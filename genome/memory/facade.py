"""The Memory facade -- user-facing API.

Combines EmbeddingProvider + MemoryStore + FactExtractor + synthesis + consolidation
into a single clean class that mirrors Mem0's API surface.
"""

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np

from genome.embeddings import EmbeddingProvider
from genome.errors import MemoryNotFoundError, ScopeError, SynthesisError
from genome.memory.cache import ResponseCache, ScopeEpochs
from genome.memory.decision_integrity import UNSEARCHABLE_OPERATORS
from genome.memory.extraction import (
    FactExtractor,
    IdentityExtractor,
    LLMCallFn,
    LLMExtractor,
)
from genome.memory.graph import MemoryEdge
from genome.memory.schema import MemoryRecord, SearchResult, _now
from genome.memory.sqlite_store import SQLiteMemoryStore
from genome.memory.store import MemoryStore
from genome.observability import get_error_capture, get_logger, get_metrics
from genome.synthesis import recombine as synthesize_embeddings


class Memory:
    """A persistent, searchable memory layer with recombination support.

    Quick start::

        from genome import Memory

        m = Memory()  # in-memory SQLite by default
        m.add("I love pour-over coffee", user_id="alice")
        results = m.search("what drinks does Alice like?", user_id="alice")
        for r in results:
            print(r.content, r.score)

    With an LLM for fact extraction::

        def claude(prompt: str) -> str:
            # your Anthropic client call here
            ...

        m = Memory(llm_call=claude)
        # Extracts "user likes pour-over coffee" and "user lives in Tokyo" as separate memories
        m.add("I love pour-over coffee and just moved to Tokyo", user_id="alice")

    With synthesis (the recombination differentiator)::

        ids = [r.id for r in m.search("...", user_id="alice", limit=3)]
        hybrid = m.synthesize(memory_ids=ids, user_id="alice",
                              operator="uniform_crossover")
    """

    def __init__(
        self,
        *,
        storage: str | Path | MemoryStore = ":memory:",
        embedding_provider: EmbeddingProvider | None = None,
        llm_call: LLMCallFn | None = None,
        extractor: FactExtractor | None = None,
        cache_size: int = 1024,
        enable_cache: bool = True,
        resolve_conflicts: bool = False,
        conflict_llm: LLMCallFn | None = None,
        conflict_topk: int = 3,
        conflict_skip_unrelated: bool = False,
        auto_extract_entities: bool = False,
        auto_fact_confidence_threshold: float = 0.7,
        auto_consolidate_threshold: int | None = None,
        auto_consolidate_target: int = 150,
        auto_consolidate_synthesize: bool = True,
        auto_consolidate_operator: str = "frequency_crossover",
        close_drain_timeout_seconds: float = 30.0,
        reranker: Any = None,
        trust_policy: Any = None,
        journal: Any = None,
        journal_key: bytes | None = None,
        journal_checkpoint: Any = None,
        decision_key: bytes | None = None,
        retry_integrity: str = "auto",
    ) -> None:
        # Store
        if isinstance(storage, MemoryStore):
            self.store = storage
        else:
            self.store = SQLiteMemoryStore(path=storage)

        # Journal (opt-in): wrap the store so every mutation - including fact,
        # entity, synthesis, and conflict-resolution writes - is recorded for
        # deterministic replay. See genome.journal.
        if journal is not None:
            from genome.journal import Journal, JournalingStore

            if not isinstance(journal, Journal):
                journal = Journal(
                    journal, key=journal_key, checkpoint=journal_checkpoint
                )
            else:
                if journal_key is not None:
                    raise ValueError(
                        "pass journal_key only with a path; a Journal instance already "
                        "carries its own key (Journal(path, key=...))"
                    )
                if journal_checkpoint is not None:
                    raise ValueError(
                        "pass journal_checkpoint only with a path; a Journal instance "
                        "already carries its own checkpoint (Journal(path, checkpoint=...))"
                    )
            self.store = JournalingStore(self.store, journal)
        elif journal_checkpoint is not None:
            raise ValueError("journal_checkpoint requires journal to be set")

        # Signs decision records. Falls back to the journal's key, so a keyed
        # journal needs no second secret. See genome.memory.decision_integrity.
        if decision_key is not None:
            if not isinstance(decision_key, (bytes, bytearray)):
                raise TypeError(
                    f"decision_key must be bytes, got {type(decision_key).__name__}"
                )
            if not decision_key:
                raise ValueError("decision_key must not be empty")
            decision_key = bytes(decision_key)
        self._decision_key = decision_key

        from genome.memory.retry_integrity import validate_retry_integrity
        self._retry_integrity = validate_retry_integrity(retry_integrity)

        # Memory firewall (opt-in). See genome.firewall: provenance tagging is
        # always available; quarantine and origin-bound authority activate when
        # a TrustPolicy is supplied.
        self._trust_policy = trust_policy

        # Embedding provider
        self.embed = embedding_provider or EmbeddingProvider()

        # Optional reranker (genome.memory.rerank.Reranker); reorders a wider
        # retrieval pool to the top-k. None = no reranking (default).
        self._reranker = reranker

        # Extractor priority: explicit > llm_call > identity
        if extractor is not None:
            self.extractor = extractor
        elif llm_call is not None:
            self.extractor = LLMExtractor(llm_call)
        else:
            self.extractor = IdentityExtractor()

        # Conflict resolution (opt-in). Requires an LLM. When True, every
        # extracted fact is checked against top-k existing memories in the
        # same scope and may ADD / UPDATE existing / DELETE existing / NONE.
        self._resolve_conflicts = resolve_conflicts
        self._conflict_topk = conflict_topk
        self._conflict_skip_unrelated = conflict_skip_unrelated
        self._conflict_llm: LLMCallFn | None = conflict_llm or llm_call
        if resolve_conflicts and self._conflict_llm is None:
            raise ValueError(
                "resolve_conflicts=True requires conflict_llm or llm_call"
            )

        # Auto entity + temporal-fact extraction on add() (opt-in). Requires
        # an LLM. When True, every successfully inserted memory triggers
        # entity extraction; for each discovered entity, a fact-detection
        # prompt produces (fact_type, value, confidence). High-confidence
        # detections become EntityFact records via record_fact().
        self._auto_extract_entities = auto_extract_entities
        self._auto_fact_threshold = auto_fact_confidence_threshold
        self._llm_for_auto: LLMCallFn | None = llm_call
        if auto_extract_entities and self._llm_for_auto is None:
            raise ValueError(
                "auto_extract_entities=True requires llm_call (or pass an LLM "
                "via llm_call)"
            )

        # Auto-consolidation trigger (opt-in). When the per-scope memory count
        # exceeds threshold, run consolidate() down to target, optionally
        # synthesizing hybrids of pruned pairs first. This is what makes
        # GENOME's recombination operators actually fire on a vanilla
        # add()+search() benchmark protocol -- without it, synthesize() and
        # consolidate() require explicit user calls.
        # WARNING (measured, benchmarks/consolidation_scale_result.txt): this
        # is a LOSSY compression knob, not a free win. At an aggressive cap
        # (threshold=300, default target=150, evidence-dense conversation)
        # answer accuracy collapsed ~5x (0.454 -> 0.09, p<1e-4) and synthesis
        # did not rescue it. Size the threshold well above the working set the
        # workload's questions actually need, and measure before enabling.
        if auto_consolidate_threshold is not None and auto_consolidate_threshold <= 0:
            raise ValueError(
                f"auto_consolidate_threshold must be positive or None, "
                f"got {auto_consolidate_threshold}"
            )
        if auto_consolidate_target <= 0:
            raise ValueError(
                f"auto_consolidate_target must be positive, "
                f"got {auto_consolidate_target}"
            )
        if (
            auto_consolidate_threshold is not None
            and auto_consolidate_target >= auto_consolidate_threshold
        ):
            raise ValueError(
                f"auto_consolidate_target ({auto_consolidate_target}) must be "
                f"strictly less than threshold ({auto_consolidate_threshold}); "
                f"otherwise consolidation cannot make progress."
            )
        self._auto_consolidate_threshold = auto_consolidate_threshold
        # Per-scope busy flags + a lock so two concurrent add() calls in the
        # same scope can't both fire consolidate. Without this, AsyncMemory
        # workloads that drive two threads through to_thread can double-prune
        # on the count==threshold boundary. The same lock guards the
        # auto-extract counter so close() can drain BOTH paths atomically.
        import threading as _t
        self._auto_consolidate_lock = _t.Lock()
        self._auto_consolidate_busy: set[tuple[str | None, str | None]] = set()
        # Counter (not set) because multiple records in the same scope can
        # be auto-extracting concurrently; track in-flight count, not just
        # "is anybody running".
        self._auto_extract_inflight = 0
        # Same pattern for explicit Memory.consolidate() calls so close()
        # can drain those too. The auto- vs explicit distinction matters
        # only because auto is gated by per-scope busy flag, while explicit
        # can run multiple times concurrently across scopes.
        self._explicit_consolidate_inflight = 0
        # Lock for record_fact()'s invalidate-previous-then-add sequence.
        # Without it, two concurrent record_fact() calls for the same
        # (entity_id, fact_type) can both find the same `prior` fact
        # (valid_until=None), both close it, both add a new fact -- result
        # is TWO simultaneously-valid facts for the same slot, which breaks
        # current_facts() and the SQL:2011 half-open interval invariant.
        self._fact_mutation_lock = _t.Lock()
        # Serializes the entity check-existing-then-create sequence so two
        # concurrent same-scope adds extracting the same new entity don't both
        # miss it and create duplicate entity records.
        self._entity_mutation_lock = _t.Lock()
        # Drain budget for close(). Default 30s covers slow LLM calls
        # (auto-extract) on real APIs without hanging tests forever.
        self._close_drain_timeout_seconds = float(close_drain_timeout_seconds)
        self._auto_consolidate_target = auto_consolidate_target
        self._auto_consolidate_synthesize = auto_consolidate_synthesize
        self._auto_consolidate_operator = auto_consolidate_operator

        # Response cache with O(1) epoch-based invalidation
        self._cache: ResponseCache | None = (
            ResponseCache(capacity=cache_size) if enable_cache else None
        )
        self._scope_epochs = ScopeEpochs()

        self._log = get_logger("memory")
        self._metrics = get_metrics()
        self._error_capture = get_error_capture()

    # ---------- add / get / update / delete ----------

    def add(
        self,
        text: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        metadata: dict | None = None,
        provenance: str | None = None,
    ) -> list[MemoryRecord]:
        """Extract facts from `text` and store each as a separate memory.

        When `resolve_conflicts=True` was passed to the constructor, each
        extracted fact is first compared against the top-K existing memories
        in the same scope; the LLM decides ADD / UPDATE / DELETE / NONE and
        only ADD-decided facts produce a new INSERT. Returns the list of
        newly-stored records.

        `provenance` declares where the content came from ("user", "system",
        "agent", "tool", "web") and is recorded on every stored record. With a
        TrustPolicy on the Memory, low-trust origins can be quarantined from
        recall and can never supersede higher-trust memories through conflict
        resolution. See genome.firewall.
        """
        # Type-guard the public boundary. Without these, a null text field, an
        # integer ORM primary key as user_id, or pre-serialized metadata each
        # crash deep inside an unrelated internal line with a stdlib error that
        # names neither the argument nor the fix.
        if not isinstance(text, str):
            raise TypeError(
                f"text must be a string, got {type(text).__name__}. "
                f"If this came from a nullable field, guard it before calling "
                f"add() -- there is nothing to remember in a null."
            )
        for name, value in (("user_id", user_id), ("agent_id", agent_id)):
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    f"{name} must be a string or None, got "
                    f"{type(value).__name__}. Integer primary keys are common "
                    f"here -- call str({name})."
                )
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError(
                f"metadata must be a dict or None, got {type(metadata).__name__}. "
                f"Pass the object itself, not a JSON string."
            )
        # Checked here, before extraction/embedding: an unpaired surrogate reaches
        # the tokenizer and dies with an opaque internal TypeError otherwise.
        from genome.memory.schema import assert_encodable_text

        assert_encodable_text(text, where="text")

        provenance_tag = None
        if provenance is not None:
            from genome.firewall import provenance_metadata

            # Validates the source name against the policy's tiers (or defaults).
            provenance_tag = provenance_metadata(self._trust_policy, provenance)

        with self._metrics.histogram(
            "memory.add.duration", tags={"user_id": user_id or ""}
        ).time():
            facts = self.extractor.extract(text)
            if not facts:
                return []
            vecs = self.embed.encode_batch(facts)
            records: list[MemoryRecord] = []
            mutated_scope = False
            for fact, vec in zip(facts, vecs, strict=True):
                if self._resolve_conflicts:
                    decision, candidate_ids = self._resolve_one(
                        fact=fact, user_id=user_id, agent_id=agent_id
                    )
                    if decision.kind == "NONE":
                        continue
                    # SECURITY: target_id is parsed from LLM output. It MUST be
                    # one of the candidates we actually showed the resolver --
                    # which were scope-filtered by search() -- else a
                    # hallucinated or injected id could mutate/delete another
                    # memory (across tenants). Membership in candidate_ids IS
                    # the scope guarantee; never pass an unvetted id to the
                    # store's raw update/delete.
                    if (
                        decision.kind in ("UPDATE", "DELETE")
                        and decision.target_id not in candidate_ids
                    ):
                        self._log.warning(
                            "conflict-resolution target_id not in candidate "
                            "set; ignoring the %s and adding the fact instead",
                            decision.kind,
                            extra={
                                "target_id": decision.target_id,
                                "user_id": user_id or "",
                                "agent_id": agent_id or "",
                            },
                        )
                        # Fall through to ADD (safe: never touch an id the
                        # resolver was never shown).
                    elif (
                        decision.kind in ("UPDATE", "DELETE")
                        and decision.target_id
                        and self._supersede_refused(decision.target_id, provenance_tag)
                    ):
                        # Origin-bound authority: a lower-trust origin can never
                        # rewrite a higher-trust memory, even when the resolver
                        # LLM was fooled into asking for it. Fall through to ADD.
                        self._log.warning(
                            "origin-bound authority refused a %s: incoming trust "
                            "is below the target's; adding instead",
                            decision.kind,
                            extra={
                                "target_id": decision.target_id,
                                "user_id": user_id or "",
                                "agent_id": agent_id or "",
                            },
                        )
                    elif decision.kind == "UPDATE" and decision.target_id:
                        updated = self.store.update(
                            decision.target_id,
                            content=fact,
                            embedding=vec,
                            metadata=None,
                        )
                        if updated is not None:
                            mutated_scope = True
                        continue
                    elif decision.kind == "DELETE" and decision.target_id:
                        from genome.memory.temporal import remove_record

                        target = self.store.get(decision.target_id)
                        if target is not None and remove_record(self, target):
                            mutated_scope = True
                        continue
                    # else: ADD -> fall through to insert
                # Per-record copy: caller-side mutation of the metadata dict
                # must not bleed into stored records, and multi-fact add()
                # must not have all records share one reference.
                record_meta = dict(metadata) if metadata else {}
                # Provenance is a trust signal; it must come ONLY from the validated
                # `provenance=` argument, never from caller-supplied metadata. Otherwise
                # a caller could pass metadata={"_provenance": {"trust": 999}} and
                # self-assign authority, defeating quarantine and origin-bound authority.
                from genome.firewall import PROVENANCE_KEY

                record_meta.pop(PROVENANCE_KEY, None)
                if provenance_tag is not None:
                    record_meta[PROVENANCE_KEY] = dict(provenance_tag)
                rec = MemoryRecord(
                    content=fact,
                    embedding=vec,
                    user_id=user_id,
                    agent_id=agent_id,
                    metadata=record_meta,
                )
                self.store.add(rec)
                records.append(rec)
                mutated_scope = True
                if self._auto_extract_entities:
                    self._auto_extract_for_record(rec)
            if mutated_scope:
                self._scope_epochs.bump(user_id, agent_id)
            self._maybe_auto_consolidate(user_id=user_id, agent_id=agent_id)
            self._metrics.counter(
                "memory.add.count", tags={"user_id": user_id or ""}
            ).inc(len(records))
            self._log.debug(
                "added memories",
                extra={"user_id": user_id, "agent_id": agent_id, "count": len(records)},
            )
        return records

    def _is_quarantined(self, record: Any) -> bool:
        """True when the trust policy holds this record out of recall.

        Centralized so every retrieval path - dense, hybrid, graph expansion, and
        synthesized-parent selection - applies the SAME quarantine test. A path that
        forgets this is a poisoning bypass, which is exactly what the firewall exists
        to prevent.
        """
        if self._trust_policy is None:
            return False
        from genome.firewall import is_quarantined

        return is_quarantined(record, self._trust_policy)

    def _supersede_refused(
        self, target_id: str, provenance_tag: dict | None
    ) -> bool:
        """Origin-bound authority check for one conflict decision.

        True when the policy forbids this supersede: the incoming fact's trust
        is strictly below the target record's. Without a policy, never refuses.
        """
        policy = self._trust_policy
        if policy is None or not getattr(policy, "supersede_requires_geq", False):
            return False
        from genome.firewall import trust_of

        target = self.store.get(target_id)
        if target is None:
            return False
        incoming_trust = (
            provenance_tag["trust"] if provenance_tag else policy.untagged_trust
        )
        return incoming_trust < trust_of(target, policy)

    def _resolve_one(
        self,
        *,
        fact: str,
        user_id: str | None,
        agent_id: str | None,
    ):
        """Consult the conflict resolver for one fact.

        Returns (ConflictDecision, candidate_ids) where candidate_ids is the
        set of memory ids actually offered to the resolver. The caller MUST
        validate any UPDATE/DELETE target_id against this set before mutating
        -- the ids are scope-filtered here, so membership enforces tenant
        isolation on the LLM-supplied target.

        Searches dense top-k existing memories in scope, ignoring parent_filter
        and the response cache (we want the freshest view, including hybrids).
        """
        from genome.memory.conflict import ConflictResolver

        existing_results = self.search(
            fact,
            user_id=user_id,
            agent_id=agent_id,
            limit=self._conflict_topk,
            filter_parents=False,
            use_cache=False,
            mode="dense",
        )
        # Decisions are not facts to be superseded. Offering one would let the
        # resolver rewrite it, or drop a new fact as a duplicate of an outcome.
        existing_results = [
            r for r in existing_results if not self._is_decision(r.record)
        ]
        existing = [(r.id, r.content) for r in existing_results]
        candidate_ids = {r.id for r in existing_results}
        resolver = ConflictResolver(self._conflict_llm)
        if self._conflict_skip_unrelated:
            decision = resolver.decide_with_skip(new_fact=fact, existing=existing)
        else:
            decision = resolver.decide(new_fact=fact, existing=existing)
        return decision, candidate_ids

    AUTO_FACT_DETECTION_PROMPT = """\
You analyze a single atomic fact about a user and extract one structured
attribute if present.

Fact: {fact}

Output exactly:
FACT_TYPE: <one of: location, employer, occupation, relationship, preference, age, none>
VALUE: <the attribute value, e.g. "Tokyo" or "Google">
CONFIDENCE: <a float 0.0-1.0>

If no clean attribute can be extracted, output FACT_TYPE: none and CONFIDENCE: 0.0.
"""

    def _auto_extract_for_record(self, rec: MemoryRecord) -> None:
        """If auto_extract_entities is on, run entity extraction + fact detection.

        Increments _auto_extract_inflight for the lifetime of this call so
        Memory.close() can drain in-flight LLM calls before tearing down the
        store. Without this, AsyncMemory + close() can race and the
        post-LLM `self.related()` / `self.record_fact()` hits a closed store.
        """
        if self._llm_for_auto is None:
            return
        with self._auto_consolidate_lock:
            self._auto_extract_inflight += 1
        try:
            self._auto_extract_for_record_impl(rec)
        finally:
            with self._auto_consolidate_lock:
                self._auto_extract_inflight -= 1

    def _auto_extract_for_record_impl(self, rec: MemoryRecord) -> None:
        """Inner implementation -- the in-flight counter wraps this."""
        from genome.memory.entities import (
            LLMEntityExtractor,
            persist_entities_for_memory,
        )

        try:
            persist_entities_for_memory(
                self, rec, LLMEntityExtractor(self._llm_for_auto)
            )
        except Exception as e:  # noqa: BLE001 - log + continue
            self._log.debug(
                "auto-entity-extract failed; skipping",
                extra={"record_id": rec.id, "error": repr(e)},
            )
            return

        # Find entities just linked from this record via MENTIONS edges.
        # Relation constant lives in genome.memory.entities as "mentions".
        from genome.memory.entities import MENTIONS as _MENTIONS

        entities = self.related(
            rec.id,
            relation=_MENTIONS,
            direction="out",
            user_id=rec.user_id,
            agent_id=rec.agent_id,
        )
        if not entities:
            return

        prompt = self.AUTO_FACT_DETECTION_PROMPT.format(fact=rec.content)
        try:
            response = self._llm_for_auto(prompt)
        except Exception as e:  # noqa: BLE001 - log + continue
            self._log.debug(
                "auto-fact-detection LLM call failed; skipping",
                extra={"record_id": rec.id, "error": repr(e)},
            )
            return
        fact_type, value, confidence = self._parse_fact_detection(response)
        if not fact_type or fact_type == "none":
            return
        if not value:
            # Empty/missing VALUE -- LLM omitted the field. Don't record an
            # empty fact; that would silently pollute the temporal KG.
            return
        if confidence < self._auto_fact_threshold:
            return

        for entity in entities:
            try:
                self.record_fact(
                    entity.id,
                    fact_type=fact_type,
                    value=value,
                    source_memory_id=rec.id,
                    confidence=confidence,
                )
            except Exception as e:  # noqa: BLE001 - log + continue
                self._log.debug(
                    "auto-record-fact failed; skipping",
                    extra={"entity_id": entity.id, "error": repr(e)},
                )

    def _maybe_auto_consolidate(
        self, *, user_id: str | None, agent_id: str | None
    ) -> None:
        """Trigger consolidation if scope size exceeds threshold."""
        if self._auto_consolidate_threshold is None:
            return
        scope_key = (user_id, agent_id)
        # Serialize concurrent triggers per-scope: if a consolidation is
        # already running for this scope, skip. Two threads hitting count
        # == threshold simultaneously must NOT both call consolidate.
        with self._auto_consolidate_lock:
            if scope_key in self._auto_consolidate_busy:
                return
            scope_count = self.store.count(user_id=user_id, agent_id=agent_id)
            if scope_count <= self._auto_consolidate_threshold:
                return
            self._auto_consolidate_busy.add(scope_key)
        from genome.memory.consolidation import consolidate as _consolidate

        try:
            try:
                result = _consolidate(
                    self.store,
                    user_id=user_id,
                    agent_id=agent_id,
                    max_memories=self._auto_consolidate_target,
                    synthesize_before_prune=self._auto_consolidate_synthesize,
                    synthesis_operator=self._auto_consolidate_operator,
                    trust_policy=self._trust_policy,
                )
            except Exception as e:  # noqa: BLE001 - log + continue
                self._log.warning(
                    "auto-consolidation failed; scope left at current size",
                    extra={
                        "user_id": user_id,
                        "agent_id": agent_id,
                        "before": scope_count,
                        "error": repr(e),
                    },
                )
                return
            self._scope_epochs.bump(user_id, agent_id)
            self._log.info(
                "auto-consolidation fired",
                extra={
                    "user_id": user_id,
                    "agent_id": agent_id,
                    "before": scope_count,
                    "kept": result.kept,
                    "pruned": result.pruned,
                    "synthesized": result.synthesized,
                },
            )
        finally:
            # Always release the busy flag, even on raise/return paths above.
            with self._auto_consolidate_lock:
                self._auto_consolidate_busy.discard(scope_key)

    @staticmethod
    def _parse_fact_detection(response: str) -> tuple[str | None, str | None, float]:
        ftype: str | None = None
        value: str | None = None
        conf = 0.0
        for line in response.splitlines():
            line = line.strip()
            if line.upper().startswith("FACT_TYPE:"):
                raw = line.split(":", 1)[1].strip().lower()
                ftype = raw or None
            elif line.upper().startswith("VALUE:"):
                # Reject empty values so we don't store ("location", "")
                # facts when the LLM omits the field.
                raw = line.split(":", 1)[1].strip()
                value = raw or None
            elif line.upper().startswith("CONFIDENCE:"):
                try:
                    conf = float(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
        return ftype, value, conf

    @staticmethod
    def _is_decision(record: MemoryRecord) -> bool:
        from genome.memory.decisions import PROTECTED_DECISION_OPERATORS

        return record.operator in PROTECTED_DECISION_OPERATORS

    def _refuse_if_decision(self, record: MemoryRecord, action: str) -> None:
        if self._is_decision(record):
            from genome.memory.decisions import DecisionProtectedError

            raise DecisionProtectedError(
                f"refusing to {action} protected decision record {record.id}"
            )

    def get(
        self,
        memory_id: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        include_quarantined: bool = False,
    ) -> MemoryRecord | None:
        """Get a single memory by id. Touches accessed_at (post-touch snapshot).

        If `user_id` and/or `agent_id` are given, the returned record must also
        match that scope -- returns None if the id exists under a different
        scope. Use this to prevent cross-tenant reads in a multi-tenant
        deployment.
        """
        probe = self.store.get(memory_id)
        if probe is None:
            return None
        if user_id is not None and probe.user_id != user_id:
            return None
        if agent_id is not None and probe.agent_id != agent_id:
            return None
        # Knowing an id must not be a way around quarantine: add() hands the id
        # back to the writer, so an agent that ingested hostile content could
        # simply fetch it straight back by id and feed it to the model.
        if not include_quarantined and self._is_quarantined(probe):
            return None
        self.store.touch(memory_id)
        # Patch the in-memory copy to reflect the touch -- saves a round-trip
        # and closes the TOCTOU window between touch() and a second get().
        probe.access_count += 1
        probe.accessed_at = _now()
        return probe

    def update(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        metadata: dict | None = None,
        re_embed: bool = True,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> MemoryRecord | None:
        """Update a memory's content and/or metadata. If content changes and
        `re_embed` is True (default), the embedding is recomputed.

        If `user_id`/`agent_id` are given, the target must match that scope or
        the update is refused (returns None). Prevents cross-tenant writes.

        Raises DecisionProtectedError for a decision record: those are immutable.
        """
        existing = self.store.get(memory_id)
        if existing is None:
            return None
        if user_id is not None and existing.user_id != user_id:
            return None
        if agent_id is not None and existing.agent_id != agent_id:
            return None
        self._refuse_if_decision(existing, "update")
        new_embedding: np.ndarray | None = None
        if content is not None and re_embed:
            new_embedding = self.embed.encode(content)
        result = self.store.update(
            memory_id,
            content=content,
            embedding=new_embedding,
            metadata=metadata,
        )
        if result is not None:
            self._scope_epochs.bump(result.user_id, result.agent_id)
        return result

    def delete(
        self,
        memory_id: str,
        *,
        erase: bool = False,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> bool:
        """Delete a memory. Returns True if something was deleted.

        A deleted fact disappears from search, timelines and current facts, but
        `facts_known_at` still shows it for times before the deletion. Deleting an
        entity does the same to the entity and its facts. Any other memory is
        deleted outright.

        `erase=True` is the privacy delete: nothing is kept. It also works on a fact
        or entity that was already deleted. It does not reach copies held elsewhere:
        the evidence inside decision records, memories the fact came from, or a
        journal. `reset` erases a whole scope, decisions included.

        If `user_id`/`agent_id` are given, the target must match scope; returns
        False without deleting if the record is out-of-scope. Prevents
        cross-tenant deletion.

        Raises DecisionProtectedError for a decision record; use
        `admin_delete_decision` to remove one deliberately. Deleting the entity
        or the facts a decision cites leaves the decision and its copy of the
        evidence intact.
        """
        from genome.memory.temporal import remove_record

        existing = self.store.get(memory_id)
        if existing is None and erase:
            existing = self.store.get_retired(memory_id)
        if existing is None:
            return False
        if user_id is not None and existing.user_id != user_id:
            return False
        if agent_id is not None and existing.agent_id != agent_id:
            return False
        self._refuse_if_decision(existing, "delete")
        result = remove_record(self, existing, erase=erase)
        if result:
            self._scope_epochs.bump(existing.user_id, existing.agent_id)
        return result

    # ---------- search ----------

    def search(
        self,
        query: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        limit: int = 10,
        filter_parents: bool = True,
        exclude_ids: set[str] | None = None,
        use_cache: bool = True,
        mode: str = "dense",
        reranker: Any = None,
        rerank_pool: int = 50,
    ) -> list[SearchResult]:
        """Cosine search for the top-k most similar memories within scope.

        If a `reranker` is provided (or one was set on the Memory), the base retrieval
        pulls a wider pool of `rerank_pool` candidates and the reranker reorders them to
        the top `limit` -- a large retrieval-quality gain (LoCoMo gold-evidence hit@10
        0.732 -> 0.792). See genome.memory.rerank.

        `mode` controls retrieval strategy:
            - "dense" (default): pure cosine similarity on embeddings (legacy)
            - "hybrid": BM25 + dense via Reciprocal Rank Fusion

        `filter_parents` (default True) removes any memory whose id is in another
        memory's `parents` list -- preventing parents from crowding out hybrids,
        per the v0.2 validation finding.

        `use_cache` (default True) enables the response cache. Identical queries
        against unchanged scopes return cached results without re-computing the
        embedding or re-scoring. The cache invalidates automatically on
        add/update/delete/reset. The cache key includes `mode` so dense and
        hybrid results for the same query do not collide.
        """
        if mode not in {"dense", "hybrid", "graph"}:
            raise ValueError(
                f"mode must be 'dense', 'hybrid' or 'graph', got {mode!r}"
            )
        # A negative limit used to hit Python slice semantics downstream
        # (scored[:-1]), silently returning all-but-the-last result. Silent
        # truncation is worse than a crash: it looks like it worked.
        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError(f"limit must be an int, got {type(limit).__name__}")
        if limit < 0:
            raise ValueError(
                f"limit must be >= 0, got {limit}. genome has no 'unlimited' "
                f"sentinel; pass an explicit count."
            )
        if mode == "graph":
            return self._graph_search(
                query, user_id=user_id, agent_id=agent_id, limit=limit,
                filter_parents=filter_parents, exclude_ids=exclude_ids,
                use_cache=use_cache,
            )
        with self._metrics.histogram(
            "memory.search.duration", tags={"user_id": user_id or ""}
        ).time():
            _rr = reranker if reranker is not None else getattr(self, "_reranker", None)
            fetch = max(limit, rerank_pool) if _rr else limit
            cache_usable = (
                use_cache and self._cache is not None and exclude_ids is None
                and _rr is None
            )
            if cache_usable:
                epoch = self._scope_epochs.current(user_id, agent_id)
                cached = self._cache.get(
                    query, user_id, agent_id, limit, filter_parents, epoch,
                    mode=mode,
                )
                if cached is not None:
                    self._metrics.counter(
                        "memory.search.cache_hit", tags={"user_id": user_id or ""}
                    ).inc()
                    return cached

            q = self.embed.encode(query)
            exclude = set(exclude_ids or set())
            quarantine_active = (
                self._trust_policy is not None
                and getattr(self._trust_policy, "recall_min_trust", None) is not None
            )
            if filter_parents or quarantine_active:
                in_scope = self.store.list_by_scope(user_id=user_id, agent_id=agent_id)
                if filter_parents:
                    parent_ids: set[str] = set()
                    for rec in in_scope:
                        parent_ids.update(rec.parents)
                    exclude |= parent_ids
                if quarantine_active:
                    from genome.firewall import is_quarantined

                    exclude |= {
                        rec.id
                        for rec in in_scope
                        if is_quarantined(rec, self._trust_policy)
                    }

            if mode == "dense":
                results = self.store.search(
                    q,
                    user_id=user_id,
                    agent_id=agent_id,
                    limit=fetch,
                    exclude_ids=exclude or None,
                )
            else:  # hybrid
                from genome.memory.hybrid import HybridScorer

                # Pull a wider dense window so RRF has room to re-rank
                dense_window = max(50, fetch * 5)
                dense_raw = self.store.search(
                    q,
                    user_id=user_id,
                    agent_id=agent_id,
                    limit=dense_window,
                    exclude_ids=exclude or None,
                )
                # Build BM25 corpus from same scope, excluding filtered ids
                in_scope_recs = self.store.list_by_scope(
                    user_id=user_id, agent_id=agent_id
                )
                corpus = {
                    r.id: r.content
                    for r in in_scope_recs
                    if r.id not in exclude and r.operator not in UNSEARCHABLE_OPERATORS
                }
                dense_pairs = [(r.id, r.score) for r in dense_raw]
                fused = HybridScorer().fuse(
                    query=query, dense_results=dense_pairs, corpus=corpus
                )
                # Re-hydrate SearchResult in fused order, top `limit`.
                # SearchResult is (record: MemoryRecord, score: float).
                by_id = {r.id: r for r in dense_raw}
                results = []
                for fid, fscore in fused[:fetch]:
                    if fid in by_id:
                        sr = by_id[fid]
                        sr.score = float(fscore)
                        results.append(sr)
                    else:
                        rec = self.store.get(fid)
                        if rec is not None:
                            results.append(SearchResult(record=rec, score=float(fscore)))

            if _rr is not None:                       # rerank the wider pool -> top `limit`
                results = _rr.rerank(query, results, top_k=limit)
            for r in results:
                self.store.touch(r.id)

            if cache_usable:
                self._cache.put(
                    query, user_id, agent_id, limit, filter_parents, epoch,
                    results, mode=mode,
                )
            self._metrics.counter(
                "memory.search.count", tags={"user_id": user_id or ""}
            ).inc()
        return results

    def search_quarantined(
        self,
        query: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        limit: int = 10,
    ) -> list[SearchResult]:
        """Search ONLY the memories the trust policy holds out of normal recall.

        Quarantine must be inspectable, not silent: this is how an operator (or
        a review step) sees what untrusted-origin content is being withheld, and
        decides whether to re-ingest any of it at a higher trust.
        """
        from genome.firewall import is_quarantined

        if self._trust_policy is None:
            return []
        held = {
            rec.id
            for rec in self.store.list_by_scope(user_id=user_id, agent_id=agent_id)
            if is_quarantined(rec, self._trust_policy)
        }
        if not held:
            return []
        q = self.embed.encode(query)
        results = self.store.search(
            q, user_id=user_id, agent_id=agent_id, limit=limit + len(held)
        )
        return [r for r in results if r.id in held][:limit]

    # ---------- synthesize (the differentiator) ----------

    def synthesize(
        self,
        memory_ids: list[str],
        *,
        operator: str = "uniform_crossover",
        user_id: str | None = None,
        agent_id: str | None = None,
        content: str | None = None,
        metadata: dict | None = None,
        **operator_kwargs: Any,
    ) -> MemoryRecord:
        """Create a new memory whose embedding is a recombination of the given
        parent memories.

        Parameters
        ----------
        memory_ids : list of existing memory ids (>=2)
        operator : name of a registered N-parent operator
            (see `genome.synthesis.N_PARENT_OPERATORS`)
        user_id, agent_id : scope for the new hybrid memory
        content : optional explicit content string. If None, defaults to a
            compact summary like "hybrid of <A> + <B>".
        metadata : optional extra metadata; provenance is added automatically.

        Raises
        ------
        ValueError if fewer than 2 ids given or any id is not found.
        """
        if len(memory_ids) < 2:
            raise SynthesisError(
                f"synthesize needs at least 2 parent memory ids, got {len(memory_ids)}",
                hint="Pass at least 2 ids from Memory.search() or .list_all().",
            )
        parents: list[MemoryRecord] = []
        for mid in memory_ids:
            p = self.store.get(mid)
            if p is None:
                raise MemoryNotFoundError(mid)
            parents.append(p)

        # Tenant isolation: if caller specifies a scope, every parent MUST
        # live in that same scope. This prevents an attacker from passing
        # another tenant's memory_ids to leak their content into a hybrid
        # created in the attacker's scope (cross-tenant data leak).
        if user_id is not None:
            mismatched = [p.id for p in parents if p.user_id != user_id]
            if mismatched:
                raise ScopeError(
                    f"parent memories {mismatched} not in user_id={user_id!r}",
                    hint=(
                        "All parents must belong to the same user_id as the "
                        "hybrid. Pass memory_ids obtained from Memory.search("
                        "user_id=...) to avoid cross-tenant leaks."
                    ),
                )
        if agent_id is not None:
            mismatched = [p.id for p in parents if p.agent_id != agent_id]
            if mismatched:
                raise ScopeError(
                    f"parent memories {mismatched} not in agent_id={agent_id!r}",
                    hint="All parents must match the specified agent_id.",
                )
        # If no scope given, enforce that all parents share the same scope --
        # refuse silent cross-scope synthesis.
        parent_scopes = {(p.user_id, p.agent_id) for p in parents}
        if len(parent_scopes) > 1:
            raise ScopeError(
                f"parent memories span multiple scopes: {parent_scopes}",
                hint=(
                    "All parents must share the same (user_id, agent_id). "
                    "Filter by scope before passing ids to synthesize()."
                ),
            )

        hybrid_embedding = synthesize_embeddings(
            [p.embedding for p in parents], operator=operator, **operator_kwargs
        )

        if content is None:
            short = [p.content[:40] for p in parents]
            content = f"hybrid of: {' + '.join(short)}"
        meta = dict(metadata or {})
        meta.setdefault("parent_contents", [p.content for p in parents])
        # A hybrid must not launder quarantined content into a fresh, trusted
        # record. Provenance is caller-controlled (stripped above), so derive the
        # hybrid's trust as the MINIMUM of its parents': a synthesis of untrusted
        # inputs is at most as trusted as its least-trusted input.
        from genome.firewall import PROVENANCE_KEY, trust_of

        meta.pop(PROVENANCE_KEY, None)
        if self._trust_policy is not None:
            min_trust = min(trust_of(p, self._trust_policy) for p in parents)
            worst = min(
                parents, key=lambda p: trust_of(p, self._trust_policy)
            )
            worst_tag = (worst.metadata or {}).get(PROVENANCE_KEY) or {}
            meta[PROVENANCE_KEY] = {
                "source": worst_tag.get("source", "synthesized"),
                "trust": min_trust,
            }

        rec = MemoryRecord(
            content=content,
            embedding=hybrid_embedding,
            user_id=user_id,
            agent_id=agent_id,
            parents=[p.id for p in parents],
            operator=operator,
            metadata=meta,
        )
        self.store.add(rec)
        self._scope_epochs.bump(user_id, agent_id)
        return rec

    # ---------- graph relations (v0.4) ----------

    def link(
        self,
        from_id: str,
        to_id: str,
        relation: str,
        *,
        weight: float = 1.0,
        metadata: dict | None = None,
    ) -> MemoryEdge:
        """Create a typed directed edge between two memories.

        Endpoints must be in the same (user_id, agent_id) scope. Cross-scope
        links are refused to prevent tenant-boundary pollution (which would then
        leak via `related()`).
        """
        a = self.store.get(from_id)
        if a is None:
            raise MemoryNotFoundError(from_id)
        b = self.store.get(to_id)
        if b is None:
            raise MemoryNotFoundError(to_id)
        if a.user_id != b.user_id or a.agent_id != b.agent_id:
            raise ScopeError(
                f"link endpoints are in different scopes: "
                f"{from_id}=({a.user_id},{a.agent_id}) vs "
                f"{to_id}=({b.user_id},{b.agent_id})",
                hint=(
                    "Edges must connect memories in the same (user_id, "
                    "agent_id) scope. Cross-tenant links would leak memories "
                    "via related()."
                ),
            )
        edge = MemoryEdge(
            from_id=from_id,
            to_id=to_id,
            relation=relation,
            weight=weight,
            metadata=dict(metadata) if metadata else {},
        )
        stored = self.store.add_edge(edge)
        # Edges affect related() results; bump the endpoint scope so cached
        # graph-based queries invalidate.
        self._scope_epochs.bump(a.user_id, a.agent_id)
        return stored

    def unlink(
        self,
        edge_id: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> bool:
        """Delete an edge by id. Returns True if deleted.

        If `user_id`/`agent_id` are given, the edge's `from` endpoint must match
        that scope or the call is refused (returns False). Prevents cross-tenant
        edge deletion via guessed UUIDs.
        """
        edge = self.store.get_edge(edge_id)
        if edge is None:
            return False
        if user_id is not None or agent_id is not None:
            a = self.store.get(edge.from_id)
            if a is None:
                return False
            if user_id is not None and a.user_id != user_id:
                return False
            if agent_id is not None and a.agent_id != agent_id:
                return False
        result = self.store.delete_edge(edge_id)
        if result:
            a = self.store.get(edge.from_id)
            if a is not None:
                self._scope_epochs.bump(a.user_id, a.agent_id)
        return result

    def _graph_search(
        self,
        query: str,
        *,
        user_id: str | None,
        agent_id: str | None,
        limit: int,
        filter_parents: bool,
        exclude_ids: set[str] | None,
        use_cache: bool,
        seed_k: int | None = None,
        expand_per_entity: int = 12,
    ) -> list[SearchResult]:
        """Multi-hop graph retrieval.

        Dense-seed, then expand along the entity graph: for each seed memory,
        follow its MENTIONS edges to entities, and pull other memories that
        mention those same entities (co-mention siblings). This surfaces
        evidence scattered across non-adjacent turns that a single-shot cosine
        search misses -- the multi-hop aggregation case ("what do BOTH X and Y
        like?"). Candidates are re-ranked by cosine to the query plus a bonus
        proportional to how many seed-entities point at them (co-mention
        strength = a cheap stand-in for personalized-PageRank centrality).

        Falls back to the seed ranking when no entity graph exists in scope, so
        it is safe on data ingested without entity extraction.
        """
        from genome.memory.entities import (
            ENTITY_OPERATOR,
            MENTIONS,
            list_entities,
        )

        # Strong base: the best-performing retrieval (dense + parent filter, the
        # top config on LoCoMo). Returned UNCHANGED unless the question is
        # genuinely multi-hop -- so genome-graph is never-worse-than-baseline by
        # construction, and only diverges on the questions the graph targets.
        base = self.search(
            query, user_id=user_id, agent_id=agent_id, limit=limit,
            filter_parents=filter_parents, exclude_ids=exclude_ids,
            use_cache=use_cache, mode="dense",
        )
        if not base:
            return []

        # Query-anchor: which known entities are NAMED in the question? Multi-hop
        # questions reference the specific entities whose scattered facts must be
        # joined. Expanding along ONLY those (not along every entity in every
        # seed) is what keeps precision -- the v1 failure expanded blindly.
        qlow = query.casefold()
        named: list[MemoryRecord] = []
        for e in list_entities(self, user_id=user_id, agent_id=agent_id):
            name = str(e.metadata.get("entity_name", "")).strip().casefold()
            if len(name) >= 3 and name in qlow:
                named.append(e)
        # Gate: need >= 2 distinct named entities to call it multi-hop.
        if len(named) < 2:
            return base

        q = self.embed.encode(query)
        qn = float(np.linalg.norm(q)) or 1.0

        def cos(rec: MemoryRecord) -> float:
            e = rec.embedding
            en = float(np.linalg.norm(e)) or 1.0
            return float(e @ q) / (en * qn)

        base_ids = {r.record.id for r in base}
        # Relevance floor: candidates must be near the retrieval boundary, i.e.
        # at least (weakest kept hit - margin) -- admits near-miss evidence, not
        # deep off-topic noise. This is the guard the v1 design lacked.
        floor = min(cos(r.record) for r in base) - 0.05

        cand: dict[str, tuple[MemoryRecord, int]] = {}
        for e in named:
            for m in self.related(
                e.id, relation=MENTIONS, direction="in",
                user_id=user_id, agent_id=agent_id,
            )[:expand_per_entity]:
                if m.id in base_ids or m.operator == ENTITY_OPERATOR:
                    continue
                if self._is_quarantined(m):
                    continue  # a quarantined memory must not re-enter via graph mode
                if cos(m) < floor:
                    continue  # relevance gate
                rec, n = cand.get(m.id, (m, 0))
                cand[m.id] = (rec, n + 1)  # n = # named entities co-mentioned
        if not cand:
            return base

        # Add a small number of the best query-anchored candidates, replacing
        # only the weakest base hits (fixed top-k, additive-in-spirit).
        m_slots = min(max(1, limit // 6), len(cand))
        cand_ranked = sorted(
            cand.values(), key=lambda t: (t[1], cos(t[0])), reverse=True,
        )[:m_slots]
        base_ranked = sorted(base, key=lambda r: cos(r.record), reverse=True)
        out: list[SearchResult] = [
            SearchResult(record=rec, score=cos(rec) + 0.02 * n)
            for rec, n in cand_ranked
        ]
        for r in base_ranked[: limit - len(out)]:
            out.append(SearchResult(record=r.record, score=cos(r.record)))
        out.sort(key=lambda s: s.score, reverse=True)
        return out[:limit]

    def related(
        self,
        memory_id: str,
        relation: str | None = None,
        *,
        direction: str = "out",
        user_id: str | None = None,
        agent_id: str | None = None,
        include_quarantined: bool = False,
    ) -> list[MemoryRecord]:
        """Get memories linked from/to this one.

        direction='out' returns targets of outgoing edges (default).
        direction='in'  returns sources of incoming edges.
        direction='both' returns the union.

        If `user_id`/`agent_id` are given, only returns memories that match
        that scope. Given `link()` refuses cross-scope edges this is a defense
        in depth -- enforces scope on historical data from before the link()
        fix, and on records created via direct store manipulation.

        Quarantine applies here too: with a TrustPolicy that quarantines low-trust
        origins, graph traversal must not become the side door that recall closed.
        Pass `include_quarantined=True` to inspect held-back neighbors deliberately.
        """
        if direction not in {"out", "in", "both"}:
            raise ValueError(f"direction must be out/in/both, got {direction!r}")
        ids: set[str] = set()
        if direction in {"out", "both"}:
            for e in self.store.edges_from(memory_id, relation=relation):
                ids.add(e.to_id)
        if direction in {"in", "both"}:
            for e in self.store.edges_to(memory_id, relation=relation):
                ids.add(e.from_id)
        out: list[MemoryRecord] = []
        for i in ids:
            rec = self.store.get(i)
            if rec is None:
                continue
            if user_id is not None and rec.user_id != user_id:
                continue
            if agent_id is not None and rec.agent_id != agent_id:
                continue
            if not include_quarantined and self._is_quarantined(rec):
                continue
            out.append(rec)
        return out

    def edges_of(
        self,
        memory_id: str,
        relation: str | None = None,
        direction: str = "out",
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> list[MemoryEdge]:
        """Return the edges themselves (not the linked memories). Useful for introspection.

        If `user_id`/`agent_id` are given, the anchor `memory_id` must match
        that scope or an empty list is returned. Prevents cross-tenant edge
        enumeration via guessed UUIDs.
        """
        if user_id is not None or agent_id is not None:
            anchor = self.store.get(memory_id)
            if anchor is None:
                return []
            if user_id is not None and anchor.user_id != user_id:
                return []
            if agent_id is not None and anchor.agent_id != agent_id:
                return []
        if direction == "out":
            return self.store.edges_from(memory_id, relation=relation)
        if direction == "in":
            return self.store.edges_to(memory_id, relation=relation)
        if direction == "both":
            return self.store.edges_from(memory_id, relation=relation) + \
                self.store.edges_to(memory_id, relation=relation)
        raise ValueError(f"direction must be out/in/both, got {direction!r}")

    # ---------- housekeeping ----------

    def count(
        self, *, user_id: str | None = None, agent_id: str | None = None
    ) -> int:
        """Count memories in the given scope."""
        return self.store.count(user_id=user_id, agent_id=agent_id)

    def list_all(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        include_quarantined: bool = False,
    ) -> list[MemoryRecord]:
        """List all memories in the given scope. No ordering guarantee.

        Quarantined records are withheld like they are in search(): listing is a
        recall path too, and a caller that iterates list_all() to build context for
        a model would otherwise hand it the exact content quarantine excluded. Pass
        `include_quarantined=True` to inspect what is being held back.
        """
        records = self.store.list_by_scope(user_id=user_id, agent_id=agent_id)
        if include_quarantined:
            return records
        return [r for r in records if not self._is_quarantined(r)]

    def reset(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> int:
        """Delete everything in scope. Returns the count deleted, history included.

        WARNING: if both user_id and agent_id are None, this wipes every tenant.

        This is the full erasure call: decision records, retry revocations, refused
        retries and the notes left by `admin_delete_decision` go too, although `update` and `delete` refuse to
        touch them, and so do deleted facts kept for `facts_known_at`. A journal, if
        configured, keeps its own lines.
        """
        scope = {"user_id": user_id, "agent_id": agent_id}
        # The locks keep a concurrent delete from moving a fact into history after
        # history was listed, and a concurrent retry, here or in another process, from
        # saving a decision or a refusal that the listing missed.
        with self._fact_mutation_lock, self.store.exclusive():
            records = [*self.store.list_by_scope(**scope), *self.store.list_retired(**scope)]
            for r in records:
                self.store.delete(r.id)
        if records:
            self._scope_epochs.bump(user_id, agent_id)
            # If caller omitted both filters, this wiped everything --
            # invalidate all cached entries, not just this (None, None) epoch.
            if user_id is None and agent_id is None and self._cache is not None:
                self._cache.clear()
        return len(records)

    @property
    def cache_stats(self):
        """Return a frozen snapshot of ResponseCache stats, or None if disabled.

        Snapshot semantics: each call returns a fresh `CacheStats` copy so that
        a captured value reflects the cache state at the time of the call. The
        underlying counters keep mutating, but your local reference does not.
        """
        if self._cache is None:
            return None
        import dataclasses
        return dataclasses.replace(self._cache.stats)

    def clear_cache(self) -> None:
        """Manually clear the response cache."""
        if self._cache is not None:
            self._cache.clear()

    def consolidate(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        max_memories: int = 500,
        half_life_days: float = 30.0,
        synthesize_before_prune: bool = False,
        synthesis_operator: str = "frequency_crossover",
    ):
        """Prune to `max_memories` by fitness (access count + recency + density).

        If `synthesize_before_prune`, pairs of about-to-be-pruned memories are
        first recombined into hybrids so their information lives on in compressed
        form. This is genome's "sleep cycle" in miniature.

        Returns a ConsolidationResult with before/kept/pruned/synthesized counts.
        """
        # Track in-flight so close() can drain explicit consolidate calls
        # before tearing down the store. Without this, m.consolidate() in
        # one thread + m.close() in another races on the SQLite connection.
        with self._auto_consolidate_lock:
            self._explicit_consolidate_inflight += 1
        try:
            from genome.memory.consolidation import consolidate as _consolidate
            result = _consolidate(
                self.store,
                user_id=user_id,
                agent_id=agent_id,
                max_memories=max_memories,
                half_life_days=half_life_days,
                synthesize_before_prune=synthesize_before_prune,
                synthesis_operator=synthesis_operator,
                trust_policy=self._trust_policy,
            )
            # Invalidate cached search results for this scope: consolidation
            # prunes (and may synthesize) records, so a stale cache would
            # otherwise serve just-deleted memories and hide new hybrids. The
            # auto-consolidate path bumps too; the explicit API must match.
            self._scope_epochs.bump(user_id, agent_id)
            return result
        finally:
            with self._auto_consolidate_lock:
                self._explicit_consolidate_inflight -= 1

    # ---------- Entity graph (v0.5) ----------

    def extract_entities(
        self,
        memory_id: str,
        *,
        extractor: Any = None,
        llm_call: LLMCallFn | None = None,
    ):
        """Extract entities from a memory's content, persist them as entity
        records, and link via MENTIONS edges. Entity relations also link between
        entities.

        If `extractor` is provided, it's used directly. Else if `llm_call` is
        provided, an `LLMEntityExtractor` is built. Else a regex-only fallback.

        Returns an EntityPersistResult.
        """
        from genome.memory.entities import (
            LLMEntityExtractor,
            RegexEntityExtractor,
            persist_entities_for_memory,
        )
        rec = self.store.get(memory_id)
        if rec is None:
            raise MemoryNotFoundError(memory_id)
        if extractor is None:
            extractor = (
                LLMEntityExtractor(llm_call) if llm_call is not None
                else RegexEntityExtractor()
            )
        return persist_entities_for_memory(self, rec, extractor)

    def find_or_create_entity(
        self, name: str, *, user_id: str | None = None, agent_id: str | None = None
    ) -> MemoryRecord:
        """The entity with this name in this scope, created if there is none."""
        from genome.memory.entities import find_or_create_entity as _fce
        return _fce(self, name, user_id=user_id, agent_id=agent_id)

    def list_entities(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        entity_type: str | None = None,
    ) -> list[MemoryRecord]:
        """List entity records in scope, optionally filtered by type."""
        from genome.memory.entities import list_entities as _le
        return _le(
            self, user_id=user_id, agent_id=agent_id, entity_type=entity_type
        )

    def memories_mentioning(
        self,
        entity_id: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> list[MemoryRecord]:
        """Return memories that mention the given entity, confined to `user_id`/
        `agent_id` when given. Quarantined memories are excluded (see `related`)."""
        from genome.memory.entities import memories_mentioning as _mm
        return _mm(self, entity_id, user_id=user_id, agent_id=agent_id)

    # ---------- Temporal knowledge graph (v1.1) ----------

    def record_fact(
        self,
        entity_id: str,
        fact_type: str,
        value: str,
        *,
        valid_from: float | None = None,
        source_memory_id: str | None = None,
        confidence: float = 1.0,
        invalidate_previous: bool = True,
        believed_by: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
    ):
        """Record a new fact about an entity. Closes prior current fact of
        the same type AND believer (unless invalidate_previous=False).

        Pass `user_id`/`agent_id` to assert the caller's tenant: the entity and the
        source memory must both belong to it, or ScopeError is raised. Multi-tenant
        callers should always pass it - it is what stops a caller from writing facts
        onto another tenant's entity.

        Returns an EntityFact. See `genome.memory.temporal` for details.
        """
        from genome.memory.temporal import record_fact as _rf
        return _rf(
            self, entity_id, fact_type, value,
            valid_from=valid_from,
            source_memory_id=source_memory_id,
            confidence=confidence,
            invalidate_previous=invalidate_previous,
            believed_by=believed_by,
            user_id=user_id,
            agent_id=agent_id,
        )

    def invalidate_fact(self, fact_id: str, *, at: float | None = None):
        """Mark a fact as no longer true from `at` (default: now) onward.

        Only ever shortens a fact. Invalidating at or after its current end is a
        no-op; before its start raises GenomeError.
        """
        from genome.memory.temporal import invalidate_fact as _if
        return _if(self, fact_id, at=at)

    def entity_timeline(
        self, entity_id: str, *, user_id: str | None = None,
        agent_id: str | None = None,
    ):
        """Return all facts about an entity, newest first, confined to the scope."""
        from genome.memory.temporal import entity_timeline as _et
        return _et(self, entity_id, user_id=user_id, agent_id=agent_id)

    def current_facts(
        self, entity_id: str, *, user_id: str | None = None,
        agent_id: str | None = None,
    ):
        """Return currently-true facts about an entity, confined to the scope given."""
        from genome.memory.temporal import current_facts as _cf
        return _cf(self, entity_id, user_id=user_id, agent_id=agent_id)

    def facts_valid_at(
        self, entity_id: str, timestamp: float,
        *, user_id: str | None = None, agent_id: str | None = None,
    ):
        """Return facts about an entity that were true at a specific timestamp."""
        from genome.memory.temporal import facts_valid_at as _fva
        return _fva(
            self, entity_id, timestamp, user_id=user_id, agent_id=agent_id
        )

    def facts_known_at(
        self,
        entity_id: str,
        *,
        known_at: float | None = None,
        known_at_seq: int | None = None,
        valid_at: float | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
    ):
        """Return facts as the store knew them at a recorded time or journal seq.

        Distinct from `facts_valid_at`, which answers domain-time questions using
        everything the store knows now, including late-arriving facts.
        """
        from genome.memory.temporal import facts_known_at as _fka
        return _fka(
            self, entity_id,
            known_at=known_at, known_at_seq=known_at_seq, valid_at=valid_at,
            user_id=user_id, agent_id=agent_id,
        )

    def record_decision(
        self,
        outcome: str,
        *,
        entity_id: str | None = None,
        valid_at: float | None = None,
        decided_by: str | None = None,
        retry_authority: str | None = None,
        rationale: str | None = None,
        revises: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        fact_ids: list[str] | None = None,
        issue_retry_token: bool = False,
        retry_token: str | None = None,
        issue_revoke_token: bool = False,
        supersedes: str | None = None,
        revoke_token: str | None = None,
    ):
        """Persist an immutable, signed decision and the facts it relied on.

        `fact_ids` must name facts in the decision's tenant and on its entity.
        To revise an earlier decision, prefer `retry_decision`. `revises=<id>` makes
        the same checks, with `decided_by` as the actor.

        `issue_retry_token=True` returns a secret in the result's `retry_token`, once.
        Every retry must then pass it; only its hash is stored. `issue_revoke_token=True`
        does the same for `revoke_retry`, in `revoke_token`.

        `supersedes=<id>` replaces a decision that cannot be retried: it revokes the old
        chain (with its `revoke_token`, if it has one) and links the two.
        """
        from genome.memory.decisions import record_decision as _rd
        return _rd(
            self, outcome,
            entity_id=entity_id, valid_at=valid_at, decided_by=decided_by,
            retry_authority=retry_authority, rationale=rationale, revises=revises,
            user_id=user_id, agent_id=agent_id, fact_ids=fact_ids,
            issue_retry_token=issue_retry_token, retry_token=retry_token,
            issue_revoke_token=issue_revoke_token, supersedes=supersedes,
            revoke_token=revoke_token,
        )

    def list_decisions(
        self, *, entity_id: str | None = None,
        user_id: str | None = None, agent_id: str | None = None,
        limit: int | None = None,
    ):
        """Decisions in scope, newest first. Altered ones are listed with
        `integrity="invalid"` rather than raising."""
        from genome.memory.decisions import list_decisions as _ld
        return _ld(
            self, entity_id=entity_id, user_id=user_id, agent_id=agent_id, limit=limit
        )

    def get_decision(
        self, decision_id: str, *,
        user_id: str | None = None, agent_id: str | None = None,
    ):
        """Load an immutable decision record, verifying its signature."""
        from genome.memory.decisions import get_decision as _gd
        return _gd(self, decision_id, user_id=user_id, agent_id=agent_id)

    def explain_decision(
        self, decision_id: str, *, revised: bool = False,
        user_id: str | None = None, agent_id: str | None = None,
    ):
        """Explain a decision from its frozen snapshot, or (`revised=True`) from
        what is now known about the same point in time."""
        from genome.memory.decisions import explain_decision as _ed
        return _ed(
            self, decision_id, revised=revised,
            user_id=user_id, agent_id=agent_id,
        )

    def may_retry_decision(
        self, decision_id: str, *, actor: str, retry_token: str | None = None,
        user_id: str | None = None, agent_id: str | None = None,
    ) -> bool:
        """True iff `actor` may retry, with `retry_token` if the decision needs one.
        False outside the scope given."""
        from genome.memory.decisions import may_retry_decision as _mrd
        return _mrd(
            self, decision_id, actor=actor, retry_token=retry_token,
            user_id=user_id, agent_id=agent_id,
        )

    def revoke_retry(
        self, decision_id: str, *, reason: str, revoked_by: str | None = None,
        revoke_token: str | None = None,
        user_id: str | None = None, agent_id: str | None = None,
    ):
        """Withdraw retry permission for good, for a decision and its whole chain.

        `decision_id` is any decision in the chain. Decisions are not changed; a
        signed `RetryRevocation` is stored and returned. Revoking again changes
        nothing and returns the first one. A chain recorded with a revoke token needs
        it here. `revoked_by` is recorded, not checked: without a token, the
        application must decide who may call this.
        """
        from genome.memory.decisions import revoke_retry as _rr
        return _rr(
            self, decision_id, reason=reason, revoked_by=revoked_by,
            revoke_token=revoke_token,
            user_id=user_id, agent_id=agent_id,
        )

    def admin_delete_decision(
        self, decision_id: str, *, reason: str, deleted_by: str | None = None,
        user_id: str | None = None, agent_id: str | None = None,
    ):
        """Permanently delete one decision and the evidence copied into it, leaving a
        signed record of who and why. Its retries are separate decisions and stay."""
        from genome.memory.decisions import admin_delete_decision as _add
        return _add(
            self, decision_id, reason=reason, deleted_by=deleted_by,
            user_id=user_id, agent_id=agent_id,
        )

    def decision_audit(
        self, decision_id: str, *,
        user_id: str | None = None, agent_id: str | None = None,
    ) -> dict[str, Any]:
        """A JSON-serializable report on a decision: its evidence, what has changed
        since, each agent's account, its revision chain, signature status, and whether
        the journal, if there is one, still matches. Also takes the id of a deleted
        decision, or of the note its deletion left. See `genome.memory.decision_audit` for the fields."""
        from genome.memory.decision_audit import decision_audit as _da
        return _da(self, decision_id, user_id=user_id, agent_id=agent_id)

    def check_retry_execution(
        self,
        decision_id: str,
        *,
        actor: str,
        retry_token: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        """Read-only check combining retry authority, keyed-journal, and checkpoint integrity.

        Always strict (requires a verified keyed journal and any configured external
        checkpoint regardless of retry_integrity). Does not reserve or consume the
        retry; call claim_retry to record the retry, then validate_claim right before
        performing an external action.
        """
        from genome.memory.decisions import check_retry_execution as _cre
        return _cre(
            self, decision_id, actor=actor, retry_token=retry_token,
            user_id=user_id, agent_id=agent_id,
        )

    def validate_claim(
        self,
        decision_id: str,
        *,
        actor: str,
        retry_token: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        """Read-only execution-time check for an already-claimed retry.

        Confirms in one locked read that the claimed decision exists, is still
        current, has not been revoked, and passes keyed-journal and external
        checkpoint verification. Identity and retry token are checked first.
        A revocation can still land between this check and the external action.
        """
        from genome.memory.decisions import validate_claim as _vc
        return _vc(
            self, decision_id, actor=actor, retry_token=retry_token,
            user_id=user_id, agent_id=agent_id,
        )

    def claim_retry(
        self,
        decision_id: str,
        outcome: str,
        *,
        actor: str,
        retry_token: str | None = None,
        rationale: str | None = None,
        valid_at: float | None = None,
        fact_ids: list[str] | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
    ):
        """Atomically verify retry authority + keyed journal (and checkpoint) and record one retry.

        Always strict (requires a verified keyed journal and any configured external
        checkpoint regardless of retry_integrity). Treat the claim as provisional
        until validate_claim succeeds right before acting. Pass the returned decision's
        id as an idempotency key to prevent duplicate execution (it does not detect a
        revocation between claim and execution).
        """
        from genome.memory.decisions import claim_retry as _cr
        return _cr(
            self, decision_id, outcome, actor=actor, retry_token=retry_token,
            rationale=rationale, valid_at=valid_at, fact_ids=fact_ids,
            user_id=user_id, agent_id=agent_id,
        )

    def publish_journal_checkpoint(self):
        """Publish the current journal head to the configured external checkpoint store."""
        journal = getattr(self.store, "journal", None)
        if journal is None:
            raise ValueError("no journal is configured on this Memory instance")
        return journal.publish_checkpoint()

    def verify_journal(self):
        """Check that the journal is unbroken and that the store still matches it.

        Returns a `genome.journal.JournalCheck`; its `status` is `verified`, `failed`,
        `inconclusive` or `not_configured`. This notices records removed from or edited
        in the database file. It replays the whole journal, for every tenant.
        """
        from genome.journal import check_journal

        return check_journal(self)[0]

    def retry_decision(
        self, decision_id: str, outcome: str, *, actor: str,
        retry_token: str | None = None,
        rationale: str | None = None, valid_at: float | None = None,
        fact_ids: list[str] | None = None,
        user_id: str | None = None, agent_id: str | None = None,
    ):
        """Record a new decision; original stays intact. Requires retry authority, and
        the decision's `retry_token` if it was recorded with one. A decision can be
        retried once; after that, retry its latest retry. A refusal is noted for
        `decision_audit`."""
        from genome.memory.decisions import retry_decision as _rtd
        return _rtd(
            self, decision_id, outcome, actor=actor, retry_token=retry_token,
            rationale=rationale,
            valid_at=valid_at, fact_ids=fact_ids,
            user_id=user_id, agent_id=agent_id,
        )

    def repair_timelines(
        self,
        *,
        dry_run: bool = True,
        user_id: str | None = None,
        agent_id: str | None = None,
        entity_id: str | None = None,
        fact_types: Collection[str] | None = None,
        exclude_fact_types: Collection[str] = (),
    ):
        """Fix overlapping same-slot facts stored by earlier releases.

        Never runs on its own. Dry run by default; see `genome.memory.repair`.
        """
        from genome.memory.repair import repair_timelines as _rt
        return _rt(
            self, dry_run=dry_run, user_id=user_id, agent_id=agent_id,
            entity_id=entity_id, fact_types=fact_types,
            exclude_fact_types=exclude_fact_types,
        )

    def merge_entity_facts(self, from_entity_id: str, to_entity_id: str) -> int:
        """Move all facts from one entity to another (dedup). Same-scope only."""
        from genome.memory.temporal import merge_entity_facts as _merge
        return _merge(self, from_entity_id, to_entity_id)

    # ---------- RAPTOR hierarchical summaries (v0.5) ----------

    def build_raptor_tree(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        branching_factor: int = 4,
        max_levels: int = 3,
        llm_call: LLMCallFn | None = None,
    ):
        """Build a RAPTOR summary tree over the user's memories.

        Clusters similar memories, summarizes each cluster into a higher-level
        memory, and repeats up to `max_levels`. Summaries are added as regular
        memories with `operator='raptor_summary'` and stored alongside atomics.

        If `llm_call` is provided, it's used for summarization. Otherwise the
        fallback is textual concatenation (still useful since the embedding is
        the cluster centroid).

        Returns a RaptorBuildResult with per-level counts.
        """
        from genome.memory.raptor import build_raptor_tree as _build
        return _build(
            self,
            user_id=user_id,
            agent_id=agent_id,
            branching_factor=branching_factor,
            max_levels=max_levels,
            llm_call=llm_call,
        )

    def search_at_level(
        self,
        query: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        level: int | None = None,
        limit: int = 10,
    ):
        """Search at a specific RAPTOR level (0 = atomic, 1+ = summaries)."""
        from genome.memory.raptor import search_raptor
        return search_raptor(
            self, query,
            user_id=user_id, agent_id=agent_id,
            level=level, limit=limit,
        )

    def close(self) -> None:
        """Release resources held by the store.

        Drains any in-flight auto-consolidation, in-flight auto-extract
        LLM calls, AND in-flight explicit consolidate() calls so the store
        isn't closed out from under them. Without this, AsyncMemory +
        concurrent add() racing close() can hit OperationalError
        mid-LLM-call (since auto-extract runs LLM then immediately calls
        self.related() / self.record_fact() against a store that may now
        be closed). Same race exists for any caller that fires
        consolidate() in a thread and then calls close() before it
        finishes. Bounded wait so close() never hangs; budget is tunable
        via close_drain_timeout_seconds (default 30s, generous for slow
        LLM round-trips).
        """
        import time as _time
        deadline = _time.monotonic() + self._close_drain_timeout_seconds
        while _time.monotonic() < deadline:
            with self._auto_consolidate_lock:
                if (
                    not self._auto_consolidate_busy
                    and self._auto_extract_inflight == 0
                    and self._explicit_consolidate_inflight == 0
                ):
                    break
            _time.sleep(0.05)
        self.store.close()

    # Context manager sugar
    def __enter__(self) -> Memory:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
