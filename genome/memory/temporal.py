"""Temporal knowledge graph over entity facts.

Each entity (person, org, place, etc.) has a history of facts that were true
over specific time windows. Facts carry (valid_from, valid_until, fact_type,
value) and support:

- `record_fact`: assert a new fact about an entity as of a time
- `invalidate_fact`: mark a fact as no longer true (sets valid_until); it can
  only shorten a fact, never reopen one
- `entity_timeline`: return all facts about an entity, newest first
- `facts_valid_at`: return facts that were true at a specific DOMAIN timestamp
- `current_facts`: return facts that are true right now
- `facts_known_at`: return the timeline as the store knew it at a recorded
  transaction time or journal sequence, distinct from domain-time validity
- `remove_record`: take a fact, or an entity with its facts, out of the live store.
  By default the store keeps them for `facts_known_at`; `erase=True` keeps nothing.

This is the Zep-parity feature. Built on top of the existing entity
infrastructure (entities are memories with `operator="entity"`), with facts
stored as memories tagged `operator="entity_fact"`.

Why store facts as memory records instead of a separate table? So they
inherit:
- scope isolation (user_id / agent_id)
- cascade delete (`Memory.delete` on an entity removes its facts)
- embedding + search (query "where did Alice live?" finds relevant facts)
- parent-filtered retrieval (facts about an entity are parents of its timeline)
"""

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from genome.errors import GenomeError, MemoryNotFoundError, ScopeError
from genome.memory.entities import ENTITY_OPERATOR
from genome.memory.schema import MemoryRecord
from genome.memory.store import REMOVED_AT_KEY

FACT_OPERATOR = "entity_fact"

#: Set on facts written with ``invalidate_previous=False``. Those overlap on
#: purpose (two hobbies), and the timeline repair must not mistake them for damage.
COEXISTS_KEY = "coexists"


class FactTrustError(GenomeError):
    """Raised when a fact would overlap a higher-trust fact in its slot."""


@dataclass
class EntityFact:
    """A fact about an entity with a validity window."""
    id: str
    entity_id: str
    fact_type: str                  # e.g. "lives_in", "works_at", "age"
    value: str                      # e.g. "Tokyo", "OpenAI", "35"
    valid_from: float               # unix timestamp
    valid_until: float | None       # None = still currently true
    source_memory_id: str | None    # optional: which memory introduced this fact
    confidence: float               # [0, 1]
    metadata: dict[str, Any]
    believed_by: str | None = None  # attribution in a shared multi-agent store
    recorded_at: float | None = None  # transaction time the fact was written

    @property
    def is_current(self) -> bool:
        return self.valid_until is None

    @classmethod
    def from_record(cls, r: MemoryRecord) -> EntityFact:
        m = r.metadata
        recorded = m.get("recorded_at")
        return cls(
            id=r.id,
            entity_id=m["entity_id"],
            fact_type=m["fact_type"],
            value=m["value"],
            valid_from=m["valid_from"],
            valid_until=m.get("valid_until"),
            source_memory_id=m.get("source_memory_id"),
            confidence=m.get("confidence", 1.0),
            believed_by=m.get("believed_by"),
            recorded_at=float(recorded) if recorded is not None else r.created_at,
            metadata={k: v for k, v in m.items() if k not in {
                "entity_id", "fact_type", "value", "valid_from", "valid_until",
                "source_memory_id", "confidence", "believed_by",
                "recorded_at", "interval_history", COEXISTS_KEY, REMOVED_AT_KEY,
            }},
        )


def _fact_trust(memory: Any, source_memory_id: str | None) -> int | None:
    """The trust of the memory that sourced a fact, or None when trust is off.

    Used to enforce origin-bound authority on the fact timeline: a fact sourced
    from a low-trust memory must not close one sourced from a high-trust memory.
    """
    policy = getattr(memory, "_trust_policy", None)
    if policy is None or not getattr(policy, "supersede_requires_geq", False):
        return None
    from genome.firewall import trust_of

    if source_memory_id is None:
        return policy.untagged_trust
    src = memory.store.get(source_memory_id)
    return trust_of(src, policy) if src is not None else policy.untagged_trust


def _refuse_close(memory: Any, incoming_trust: int | None, prior: MemoryRecord) -> bool:
    """True when the incoming fact is too low-trust to close ``prior``."""
    if incoming_trust is None:
        return False
    prior_trust = _fact_trust(memory, prior.metadata.get("source_memory_id"))
    return prior_trust is not None and incoming_trust < prior_trust


def _fact_records_for_entity(
    memory: Any, entity_id: str
) -> list[MemoryRecord]:
    """All fact records linked to an entity, ordered by valid_from descending."""
    ent = memory.store.get(entity_id)
    if ent is None:
        return []
    facts = _facts_about(
        ent, memory.store.list_by_scope(user_id=ent.user_id, agent_id=ent.agent_id)
    )
    facts.sort(key=lambda r: r.metadata.get("valid_from", 0), reverse=True)
    return facts


def _facts_about(entity: MemoryRecord, records: list[MemoryRecord]) -> list[MemoryRecord]:
    return [
        r for r in records
        if r.operator == FACT_OPERATOR and r.metadata.get("entity_id") == entity.id
    ]


def _live_and_removed_facts(memory: Any, entity: MemoryRecord) -> list[MemoryRecord]:
    scope = {"user_id": entity.user_id, "agent_id": entity.agent_id}
    return _facts_about(
        entity,
        [*memory.store.list_by_scope(**scope), *memory.store.list_retired(**scope)],
    )


def remove_record(memory: Any, record: MemoryRecord, *, erase: bool = False) -> bool:
    """Remove one record; the shared path behind every ordinary delete.

    A fact, or an entity together with its facts, leaves every current query but
    stays in the store's history, so `facts_known_at` still answers for the time
    before. Any other record is simply deleted. `erase=True` keeps nothing, and also
    removes what earlier deletes left in history for that fact or entity.
    """
    store = memory.store
    lock = getattr(memory, "_fact_mutation_lock", None)
    if lock is not None:
        lock.acquire()
    try:
        # The entity goes last: if this is interrupted, running it again finishes it.
        doomed = [record]
        if record.operator == ENTITY_OPERATOR:
            facts = (
                _live_and_removed_facts(memory, record) if erase
                else _fact_records_for_entity(memory, record.id)
            )
            doomed = [*facts, record]
        keep = not erase and record.operator in {ENTITY_OPERATOR, FACT_OPERATOR}
        removed_at = time.time()
        removed = False
        for rec in doomed:
            removed = (
                store.retire(rec.id, at=removed_at) if keep else store.delete(rec.id)
            )
        return removed
    finally:
        if lock is not None:
            lock.release()


def _until_or_inf(valid_until: float | None) -> float:
    return math.inf if valid_until is None else float(valid_until)


def _interval(record: MemoryRecord) -> tuple[float, float]:
    """A fact's [from, until) with an open end as infinity."""
    return (
        float(record.metadata.get("valid_from", 0)),
        _until_or_inf(record.metadata.get("valid_until")),
    )


def _covers(record: MemoryRecord, timestamp: float) -> bool:
    start, end = _interval(record)
    return start <= timestamp < end


def _same_slot(record: MemoryRecord, fact_type: str, believed_by: str | None) -> bool:
    return (
        record.metadata.get("fact_type") == fact_type
        and record.metadata.get("believed_by") == believed_by
    )


def _revise_fact_until(
    memory: Any,
    record: MemoryRecord,
    new_until: float | None,
    *,
    at: float,
    extra: dict[str, Any] | None = None,
) -> None:
    """Set valid_until and append a transaction-time interval snapshot.

    ``extra`` metadata is written in the same store update, so a note about the
    revision can never be separated from the revision by a crash.

    Existing stores that predate interval_history keep their current window;
    the first revision writes the pre-change window into history so later
    knowledge-time queries can reconstruct what the store showed then.
    """
    new_meta = dict(record.metadata)
    history = list(new_meta.get("interval_history") or [])
    if not history:
        history.append({
            "at": float(new_meta.get("recorded_at", record.created_at)),
            "valid_until": new_meta.get("valid_until"),
        })
    history.append({"at": at, "valid_until": new_until})
    new_meta["valid_until"] = new_until
    new_meta["interval_history"] = history
    if "recorded_at" not in new_meta:
        new_meta["recorded_at"] = record.created_at
    if extra:
        new_meta.update(extra)
    memory.store.update(record.id, metadata=new_meta, embedding=None)


def _fact_as_known_at(record: MemoryRecord, known_at: float) -> EntityFact | None:
    """Reconstruct a fact as it stood at transaction time ``known_at``.

    Facts recorded after ``known_at``, or removed at or before it, are omitted. Interval revisions after
    ``known_at`` are rolled back via interval_history. Legacy facts without
    history keep their current window (the pre-upgrade limitation).
    """
    recorded = record.metadata.get("recorded_at", record.created_at)
    if float(recorded) > known_at:
        return None
    removed_at = record.metadata.get(REMOVED_AT_KEY)
    if removed_at is not None and float(removed_at) <= known_at:
        return None
    history = record.metadata.get("interval_history")
    valid_until = record.metadata.get("valid_until")
    if history:
        applicable = [entry for entry in history if float(entry["at"]) <= known_at]
        if not applicable:
            return None
        valid_until = applicable[-1].get("valid_until")
    fact = EntityFact.from_record(record)
    fact.valid_until = valid_until
    return fact


def _journal_of(memory: Any) -> Any | None:
    store = getattr(memory, "store", None)
    return getattr(store, "journal", None)


def current_journal_seq(memory: Any) -> int | None:
    """Last journal sequence number, or None when journaling is off."""
    journal = _journal_of(memory)
    if journal is None:
        return None
    from genome.journal import _last_seq_in_file

    if not journal.path.is_file():
        return 0
    return _last_seq_in_file(journal.path)


def record_fact(
    memory: Any,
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
) -> EntityFact:
    """Record a new fact about an entity as of `valid_from` (default: now).

    If `invalidate_previous=True` (default), the new fact occupies
    `[valid_from, next_successor)` on this believer's timeline for `fact_type`.
    Any same-believer fact that overlaps that window is split or closed so the
    slot never holds two contradictory values at the same domain time. A late
    fact that lands inside an already closed interval therefore shortens the
    earlier fact instead of sitting on top of it. The window ends at the next
    same-slot fact that starts later, so a backdated insert does not erase a
    successor that was already recorded. When the window it lands in had been
    ended with `invalidate_fact`, the new fact ends there too: the store was told
    the slot has no value after that point, and a late fact is not evidence
    otherwise.

    With a trust policy (`supersede_requires_geq`), a fact never overlaps a
    higher-trust fact in its slot, and never changes one. It is capped where the
    next higher-trust fact starts, and refused with `FactTrustError` when its
    `valid_from` falls inside a higher-trust fact. To keep the dissenting value,
    record it under its own `believed_by`.

    `invalidate_previous=False` opts out of all of the above: the fact coexists
    with whatever else is in the slot (multi-valued attributes such as hobbies).

    `believed_by` attributes the fact to a believer (an agent id) in a shared
    store. Invalidation is believer-aware: a new fact only closes facts of the
    SAME believer (None matches None), so two agents that disagree hold their
    beliefs side by side instead of clobbering each other.
    Use `belief_conflicts` to surface the disagreements.
    """
    # Reject non-finite numbers at the boundary. A NaN confidence or valid_from is
    # accepted silently by SQLite but is not JSON-representable, so it detonates much
    # later - in an unrelated module, at report/receipt time - and permanently breaks
    # every downstream operation on that entity until someone finds the bad fact.
    if not math.isfinite(float(confidence)):
        raise ValueError(
            f"confidence must be a finite number, got {confidence!r}"
        )
    if valid_from is not None and not math.isfinite(float(valid_from)):
        raise ValueError(f"valid_from must be a finite epoch, got {valid_from!r}")

    entity = memory.store.get(entity_id)
    if entity is None:
        raise MemoryNotFoundError(entity_id)
    if entity.operator != ENTITY_OPERATOR:
        raise ValueError(
            f"record_fact expects an entity record, got "
            f"operator={entity.operator!r} for {entity_id}"
        )
    # Tenant ownership, mirroring link()'s cross-scope refusal: a caller that names
    # another tenant's entity_id must not be able to write facts onto their timeline.
    if user_id is not None and entity.user_id != user_id:
        raise ScopeError(
            f"entity {entity_id} is not in user_id={user_id!r}",
            hint=(
                "Pass the entity_id of an entity in your own scope. Facts are part "
                "of a tenant's record; writing across tenants is refused."
            ),
        )
    if agent_id is not None and entity.agent_id != agent_id:
        raise ScopeError(
            f"entity {entity_id} is not in agent_id={agent_id!r}",
            hint="Facts must be recorded within the entity's own scope.",
        )
    # A fact's provenance must belong to the same tenant as the fact.
    if source_memory_id is not None:
        src = memory.store.get(source_memory_id)
        if src is not None and (
            src.user_id != entity.user_id or src.agent_id != entity.agent_id
        ):
            raise ScopeError(
                f"source memory {source_memory_id} is in a different scope than "
                f"entity {entity_id}",
                hint=(
                    "A fact's source must be a memory in the same tenant; a "
                    "cross-tenant source would forge provenance."
                ),
            )

    now = valid_from if valid_from is not None else time.time()

    # Embed the fact's natural-language rendering so it's retrievable.
    # Done OUTSIDE the mutation lock because embeddings can be slow
    # (sentence-transformers, OpenAI API) and we don't want to serialize
    # all record_fact calls behind one another -- only the read-modify-
    # write needs to be atomic per (entity_id, fact_type) slot.
    rendered = f"{fact_type}: {value}"
    embedding = memory.embed.encode(rendered)

    # Mutation lock: prevent two concurrent record_fact() calls for the
    # same (entity_id, fact_type) from BOTH finding the same prior fact
    # (valid_until=None) and BOTH closing it then adding a new one --
    # which would leave two simultaneously-valid facts for the same slot
    # and corrupt the temporal timeline invariant.
    # Duck-type the lock so this works for any caller that doesn't
    # have a Memory facade (e.g. direct AgentMemory wrappers); the
    # uncoordinated path is documented as not safe for concurrent
    # record_fact in the same slot.
    fact_lock = getattr(memory, "_fact_mutation_lock", None)
    if fact_lock is not None:
        fact_lock.acquire()
    new_valid_until: float | None = None
    try:
        # Checked again under the lock: a concurrent delete of the entity would
        # otherwise leave this fact behind, attached to nothing.
        if memory.store.get(entity_id) is None:
            raise MemoryNotFoundError(entity_id)
        incoming_trust = _fact_trust(memory, source_memory_id)
        recorded_at = time.time()
        if invalidate_previous:
            # Retired facts (empty intervals) were never valid, so they neither
            # cap the new fact nor need closing.
            slot = [
                prior for prior in _fact_records_for_entity(memory, entity_id)
                if _same_slot(prior, fact_type, believed_by)
                and _interval(prior)[0] < _interval(prior)[1]
            ]
            covering = [prior for prior in slot if _covers(prior, now)]
            for prior in covering:
                if _refuse_close(memory, incoming_trust, prior):
                    raise FactTrustError(
                        f"fact {fact_type!r} valid from {now} would overlap "
                        f"higher-trust fact {prior.id} on entity {entity_id}",
                        hint=(
                            "A lower-trust source cannot contradict a higher-trust "
                            "fact. Record it with its own believed_by to keep both."
                        ),
                    )
            caps = [_interval(prior)[0] for prior in slot if _interval(prior)[0] > now]
            if covering:
                caps.append(max(_interval(prior)[1] for prior in covering))
            cap = min(caps, default=math.inf)
            new_valid_until = None if math.isinf(cap) else cap
            for prior in covering:
                # A prior with the same start becomes an empty interval: retired,
                # still on the timeline, valid at no domain time.
                _revise_fact_until(memory, prior, now, at=recorded_at)

        fact_meta: dict[str, Any] = {
            "entity_id": entity_id,
            "fact_type": fact_type,
            "value": value,
            "valid_from": now,
            "valid_until": new_valid_until,
            "source_memory_id": source_memory_id,
            "confidence": confidence,
            "recorded_at": recorded_at,
            "interval_history": [
                {"at": recorded_at, "valid_until": new_valid_until},
            ],
        }
        if believed_by is not None:
            fact_meta["believed_by"] = believed_by
        if not invalidate_previous:
            fact_meta[COEXISTS_KEY] = True
        fact_record = MemoryRecord(
            content=rendered,
            embedding=np.asarray(embedding, dtype=np.float32),
            user_id=entity.user_id,
            agent_id=entity.agent_id,
            operator=FACT_OPERATOR,
            metadata=fact_meta,
        )
        memory.store.add(fact_record)
    finally:
        if fact_lock is not None:
            fact_lock.release()

    # Bump scope epoch so caches invalidate (outside lock; cheap atomic ops)
    if hasattr(memory, "_scope_epochs"):
        memory._scope_epochs.bump(entity.user_id, entity.agent_id)

    return EntityFact.from_record(fact_record)


def invalidate_fact(
    memory: Any,
    fact_id: str,
    *,
    at: float | None = None,
) -> EntityFact | None:
    """Mark a fact as no longer true from `at` (default: now) onward.

    Returns the fact as it now stands, or None if the id does not exist.

    Invalidation only ever shortens a fact:

    - `at` inside the fact's window ends it there. `at == valid_from` retires it
      completely (an empty window, valid at no time).
    - `at` on or after the current `valid_until` is a no-op: the fact had already
      stopped being true, and moving its end later would reopen it. Nothing is
      written, so the knowledge-time history gains no entry.
    - `at` before `valid_from` raises GenomeError, since a window cannot end
      before it starts. This includes invalidating a future-dated fact without
      `at`; pass `at=fact.valid_from` to retire one.
    """
    if at is not None and not math.isfinite(float(at)):
        raise ValueError(f"at must be a finite epoch, got {at!r}")
    fact_lock = getattr(memory, "_fact_mutation_lock", None)
    if fact_lock is not None:
        fact_lock.acquire()
    try:
        # Read under the lock record_fact holds: a window read before it could
        # already have been shortened, and writing it back would undo that.
        rec = memory.store.get(fact_id)
        if rec is None:
            return None
        if rec.operator != FACT_OPERATOR:
            raise ValueError(f"{fact_id} is not an entity_fact record")
        close_at = float(at) if at is not None else time.time()
        start, end = _interval(rec)
        if close_at < start:
            raise GenomeError(
                f"cannot invalidate fact {fact_id} at {close_at}: it is only "
                f"valid from {start}",
                hint="Pass at=fact.valid_from to retire the fact completely.",
            )
        if close_at >= end:
            return EntityFact.from_record(rec)
        _revise_fact_until(memory, rec, close_at, at=time.time())
    finally:
        if fact_lock is not None:
            fact_lock.release()
    if hasattr(memory, "_scope_epochs"):
        memory._scope_epochs.bump(rec.user_id, rec.agent_id)
    updated = memory.store.get(fact_id)
    return EntityFact.from_record(updated) if updated else None


def entity_timeline(
    memory: Any,
    entity_id: str,
    *,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> list[EntityFact]:
    """Return all facts about an entity, ordered newest first.

    If `user_id`/`agent_id` are given, the entity must match that scope or an empty
    list returns. BOTH dimensions are checked: a deployment that tenants by
    agent_id gets the same isolation as one that tenants by user_id.
    """
    ent = memory.store.get(entity_id)
    if ent is None:
        return []
    if user_id is not None and ent.user_id != user_id:
        return []
    if agent_id is not None and ent.agent_id != agent_id:
        return []
    return [EntityFact.from_record(r) for r in _fact_records_for_entity(memory, entity_id)]


def current_facts(
    memory: Any,
    entity_id: str,
    *,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> list[EntityFact]:
    """Return facts about an entity that are true *right now*.

    A fact is current iff `valid_from <= now < valid_until` (or valid_until is
    None). Filtering on `valid_until is None` alone is wrong: a future-dated
    open fact (valid_from in the future, valid_until None) would be reported as
    true now when it is not yet in effect.
    """
    return facts_valid_at(
        memory, entity_id, time.time(), user_id=user_id, agent_id=agent_id
    )


def facts_valid_at(
    memory: Any,
    entity_id: str,
    timestamp: float,
    *,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> list[EntityFact]:
    """Return facts about an entity that were true at `timestamp`.

    Boundary semantics (SQL:2011 application-time period style):
        valid_from is INCLUSIVE  -- a fact becomes valid AT exactly valid_from
        valid_until is EXCLUSIVE -- a fact stops being valid AT exactly valid_until

    Concretely: a fact is valid at T iff `valid_from <= T < valid_until`
    (or `valid_until is None`, meaning currently true). Querying at exactly
    valid_until returns the SUCCESSOR fact, not this one. This matches the
    Zep / temporal-KG convention.
    """
    timeline = entity_timeline(
        memory, entity_id, user_id=user_id, agent_id=agent_id
    )
    return [
        f for f in timeline
        if f.valid_from <= timestamp
        and (f.valid_until is None or f.valid_until > timestamp)
    ]


def _timeline_from_records(
    records: list[MemoryRecord],
    *,
    known_at: float | None = None,
) -> list[EntityFact]:
    facts: list[EntityFact] = []
    for record in records:
        if known_at is None:
            facts.append(EntityFact.from_record(record))
            continue
        reconstructed = _fact_as_known_at(record, known_at)
        if reconstructed is not None:
            facts.append(reconstructed)
    facts.sort(key=lambda f: f.valid_from, reverse=True)
    return facts


def _replay_known_store(memory: Any, until_seq: int) -> Any:
    journal = _journal_of(memory)
    if journal is None:
        raise ValueError(
            "known_at_seq requires Memory(journal=...); without a journal the "
            "store has no sequence to replay"
        )
    from genome.journal import replay_journal
    from genome.memory.facade import Memory

    if not journal.path.is_file():
        return Memory(embedding_provider=memory.embed)
    return replay_journal(
        journal.path,
        embedding_provider=memory.embed,
        until_seq=until_seq,
    )


def _seq_at_or_before(memory: Any, known_at: float) -> int | None:
    """Map a wall-clock instant to a journal seq when every line carries ts.

    Returns None when the journal is missing or predates timestamps, so the
    caller can fall back to in-store interval history.
    """
    journal = _journal_of(memory)
    if journal is None or not journal.path.is_file():
        return None
    from genome.journal import Journal

    ops = Journal.read(journal.path)
    if not ops or any("ts" not in op for op in ops):
        return None
    seq = 0
    for op in ops:
        if float(op["ts"]) <= known_at:
            seq = int(op["seq"])
        else:
            break
    return seq


def facts_known_at(
    memory: Any,
    entity_id: str,
    *,
    known_at: float | None = None,
    known_at_seq: int | None = None,
    valid_at: float | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> list[EntityFact]:
    """Return facts as the store knew them at a recorded point.

    This is transaction-time / knowledge-time, not domain time:

    - ``facts_valid_at(entity, T)`` answers "what was true in the world at T?"
      using everything the store knows *now*, including facts that arrived late.
    - ``facts_known_at(..., known_at=K)`` answers "what did the store show at
      wall-clock K?", so a later correction does not rewrite that earlier view.
    - ``known_at_seq=N`` pins the view to journal sequence N.

    Pass exactly one of ``known_at`` or ``known_at_seq``. Optional ``valid_at``
    then filters the reconstructed timeline to facts valid at that domain time.

    When a journal is present and every line has a timestamp, ``known_at`` is
    resolved by replaying through the last seq at or before that instant.
    Otherwise reconstruction uses each fact's ``recorded_at`` and
    ``interval_history``. Legacy facts written before those fields existed
    remain readable; without history their current window is used.

    Facts and entities removed by an ordinary ``Memory.delete`` are included for
    knowledge times before the removal, with or without a journal. Erased ones
    (``delete(erase=True)``, ``reset``) are not, even when a journal still holds
    them. Facts removed before the store kept history can only come from a journal.
    """
    if (known_at is None) == (known_at_seq is None):
        raise ValueError("pass exactly one of known_at or known_at_seq")
    if known_at is not None and not math.isfinite(float(known_at)):
        raise ValueError(f"known_at must be a finite epoch, got {known_at!r}")
    if known_at_seq is not None and int(known_at_seq) < 0:
        raise ValueError(f"known_at_seq must be >= 0, got {known_at_seq!r}")

    replay_seq = known_at_seq
    if known_at is not None:
        mapped = _seq_at_or_before(memory, float(known_at))
        if mapped is not None:
            replay_seq = mapped

    if replay_seq is not None:
        replayed = _replay_known_store(memory, int(replay_seq))
        try:
            if valid_at is None:
                facts = entity_timeline(
                    replayed, entity_id, user_id=user_id, agent_id=agent_id
                )
            else:
                facts = facts_valid_at(
                    replayed, entity_id, valid_at, user_id=user_id, agent_id=agent_id
                )
        finally:
            replayed.close()
        store = memory.store
        if not store.keeps_history:
            return facts
        # The journal is append-only, so it still holds what was erased. A fact in
        # neither the live store nor its history was erased, and stays gone here.
        return [
            f for f in facts
            if store.get(f.id) is not None or store.get_retired(f.id) is not None
        ]

    ent = memory.store.get(entity_id) or memory.store.get_retired(entity_id)
    if ent is None:
        return []
    if user_id is not None and ent.user_id != user_id:
        return []
    if agent_id is not None and ent.agent_id != agent_id:
        return []
    timeline = _timeline_from_records(
        _live_and_removed_facts(memory, ent), known_at=float(known_at)
    )
    if valid_at is None:
        return timeline
    return [
        f for f in timeline
        if f.valid_from <= valid_at
        and (f.valid_until is None or f.valid_until > valid_at)
    ]


def merge_entity_facts(
    memory: Any,
    from_entity_id: str,
    to_entity_id: str,
) -> int:
    """Move all facts from one entity to another (e.g. deduplication).

    Both entities must be in the same scope. Returns count of facts moved.
    Fails with ScopeError if scopes differ.
    """
    a = memory.store.get(from_entity_id)
    b = memory.store.get(to_entity_id)
    if a is None:
        raise MemoryNotFoundError(from_entity_id)
    if b is None:
        raise MemoryNotFoundError(to_entity_id)
    if a.user_id != b.user_id or a.agent_id != b.agent_id:
        raise ScopeError(
            f"cannot merge facts across scopes: "
            f"{from_entity_id}=({a.user_id},{a.agent_id}) vs "
            f"{to_entity_id}=({b.user_id},{b.agent_id})",
            hint="Entities in different user_id/agent_id scopes cannot be merged.",
        )
    # Serialize the fact re-parenting with concurrent record_fact/
    # invalidate_fact on the same slot to avoid lost updates.
    fact_lock = getattr(memory, "_fact_mutation_lock", None)
    if fact_lock is not None:
        fact_lock.acquire()
    try:
        moved = 0
        for fact in _fact_records_for_entity(memory, from_entity_id):
            new_meta = dict(fact.metadata)
            new_meta["entity_id"] = to_entity_id
            new_meta["merged_from"] = from_entity_id
            memory.store.update(fact.id, metadata=new_meta, embedding=None)
            moved += 1
    finally:
        if fact_lock is not None:
            fact_lock.release()
    if moved > 0 and hasattr(memory, "_scope_epochs"):
        memory._scope_epochs.bump(a.user_id, a.agent_id)
    return moved


__all__ = [
    "FACT_OPERATOR",
    "EntityFact",
    "FactTrustError",
    "record_fact",
    "invalidate_fact",
    "entity_timeline",
    "current_facts",
    "facts_valid_at",
    "facts_known_at",
    "current_journal_seq",
    "merge_entity_facts",
    "remove_record",
]


# ---------------------------------------------------------------------------
# Multi-agent belief attribution
# ---------------------------------------------------------------------------


@dataclass
class BeliefPosition:
    """One believer's current stance in a conflict."""
    believed_by: str | None
    value: str
    valid_from: float
    source_memory_id: str | None
    fact_id: str


@dataclass
class BeliefConflict:
    """Believers currently disagreeing about one attribute of one entity."""
    entity_id: str
    fact_type: str
    positions: list[BeliefPosition]


def facts_believed_by(
    memory: Any,
    entity_id: str,
    believer: str | None,
    *,
    user_id: str | None = None,
) -> list[EntityFact]:
    """The timeline as one believer holds it, newest first.

    `believer=None` returns the unattributed (shared) timeline only -- an
    agent's attributed beliefs never leak into the shared view, and vice versa.
    """
    return [
        f for f in entity_timeline(memory, entity_id, user_id=user_id)
        if f.believed_by == believer
    ]


def belief_conflicts(
    memory: Any,
    entity_id: str,
    *,
    user_id: str | None = None,
) -> list[BeliefConflict]:
    """Surface attributes where believers currently hold different values.

    A conflict is >1 distinct current value for the same fact_type across
    believers (including the unattributed shared view). Agreement in different
    voices is not a conflict. Conflicts are surfaced for the caller to resolve
    deliberately -- silently picking a winner is how shared stores rot.
    """
    current = current_facts(memory, entity_id, user_id=user_id)
    by_type: dict[str, list[EntityFact]] = {}
    for fact in current:
        by_type.setdefault(fact.fact_type, []).append(fact)

    conflicts: list[BeliefConflict] = []
    for fact_type in sorted(by_type):
        facts = by_type[fact_type]
        if len({f.value for f in facts}) <= 1:
            continue
        conflicts.append(BeliefConflict(
            entity_id=entity_id,
            fact_type=fact_type,
            positions=[
                BeliefPosition(
                    believed_by=f.believed_by,
                    value=f.value,
                    valid_from=f.valid_from,
                    source_memory_id=f.source_memory_id,
                    fact_id=f.id,
                )
                for f in sorted(facts, key=lambda f: (f.believed_by or "", f.id))
            ],
        ))
    return conflicts
