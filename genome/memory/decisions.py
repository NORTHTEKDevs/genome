"""Immutable decision records and retry authority.

A decision captures the facts and beliefs the store held when an outcome was
chosen. Later facts may change what is true now, and they may support a revised
explanation, but they never rewrite the original record.

Retry authority is a separate grant. An agent's current belief does not confer
the right to retry, and two agents may keep disagreeing about the outcome.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from genome.errors import GenomeError, MemoryNotFoundError, ScopeError
from genome.memory.schema import MemoryRecord
from genome.memory.temporal import (
    current_journal_seq,
    facts_known_at,
    facts_valid_at,
)

DECISION_OPERATOR = "decision"


class RetryAuthorityError(GenomeError):
    """Raised when an actor tries to retry a decision without the grant."""


@dataclass(frozen=True)
class FactSnapshot:
    """One fact as it stood when the decision was recorded."""

    fact_id: str
    fact_type: str
    value: str
    valid_from: float
    valid_until: float | None
    believed_by: str | None
    source_memory_id: str | None
    confidence: float


@dataclass(frozen=True)
class DecisionRecord:
    """An immutable snapshot of a decision and the evidence it used."""

    id: str
    outcome: str
    decided_at: float
    decided_by: str | None
    retry_authority: str | None
    entity_id: str | None
    journal_seq: int | None
    known_at: float
    valid_at: float | None
    facts: tuple[FactSnapshot, ...]
    rationale: str | None
    revises: str | None
    user_id: str | None
    agent_id: str | None


@dataclass(frozen=True)
class DecisionExplanation:
    """The original snapshot, or a later re-reading of current facts."""

    decision_id: str
    outcome: str
    revised: bool
    facts: tuple[FactSnapshot, ...]
    original_outcome: str


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _snapshot_hash(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "snapshot_hash"}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def _fact_snapshot(fact: Any) -> FactSnapshot:
    return FactSnapshot(
        fact_id=fact.id,
        fact_type=fact.fact_type,
        value=fact.value,
        valid_from=fact.valid_from,
        valid_until=fact.valid_until,
        believed_by=fact.believed_by,
        source_memory_id=fact.source_memory_id,
        confidence=fact.confidence,
    )


def _snapshots_from_meta(raw: list[dict[str, Any]]) -> tuple[FactSnapshot, ...]:
    return tuple(
        FactSnapshot(
            fact_id=item["fact_id"],
            fact_type=item["fact_type"],
            value=item["value"],
            valid_from=item["valid_from"],
            valid_until=item.get("valid_until"),
            believed_by=item.get("believed_by"),
            source_memory_id=item.get("source_memory_id"),
            confidence=item.get("confidence", 1.0),
        )
        for item in raw
    )


def _snapshot_to_meta(snap: FactSnapshot) -> dict[str, Any]:
    return {
        "fact_id": snap.fact_id,
        "fact_type": snap.fact_type,
        "value": snap.value,
        "valid_from": snap.valid_from,
        "valid_until": snap.valid_until,
        "believed_by": snap.believed_by,
        "source_memory_id": snap.source_memory_id,
        "confidence": snap.confidence,
    }


def _record_from_memory(rec: MemoryRecord) -> DecisionRecord:
    meta = rec.metadata
    expected = meta.get("snapshot_hash")
    if expected:
        actual = _snapshot_hash(meta)
        if actual != expected:
            raise GenomeError(
                f"decision {rec.id} snapshot hash mismatch",
                hint="Decision records are immutable; the stored snapshot was altered.",
            )
    return DecisionRecord(
        id=rec.id,
        outcome=meta["outcome"],
        decided_at=float(meta["decided_at"]),
        decided_by=meta.get("decided_by"),
        retry_authority=meta.get("retry_authority"),
        entity_id=meta.get("entity_id"),
        journal_seq=meta.get("journal_seq"),
        known_at=float(meta["known_at"]),
        valid_at=meta.get("valid_at"),
        facts=_snapshots_from_meta(list(meta.get("facts") or [])),
        rationale=meta.get("rationale"),
        revises=meta.get("revises"),
        user_id=rec.user_id,
        agent_id=rec.agent_id,
    )


def _collect_facts(
    memory: Any,
    *,
    entity_id: str | None,
    valid_at: float | None,
    user_id: str | None,
    agent_id: str | None,
    known_at_seq: int | None,
) -> list[Any]:
    if entity_id is None:
        return []
    if known_at_seq is not None:
        return facts_known_at(
            memory,
            entity_id,
            known_at_seq=known_at_seq,
            valid_at=valid_at,
            user_id=user_id,
            agent_id=agent_id,
        )
    at = valid_at if valid_at is not None else time.time()
    return facts_valid_at(
        memory, entity_id, at, user_id=user_id, agent_id=agent_id
    )


def record_decision(
    memory: Any,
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
) -> DecisionRecord:
    """Persist an immutable decision and the facts it relied on.

    The snapshot is taken from the store as it stands now (or as of
    ``valid_at`` / the current journal sequence). Later ``record_fact`` calls
    do not change this record. ``retry_authority`` names who may retry; it is
    independent of ``decided_by`` and of any agent's current belief.
    """
    if not outcome or not str(outcome).strip():
        raise ValueError("outcome must be a non-empty string")
    if entity_id is not None:
        entity = memory.store.get(entity_id)
        if entity is None:
            raise MemoryNotFoundError(entity_id)
        if user_id is not None and entity.user_id != user_id:
            raise ScopeError(
                f"entity {entity_id} is not in user_id={user_id!r}",
                hint="Record the decision in the entity's own tenant.",
            )
        if agent_id is not None and entity.agent_id != agent_id:
            raise ScopeError(
                f"entity {entity_id} is not in agent_id={agent_id!r}",
                hint="Record the decision in the entity's own tenant.",
            )
        user_id = entity.user_id if user_id is None else user_id
        agent_id = entity.agent_id if agent_id is None else agent_id

    decided_at = time.time()
    journal_seq = current_journal_seq(memory)
    facts = _collect_facts(
        memory,
        entity_id=entity_id,
        valid_at=valid_at,
        user_id=user_id,
        agent_id=agent_id,
        known_at_seq=None,
    )
    if fact_ids is not None:
        wanted = set(fact_ids)
        facts = [f for f in facts if f.id in wanted]
        missing = wanted - {f.id for f in facts}
        if missing:
            # Allow citing a fact that is on the timeline even if it is not
            # valid at `valid_at` -- the caller named the evidence explicitly.
            from genome.memory.temporal import EntityFact

            for fid in sorted(missing):
                rec = memory.store.get(fid)
                if rec is None:
                    raise MemoryNotFoundError(fid)
                facts.append(EntityFact.from_record(rec))

    snapshots = tuple(_fact_snapshot(f) for f in facts)
    payload: dict[str, Any] = {
        "outcome": outcome,
        "decided_at": decided_at,
        "decided_by": decided_by,
        "retry_authority": retry_authority,
        "entity_id": entity_id,
        "journal_seq": journal_seq,
        "known_at": decided_at,
        "valid_at": valid_at,
        "facts": [_snapshot_to_meta(s) for s in snapshots],
        "rationale": rationale,
        "revises": revises,
    }
    payload["snapshot_hash"] = _snapshot_hash(payload)
    rendered = f"decision: {outcome}"
    embedding = memory.embed.encode(rendered)
    rec = MemoryRecord(
        content=rendered,
        embedding=np.asarray(embedding, dtype=np.float32),
        user_id=user_id,
        agent_id=agent_id,
        operator=DECISION_OPERATOR,
        metadata=payload,
    )
    memory.store.add(rec)
    if hasattr(memory, "_scope_epochs"):
        memory._scope_epochs.bump(user_id, agent_id)
    stored = memory.store.get(rec.id)
    return _record_from_memory(stored if stored is not None else rec)


def get_decision(
    memory: Any,
    decision_id: str,
    *,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionRecord | None:
    """Load an immutable decision record. Returns None if it does not exist."""
    rec = memory.store.get(decision_id)
    if rec is None:
        return None
    if rec.operator != DECISION_OPERATOR:
        raise ValueError(f"{decision_id} is not a decision record")
    if user_id is not None and rec.user_id != user_id:
        return None
    if agent_id is not None and rec.agent_id != agent_id:
        return None
    return _record_from_memory(rec)


def may_retry_decision(
    memory: Any,
    decision_id: str,
    *,
    actor: str,
) -> bool:
    """True iff ``actor`` holds retry authority for this decision.

    Beliefs held by ``actor`` (or anyone else) are ignored. A missing
    ``retry_authority`` means retry is not granted.
    """
    decision = get_decision(memory, decision_id)
    if decision is None:
        return False
    return decision.retry_authority is not None and decision.retry_authority == actor


def explain_decision(
    memory: Any,
    decision_id: str,
    *,
    revised: bool = False,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionExplanation:
    """Explain a decision from its frozen snapshot, or from current facts.

    ``revised=False`` (default) returns the original evidence. ``revised=True``
    re-reads the entity's current facts and leaves the stored decision unchanged.
    """
    decision = get_decision(
        memory, decision_id, user_id=user_id, agent_id=agent_id
    )
    if decision is None:
        raise MemoryNotFoundError(decision_id)
    if not revised:
        return DecisionExplanation(
            decision_id=decision.id,
            outcome=decision.outcome,
            revised=False,
            facts=decision.facts,
            original_outcome=decision.outcome,
        )
    current: tuple[FactSnapshot, ...] = ()
    if decision.entity_id is not None:
        current = tuple(
            _fact_snapshot(f)
            for f in facts_valid_at(
                memory,
                decision.entity_id,
                time.time(),
                user_id=user_id,
                agent_id=agent_id,
            )
        )
    return DecisionExplanation(
        decision_id=decision.id,
        outcome=decision.outcome,
        revised=True,
        facts=current,
        original_outcome=decision.outcome,
    )


def retry_decision(
    memory: Any,
    decision_id: str,
    outcome: str,
    *,
    actor: str,
    rationale: str | None = None,
    valid_at: float | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionRecord:
    """Record a new decision that revises ``decision_id``.

    The original record is left intact. Only the stored ``retry_authority``
    may retry; holding a different belief is not sufficient.
    """
    original = get_decision(
        memory, decision_id, user_id=user_id, agent_id=agent_id
    )
    if original is None:
        raise MemoryNotFoundError(decision_id)
    if not may_retry_decision(memory, decision_id, actor=actor):
        raise RetryAuthorityError(
            f"actor {actor!r} is not authorized to retry decision {decision_id}",
            hint=(
                "Retry authority is granted on the decision record and is "
                "independent of any agent's current belief."
            ),
        )
    return record_decision(
        memory,
        outcome,
        entity_id=original.entity_id,
        valid_at=valid_at if valid_at is not None else original.valid_at,
        decided_by=actor,
        retry_authority=original.retry_authority,
        rationale=rationale,
        revises=original.id,
        user_id=original.user_id,
        agent_id=original.agent_id,
    )


__all__ = [
    "DECISION_OPERATOR",
    "DecisionExplanation",
    "DecisionRecord",
    "FactSnapshot",
    "RetryAuthorityError",
    "explain_decision",
    "get_decision",
    "may_retry_decision",
    "record_decision",
    "retry_decision",
]
