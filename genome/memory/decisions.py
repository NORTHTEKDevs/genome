"""Immutable decision records and retry authority.

A decision captures the facts and beliefs the store held when an outcome was
chosen. Later facts may change what is true now, and they may support a revised
explanation, but they never rewrite the original record.

Retry authority is a separate grant. An agent's current belief does not confer
the right to retry, and two agents may keep disagreeing about the outcome.
``retry_decision`` is the recommended way to revise a decision;
``record_decision(revises=...)`` still works and makes the same checks.

Decision records are protected: ``Memory.update``, ``Memory.delete``,
consolidation, conflict resolution and the MCP ``forget`` tool leave them alone.
``admin_delete_decision`` removes one deliberately and leaves a record of why.
``Memory.reset`` erases a whole scope, decisions included. Each record is signed;
see ``genome.memory.decision_integrity`` for what that does and does not detect.

The evidence is copied into the record, so deleting the entity or the cited facts
later does not affect it.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from genome.errors import GenomeError, MemoryNotFoundError, ScopeError
from genome.memory.decision_integrity import (
    DecisionIntegrityError,
    check_integrity,
    new_signed_record,
    require_integrity,
)
from genome.memory.entities import ENTITY_OPERATOR
from genome.memory.schema import MemoryRecord
from genome.memory.temporal import (
    FACT_OPERATOR,
    EntityFact,
    current_journal_seq,
    facts_valid_at,
)

DECISION_OPERATOR = "decision"
#: What admin_delete_decision leaves behind: who removed which decision, and why.
DECISION_DELETION_OPERATOR = "decision_deletion"
#: Record types that only the functions in this module may write or remove.
PROTECTED_DECISION_OPERATORS = frozenset({DECISION_OPERATOR, DECISION_DELETION_OPERATOR})


class DecisionProtectedError(GenomeError):
    """Raised when a general-purpose call tries to change or delete a decision."""

    hint = (
        "Decision records are immutable. Use retry_decision() to revise one, or "
        "admin_delete_decision(decision_id, reason=...) to remove it."
    )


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
    integrity: str = "unsigned"
    """``signed``, ``digest`` or ``unsigned``; see genome.memory.decision_integrity."""


@dataclass(frozen=True)
class DecisionDeletion:
    """The record an administrative deletion leaves in place of a decision."""

    id: str
    decision_id: str
    reason: str
    deleted_by: str | None
    deleted_at: float


@dataclass(frozen=True)
class DecisionExplanation:
    """The original snapshot, or a re-reading of the same instant as known now."""

    decision_id: str
    outcome: str
    revised: bool
    facts: tuple[FactSnapshot, ...]
    original_outcome: str


def fact_snapshot(fact: Any) -> FactSnapshot:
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


def snapshot_to_dict(snap: FactSnapshot) -> dict[str, Any]:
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


def decode_decision(rec: MemoryRecord, *, integrity: str) -> DecisionRecord:
    """Read a stored record's fields. The caller has already checked integrity."""
    meta = rec.metadata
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
        integrity=integrity,
    )


def _verified_decision(memory: Any, rec: MemoryRecord) -> DecisionRecord:
    return decode_decision(rec, integrity=require_integrity(memory, rec).status)


def decision_instant(decision: DecisionRecord) -> float:
    """The domain time a decision was about: its valid_at, else when it was made."""
    return decision.decided_at if decision.valid_at is None else decision.valid_at


def _resolve_scope(
    memory: Any, entity_id: str, user_id: str | None, agent_id: str | None
) -> tuple[str | None, str | None]:
    """The entity's tenant, after checking the caller did not claim another one."""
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
    if entity.operator != ENTITY_OPERATOR:
        raise GenomeError(
            f"{entity_id} is not an entity record",
            hint="Pass the id of an entity, as returned by list_entities().",
        )
    return entity.user_id, entity.agent_id


def _load_cited_fact(
    memory: Any,
    fact_id: str,
    *,
    entity_id: str | None,
    user_id: str | None,
    agent_id: str | None,
) -> EntityFact:
    rec = memory.store.get(fact_id)
    if rec is None:
        raise MemoryNotFoundError(fact_id)
    if rec.user_id != user_id or rec.agent_id != agent_id:
        raise ScopeError(
            f"fact {fact_id} is not in the decision's scope "
            f"(user_id={user_id!r}, agent_id={agent_id!r})",
            hint="A decision may only cite facts from its own tenant.",
        )
    if rec.operator != FACT_OPERATOR:
        raise GenomeError(
            f"{fact_id} is not a fact record",
            hint="fact_ids takes ids returned by record_fact() or entity_timeline().",
        )
    fact = EntityFact.from_record(rec)
    if entity_id is not None and fact.entity_id != entity_id:
        raise GenomeError(
            f"fact {fact_id} is about entity {fact.entity_id}, not {entity_id}",
            hint="Cite facts about the decision's own entity.",
        )
    return fact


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

    The snapshot is taken from the store as it stands now, at domain time
    ``valid_at`` (default: now). Later ``record_fact`` calls do not change it.
    ``retry_authority`` names who may retry; it is independent of ``decided_by``
    and of any agent's current belief.

    ``fact_ids`` narrows the evidence to the named facts. They may have been valid
    at another time than ``valid_at``, but each must exist, be a fact, belong to
    the decision's tenant and, when ``entity_id`` is given, to that entity.

    To revise an earlier decision, prefer ``retry_decision``. Passing its id as
    ``revises`` does the same thing with the same checks, with ``decided_by`` as
    the actor: RetryAuthorityError is raised unless ``decided_by`` holds the
    original's retry authority. The revision stays in the original's tenant, on
    its entity and under its retry authority, so ``entity_id`` and
    ``retry_authority`` can be omitted and must match the original when given.
    """
    if revises is not None:
        return _revise_decision(
            memory, revises, outcome,
            actor=decided_by, entity_id=entity_id, retry_authority=retry_authority,
            rationale=rationale, valid_at=valid_at, fact_ids=fact_ids,
            user_id=user_id, agent_id=agent_id,
        )
    return _write_decision(
        memory, outcome,
        entity_id=entity_id, valid_at=valid_at, decided_by=decided_by,
        retry_authority=retry_authority, rationale=rationale, revises=None,
        user_id=user_id, agent_id=agent_id, fact_ids=fact_ids,
    )


def _write_decision(
    memory: Any,
    outcome: str,
    *,
    entity_id: str | None,
    valid_at: float | None,
    decided_by: str | None,
    retry_authority: str | None,
    rationale: str | None,
    revises: str | None,
    user_id: str | None,
    agent_id: str | None,
    fact_ids: list[str] | None,
) -> DecisionRecord:
    if not outcome or not str(outcome).strip():
        raise ValueError("outcome must be a non-empty string")
    if valid_at is not None and not math.isfinite(float(valid_at)):
        raise ValueError(f"valid_at must be a finite epoch, got {valid_at!r}")
    if entity_id is not None:
        user_id, agent_id = _resolve_scope(memory, entity_id, user_id, agent_id)
    rendered = f"decision: {outcome}"
    embedding = memory.embed.encode(rendered)

    # record_fact closes the old fact and adds the new one in two writes. Without
    # its lock, a snapshot taken between them would show neither.
    with getattr(memory, "_fact_mutation_lock", None) or nullcontext():
        decided_at = time.time()
        journal_seq = current_journal_seq(memory)
        in_view: list[EntityFact] = []
        if entity_id is not None:
            in_view = facts_valid_at(
                memory, entity_id, decided_at if valid_at is None else valid_at,
                user_id=user_id, agent_id=agent_id,
            )
        facts = in_view
        if fact_ids is not None:
            facts = [
                _load_cited_fact(
                    memory, fact_id,
                    entity_id=entity_id, user_id=user_id, agent_id=agent_id,
                )
                for fact_id in dict.fromkeys(fact_ids)
            ]
    cited = {f.id for f in facts}

    rec = new_signed_record(
        memory,
        operator=DECISION_OPERATOR,
        content=rendered,
        embedding=embedding,
        user_id=user_id,
        agent_id=agent_id,
        metadata={
            "outcome": outcome,
            "decided_at": decided_at,
            "decided_by": decided_by,
            "retry_authority": retry_authority,
            "entity_id": entity_id,
            "journal_seq": journal_seq,
            "known_at": decided_at,
            "valid_at": valid_at,
            "facts": [snapshot_to_dict(fact_snapshot(f)) for f in facts],
            # Lets an audit tell a fact that was known but not cited from one
            # that arrived later, without comparing timestamps.
            "uncited_fact_ids": [f.id for f in in_view if f.id not in cited],
            "rationale": rationale,
            "revises": revises,
        },
    )
    memory.store.add(rec)
    if hasattr(memory, "_scope_epochs"):
        memory._scope_epochs.bump(user_id, agent_id)
    stored = memory.store.get(rec.id)
    return _verified_decision(memory, stored if stored is not None else rec)


def in_scope(rec: MemoryRecord, user_id: str | None, agent_id: str | None) -> bool:
    """True when the record matches every scope filter the caller gave."""
    return (user_id is None or rec.user_id == user_id) and (
        agent_id is None or rec.agent_id == agent_id
    )


def load_decision_record(
    memory: Any, decision_id: str, *, user_id: str | None, agent_id: str | None
) -> MemoryRecord | None:
    """The raw stored record, or None if it is absent or out of scope."""
    rec = memory.store.get(decision_id)
    if rec is None or not in_scope(rec, user_id, agent_id):
        return None
    if rec.operator != DECISION_OPERATOR:
        raise ValueError(f"{decision_id} is not a decision record")
    return rec


def get_decision(
    memory: Any,
    decision_id: str,
    *,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionRecord | None:
    """Load an immutable decision record, verifying its signature.

    Returns None if it does not exist or is outside the given scope. Raises
    DecisionIntegrityError if the stored record was altered, or was signed with a
    key this Memory does not have.
    """
    rec = load_decision_record(
        memory, decision_id, user_id=user_id, agent_id=agent_id
    )
    return None if rec is None else _verified_decision(memory, rec)


def _holds_retry_authority(decision: DecisionRecord, actor: str | None) -> bool:
    return decision.retry_authority is not None and decision.retry_authority == actor


def may_retry_decision(
    memory: Any,
    decision_id: str,
    *,
    actor: str,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> bool:
    """True iff ``actor`` holds retry authority for this decision.

    Beliefs held by ``actor`` (or anyone else) are ignored. A missing
    ``retry_authority`` means retry is not granted. Pass ``user_id``/``agent_id``
    to assert the caller's tenant: a decision outside it is never retryable, even
    if the same actor name holds authority there.
    """
    decision = get_decision(memory, decision_id, user_id=user_id, agent_id=agent_id)
    return decision is not None and _holds_retry_authority(decision, actor)


def explain_decision(
    memory: Any,
    decision_id: str,
    *,
    revised: bool = False,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionExplanation:
    """Explain a decision from its frozen snapshot, or as the evidence reads now.

    ``revised=False`` (default) returns the original evidence. ``revised=True``
    answers "what do we now know was true at the time this decision was about?":
    it re-reads the entity's facts at the decision's own ``valid_at`` (or, when
    none was given, at the moment it was made) using everything known today. The
    stored decision is unchanged either way.
    """
    decision = get_decision(
        memory, decision_id, user_id=user_id, agent_id=agent_id
    )
    if decision is None:
        raise MemoryNotFoundError(decision_id)
    facts = decision.facts
    if revised:
        facts = ()
        if decision.entity_id is not None:
            facts = tuple(
                fact_snapshot(f)
                for f in facts_valid_at(
                    memory,
                    decision.entity_id,
                    decision_instant(decision),
                    user_id=decision.user_id,
                    agent_id=decision.agent_id,
                )
            )
    return DecisionExplanation(
        decision_id=decision.id,
        outcome=decision.outcome,
        revised=revised,
        facts=facts,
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
    fact_ids: list[str] | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionRecord:
    """Record a new decision that revises ``decision_id``.

    The original record is left intact. Only the stored ``retry_authority``
    may retry; holding a different belief is not sufficient. The new decision
    stays in the original's tenant and on its entity. Multi-tenant callers should
    always pass ``user_id``/``agent_id``: a decision outside that scope is treated
    as nonexistent.
    """
    return _revise_decision(
        memory, decision_id, outcome,
        actor=actor, entity_id=None, retry_authority=None,
        rationale=rationale, valid_at=valid_at, fact_ids=fact_ids,
        user_id=user_id, agent_id=agent_id,
    )


def _revise_decision(
    memory: Any,
    decision_id: str,
    outcome: str,
    *,
    actor: str | None,
    entity_id: str | None,
    retry_authority: str | None,
    rationale: str | None,
    valid_at: float | None,
    fact_ids: list[str] | None,
    user_id: str | None,
    agent_id: str | None,
) -> DecisionRecord:
    """The one path that writes a revision, so every caller gets the same checks.

    ``entity_id`` and ``retry_authority`` are the caller's expectations. A value
    that differs from the original is refused rather than silently ignored.
    """
    original = get_decision(
        memory, decision_id, user_id=user_id, agent_id=agent_id
    )
    if original is None:
        raise MemoryNotFoundError(decision_id)
    if not _holds_retry_authority(original, actor):
        raise RetryAuthorityError(
            f"actor {actor!r} is not authorized to retry decision {decision_id}",
            hint=(
                "Retry authority is granted on the decision record and is "
                "independent of any agent's current belief. record_decision"
                "(revises=...) takes the actor from decided_by."
            ),
        )
    if entity_id is not None and entity_id != original.entity_id:
        raise GenomeError(
            f"decision {decision_id} is about entity {original.entity_id}, not {entity_id}",
            hint="A revision stays on the original's entity; omit entity_id.",
        )
    if retry_authority is not None and retry_authority != original.retry_authority:
        raise GenomeError(
            f"a revision cannot change the retry authority of decision {decision_id}",
            hint="The original's retry_authority carries over; omit it.",
        )
    return _write_decision(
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
        fact_ids=fact_ids,
    )


def admin_delete_decision(
    memory: Any,
    decision_id: str,
    *,
    reason: str,
    deleted_by: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionDeletion:
    """Delete one decision record on purpose, recording who did it and why.

    A signed, protected deletion record takes its place. It keeps the decision's
    id and its position in the revision chain, but not its outcome, rationale or
    evidence, so this also serves an erasure request. A journal, if configured,
    still holds the original line.

    Works on a record that fails verification, since removing a corrupted record
    is a legitimate use; the deletion record notes the integrity status it had.
    """
    if not reason or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    rec = load_decision_record(
        memory, decision_id, user_id=user_id, agent_id=agent_id
    )
    if rec is None:
        raise MemoryNotFoundError(decision_id)
    deleted_at = time.time()
    content = f"decision record deleted: {decision_id}"
    deletion = new_signed_record(
        memory,
        operator=DECISION_DELETION_OPERATOR,
        content=content,
        embedding=memory.embed.encode(content),
        user_id=rec.user_id,
        agent_id=rec.agent_id,
        metadata={
            "decision_id": decision_id,
            "reason": reason,
            "deleted_by": deleted_by,
            "deleted_at": deleted_at,
            "revises": rec.metadata.get("revises"),
            "integrity_at_deletion": check_integrity(memory, rec).status,
        },
    )
    # The deletion record goes in first: a crash between the two writes leaves an
    # extra note rather than a decision that vanished without one.
    memory.store.add(deletion)
    memory.store.delete(decision_id)
    if hasattr(memory, "_scope_epochs"):
        memory._scope_epochs.bump(rec.user_id, rec.agent_id)
    return DecisionDeletion(
        id=deletion.id,
        decision_id=decision_id,
        reason=reason,
        deleted_by=deleted_by,
        deleted_at=deleted_at,
    )


__all__ = [
    "DECISION_DELETION_OPERATOR",
    "DECISION_OPERATOR",
    "PROTECTED_DECISION_OPERATORS",
    "DecisionDeletion",
    "DecisionExplanation",
    "DecisionIntegrityError",
    "DecisionProtectedError",
    "DecisionRecord",
    "FactSnapshot",
    "RetryAuthorityError",
    "admin_delete_decision",
    "explain_decision",
    "get_decision",
    "may_retry_decision",
    "record_decision",
    "retry_decision",
]
