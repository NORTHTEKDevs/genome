"""The audit report for one decision.

``decision_audit`` returns plain dicts, lists, strings and numbers, so the report
can go straight to ``json.dumps``. Top-level fields:

- ``summary``: the main points as a list of plain sentences, with readable times. For
  people and agents; its wording may change, so programs should read the other fields.
- ``integrity``: whether the record still matches its signature. Unlike
  ``get_decision``, the audit does not raise on an altered record. It reports the
  contents next to an ``invalid`` status, because an auditor needs to see them.
  A retry token appears only as ``requires_retry_token``; its hash is never shown.
- ``decision``: the stored decision, with its evidence snapshot in ``facts``.
- ``changes``: how the evidence reads today at the decision's own point in time
  (``evaluated_at``), compared with the snapshot. ``has_changed`` is True when the
  evidence for that instant differs. A fact that has ended since, but still held at
  that instant, is listed in ``ended_since`` and does not count. ``deleted`` facts
  carry ``removed_at``, or None when they were erased.
- ``agents``: each believer's account in the snapshot and now, plus the fact types
  on which they disagree.
- ``revision_chain``: the first decision and every retry of it, oldest first
  within each branch, including ones that were administratively deleted.
- ``retry_revocation``: who withdrew retry permission for the chain, when and why, or
  None.
- ``refused_retries``: attempts to retry any decision in the chain that were refused.
  ``saved`` lists the first ones: which decision, the ``actor`` that was claimed, and
  the ``reason``. ``not_saved`` counts the rest, or is None; when ``count_is_capped``
  there were at least that many. See ``genome.memory.retry_control``.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import asdict
from typing import Any

from genome.errors import MemoryNotFoundError
from genome.memory.decision_integrity import (
    DECISION_DELETION_OPERATOR,
    DECISION_OPERATOR,
    check_integrity,
)
from genome.memory.decision_summary import subject_name, summarize_audit
from genome.memory.decisions import (
    DecisionRecord,
    FactSnapshot,
    decision_instant,
    decision_to_dict,
    decode_decision,
    fact_snapshot,
    snapshot_to_dict,
)
from genome.memory.retry_control import (
    RETRY_TOKEN_HASH_FIELD,
    load_decision_record,
    retry_blocker,
    retry_history,
)
from genome.memory.schema import MemoryRecord
from genome.memory.store import REMOVED_AT_KEY
from genome.memory.temporal import FACT_OPERATOR, EntityFact, facts_valid_at


def _holds_at(fact: FactSnapshot, instant: float) -> bool:
    return fact.valid_from <= instant and (
        fact.valid_until is None or fact.valid_until > instant
    )


def _same_tenant(memory: Any, record_id: str, decision: DecisionRecord) -> MemoryRecord | None:
    """A record only if it is in the decision's exact tenant.

    Ids inside a stored decision are not trusted to stay in scope: the record may
    have been altered, or written before cited ids were validated.
    """
    rec = memory.store.get(record_id)
    if rec is None or (rec.user_id, rec.agent_id) != (decision.user_id, decision.agent_id):
        return None
    return rec


def _facts_now(memory: Any, decision: DecisionRecord, instant: float) -> list[EntityFact]:
    """The decision's facts at ``instant``, using everything known today."""
    if decision.entity_id is not None:
        if _same_tenant(memory, decision.entity_id, decision) is None:
            return []
        return facts_valid_at(
            memory, decision.entity_id, instant,
            user_id=decision.user_id, agent_id=decision.agent_id,
        )
    # No entity: the cited facts are all there is to re-read.
    recs = (_same_tenant(memory, snap.fact_id, decision) for snap in decision.facts)
    return [
        fact for fact in (
            EntityFact.from_record(r) for r in recs
            if r is not None and r.operator == FACT_OPERATOR
        )
        if _holds_at(fact_snapshot(fact), instant)
    ]


def _changes(
    memory: Any,
    rec: MemoryRecord,
    decision: DecisionRecord,
    facts_now: list[EntityFact],
    instant: float,
) -> dict[str, Any]:
    deleted, altered, no_longer_valid, ended_since = [], [], [], []
    for snap in decision.facts:
        then = snapshot_to_dict(snap)
        current = _same_tenant(memory, snap.fact_id, decision)
        if current is None or current.operator != FACT_OPERATOR:
            kept = memory.store.get_retired(snap.fact_id)
            removed_at = None if kept is None else kept.metadata.get(REMOVED_AT_KEY)
            deleted.append({**then, "removed_at": removed_at})
            continue
        now_snap = fact_snapshot(EntityFact.from_record(current))
        now = snapshot_to_dict(now_snap)
        differing = {
            name for name, value in then.items() if now[name] != value
        }
        pair = {"at_decision": then, "now": now}
        # Nothing in the API rewrites these fields of a stored fact.
        if differing - {"valid_until"}:
            altered.append(pair)
        if _holds_at(snap, instant) and not _holds_at(now_snap, instant):
            no_longer_valid.append(pair)
        elif "valid_until" in differing:
            ended_since.append(pair)

    snapshot_ids = {snap.fact_id for snap in decision.facts}
    uncited = rec.metadata.get("uncited_fact_ids")
    learned_later, not_cited = [], []
    for fact in facts_now:
        if fact.id in snapshot_ids:
            continue
        # Records from before uncited_fact_ids existed fall back to timestamps.
        known_then = (
            fact.id in uncited if uncited is not None
            else (fact.recorded_at or 0.0) <= decision.known_at
        )
        (not_cited if known_then else learned_later).append(
            snapshot_to_dict(fact_snapshot(fact))
        )
    return {
        "evaluated_at": instant,
        "has_changed": bool(deleted or altered or no_longer_valid or learned_later),
        "entity_exists": (
            None if decision.entity_id is None
            else _same_tenant(memory, decision.entity_id, decision) is not None
        ),
        "learned_later": learned_later,
        "no_longer_valid": no_longer_valid,
        "altered": altered,
        "deleted": deleted,
        "ended_since": ended_since,
        "not_cited": not_cited,
    }


def _conflicts(facts: Iterable[FactSnapshot]) -> list[dict[str, Any]]:
    by_type: dict[str, list[FactSnapshot]] = {}
    for fact in facts:
        by_type.setdefault(fact.fact_type, []).append(fact)
    return [
        {
            "fact_type": fact_type,
            "positions": [
                {"believed_by": f.believed_by, "value": f.value, "fact_id": f.fact_id}
                for f in sorted(held, key=lambda f: (f.believed_by or "", f.fact_id))
            ],
        }
        for fact_type, held in sorted(by_type.items())
        if len({f.value for f in held}) > 1
    ]


def _agents(
    decision: DecisionRecord, facts_now: list[EntityFact], instant: float
) -> dict[str, Any]:
    now = [fact_snapshot(f) for f in facts_now]
    believers = {f.believed_by for f in (*decision.facts, *now)}
    return {
        "accounts": [
            {
                "believed_by": believer,
                "at_decision": [
                    snapshot_to_dict(f) for f in decision.facts if f.believed_by == believer
                ],
                "now": [snapshot_to_dict(f) for f in now if f.believed_by == believer],
            }
            for believer in sorted(believers, key=lambda b: (b is not None, b or ""))
        ],
        "conflicts_at_decision": _conflicts(
            f for f in decision.facts if _holds_at(f, instant)
        ),
        "conflicts_now": _conflicts(now),
    }


def _revision_chain(memory: Any, subject: MemoryRecord) -> list[dict[str, Any]]:
    decisions: dict[str, MemoryRecord] = {}
    deletions: dict[str, MemoryRecord] = {}
    for rec in memory.store.list_by_scope(
        user_id=subject.user_id, agent_id=subject.agent_id
    ):
        # list_by_scope(None) means "any tenant", not "the unscoped tenant".
        if (rec.user_id, rec.agent_id) != (subject.user_id, subject.agent_id):
            continue
        if rec.operator == DECISION_OPERATOR:
            decisions[rec.id] = rec
        elif rec.operator == DECISION_DELETION_OPERATOR:
            deletions[rec.metadata.get("decision_id", "")] = rec

    def parent_of(decision_id: str) -> str | None:
        rec = decisions.get(decision_id) or deletions.get(decision_id)
        return rec.metadata.get("revises") if rec is not None else None

    children: dict[str, list[str]] = {}
    for decision_id in {**deletions, **decisions}:
        parent = parent_of(decision_id)
        if parent is not None:
            children.setdefault(parent, []).append(decision_id)

    def when(decision_id: str) -> float:
        rec = decisions.get(decision_id) or deletions[decision_id]
        try:
            return float(rec.metadata.get("decided_at") or rec.created_at)
        except (TypeError, ValueError):  # altered; the entry's integrity says so
            return rec.created_at

    # `seen` guards both walks: altered records could form a cycle.
    root, seen = subject.id, {subject.id}
    while (parent := parent_of(root)) is not None and parent not in seen:
        root = parent
        seen.add(root)

    chain: list[dict[str, Any]] = []
    queue, seen = [root], {root}
    while queue:
        decision_id = queue.pop(0)
        chain.append(_chain_entry(memory, decision_id, subject.id, decisions, deletions))
        for child in sorted(children.get(decision_id, []), key=when):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return chain


def _was_authorized(parent: dict[str, Any], revision: dict[str, Any]) -> bool:
    """Whether a stored revision met its parent's retry conditions.

    A revision carries its parent's token hash only if the token was presented.
    """
    authority = parent.get("retry_authority")
    token_hash = parent.get(RETRY_TOKEN_HASH_FIELD)
    if authority is None and token_hash is None:
        return False
    return (
        authority is None or authority == revision.get("decided_by")
    ) and revision.get(RETRY_TOKEN_HASH_FIELD) == token_hash


def _chain_entry(
    memory: Any,
    decision_id: str,
    subject_id: str,
    decisions: dict[str, MemoryRecord],
    deletions: dict[str, MemoryRecord],
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "decision_id": decision_id,
        "is_subject": decision_id == subject_id,
    }
    if (rec := decisions.get(decision_id)) is not None:
        meta = rec.metadata
        parent = decisions.get(meta.get("revises") or "")
        return {
            **entry,
            "status": "recorded",
            "revises": meta.get("revises"),
            "outcome": meta.get("outcome"),
            "decided_by": meta.get("decided_by"),
            "decided_at": meta.get("decided_at"),
            "rationale": meta.get("rationale"),
            "retry_authority": meta.get("retry_authority"),
            "requires_retry_token": meta.get(RETRY_TOKEN_HASH_FIELD) is not None,
            # None when there is no parent record left to check against.
            "retry_was_authorized": (
                None if parent is None else _was_authorized(parent.metadata, meta)
            ),
            "integrity": asdict(check_integrity(memory, rec)),
        }
    if (rec := deletions.get(decision_id)) is not None:
        meta = rec.metadata
        return {
            **entry,
            "status": "deleted",
            "revises": meta.get("revises"),
            "deleted_by": meta.get("deleted_by"),
            "deleted_at": meta.get("deleted_at"),
            "reason": meta.get("reason"),
            "integrity": asdict(check_integrity(memory, rec)),
        }
    return {**entry, "status": "not_found"}


def decision_audit(
    memory: Any,
    decision_id: str,
    *,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> dict[str, Any]:
    """Report on one decision; the fields are described in the module docstring.

    Raises MemoryNotFoundError if the decision does not exist or is outside the
    given scope. If a stored record is too damaged to read, ``decision``,
    ``changes`` and ``agents`` are None and ``integrity`` says why.
    """
    rec = load_decision_record(
        memory, decision_id, user_id=user_id, agent_id=agent_id
    )
    if rec is None:
        raise MemoryNotFoundError(decision_id)
    integrity = check_integrity(memory, rec)
    chain = _revision_chain(memory, rec)
    report: dict[str, Any] = {
        "summary": [],
        "report_version": 1,
        "generated_at": time.time(),
        "decision_id": decision_id,
        "integrity": asdict(integrity),
        "decision": None,
        "changes": None,
        "agents": None,
        "revision_chain": chain,
        **retry_history(memory, rec, chain[0]["decision_id"]),
    }
    try:
        decision = decode_decision(rec, integrity=integrity.status)
    except (KeyError, TypeError, ValueError):
        if integrity.is_readable:
            raise
        report["summary"] = summarize_audit(report, about=None, blocker="unverified")
        return report
    instant = decision_instant(decision)
    facts_now = _facts_now(memory, decision, instant)
    report["decision"] = decision_to_dict(decision)
    report["changes"] = _changes(memory, rec, decision, facts_now, instant)
    report["agents"] = _agents(decision, facts_now, instant)
    report["summary"] = summarize_audit(
        report, about=subject_name(memory, rec), blocker=retry_blocker(memory, rec)
    )
    return report


__all__ = ["decision_audit"]
