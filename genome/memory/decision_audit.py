"""The audit report for one decision.

``decision_audit`` returns plain dicts, lists, strings and numbers, so the report
can go straight to ``json.dumps``. Top-level fields:

- ``summary``: the main points as a list of plain sentences, with readable times. For
  people and agents; its wording may change, so programs should read the other fields.
- ``integrity``: whether the record still matches its signature. Unlike
  ``get_decision``, the audit does not raise on an altered record. It reports the
  contents next to an ``invalid`` status, because an auditor needs to see them.
  Tokens appear only as ``requires_retry_token`` and ``requires_revoke_token``; their
  hashes are never shown.
- ``decision``: the stored decision, with its evidence snapshot in ``facts``.
- ``deletion``: for a decision removed by ``admin_delete_decision``, the note left in
  its place: who deleted it, when and why. ``integrity`` is then the note's. None for
  any other decision.
- ``changes``: how the evidence reads today at the decision's own point in time
  (``evaluated_at``), compared with the snapshot. ``has_changed`` is True when the
  evidence for that instant differs. A fact that has ended since, but still held at
  that instant, is listed in ``ended_since`` and does not count. ``deleted`` facts
  carry ``removed_at``, or None when they were erased.
- ``agents``: each believer's account in the snapshot and now, plus the fact types
  on which they disagree.
- ``revision_chain``: the first decision and every retry of it, oldest first
  within each branch, including ones that were administratively deleted.
- ``splits``: decisions in the chain that were retried more than once, with the ids of
  those retries. Always empty for chains recorded since a second retry is refused.
- ``supersedes``: the decision this chain replaced, or None. ``superseded_by``: the
  decisions recorded to replace this chain, normally at most one. Both in the form of a
  ``revision_chain`` entry.
- ``retry_revocation``: who withdrew retry permission for the chain, when and why, or
  None.
- ``refused_retries``: attempts to retry any decision in the chain that were refused.
  ``saved`` lists the first ones: which decision, the ``actor`` that was claimed, and
  the ``reason``. ``not_saved`` counts the rest, or is None; when ``count_is_capped``
  there were at least that many. See ``genome.memory.retry_control``.
- ``journal``: whether the store still matches its journal, as in
  ``Memory.verify_journal``. This is what notices a record that was removed from the
  database file, such as a revocation. ``affected`` names the records of this chain
  that are ``missing``, ``changed`` or ``unexpected``. The check replays the whole
  journal, so with one configured an audit takes longer as the journal grows.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import asdict
from typing import Any

from genome.errors import MemoryNotFoundError
from genome.journal import check_journal
from genome.memory.decision_integrity import (
    DECISION_DELETION_OPERATOR,
    DECISION_OPERATOR,
    PROTECTED_DECISION_OPERATORS,
    check_integrity,
)
from genome.memory.decision_summary import subject_name, summarize_audit
from genome.memory.decision_tokens import RETRY_TOKEN_HASH_FIELD, redact_tokens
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
    SUPERSEDES_FIELD,
    SUPERSEDES_ROOT_FIELD,
    decision_index,
    in_scope,
    load_decision_record,
    retries_by_decision,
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


def _revision_chain(
    memory: Any, subject_id: str, index: dict[str, MemoryRecord]
) -> list[dict[str, Any]]:
    def parent_of(decision_id: str) -> str | None:
        rec = index.get(decision_id)
        parent = None if rec is None else rec.metadata.get("revises")
        return parent if isinstance(parent, str) else None

    # `seen` guards both walks: altered records could form a cycle.
    root, seen = subject_id, {subject_id}
    while (parent := parent_of(root)) is not None and parent not in seen:
        root = parent
        seen.add(root)

    retries = retries_by_decision(index)
    chain: list[dict[str, Any]] = []
    queue, seen = [root], {root}
    while queue:
        decision_id = queue.pop(0)
        chain.append(_chain_entry(memory, decision_id, subject_id, index))
        for child in retries.get(decision_id, []):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return chain


def _splits(chain: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The decisions in a chain that were retried more than once."""
    retries: dict[str, list[str]] = {}
    for entry in chain:
        if isinstance(entry.get("revises"), str):
            retries.setdefault(entry["revises"], []).append(entry["decision_id"])
    return [
        {"decision_id": decision_id, "retries": ids}
        for decision_id, ids in retries.items() if len(ids) > 1
    ]


def _replacements(
    memory: Any, chain: list[dict[str, Any]], index: dict[str, MemoryRecord]
) -> dict[str, Any]:
    """What this chain replaced, and what replaced it."""
    root = chain[0]["decision_id"]
    first = index.get(root)
    replaced = None if first is None else first.metadata.get(SUPERSEDES_FIELD)
    return {
        "supersedes": (
            _chain_entry(memory, replaced, None, index) if isinstance(replaced, str) else None
        ),
        "superseded_by": [
            _chain_entry(memory, decision_id, None, index)
            for decision_id, rec in index.items()
            if rec.metadata.get(SUPERSEDES_ROOT_FIELD) == root
        ],
    }


def _journal_report(
    memory: Any, rec: MemoryRecord, chain: list[dict[str, Any]]
) -> dict[str, Any]:
    """The journal check, with the differences that touch this chain.

    The whole journal is checked, but only this chain's records are named: the others
    can belong to another tenant.
    """
    check, differences = check_journal(memory)
    ids = {entry["decision_id"] for entry in chain}
    links = ("decision_id", "root_decision_id", "revises", SUPERSEDES_ROOT_FIELD)
    return {
        "status": check.status,
        "detail": check.detail,
        "checkpoint_status": check.checkpoint_status,
        "affected": [
            {"id": found["id"], "kind": found["operator"], "problem": problem}
            for problem, found in differences
            if (found["user_id"], found["agent_id"]) == (rec.user_id, rec.agent_id)
            and found["operator"] in PROTECTED_DECISION_OPERATORS
            and (
                found["id"] in ids
                or any(str(found["metadata"].get(link)) in ids for link in links)
            )
        ],
    }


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
    memory: Any, decision_id: str, subject_id: str | None, index: dict[str, MemoryRecord]
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "decision_id": decision_id,
        "is_subject": decision_id == subject_id,
    }
    rec = index.get(decision_id)
    if rec is not None and rec.operator == DECISION_OPERATOR:
        meta = rec.metadata
        parent = index.get(str(meta.get("revises")))
        if parent is not None and parent.operator != DECISION_OPERATOR:
            parent = None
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
    if rec is not None:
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


def _load_subject(
    memory: Any, record_id: str, *, user_id: str | None, agent_id: str | None
) -> MemoryRecord:
    """The decision with this id, or the note left by its deletion.

    The note is found by its own id too, since that is what a search returns.
    """
    rec = memory.store.get(record_id)
    if rec is not None and rec.operator == DECISION_DELETION_OPERATOR:
        if in_scope(rec, user_id, agent_id):
            return rec
        raise MemoryNotFoundError(record_id)
    rec = load_decision_record(memory, record_id, user_id=user_id, agent_id=agent_id)
    if rec is not None:
        return rec
    notes = [
        note for note in memory.store.list_by_operator(
            {DECISION_DELETION_OPERATOR}, user_id=user_id, agent_id=agent_id
        )
        if note.metadata.get("decision_id") == record_id
    ]
    if not notes:
        raise MemoryNotFoundError(record_id)
    return min(notes, key=lambda note: note.created_at)


def decision_audit(
    memory: Any,
    decision_id: str,
    *,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> dict[str, Any]:
    """Report on one decision; the fields are described in the module docstring.

    ``decision_id`` may also be the id of a deleted decision or of its deletion note.
    ``decision``, ``changes`` and ``agents`` are then None and ``deletion`` is set.

    Raises MemoryNotFoundError if there is no such decision or it is outside the
    given scope. If a stored record is too damaged to read, ``decision``,
    ``changes`` and ``agents`` are None and ``integrity`` says why.
    """
    rec = _load_subject(memory, decision_id, user_id=user_id, agent_id=agent_id)
    is_deleted = rec.operator == DECISION_DELETION_OPERATOR
    subject_id = str(rec.metadata.get("decision_id")) if is_deleted else rec.id
    integrity = check_integrity(memory, rec)
    index = decision_index(memory, rec)
    chain = _revision_chain(memory, subject_id, index)
    report: dict[str, Any] = {
        "summary": [],
        "report_version": 1,
        "generated_at": time.time(),
        "decision_id": subject_id,
        "integrity": asdict(integrity),
        "decision": None,
        "deletion": _deletion(rec) if is_deleted else None,
        "changes": None,
        "agents": None,
        "revision_chain": chain,
        "splits": _splits(chain),
        **_replacements(memory, chain, index),
        **retry_history(memory, rec, chain[0]["decision_id"]),
        "journal": _journal_report(memory, rec, chain),
    }
    about, blocker = None, None
    if not is_deleted:
        try:
            decision = decode_decision(rec, integrity=integrity.status)
        except (KeyError, TypeError, ValueError):
            if integrity.is_readable:
                raise
            blocker = "unverified"
        else:
            instant = decision_instant(decision)
            facts_now = _facts_now(memory, decision, instant)
            report["decision"] = decision_to_dict(decision)
            report["changes"] = _changes(memory, rec, decision, facts_now, instant)
            report["agents"] = _agents(decision, facts_now, instant)
            about, blocker = subject_name(memory, rec), retry_blocker(memory, rec)
    # Records from before tokens were redacted on the way in may still hold one.
    report = redact_tokens(report)
    report["summary"] = summarize_audit(report, about=about, blocker=blocker)
    return report


def _deletion(note: MemoryRecord) -> dict[str, Any]:
    meta = note.metadata
    return {
        "id": note.id,
        **{
            field: meta.get(field) for field in
            ("decision_id", "reason", "deleted_by", "deleted_at", "integrity_at_deletion")
        },
    }


__all__ = ["decision_audit"]
