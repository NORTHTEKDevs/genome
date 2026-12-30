"""Decision and fact calls that take a subject's name instead of record ids.

Clients of the MCP and HTTP servers have no way to create the entity and fact
records that evidence is made of. They say what a decision is ``about`` and give
``facts`` as plain names and values. Both servers call these functions, so scope
and retry checks cannot differ between them.

Names are matched in exactly the given (user_id, agent_id), like
``find_or_create_entity``: a subject recorded for one tenant is unknown in another.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from typing import Any

from genome.errors import GenomeError
from genome.memory.decision_tokens import redact_tokens
from genome.memory.decisions import DecisionRecord, authorize_retry, refuse_misplaced_tokens
from genome.memory.entities import find_entities, find_or_create_entity
from genome.memory.retry_control import check_supersede
from genome.memory.schema import MemoryRecord
from genome.memory.temporal import EntityFact

FactValue = str | int | float | bool


def _clean(text: str | None) -> str | None:
    return (text or "").strip() or None


def _clean_facts(facts: Mapping[str, FactValue] | None) -> dict[str, str]:
    """Facts as stripped text, refusing bad ones before anything is written."""
    cleaned = {
        redact_tokens(str(name).strip()): redact_tokens(
            (value if isinstance(value, str) else json.dumps(value)).strip()
        )
        for name, value in (facts or {}).items()
    }
    for name, value in cleaned.items():
        if not name or not value:
            raise ValueError("every fact needs a name and a value")
        if len(f"{name}: {value}") > MemoryRecord.MAX_CONTENT_LEN:
            raise ValueError(f"fact {name[:40]!r} is too long")
    return cleaned


def _save_facts(
    memory: Any,
    entity_id: str,
    facts: Mapping[str, str],
    *,
    believer: str | None,
    user_id: str | None,
    agent_id: str | None,
) -> None:
    """Record what ``believer`` holds true now, skipping facts already on file."""
    scope = {"user_id": user_id, "agent_id": agent_id}
    known = {
        (f.fact_type, f.value)
        for f in memory.current_facts(entity_id, **scope)
        if f.believed_by == believer
    }
    for name, value in facts.items():
        if (name, value) not in known:
            memory.record_fact(entity_id, name, value, believed_by=believer, **scope)


def record_decision_about(
    memory: Any,
    outcome: str,
    *,
    about: str | None = None,
    facts: Mapping[str, FactValue] | None = None,
    rationale: str | None = None,
    decided_by: str | None = None,
    retry_authority: str | None = None,
    issue_retry_token: bool = False,
    issue_revoke_token: bool = False,
    supersedes: str | None = None,
    revoke_token: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionRecord:
    """Record a decision about a named subject, saving ``facts`` as its evidence.

    Everything currently known about the subject is cited, not only ``facts``.
    """
    if not (outcome := outcome.strip()):
        raise ValueError(
            'outcome was empty. Say what was decided, e.g. "approve the refund"'
        )
    evidence = _clean_facts(facts)
    about, decided_by = _clean(about), _clean(decided_by)
    supersedes, revoke_token = _clean(supersedes), _clean(revoke_token)
    refuse_misplaced_tokens(retry_authority, supersedes=supersedes, revoke_token=revoke_token)
    if supersedes is not None:
        # Before anything is written, and so that the subject is found in the tenant of
        # the decision being replaced. record_decision checks again under its lock.
        old, _ = check_supersede(
            memory, supersedes,
            revoke_token=revoke_token, user_id=user_id, agent_id=agent_id,
        )
        user_id, agent_id = old.user_id, old.agent_id
    if evidence and about is None:
        raise ValueError(
            "facts need about, the person, company or thing they describe, "
            'e.g. about="order 1042"'
        )
    entity_id = None
    if about is not None:
        entity_id = find_or_create_entity(
            memory, about, user_id=user_id, agent_id=agent_id
        ).id
        _save_facts(
            memory, entity_id, evidence,
            believer=decided_by, user_id=user_id, agent_id=agent_id,
        )
    return memory.record_decision(
        outcome,
        entity_id=entity_id,
        rationale=_clean(rationale),
        decided_by=decided_by,
        retry_authority=_clean(retry_authority),
        issue_retry_token=issue_retry_token,
        issue_revoke_token=issue_revoke_token,
        supersedes=supersedes,
        revoke_token=revoke_token,
        user_id=user_id,
        agent_id=agent_id,
    )


def retry_decision_with_facts(
    memory: Any,
    decision_id: str,
    outcome: str,
    *,
    actor: str,
    facts: Mapping[str, FactValue] | None = None,
    rationale: str | None = None,
    retry_token: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionRecord:
    """Retry a decision, saving new ``facts`` first.

    A refusal saves none of the facts, only a note of the attempt for the audit. The
    exception is a retry or a revocation by someone else in the instant after the facts
    were saved.
    """
    outcome, actor = outcome.strip(), actor.strip()
    if not outcome or not actor:
        raise ValueError(
            "outcome (the new decision) and actor (the name of whoever is making it) "
            "are both required"
        )
    evidence = _clean_facts(facts)
    retry_token = _clean(retry_token)
    original = authorize_retry(
        memory, decision_id,
        actor=actor, retry_token=retry_token, user_id=user_id, agent_id=agent_id,
    )
    if original.entity_id is None:
        if evidence:
            raise GenomeError(
                "the original decision has no subject (about), so facts cannot be attached",
                hint="Put them in rationale instead.",
            )
    else:
        _save_facts(
            memory, original.entity_id, evidence,
            believer=actor, user_id=original.user_id, agent_id=original.agent_id,
        )
    return memory.retry_decision(
        decision_id,
        outcome,
        actor=actor,
        retry_token=retry_token,
        rationale=_clean(rationale),
        # New facts hold from now, so a decision that cites them is about now, even
        # if the original was about an earlier time.
        valid_at=time.time() if evidence else None,
        user_id=user_id,
        agent_id=agent_id,
    )


def facts_known_about(
    memory: Any,
    about: str,
    *,
    known_at: float,
    valid_at: float | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> list[EntityFact]:
    """``facts_known_at`` for a named subject, newest first.

    Covers every subject that has had the name, since one can be deleted and later
    recorded again.
    """
    facts = [
        fact
        for entity in find_entities(
            memory, about, user_id=user_id, agent_id=agent_id, include_removed=True
        )
        for fact in memory.facts_known_at(entity.id, known_at=known_at, valid_at=valid_at)
    ]
    return sorted(facts, key=lambda f: f.valid_from, reverse=True)


def decisions_about(
    memory: Any,
    about: str,
    *,
    user_id: str | None = None,
    agent_id: str | None = None,
    limit: int | None = None,
) -> list[DecisionRecord]:
    """``list_decisions`` for a named subject, newest first, deleted subjects included."""
    decisions = [
        decision
        for entity in find_entities(
            memory, about, user_id=user_id, agent_id=agent_id, include_removed=True
        )
        for decision in memory.list_decisions(
            entity_id=entity.id, user_id=user_id, agent_id=agent_id
        )
    ]
    return sorted(decisions, key=lambda d: d.decided_at, reverse=True)[:limit]


__all__ = [
    "decisions_about",
    "facts_known_about",
    "record_decision_about",
    "retry_decision_with_facts",
]
