"""Immutable decision records and retry authority.

A decision captures the facts and beliefs the store held when an outcome was
chosen. Later facts may change what is true now, and they may support a revised
explanation, but they never rewrite the original record.

Retry authority is a separate grant. An agent's current belief does not confer
the right to retry, and two agents may keep disagreeing about the outcome.
A name proves nothing about who is calling, so a decision can also carry a retry
token: a random secret returned once by ``record_decision(issue_retry_token=True)``
and required, in addition to any named authority, by every retry. The record holds
only the token's hash, inside the signed metadata. A separate revoke token
(``issue_revoke_token=True``) protects ``revoke_retry`` in the same way.

``retry_decision`` is the recommended way to revise a decision;
``record_decision(revises=...)`` still works and makes the same checks. A decision
can be retried once; to change the outcome again, retry the retry.

``revoke_retry`` withdraws that permission for good, for a decision and every retry
of it, and refused retries are noted for ``decision_audit``. Both live in
``genome.memory.retry_control``, with the permission checks.
``record_decision(supersedes=...)`` replaces a decision that cannot be retried: it
revokes the old chain and links the new decision to it.

Decision records are protected: ``Memory.update``, ``Memory.delete``,
consolidation, conflict resolution and the MCP ``forget`` tool leave them alone.
``admin_delete_decision`` removes one deliberately and leaves a record of why.
``Memory.reset`` erases a whole scope, decisions included. Each record is signed;
see ``genome.memory.decision_integrity`` for what that does and does not detect.

The evidence is copied into the record, so deleting the entity or the cited facts
later does not affect it. That includes erasing them: a decision keeps its copy of an
erased fact. There is deliberately no way to blank out one value. The record would have
to be signed again, and a signature that can be reissued no longer shows that the
evidence is what the decision was based on. ``admin_delete_decision`` removes the
evidence with its decision and says so openly.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from genome.errors import GenomeError, MemoryNotFoundError, ScopeError
from genome.memory.decision_integrity import (
    DECISION_DELETION_OPERATOR,
    DECISION_OPERATOR,
    PROTECTED_DECISION_OPERATORS,
    DecisionIntegrityError,
    check_integrity,
    new_signed_record,
    require_integrity,
)
from genome.memory.decision_tokens import (
    RETRY_TOKEN_HASH_FIELD,
    REVOKE_TOKEN_HASH_FIELD,
    TOKEN_HASH_FIELDS,
    new_token,
    redact_tokens,
    token_hash,
    token_matches,
)
from genome.memory.entities import ENTITY_OPERATOR
from genome.memory.retry_control import (
    SUPERSEDES_FIELD,
    SUPERSEDES_ROOT_FIELD,
    RetryAuthorityError,
    RetryRevocation,
    add_revocation,
    chain_lock,
    check_retry,
    check_supersede,
    load_decision_record,
    refusals_saved,
    retry_of,
    revoke_retry,
)
from genome.memory.retry_integrity import (
    check_keyed_journal,
    enforce_retry_integrity,
)
from genome.memory.schema import MemoryRecord
from genome.memory.temporal import (
    FACT_OPERATOR,
    EntityFact,
    current_journal_seq,
    facts_valid_at,
)


class DecisionProtectedError(GenomeError):
    """Raised when a general-purpose call tries to change or delete a decision."""

    hint = (
        "Decision records are immutable. Use retry_decision() to revise one, or "
        "admin_delete_decision(decision_id, reason=...) to remove it."
    )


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
    requires_retry_token: bool = False
    retry_token: str | None = dataclasses.field(default=None, repr=False, compare=False)
    """Set only on the object returned by the call that issued the token."""
    requires_revoke_token: bool = False
    revoke_token: str | None = dataclasses.field(default=None, repr=False, compare=False)
    """Set only on the object returned by the call that issued the token."""
    supersedes: str | None = None
    """The decision this one replaces, whose chain can no longer be retried."""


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


def decision_to_dict(decision: DecisionRecord) -> dict[str, Any]:
    """A decision as plain data, without the tokens it may be carrying."""
    fields = dataclasses.asdict(decision)
    del fields["retry_token"], fields["revoke_token"]
    return redact_tokens(fields)


def public_metadata(record: MemoryRecord) -> dict[str, Any]:
    """A record's metadata as it may leave the process: no tokens and no token hashes."""
    if record.operator not in PROTECTED_DECISION_OPERATORS:
        return record.metadata
    return redact_tokens(
        {k: v for k, v in record.metadata.items() if k not in TOKEN_HASH_FIELDS}
    )


def refuse_misplaced_tokens(
    retry_authority: str | None, *, supersedes: str | None, revoke_token: str | None
) -> None:
    """Raise ValueError if a token was passed where it does nothing or would be stored."""
    if retry_authority is not None and redact_tokens(retry_authority) != retry_authority:
        raise ValueError(
            "retry_authority is the name of whoever may retry, not a token; pass "
            "issue_retry_token=True to have a token generated"
        )
    if revoke_token is not None and supersedes is None:
        raise ValueError(
            "revoke_token is for replacing a decision, with supersedes; pass "
            "issue_revoke_token=True to have one generated for this decision"
        )


def public_content(record: MemoryRecord) -> str:
    """A record's text as it may leave the process, like ``public_metadata``."""
    if record.operator not in PROTECTED_DECISION_OPERATORS:
        return record.content
    return redact_tokens(record.content)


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
        requires_retry_token=meta.get(RETRY_TOKEN_HASH_FIELD) is not None,
        requires_revoke_token=meta.get(REVOKE_TOKEN_HASH_FIELD) is not None,
        supersedes=meta.get(SUPERSEDES_FIELD),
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
    issue_retry_token: bool = False,
    retry_token: str | None = None,
    issue_revoke_token: bool = False,
    supersedes: str | None = None,
    revoke_token: str | None = None,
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

    ``issue_retry_token=True`` protects the decision with a secret, returned once in
    the result's ``retry_token``. Only its hash is stored, so a lost token cannot be
    recovered. Every retry must then pass it as ``retry_token``, as well as acting as
    the ``retry_authority`` if one was named; with none named, the token alone is
    enough. Retries keep requiring the same token.

    ``issue_revoke_token=True`` does the same for ``revoke_retry``: a second secret,
    returned once in ``revoke_token``, without which nobody can revoke or replace this
    decision or any retry of it.

    ``supersedes`` names an earlier decision that this one replaces, for when that one
    cannot be retried or its retry token was lost. In one step it revokes the retries
    of the old chain, which needs ``revoke_token`` if the chain has one, and links the
    two; both audits show it. The new decision belongs to the old one's tenant and is
    otherwise independent: it has its own subject, authority and tokens.
    """
    refuse_misplaced_tokens(retry_authority, supersedes=supersedes, revoke_token=revoke_token)
    if revises is not None:
        if issue_retry_token or issue_revoke_token:
            raise ValueError(
                "issue_retry_token and issue_revoke_token cannot be combined with "
                "revises: a revision keeps the original's tokens"
            )
        if supersedes is not None:
            raise ValueError(
                "pass revises to retry a decision or supersedes to replace it, not both"
            )
        return _revise_decision(
            memory, revises, outcome,
            actor=decided_by, retry_token=retry_token, entity_id=entity_id, retry_authority=retry_authority,
            rationale=rationale, valid_at=valid_at, fact_ids=fact_ids,
            user_id=user_id, agent_id=agent_id,
        )
    if retry_token is not None:
        raise ValueError(
            "retry_token is for revising a decision; pass issue_retry_token=True to "
            "have one generated for this decision"
        )
    links: dict[str, Any] = {}
    replaces = None
    if supersedes is not None:
        def replaces() -> tuple[MemoryRecord, str]:
            return check_supersede(
                memory, supersedes,
                revoke_token=revoke_token, user_id=user_id, agent_id=agent_id,
            )

        old, root = replaces()
        links = {SUPERSEDES_FIELD: old.id, SUPERSEDES_ROOT_FIELD: root}
        scope = (old.user_id, old.agent_id)
        if entity_id is not None and scope != _resolve_scope(
            memory, entity_id, user_id, agent_id
        ):
            raise ScopeError(
                f"entity {entity_id} is not in the same tenant as decision {supersedes}",
                hint="A decision can only replace one from its own tenant.",
            )
        user_id, agent_id = scope
    issued = {
        field: new_token(field)
        for field, wanted in (
            (RETRY_TOKEN_HASH_FIELD, issue_retry_token),
            (REVOKE_TOKEN_HASH_FIELD, issue_revoke_token),
        )
        if wanted
    }
    decision = _write_decision(
        memory, outcome,
        entity_id=entity_id, valid_at=valid_at, decided_by=decided_by,
        retry_authority=retry_authority, rationale=rationale, revises=None,
        user_id=user_id, agent_id=agent_id, fact_ids=fact_ids,
        extra={**{f: token_hash(token, f) for f, token in issued.items()}, **links},
        replaces=replaces,
    )
    return dataclasses.replace(
        decision,
        retry_token=issued.get(RETRY_TOKEN_HASH_FIELD),
        revoke_token=issued.get(REVOKE_TOKEN_HASH_FIELD),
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
    extra: dict[str, Any],
    check_permission: Callable[[], object] | None = None,
    replaces: Callable[[], tuple[MemoryRecord, str]] | None = None,
) -> DecisionRecord:
    """``check_permission`` and ``replaces`` run under the lock the record is written
    under, so their answer cannot go out of date in between. They raise to refuse.

    ``extra`` holds the metadata fields that are left out, rather than stored as None,
    when they do not apply, so that records without them look as they always did.
    """
    if not outcome or not str(outcome).strip():
        raise ValueError("outcome must be a non-empty string")
    if valid_at is not None and not math.isfinite(float(valid_at)):
        raise ValueError(f"valid_at must be a finite epoch, got {valid_at!r}")
    outcome, rationale = redact_tokens(outcome), redact_tokens(rationale)
    decided_by = redact_tokens(decided_by)
    # A revision has its original's tenant, and check_permission looks at the entity.
    if entity_id is not None and revises is None:
        user_id, agent_id = _resolve_scope(memory, entity_id, user_id, agent_id)
    rendered = f"decision: {outcome}"
    embedding = memory.embed.encode(rendered)

    # record_fact closes the old fact and adds the new one in two writes. Without
    # its lock, a snapshot taken between them would show neither.
    with (
        (getattr(memory, "_fact_mutation_lock", None) or nullcontext())
        if check_permission is None and replaces is None else chain_lock(memory)
    ):
        if check_permission is not None:
            check_permission()
        old, root = (None, "") if replaces is None else replaces()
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
            purpose=None if revises is None else retry_of(revises),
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
                **extra,
            },
        )
        memory.store.add(rec)
        if old is not None:
            add_revocation(
                memory, old, root,
                reason=f"replaced by decision {rec.id}",
                revoked_by=decided_by,
                superseded_by=rec.id,
            )
    if hasattr(memory, "_scope_epochs"):
        memory._scope_epochs.bump(user_id, agent_id)
    stored = memory.store.get(rec.id)
    return _verified_decision(memory, stored if stored is not None else rec)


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


def list_decisions(
    memory: Any,
    *,
    entity_id: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
    limit: int | None = None,
) -> list[DecisionRecord]:
    """Decisions in scope, newest first; retries name their original in ``revises``.

    Unlike ``get_decision``, a record that fails verification is listed, not raised:
    check ``integrity``. Its contents cannot be relied on, so it is listed with only
    its stored text as the outcome; ``decision_audit`` shows the rest.
    """
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    decisions = []
    for rec in memory.store.list_by_operator(
        {DECISION_OPERATOR}, user_id=user_id, agent_id=agent_id
    ):
        if entity_id is not None and rec.metadata.get("entity_id") != entity_id:
            continue
        integrity = check_integrity(memory, rec)
        if integrity.is_readable:
            decisions.append(decode_decision(rec, integrity=integrity.status))
            continue
        decisions.append(DecisionRecord(
            id=rec.id, outcome=rec.content, decided_at=rec.created_at,
            decided_by=None, retry_authority=None, entity_id=entity_id, journal_seq=None,
            known_at=rec.created_at, valid_at=None, facts=(), rationale=None,
            revises=None, user_id=rec.user_id, agent_id=rec.agent_id,
            integrity=integrity.status,
        ))
    # A retry can share its original's clock tick, so the chain breaks the tie.
    originals = {d.id: d.revises for d in decisions}
    decisions.sort(
        key=lambda d: (d.decided_at, _retries_before(d.id, originals)), reverse=True
    )
    return decisions[:limit]


def _retries_before(decision_id: str, originals: dict[str, str | None]) -> int:
    """How many earlier decisions in ``originals`` this one descends from."""
    seen = {decision_id}
    current = originals.get(decision_id)
    # An unsigned record can be edited into a loop, hence ``seen``.
    while current is not None and current not in seen:
        seen.add(current)
        current = originals.get(current)
    return len(seen) - 1


def may_retry_decision(
    memory: Any,
    decision_id: str,
    *,
    actor: str,
    retry_token: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> bool:
    """True iff ``actor`` may retry this decision, with ``retry_token`` if it needs one.

    Beliefs held by ``actor`` (or anyone else) are ignored. A missing
    ``retry_authority`` means retry is not granted, unless the decision has a retry
    token, which is then the grant. False once ``revoke_retry`` was called for the
    chain, once this decision was retried, or once its subject was deleted. Asking is not an attempt, so a False answer is not recorded. Pass ``user_id``/``agent_id``
    to assert the caller's tenant: a decision outside it is never retryable, even
    if the same actor name holds authority there.
    """
    try:
        _permitted_original(
            memory, decision_id,
            actor=actor, retry_token=retry_token, user_id=user_id, agent_id=agent_id,
        )
        enforce_retry_integrity(memory, decision_id)
    except (MemoryNotFoundError, RetryAuthorityError):
        return False
    return True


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
    retry_token: str | None = None,
    rationale: str | None = None,
    valid_at: float | None = None,
    fact_ids: list[str] | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionRecord:
    """Record a new decision that revises ``decision_id``.

    The original record is left intact. Only the stored ``retry_authority``
    may retry; holding a different belief is not sufficient. A decision recorded with
    a retry token also needs that ``retry_token``, and so will the new decision, which
    stays in the original's tenant and on its entity. Each decision can be retried
    once; a second attempt is refused with ``reason == "already_retried"`` and names the
    decision to retry instead in ``latest_decision_id``. Multi-tenant callers should
    always pass ``user_id``/``agent_id``: a decision outside that scope is treated
    as nonexistent. A refusal is noted for ``decision_audit``, without the token.
    """
    return _revise_decision(
        memory, decision_id, outcome,
        actor=actor, retry_token=retry_token, entity_id=None, retry_authority=None,
        rationale=rationale, valid_at=valid_at, fact_ids=fact_ids,
        user_id=user_id, agent_id=agent_id,
    )


def authorize_retry(
    memory: Any,
    decision_id: str,
    *,
    actor: str | None,
    retry_token: str | None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> DecisionRecord:
    """The verified original, or an error saying why ``actor`` may not retry it.

    ``retry_decision`` makes this check itself. Call it first only to refuse before
    doing other writes. It counts as an attempt: a refusal is saved for the audit.
    ``may_retry_decision`` only asks.
    """
    with refusals_saved(
        memory, decision_id, actor=actor, user_id=user_id, agent_id=agent_id
    ):
        original = _permitted_original(
            memory, decision_id,
            actor=actor, retry_token=retry_token, user_id=user_id, agent_id=agent_id,
        )
        enforce_retry_integrity(memory, decision_id)
        return original


def _permitted_original(
    memory: Any,
    decision_id: str,
    *,
    actor: str | None,
    retry_token: str | None,
    user_id: str | None,
    agent_id: str | None,
) -> DecisionRecord:
    rec = load_decision_record(memory, decision_id, user_id=user_id, agent_id=agent_id)
    if rec is None:
        raise MemoryNotFoundError(decision_id)
    original = _verified_decision(memory, rec)
    check_retry(memory, rec, actor, retry_token)
    return original


def _revise_decision(
    memory: Any,
    decision_id: str,
    outcome: str,
    *,
    actor: str | None,
    retry_token: str | None,
    entity_id: str | None,
    retry_authority: str | None,
    rationale: str | None,
    valid_at: float | None,
    fact_ids: list[str] | None,
    user_id: str | None,
    agent_id: str | None,
    force_integrity: bool = False,
) -> DecisionRecord:
    """The one path that writes a revision, so every caller gets the same checks.

    ``entity_id`` and ``retry_authority`` are the caller's expectations. A value
    that differs from the original is refused rather than silently ignored.
    """
    def permitted() -> DecisionRecord:
        return _permitted_original(
            memory, decision_id,
            actor=actor, retry_token=retry_token, user_id=user_id, agent_id=agent_id,
        )

    def permitted_under_lock() -> DecisionRecord:
        result = permitted()
        enforce_retry_integrity(memory, decision_id, force=force_integrity)
        return result

    with refusals_saved(
        memory, decision_id, actor=actor, user_id=user_id, agent_id=agent_id
    ):
        original = permitted()
        stored = memory.store.get(decision_id)
        if entity_id is not None and entity_id != original.entity_id:
            raise GenomeError(
                f"decision {decision_id} is about entity {original.entity_id}, "
                f"not {entity_id}",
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
            # The right tokens were presented or are not needed for this, so the hashes
            # carry over as they are.
            extra={} if stored is None else {
                f: stored.metadata[f] for f in sorted(TOKEN_HASH_FIELDS)
                if stored.metadata.get(f) is not None
            },
            check_permission=permitted_under_lock,
        )


def _identity_and_token_error(
    memory: Any, rec: MemoryRecord, actor: str, retry_token: str | None
) -> tuple[str, str] | None:
    """Check caller identity and retry token before revealing journal or chain state."""
    authority = rec.metadata.get("retry_authority")
    expected = rec.metadata.get(RETRY_TOKEN_HASH_FIELD)
    granted = expected is not None if authority is None else authority == actor
    if not granted or (
        expected is not None
        and (
            not retry_token
            or not token_matches(retry_token, RETRY_TOKEN_HASH_FIELD, expected)
        )
    ):
        try:
            check_retry(memory, rec, actor, retry_token)
        except RetryAuthorityError as exc:
            return exc.reason, exc.hint
        return "not_granted", ""
    return None


def check_retry_execution(
    memory: Any,
    decision_id: str,
    *,
    actor: str,
    retry_token: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> dict[str, Any]:
    """Read-only check combining retry authority, keyed-journal, and checkpoint integrity.

    Always strict: requires a configured keyed journal whose status is ``verified``
    (and any configured external checkpoint to verify) regardless of
    ``retry_integrity``. Identity and retry token are checked first so unauthorized
    callers do not learn journal or checkpoint status. Does not save a refusal or
    reserve the retry; use :func:`claim_retry` to reserve it, then
    :func:`validate_claim` immediately before an external action.
    """
    with chain_lock(memory):
        rec = load_decision_record(memory, decision_id, user_id=user_id, agent_id=agent_id)
        if rec is None:
            raise MemoryNotFoundError(decision_id)
        try:
            _verified_decision(memory, rec)
        except DecisionIntegrityError as exc:
            return {
                "allowed": False,
                "reason": "decision_integrity_failed",
                "journal_status": None,
                "journal_keyed": None,
                "checkpoint_status": None,
                "hint": exc.hint or (
                    "Stop before taking any external action and inspect with decision_audit."
                ),
            }
        auth_err = _identity_and_token_error(memory, rec, actor, retry_token)
        if auth_err is not None:
            reason, hint = auth_err
            return {
                "allowed": False,
                "reason": reason,
                "journal_status": None,
                "journal_keyed": None,
                "checkpoint_status": None,
                "hint": hint,
            }
        journal = check_keyed_journal(memory)
        try:
            check_retry(memory, rec, actor, retry_token)
        except RetryAuthorityError as exc:
            return {
                "allowed": False,
                "reason": journal["reason"] or exc.reason,
                "journal_status": journal["journal_status"],
                "journal_keyed": journal["journal_keyed"],
                "checkpoint_status": journal["checkpoint_status"],
                "hint": journal["hint"] or exc.hint,
            }
        except DecisionIntegrityError as exc:
            return {
                "allowed": False,
                "reason": journal["reason"] or "decision_integrity_failed",
                "journal_status": journal["journal_status"],
                "journal_keyed": journal["journal_keyed"],
                "checkpoint_status": journal["checkpoint_status"],
                "hint": journal["hint"] or exc.hint,
            }
        if not journal["ok"]:
            return {
                "allowed": False,
                "reason": journal["reason"],
                "journal_status": journal["journal_status"],
                "journal_keyed": journal["journal_keyed"],
                "checkpoint_status": journal["checkpoint_status"],
                "hint": journal["hint"],
            }
        return {
            "allowed": True,
            "reason": None,
            "journal_status": journal["journal_status"],
            "journal_keyed": journal["journal_keyed"],
            "checkpoint_status": journal["checkpoint_status"],
            "hint": (
                "This is a point-in-time check. Call claim_retry to record the retry, "
                "call validate_claim on the returned id right before acting, and pass "
                "that id as the idempotency key (which prevents duplicate execution, "
                "not a revocation between claim and execution)."
            ),
        }


def validate_claim(
    memory: Any,
    decision_id: str,
    *,
    actor: str,
    retry_token: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> dict[str, Any]:
    """Read-only execution-time check for an already-claimed retry.

    Confirms in one locked read that ``decision_id`` exists, is a claimed retry
    (not an initial decision), is still the latest decision in its chain (not
    superseded by a newer retry or replacement), has not been revoked, has a live
    subject, and passes keyed-journal and configured external-checkpoint
    verification. Identity and retry token are checked first so unauthorized callers
    learn nothing about journal, checkpoint, or revocation state.

    Treat a claimed retry as provisional until this returns ``valid=True``.
    Honest limit: a revocation can still land in the window between this read-only
    check returning and the external system executing the action; passing the
    claimed decision id as an idempotency key prevents duplicate execution, not a
    post-revocation first execution.
    """
    with chain_lock(memory):
        rec = load_decision_record(memory, decision_id, user_id=user_id, agent_id=agent_id)
        if rec is None:
            raise MemoryNotFoundError(decision_id)
        revises = rec.metadata.get("revises")
        try:
            _verified_decision(memory, rec)
        except DecisionIntegrityError as exc:
            return {
                "valid": False,
                "reason": "decision_integrity_failed",
                "decision_id": rec.id,
                "revises": revises if isinstance(revises, str) else None,
                "journal_status": None,
                "journal_keyed": None,
                "checkpoint_status": None,
                "hint": exc.hint or (
                    "Stop before taking any external action and inspect with decision_audit."
                ),
            }
        auth_err = _identity_and_token_error(memory, rec, actor, retry_token)
        if auth_err is not None:
            reason, hint = auth_err
            return {
                "valid": False,
                "reason": reason,
                "decision_id": rec.id,
                "revises": revises if isinstance(revises, str) else None,
                "journal_status": None,
                "journal_keyed": None,
                "checkpoint_status": None,
                "hint": hint,
            }
        if not isinstance(revises, str) or not revises:
            return {
                "valid": False,
                "reason": "not_a_claim",
                "decision_id": rec.id,
                "revises": None,
                "journal_status": None,
                "journal_keyed": None,
                "checkpoint_status": None,
                "hint": (
                    f"Decision {rec.id} is an initial decision, not a claimed retry. "
                    "Call claim_retry first, then validate_claim on the returned id."
                ),
            }
        journal = check_keyed_journal(memory)
        try:
            check_retry(memory, rec, actor, retry_token)
        except RetryAuthorityError as exc:
            return {
                "valid": False,
                "reason": journal["reason"] or exc.reason,
                "decision_id": rec.id,
                "revises": revises,
                "journal_status": journal["journal_status"],
                "journal_keyed": journal["journal_keyed"],
                "checkpoint_status": journal["checkpoint_status"],
                "hint": journal["hint"] or exc.hint,
            }
        except DecisionIntegrityError as exc:
            return {
                "valid": False,
                "reason": journal["reason"] or "decision_integrity_failed",
                "decision_id": rec.id,
                "revises": revises,
                "journal_status": journal["journal_status"],
                "journal_keyed": journal["journal_keyed"],
                "checkpoint_status": journal["checkpoint_status"],
                "hint": journal["hint"] or exc.hint,
            }
        if not journal["ok"]:
            return {
                "valid": False,
                "reason": journal["reason"],
                "decision_id": rec.id,
                "revises": revises,
                "journal_status": journal["journal_status"],
                "journal_keyed": journal["journal_keyed"],
                "checkpoint_status": journal["checkpoint_status"],
                "hint": journal["hint"],
            }
        return {
            "valid": True,
            "reason": None,
            "decision_id": rec.id,
            "revises": revises,
            "journal_status": journal["journal_status"],
            "journal_keyed": journal["journal_keyed"],
            "checkpoint_status": journal["checkpoint_status"],
            "hint": (
                "Claim is valid at this point in time. Proceed with the external action "
                "immediately using this decision id as the idempotency key (which prevents "
                "duplicate execution, not a revocation landing between this check and the "
                "external call)."
            ),
        }


def claim_retry(
    memory: Any,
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
) -> DecisionRecord:
    """Atomically verify retry authority + keyed journal (and checkpoint) and record the retry.

    Always strict, even when ``retry_integrity="warn"``. Only one concurrent caller can
    claim a given decision's retry. Treat the returned claim as provisional until
    :func:`validate_claim` succeeds immediately before acting. Pass the returned
    decision's ``id`` as an idempotency key at the external system to prevent duplicate
    execution; an idempotency key does NOT detect a revocation between claim and
    execution.
    """
    return _revise_decision(
        memory,
        decision_id,
        outcome,
        actor=actor,
        retry_token=retry_token,
        entity_id=None,
        retry_authority=None,
        rationale=rationale,
        valid_at=valid_at,
        fact_ids=fact_ids,
        user_id=user_id,
        agent_id=agent_id,
        force_integrity=True,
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
    evidence, so this also serves an erasure request. Every retry has its own copy of
    the evidence and has to be deleted too. A journal, if configured, still holds the
    original line. ``decision_audit`` accepts the deleted decision's id, or the
    deletion record's.

    ``deleted_by`` is recorded, not checked, and no token is asked for: a lost token
    must not stand in the way of an erasure. The application decides who may call this.

    Works on a record that fails verification, since removing a corrupted record
    is a legitimate use; the deletion record notes the integrity status it had.
    """
    if not reason or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    reason, deleted_by = redact_tokens(reason), redact_tokens(deleted_by)
    content = f"decision record deleted: {decision_id}"
    embedding = memory.embed.encode(content)
    # The lock keeps two deletions of one decision from leaving two notes.
    with chain_lock(memory):
        rec = load_decision_record(
            memory, decision_id, user_id=user_id, agent_id=agent_id
        )
        if rec is None:
            raise MemoryNotFoundError(decision_id)
        deleted_at = time.time()
        deletion = new_signed_record(
            memory,
            operator=DECISION_DELETION_OPERATOR,
            content=content,
            embedding=embedding,
            user_id=rec.user_id,
            agent_id=rec.agent_id,
            metadata={
                "decision_id": decision_id,
                "reason": reason,
                "deleted_by": deleted_by,
                "deleted_at": deleted_at,
                "revises": rec.metadata.get("revises"),
                "integrity_at_deletion": check_integrity(memory, rec).status,
                **{
                    f: rec.metadata[f] for f in (SUPERSEDES_FIELD, SUPERSEDES_ROOT_FIELD)
                    if f in rec.metadata
                },
            },
        )
        # The deletion record goes in first: without a transaction, a crash between the
        # two writes leaves an extra note rather than a decision that vanished.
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
    "RetryRevocation",
    "admin_delete_decision",
    "authorize_retry",
    "check_retry_execution",
    "claim_retry",
    "decision_to_dict",
    "explain_decision",
    "get_decision",
    "list_decisions",
    "may_retry_decision",
    "public_content",
    "public_metadata",
    "record_decision",
    "retry_decision",
    "revoke_retry",
    "validate_claim",
]
