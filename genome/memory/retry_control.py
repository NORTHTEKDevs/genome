"""Who may retry a decision: the grant, its token, revocation, and refused attempts.

A decision and all its retries form a chain, named by its first decision (the root).
Permission is granted on the decision record itself and withdrawn for the whole chain
by ``revoke_retry``. Both a revocation and a refused retry are records of their own,
signed like decisions and linked to the root, so no decision is ever modified.

**Revocation is final and idempotent.** Its record id is derived from the root, so a
chain has at most one, and revoking again returns the first. The mere presence of
that record revokes: one that was altered still does.

**Checked where the retry is written.** ``chain_lock`` excludes every other retry,
revocation and reset, in other processes too on the bundled stores. A retry checks
its permission again inside it, so none is written after ``revoke_retry`` returns.

**Refusals are bounded.** The first ``MAX_SAVED_REFUSALS`` of a chain are each saved.
Later ones only raise the count in a single record, which is signed again each time
and stops changing at ``MAX_COUNTED_REFUSALS``; a journal, which keeps every change,
is therefore bounded as well. The first ones are kept, not the latest, because
keeping the latest would let a caller push an earlier attempt out of the record.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import hashlib
import hmac
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from typing import Any

from genome.errors import GenomeError, MemoryNotFoundError
from genome.memory.decision_integrity import (
    DECISION_DELETION_OPERATOR,
    DECISION_OPERATOR,
    RETRY_REFUSAL_COUNT_OPERATOR,
    RETRY_REFUSAL_OPERATOR,
    RETRY_REVOCATION_OPERATOR,
    SIGNATURE_FIELD,
    SNAPSHOT_HASH_FIELD,
    DecisionIntegrityError,
    check_integrity,
    find_by_purpose,
    new_signed_record,
    require_integrity,
    resigned_metadata,
)
from genome.memory.schema import MemoryRecord
from genome.observability import get_logger

_log = get_logger("memory.retry_control")

#: Metadata key holding the hash of a decision's retry token.
RETRY_TOKEN_HASH_FIELD = "retry_token_hash"
#: Refused retries saved in full, per chain.
MAX_SAVED_REFUSALS = 20
#: Where the count of the remaining ones stops.
MAX_COUNTED_REFUSALS = 1000
_MAX_ACTOR_CHARS = 200
_FIND_TOKEN = (
    "The retry_token was shown once, when the first decision was recorded. Ask whoever kept it. A lost "
    "token cannot be recovered; record a new decision instead."
)
_TOKEN_PATTERN = re.compile(r"grt_[A-Za-z0-9_-]{20,}")


class RetryAuthorityError(GenomeError):
    """Raised when an actor tries to retry a decision without the grant or its token.

    ``reason`` is ``not_granted`` (nobody may retry it), ``wrong_actor``,
    ``missing_token``, ``wrong_token`` or ``revoked``.
    """

    def __init__(self, message: str, hint: str = "", *, reason: str = "") -> None:
        super().__init__(message, hint)
        self.reason = reason


@dataclass(frozen=True)
class RetryRevocation:
    """The withdrawal of retry permission for a decision and all its retries."""

    id: str
    decision_id: str
    """The chain's first decision, whichever one was named in the call."""
    reason: str
    revoked_by: str | None
    revoked_at: float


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
        raise GenomeError(
            f"{decision_id} is not a decision record",
            hint='Pass the id of a decision; those start with "dec_".',
        )
    return rec


def token_hash(token: str) -> str:
    # The token is 256 random bits, so it cannot be guessed from a fast hash the way
    # a password could; no salt or slow hash is needed.
    return hashlib.sha256(
        b"genome-retry-token-v1\n" + token.encode("utf-8", "surrogatepass")
    ).hexdigest()


@contextmanager
def chain_lock(memory: Any) -> Iterator[None]:
    """Hold while checking retry permission and writing what depends on the answer."""
    with (
        getattr(memory, "_fact_mutation_lock", None) or nullcontext(),
        memory.store.exclusive(),
    ):
        yield


def chain_root(memory: Any, rec: MemoryRecord) -> str:
    """The id of the first decision in this one's chain, which may be deleted.

    Every record on the way is verified: an edited link would otherwise detach a
    decision from the revocation of its chain.
    """
    deletions: dict[str, MemoryRecord] | None = None
    root, seen = rec.id, {rec.id}
    current: MemoryRecord | None = rec
    while current is not None:
        require_integrity(memory, current)
        parent_id = current.metadata.get("revises")
        if parent_id is None:
            break
        if parent_id in seen:
            raise DecisionIntegrityError(f"the retries of decision {rec.id} form a loop")
        root = parent_id
        seen.add(parent_id)
        current = memory.store.get(parent_id)
        if current is None or not _same_tenant(current, rec):
            if deletions is None:
                deletions = {
                    r.metadata.get("decision_id", ""): r
                    for r in memory.store.list_by_scope(
                        user_id=rec.user_id, agent_id=rec.agent_id
                    )
                    if r.operator == DECISION_DELETION_OPERATOR and _same_tenant(r, rec)
                }
            current = deletions.get(parent_id)
    return root


def _same_tenant(a: MemoryRecord, b: MemoryRecord) -> bool:
    return (a.user_id, a.agent_id) == (b.user_id, b.agent_id)


def check_retry(
    memory: Any, rec: MemoryRecord, actor: str | None, retry_token: str | None
) -> None:
    """Raise RetryAuthorityError unless this verified record lets ``actor`` retry it."""
    authority = rec.metadata.get("retry_authority")
    expected_hash = rec.metadata.get(RETRY_TOKEN_HASH_FIELD)
    # With no authority named, holding the token is the grant; with neither, nobody
    # may retry.
    granted = expected_hash is not None if authority is None else authority == actor
    if not granted:
        if authority is None:
            raise RetryAuthorityError(
                f"not authorized to retry decision {rec.id}: nobody may, because no "
                "retry_authority was named when it was recorded",
                hint="If a new choice is needed, use record_decision to record a new decision.",
                reason="not_granted",
            )
        raise RetryAuthorityError(
            f"not authorized to retry decision {rec.id}: only {authority!r} may",
            hint=(
                "Ask them to decide. Do not pass that name unless you are acting for them."
                + (" They also need its retry_token." if expected_hash is not None else "")
            ),
            reason="wrong_actor",
        )
    if expected_hash is not None:
        if not retry_token:
            raise RetryAuthorityError(
                f"decision {rec.id} can only be retried with its retry token",
                hint=_FIND_TOKEN,
                reason="missing_token",
            )
        if not hmac.compare_digest(
            token_hash(retry_token).encode(), str(expected_hash).encode()
        ):
            raise RetryAuthorityError(
                f"wrong retry token for decision {rec.id}",
                hint=_FIND_TOKEN,
                reason="wrong_token",
            )
    # Last, so that only a caller who could otherwise retry learns of a revocation.
    if find_by_purpose(memory, _revocation_of(chain_root(memory, rec))) is not None:
        raise RetryAuthorityError(
            f"permission to retry decision {rec.id} was permanently revoked",
            hint=(
                "If a new choice is needed, use record_decision to record a new decision. "
                "The audit of this one shows who revoked it and why."
            ),
            reason="revoked",
        )


def retry_blocker(memory: Any, rec: MemoryRecord) -> str | None:
    """Why no one at all could retry this stored decision, or None if someone can.

    ``unverified``, ``revoked``, ``not_granted`` or ``subject_deleted``. This is for
    telling people where they stand. It is no permission check, and records nothing.
    """
    try:
        root = chain_root(memory, rec)
    except DecisionIntegrityError:
        return "unverified"
    meta = rec.metadata
    if find_by_purpose(memory, _revocation_of(root)) is not None:
        return "revoked"
    if meta.get("retry_authority") is None and meta.get(RETRY_TOKEN_HASH_FIELD) is None:
        return "not_granted"
    entity_id = meta.get("entity_id")
    if entity_id is not None and memory.store.get(entity_id) is None:
        return "subject_deleted"
    return None


def _revocation_of(root: str) -> str:
    return f"retry revocation\n{root}"


def _refusal_of(root: str, slot: int) -> str:
    return f"retry refusal {slot}\n{root}"


def _refusal_count_of(root: str) -> str:
    return f"retry refusal count\n{root}"


def _add_record(
    memory: Any,
    decision: MemoryRecord,
    *,
    operator: str,
    purpose: str,
    content: str,
    metadata: dict[str, Any],
) -> MemoryRecord:
    record = new_signed_record(
        memory,
        operator=operator,
        purpose=purpose,
        content=content,
        # Never searched, so it borrows the decision's rather than computing one.
        embedding=decision.embedding,
        user_id=decision.user_id,
        agent_id=decision.agent_id,
        metadata=metadata,
    )
    memory.store.add(record)
    return record


def revoke_retry(
    memory: Any,
    decision_id: str,
    *,
    reason: str,
    revoked_by: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> RetryRevocation:
    """Withdraw retry permission for good, for every decision in a chain.

    ``decision_id`` may be the first decision or any retry of it. From the moment
    this returns, no retry of any of them is accepted, whoever asks and whatever
    token they hold. Revoking a chain again changes nothing and returns the first
    revocation, with its reason and author.

    Raises MemoryNotFoundError for a decision outside the given scope. ``revoked_by``
    is recorded, not checked: the application decides who may call this.
    """
    if not reason or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    with chain_lock(memory):
        rec = load_decision_record(memory, decision_id, user_id=user_id, agent_id=agent_id)
        if rec is None:
            raise MemoryNotFoundError(decision_id)
        root = chain_root(memory, rec)
        record = find_by_purpose(memory, _revocation_of(root))
        if record is None:
            record = _add_record(
                memory, rec,
                operator=RETRY_REVOCATION_OPERATOR,
                purpose=_revocation_of(root),
                content=f"retry permission revoked for decision {root}",
                metadata={
                    "root_decision_id": root,
                    "reason": reason,
                    "revoked_by": revoked_by,
                    "revoked_at": time.time(),
                },
            )
    require_integrity(memory, record)
    meta = record.metadata
    return RetryRevocation(
        id=record.id,
        decision_id=meta["root_decision_id"],
        reason=meta["reason"],
        revoked_by=meta["revoked_by"],
        revoked_at=float(meta["revoked_at"]),
    )


@contextmanager
def refusals_saved(
    memory: Any,
    decision_id: str,
    *,
    actor: str | None,
    user_id: str | None,
    agent_id: str | None,
) -> Iterator[None]:
    """Note a RetryAuthorityError raised by the enclosed attempt, and let it through."""
    try:
        yield
    except RetryAuthorityError as refusal:
        try:
            with chain_lock(memory):
                rec = load_decision_record(
                    memory, decision_id, user_id=user_id, agent_id=agent_id
                )
                if rec is not None:
                    _save_refusal(memory, rec, actor, refusal.reason)
        except Exception as exc:  # the caller must see the refusal, not this
            _log.warning(
                "refused retry was not saved",
                extra={"decision_id": decision_id, "error": type(exc).__name__},
            )
        raise


def _save_refusal(memory: Any, rec: MemoryRecord, actor: str | None, reason: str) -> None:
    root, now = chain_root(memory, rec), time.time()
    counter = find_by_purpose(memory, _refusal_count_of(root))
    if counter is None:
        for slot in range(MAX_SAVED_REFUSALS):
            if find_by_purpose(memory, _refusal_of(root, slot)) is None:
                _add_record(
                    memory, rec,
                    operator=RETRY_REFUSAL_OPERATOR,
                    purpose=_refusal_of(root, slot),
                    content=f"refused retry of decision {rec.id}: {reason}",
                    metadata={
                        "root_decision_id": root,
                        "decision_id": rec.id,
                        "actor": _storable_actor(actor),
                        "reason": reason,
                        "refused_at": now,
                    },
                )
                return
        _add_record(
            memory, rec,
            operator=RETRY_REFUSAL_COUNT_OPERATOR,
            purpose=_refusal_count_of(root),
            content=f"further refused retries of decision {root}",
            metadata={
                "root_decision_id": root,
                "count": 1,
                "by_reason": {reason: 1},
                "first_at": now,
                "last_at": now,
            },
        )
        return
    # An altered count is left as it is for the audit to report.
    if not check_integrity(memory, counter).is_readable:
        return
    meta = counter.metadata
    if meta["count"] >= MAX_COUNTED_REFUSALS:
        return
    by_reason = {**meta["by_reason"], reason: meta["by_reason"].get(reason, 0) + 1}
    memory.store.update(counter.id, metadata=resigned_metadata(memory, counter, {
        **meta, "count": meta["count"] + 1, "by_reason": by_reason, "last_at": now,
    }))


def _storable_actor(actor: str | None) -> str | None:
    """The claimed name, bounded, storable, and without a token passed by mistake."""
    if actor is None:
        return None
    # Lone surrogates cannot be signed and Postgres rejects NUL; either would let a
    # caller avoid being recorded.
    text = str(actor).encode("utf-8", "replace").decode("utf-8").replace("\x00", "?")
    return _TOKEN_PATTERN.sub("[retry token]", text)[:_MAX_ACTOR_CHARS]


def retry_history(memory: Any, rec: MemoryRecord, root: str) -> dict[str, Any]:
    """The audit report's account of revocation and refusals for one chain.

    Like the rest of the audit it shows an altered record, next to its integrity
    status, rather than raising.
    """
    def shown(purpose: str) -> dict[str, Any] | None:
        record = find_by_purpose(memory, purpose)
        if record is None or not _same_tenant(record, rec):
            return None
        hidden = {SIGNATURE_FIELD, SNAPSHOT_HASH_FIELD, "root_decision_id"}
        return {
            "id": record.id,
            **{k: v for k, v in record.metadata.items() if k not in hidden},
            "integrity": asdict(check_integrity(memory, record)),
        }

    slots = (shown(_refusal_of(root, slot)) for slot in range(MAX_SAVED_REFUSALS))
    further = shown(_refusal_count_of(root))
    if further is not None:
        count = further.get("count")
        further["count_is_capped"] = isinstance(count, int) and count >= MAX_COUNTED_REFUSALS
    return {
        "retry_revocation": shown(_revocation_of(root)),
        "refused_retries": {
            "saved": [refusal for refusal in slots if refusal is not None],
            "not_saved": further,
        },
    }


__all__ = [
    "MAX_COUNTED_REFUSALS",
    "MAX_SAVED_REFUSALS",
    "RETRY_TOKEN_HASH_FIELD",
    "RetryAuthorityError",
    "RetryRevocation",
    "chain_lock",
    "chain_root",
    "check_retry",
    "in_scope",
    "load_decision_record",
    "refusals_saved",
    "retry_blocker",
    "retry_history",
    "revoke_retry",
    "token_hash",
]
