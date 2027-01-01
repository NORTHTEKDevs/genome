"""Who may retry a decision: the grant, its token, revocation, and refused attempts.

A decision and all its retries form a chain, named by its first decision (the root).
Permission is granted on the decision record itself and withdrawn for the whole chain
by ``revoke_retry``. Both a revocation and a refused retry are records of their own,
signed like decisions and linked to the root, so no decision is ever modified.

**One retry per decision.** A second retry of the same decision would leave two
answers and no way to tell which one holds, so it is refused and pointed at the end of
the chain. A retry's record id is derived from the decision it retries, so the store
itself cannot hold two. A retry that was deleted still counts. Stores written by
earlier releases can hold such a split; the audit reports it.

**Revocation is final and idempotent.** Its record id is derived from the root, so a
chain has at most one, and revoking again returns the first. The mere presence of
that record revokes: one that was altered still does. A chain recorded with a revoke
token can only be revoked, or replaced, by whoever holds it.

**Replacing a decision** (``record_decision(supersedes=...)``) revokes its chain and
links the new decision to it, in one step. A chain has one replacement at a time.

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

import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from typing import Any

from genome.errors import GenomeError, MemoryNotFoundError
from genome.memory.decision_integrity import (
    CHAIN_OPERATORS,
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
from genome.memory.decision_tokens import (
    RETRY_TOKEN_HASH_FIELD,
    REVOKE_TOKEN_HASH_FIELD,
    redact_tokens,
    token_hash,
    token_matches,
)
from genome.memory.schema import MemoryRecord
from genome.observability import get_logger

_log = get_logger("memory.retry_control")

#: Metadata keys linking a replacement to the decision it names, and to that
#: decision's root.
SUPERSEDES_FIELD = "supersedes"
SUPERSEDES_ROOT_FIELD = "supersedes_root"
#: Refused retries saved in full, per chain.
MAX_SAVED_REFUSALS = 20
#: Where the count of the remaining ones stops.
MAX_COUNTED_REFUSALS = 1000
_MAX_ACTOR_CHARS = 200
_REPLACE_IT = (
    "If a new choice is needed, use record_decision to record a new decision, with "
    "supersedes to link it to this one."
)
_FIND_TOKEN = (
    "The retry_token was shown once, when the first decision was recorded. Ask whoever kept it. A lost "
    "token cannot be recovered; record a new decision instead, with supersedes to link it "
    "to this one."
)
_FIND_REVOKE_TOKEN = (
    "The revoke_token was shown once, when the first decision was recorded, and is not the "
    "retry_token. Ask whoever kept it; a lost token cannot be recovered."
)


class RetryAuthorityError(GenomeError):
    """Raised when a retry, a revocation or a replacement of a decision is refused.

    ``reason`` for a retry is ``not_granted`` (nobody may retry it), ``wrong_actor``,
    ``missing_token``, ``wrong_token``, ``revoked``, ``subject_deleted``,
    ``already_retried``, ``journal_integrity_failed`` or ``journal_key_missing``.
    For a revocation or a replacement it is
    ``missing_revoke_token`` or ``wrong_revoke_token``, and for a replacement also
    ``already_superseded``.

    ``latest_decision_id`` is set for the two ``already_`` reasons: the decision to
    name instead, or None when it was deleted.
    """

    def __init__(
        self, message: str, hint: str = "", *, reason: str = "",
        latest_decision_id: str | None = None,
    ) -> None:
        super().__init__(message, hint)
        self.reason = reason
        self.latest_decision_id = latest_decision_id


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


@contextmanager
def chain_lock(memory: Any) -> Iterator[None]:
    """Hold while checking retry permission and writing what depends on the answer."""
    with (
        getattr(memory, "_fact_mutation_lock", None) or nullcontext(),
        memory.store.exclusive(),
    ):
        yield


def chain_root(memory: Any, rec: MemoryRecord) -> str:
    """The id of the first decision in this one's chain, which may be deleted."""
    return _ancestry(memory, rec)[0]


def _ancestry(memory: Any, rec: MemoryRecord) -> tuple[str, list[MemoryRecord]]:
    """The chain's root id, and the records from ``rec`` back to it.

    Every record on the way is verified: an edited link would otherwise detach a
    decision from the revocation of its chain.
    """
    deletions: dict[str, MemoryRecord] | None = None
    root, seen, records = rec.id, {rec.id}, []
    current: MemoryRecord | None = rec
    while current is not None:
        require_integrity(memory, current)
        records.append(current)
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
                    for r in memory.store.list_by_operator(
                        {DECISION_DELETION_OPERATOR},
                        user_id=rec.user_id, agent_id=rec.agent_id,
                    )
                    if _same_tenant(r, rec)
                }
            current = deletions.get(parent_id)
    return root, records


def decision_index(memory: Any, rec: MemoryRecord) -> dict[str, MemoryRecord]:
    """Every decision in the record's exact tenant by id, or its deletion note."""
    records = [
        r for r in memory.store.list_by_operator(
            CHAIN_OPERATORS, user_id=rec.user_id, agent_id=rec.agent_id
        )
        # A None filter means "any tenant", not "the unscoped tenant".
        if _same_tenant(r, rec)
    ]
    index: dict[str, MemoryRecord] = {}
    for r in sorted(records, key=lambda r: (r.operator == DECISION_OPERATOR, -r.created_at)):
        deleted_id = r.metadata.get("decision_id")
        index[r.id if r.operator == DECISION_OPERATOR else str(deleted_id)] = r
    return index


def retries_by_decision(index: dict[str, MemoryRecord]) -> dict[str, list[str]]:
    """The ids of each decision's retries, oldest first, deleted ones included."""
    def when(decision_id: str) -> float:
        rec = index[decision_id]
        try:
            return float(rec.metadata.get("decided_at") or rec.created_at)
        except (TypeError, ValueError):  # altered; its integrity check says so
            return rec.created_at

    retries: dict[str, list[str]] = {}
    for decision_id in sorted(index, key=when):
        original = index[decision_id].metadata.get("revises")
        if isinstance(original, str):
            retries.setdefault(original, []).append(decision_id)
    return retries


def _chain_from(
    index: dict[str, MemoryRecord], *starts: str
) -> Iterator[tuple[MemoryRecord, int, bool]]:
    """The decisions on file at or after ``starts``: record, depth, and if it was retried."""
    retries = retries_by_decision(index)
    queue, seen = [(start, 0) for start in starts], set(starts)
    while queue:
        decision_id, depth = queue.pop()
        rec, later = index.get(decision_id), retries.get(decision_id, [])
        if rec is not None and rec.operator == DECISION_OPERATOR:
            yield rec, depth, bool(later)
        fresh = [r for r in later if r not in seen]  # altered records can form a loop
        seen.update(fresh)
        queue.extend((r, depth + 1) for r in fresh)


def _newest(found: Iterable[tuple[MemoryRecord, int, bool]]) -> str | None:
    # Two decisions can share a clock tick; the longer branch then wins.
    return max(((r.created_at, depth, r.id) for r, depth, _ in found), default=(0, 0, None))[2]


def end_of_chain(index: dict[str, MemoryRecord], *starts: str) -> str | None:
    """The newest decision at or after any of ``starts`` that was not itself retried.

    None when every candidate was deleted: that chain cannot be continued.
    """
    return _newest(entry for entry in _chain_from(index, *starts) if not entry[2])


def current_replacement(index: dict[str, MemoryRecord], root: str) -> str | None:
    """The decision now standing in for the chain that starts at ``root``, if any.

    A replacement can be retried and replaced itself, so this follows both to the end.
    One whose whole chain was deleted does not count.
    """
    replacements: dict[str, list[str]] = {}
    for decision_id, rec in index.items():
        replaced = rec.metadata.get(SUPERSEDES_ROOT_FIELD)
        if isinstance(replaced, str):
            replacements.setdefault(replaced, []).append(decision_id)
    generations, seen, current = [], {root}, [root]
    while current := [
        r for replaced in current for r in replacements.get(replaced, []) if r not in seen
    ]:
        seen.update(current)
        generations.append(current)
    for starts in reversed(generations):
        found = end_of_chain(index, *starts) or _newest(_chain_from(index, *starts))
        if found is not None:
            return found
    return None


def retry_of(decision_id: str) -> str:
    """The purpose a retry's record id is derived from."""
    return f"retry of decision\n{decision_id}"


def _retries_of(
    memory: Any, rec: MemoryRecord
) -> tuple[list[str], dict[str, MemoryRecord]]:
    """The retries of this decision, and the index they were looked up in."""
    # Found by its id even if its link to this decision was edited away. Looked up
    # before the index is read, so that the index has any retry found here.
    known = find_by_purpose(memory, retry_of(rec.id))
    index = decision_index(memory, rec)
    retries = retries_by_decision(index).get(rec.id, [])
    if known is not None and known.id not in retries:
        retries = [*retries, known.id]
    return retries, index


def _subject_is_deleted(memory: Any, rec: MemoryRecord) -> bool:
    entity_id = rec.metadata.get("entity_id")
    return entity_id is not None and memory.store.get(entity_id) is None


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
                hint=_REPLACE_IT,
                reason="not_granted",
            )
        raise RetryAuthorityError(
            f"not authorized to retry decision {rec.id}: only {redact_tokens(authority)!r} may",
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
        if not token_matches(retry_token, RETRY_TOKEN_HASH_FIELD, expected_hash):
            raise RetryAuthorityError(
                f"wrong retry token for decision {rec.id}",
                hint=_FIND_TOKEN,
                reason="wrong_token",
            )
    # Last, so that only a caller who could otherwise retry learns of these.
    root = chain_root(memory, rec)
    if find_by_purpose(memory, _revocation_of(root)) is not None:
        replacement = current_replacement(decision_index(memory, rec), root)
        raise RetryAuthorityError(
            f"permission to retry decision {rec.id} was permanently revoked",
            hint=(
                f"It was replaced by decision {replacement}. Look at that one instead."
                if replacement else
                f"{_REPLACE_IT} The audit of this one shows who revoked it and why."
            ),
            reason="revoked",
        )
    if _subject_is_deleted(memory, rec):
        raise RetryAuthorityError(
            f"decision {rec.id} can no longer be retried: what it was about has been "
            "deleted from memory",
            hint=_REPLACE_IT,
            reason="subject_deleted",
        )
    retries, index = _retries_of(memory, rec)
    if retries:
        latest = end_of_chain(index, *retries)
        raise RetryAuthorityError(
            f"decision {rec.id} was already retried"
            + (f"; the latest decision in its chain is {latest}" if latest else ""),
            hint=(
                f"Read decision {latest} first. If it still needs changing, retry that one."
                if latest else
                f"The latest decision in its chain was deleted. {_REPLACE_IT}"
            ),
            reason="already_retried",
            latest_decision_id=latest,
        )


def _require_revoke_token(
    chain: list[MemoryRecord], decision_id: str, revoke_token: str | None
) -> None:
    """Check the token against every record back to the root that carries one."""
    for expected in {
        r.metadata[REVOKE_TOKEN_HASH_FIELD] for r in chain
        if r.metadata.get(REVOKE_TOKEN_HASH_FIELD) is not None
    }:
        if not revoke_token:
            raise RetryAuthorityError(
                f"retries of decision {decision_id} can only be stopped with its revoke token",
                hint=_FIND_REVOKE_TOKEN,
                reason="missing_revoke_token",
            )
        if not token_matches(revoke_token, REVOKE_TOKEN_HASH_FIELD, expected):
            raise RetryAuthorityError(
                f"wrong revoke token for decision {decision_id}",
                hint=_FIND_REVOKE_TOKEN,
                reason="wrong_revoke_token",
            )


def check_supersede(
    memory: Any,
    decision_id: str,
    *,
    revoke_token: str | None,
    user_id: str | None,
    agent_id: str | None,
) -> tuple[MemoryRecord, str]:
    """The decision to be replaced and its root id, or an error saying why not."""
    rec = load_decision_record(memory, decision_id, user_id=user_id, agent_id=agent_id)
    if rec is None:
        raise MemoryNotFoundError(decision_id)
    root, chain = _ancestry(memory, rec)
    _require_revoke_token(chain, decision_id, revoke_token)
    current = current_replacement(decision_index(memory, rec), root)
    if current is not None:
        raise RetryAuthorityError(
            f"decision {decision_id} was already replaced; the latest decision that "
            f"replaces it is {current}",
            hint=f"Read decision {current} first. If it is wrong too, supersede that one.",
            reason="already_superseded",
            latest_decision_id=current,
        )
    return rec, root


def retry_blocker(memory: Any, rec: MemoryRecord) -> str | None:
    """Why no one at all could retry this stored decision, or None if someone can.

    ``unverified``, ``revoked``, ``not_granted``, ``subject_deleted``,
    ``already_retried``, or ``retry_deleted`` when it was retried and the chain's latest
    decision is gone. This is for telling people where they stand. It is no permission
    check, and records nothing.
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
    if _subject_is_deleted(memory, rec):
        return "subject_deleted"
    retries, index = _retries_of(memory, rec)
    if retries:
        return "already_retried" if end_of_chain(index, *retries) else "retry_deleted"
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
    revoke_token: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
) -> RetryRevocation:
    """Withdraw retry permission for good, for every decision in a chain.

    ``decision_id`` may be the first decision or any retry of it. From the moment
    this returns, no retry of any of them is accepted, whoever asks and whatever
    token they hold. Revoking a chain again changes nothing and returns the first
    revocation, with its reason and author.

    Raises MemoryNotFoundError for a decision outside the given scope, and
    RetryAuthorityError without the right ``revoke_token`` when the chain was recorded
    with one. Otherwise ``revoked_by`` is recorded, not checked: the application
    decides who may call this.
    """
    if not reason or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    with chain_lock(memory):
        rec = load_decision_record(memory, decision_id, user_id=user_id, agent_id=agent_id)
        if rec is None:
            raise MemoryNotFoundError(decision_id)
        root, chain = _ancestry(memory, rec)
        _require_revoke_token(chain, decision_id, revoke_token)
        record = add_revocation(memory, rec, root, reason=reason, revoked_by=revoked_by)
    require_integrity(memory, record)
    meta = record.metadata
    return RetryRevocation(
        id=record.id,
        decision_id=meta["root_decision_id"],
        reason=redact_tokens(meta["reason"]),
        revoked_by=redact_tokens(meta["revoked_by"]),
        revoked_at=float(meta["revoked_at"]),
    )


def add_revocation(
    memory: Any,
    rec: MemoryRecord,
    root: str,
    *,
    reason: str,
    revoked_by: str | None,
    superseded_by: str | None = None,
) -> MemoryRecord:
    """The chain's revocation, written now unless it has one. Needs ``chain_lock``."""
    record = find_by_purpose(memory, _revocation_of(root))
    if record is not None:
        return record
    return _add_record(
        memory, rec,
        operator=RETRY_REVOCATION_OPERATOR,
        purpose=_revocation_of(root),
        content=f"retry permission revoked for decision {root}",
        metadata={
            "root_decision_id": root,
            "reason": redact_tokens(reason),
            "revoked_by": redact_tokens(revoked_by),
            "revoked_at": time.time(),
            **({} if superseded_by is None else {"superseded_by": superseded_by}),
        },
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
    return redact_tokens(text)[:_MAX_ACTOR_CHARS]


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
    "SUPERSEDES_FIELD",
    "SUPERSEDES_ROOT_FIELD",
    "RetryAuthorityError",
    "RetryRevocation",
    "add_revocation",
    "chain_lock",
    "chain_root",
    "check_retry",
    "check_supersede",
    "decision_index",
    "in_scope",
    "load_decision_record",
    "refusals_saved",
    "retries_by_decision",
    "retry_blocker",
    "retry_history",
    "retry_of",
    "revoke_retry",
    "token_hash",
]
