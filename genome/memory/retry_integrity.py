# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Integrity gate combining retry authority with keyed-journal and checkpoint verification.

A decision's own HMAC signature detects edits to that row, but cannot detect a
revocation row deleted directly from the database. A keyed journal catches that
deletion. An optional operator-configured external checkpoint catches rolling
back the database and the journal tail together. This module gates retries on
keyed-journal (and, when configured, external checkpoint) verification according
to the operator-configured ``retry_integrity`` policy:

- ``"auto"`` (default): enforce whenever a keyed journal is configured. Stores
  without a journal, or with an unkeyed journal, keep warning-only behavior.
- ``"warn"``: report mismatches in audits and ``verify_journal()``, do not block
  ``retry_decision`` / ``record_decision(revises=...)``.
- ``"require"``: always require a verified keyed journal on every retry, failing
  closed with ``journal_key_missing`` when no keyed journal is configured.

The explicit pre-execution APIs (``check_retry_execution``, ``claim_retry``, and
``validate_claim``) always enforce a verified keyed journal (and any configured
external checkpoint) regardless of ``retry_integrity``.
"""

from __future__ import annotations

import os
from typing import Any

from genome.errors import ConfigError

RETRY_INTEGRITY_POLICIES = ("auto", "warn", "require")

_INTEGRITY_FAILED_HINT = (
    "Stop before taking any external action. Inspect the store with decision_audit and "
    "verify_journal, then repair or restore the store before retrying."
)
_KEY_MISSING_HINT = (
    "Configure Memory(journal=..., journal_key=...) (or GENOME_JOURNAL and "
    "GENOME_JOURNAL_KEY on the server) before retrying."
)
_CHECKPOINT_MISSING_HINT = (
    "Stop before taking any external action. An external checkpoint store is configured "
    "but no checkpoint is present; verify the external store or publish the current head "
    "with publish_journal_checkpoint() after confirming store integrity."
)
_CHECKPOINT_MISMATCH_HINT = (
    "Stop before taking any external action. The local journal does not contain the "
    "externally checkpointed entry (possible database + journal rollback or fork). "
    "Inspect with verify_journal and decision_audit before proceeding."
)
_CHECKPOINT_UNREACHABLE_HINT = (
    "Stop before taking any external action. The configured external checkpoint store "
    "could not be read; restore connectivity to the checkpoint store and try again."
)

_CHECKPOINT_REASONS = {
    "missing": ("checkpoint_missing", _CHECKPOINT_MISSING_HINT),
    "mismatch": ("checkpoint_mismatch", _CHECKPOINT_MISMATCH_HINT),
    "unreachable": ("checkpoint_unreachable", _CHECKPOINT_UNREACHABLE_HINT),
}


def validate_retry_integrity(policy: str) -> str:
    """Validate and normalize ``retry_integrity``."""
    if not isinstance(policy, str):
        raise ValueError(
            f"retry_integrity must be one of {RETRY_INTEGRITY_POLICIES}, got {policy!r}"
        )
    normalized = policy.strip().lower()
    if normalized not in RETRY_INTEGRITY_POLICIES:
        raise ValueError(
            f"retry_integrity must be one of {RETRY_INTEGRITY_POLICIES}, got {policy!r}"
        )
    return normalized


def retry_integrity_from_env() -> dict[str, str]:
    """Read ``GENOME_RETRY_INTEGRITY`` for the MCP and HTTP servers."""
    raw = os.environ.get("GENOME_RETRY_INTEGRITY")
    if raw is None or not raw.strip():
        return {}
    try:
        policy = validate_retry_integrity(raw)
    except ValueError as exc:
        raise ConfigError(
            f"GENOME_RETRY_INTEGRITY={raw!r} is invalid: {exc}",
            hint='Set GENOME_RETRY_INTEGRITY to "auto", "warn", or "require".',
        ) from None
    return {"retry_integrity": policy}


def integrity_required(memory: Any) -> bool:
    """True when normal retries on ``memory`` must pass keyed-journal verification."""
    policy = getattr(memory, "_retry_integrity", "auto")
    if policy == "require":
        return True
    if policy == "warn":
        return False
    journal = getattr(memory.store, "journal", None)
    return journal is not None and bool(getattr(journal, "_key", None))


def check_keyed_journal(memory: Any) -> dict[str, Any]:
    """Check that ``memory`` has a keyed journal whose verification status is ``verified``.

    When an external checkpoint store is configured on the journal, also verifies
    that the externally saved entry is still present in journal history. Fails closed
    on ``failed``, ``inconclusive``, missing key, missing/mismatched/unreachable
    checkpoint, or any exception raised while verifying. Does not include other
    tenants' record details.
    """
    from genome.journal import check_journal

    journal = getattr(memory.store, "journal", None)
    keyed = journal is not None and bool(getattr(journal, "_key", None))
    has_checkpoint = journal is not None and getattr(journal, "_checkpoint", None) is not None
    default_cp_status = "unverified" if has_checkpoint else "not_configured"
    try:
        check, _ = check_journal(memory)
        status = check.status
        cp_status = getattr(check, "checkpoint_status", default_cp_status)
    except Exception:
        return {
            "ok": False,
            "reason": "journal_integrity_failed",
            "journal_status": "failed",
            "journal_keyed": keyed,
            "checkpoint_status": default_cp_status,
            "hint": _INTEGRITY_FAILED_HINT,
        }
    if not keyed:
        return {
            "ok": False,
            "reason": "journal_key_missing",
            "journal_status": status,
            "journal_keyed": False,
            "checkpoint_status": cp_status,
            "hint": _KEY_MISSING_HINT,
        }
    if cp_status in _CHECKPOINT_REASONS:
        reason, hint = _CHECKPOINT_REASONS[cp_status]
        return {
            "ok": False,
            "reason": reason,
            "journal_status": status,
            "journal_keyed": True,
            "checkpoint_status": cp_status,
            "hint": hint,
        }
    if status != "verified":
        return {
            "ok": False,
            "reason": "journal_integrity_failed",
            "journal_status": status,
            "journal_keyed": True,
            "checkpoint_status": cp_status,
            "hint": _INTEGRITY_FAILED_HINT,
        }
    return {
        "ok": True,
        "reason": None,
        "journal_status": status,
        "journal_keyed": True,
        "checkpoint_status": cp_status,
        "hint": None,
    }


def enforce_retry_integrity(
    memory: Any, decision_id: str, *, force: bool = False
) -> None:
    """Raise ``RetryAuthorityError`` unless keyed-journal (and checkpoint) verification succeeds."""
    if not force and not integrity_required(memory):
        return
    result = check_keyed_journal(memory)
    if result["ok"]:
        return
    from genome.memory.retry_control import RetryAuthorityError

    reason = result["reason"]
    if reason == "journal_key_missing":
        msg = (
            f"cannot retry decision {decision_id}: a keyed journal is required "
            f"(journal status: {result['journal_status']})"
        )
    elif reason == "checkpoint_missing":
        msg = (
            f"cannot retry decision {decision_id}: configured external checkpoint is missing"
        )
    elif reason == "checkpoint_mismatch":
        msg = (
            f"cannot retry decision {decision_id}: local journal does not match the "
            "configured external checkpoint"
        )
    elif reason == "checkpoint_unreachable":
        msg = (
            f"cannot retry decision {decision_id}: configured external checkpoint is unreachable"
        )
    else:
        msg = (
            f"cannot retry decision {decision_id}: keyed journal verification did not "
            f"succeed (status: {result['journal_status']})"
        )
    raise RetryAuthorityError(msg, hint=result["hint"], reason=reason)


__all__ = [
    "RETRY_INTEGRITY_POLICIES",
    "check_keyed_journal",
    "enforce_retry_integrity",
    "integrity_required",
    "retry_integrity_from_env",
    "validate_retry_integrity",
]
