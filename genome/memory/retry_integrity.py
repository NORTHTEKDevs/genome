# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Integrity gate combining retry authority with keyed-journal verification.

A decision's own HMAC signature detects edits to that row, but cannot detect a
revocation row deleted directly from the database. A keyed journal catches that
deletion. This module gates retries on keyed-journal verification according to the
operator-configured ``retry_integrity`` policy:

- ``"auto"`` (default): enforce whenever a keyed journal is configured. Stores
  without a journal, or with an unkeyed journal, keep warning-only behavior.
- ``"warn"``: report mismatches in audits and ``verify_journal()``, do not block
  ``retry_decision`` / ``record_decision(revises=...)``.
- ``"require"``: always require a verified keyed journal on every retry, failing
  closed with ``journal_key_missing`` when no keyed journal is configured.

The explicit pre-execution APIs (``check_retry_execution`` and ``claim_retry``)
always enforce a verified keyed journal regardless of ``retry_integrity``.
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

    Fails closed on ``failed``, ``inconclusive``, missing key, or any exception raised
    while verifying. Does not include other tenants' record details.
    """
    from genome.journal import check_journal

    journal = getattr(memory.store, "journal", None)
    keyed = journal is not None and bool(getattr(journal, "_key", None))
    try:
        check, _ = check_journal(memory)
        status = check.status
    except Exception:
        return {
            "ok": False,
            "reason": "journal_integrity_failed",
            "journal_status": "failed",
            "journal_keyed": keyed,
            "hint": _INTEGRITY_FAILED_HINT,
        }
    if not keyed:
        return {
            "ok": False,
            "reason": "journal_key_missing",
            "journal_status": status,
            "journal_keyed": False,
            "hint": _KEY_MISSING_HINT,
        }
    if status != "verified":
        return {
            "ok": False,
            "reason": "journal_integrity_failed",
            "journal_status": status,
            "journal_keyed": True,
            "hint": _INTEGRITY_FAILED_HINT,
        }
    return {
        "ok": True,
        "reason": None,
        "journal_status": status,
        "journal_keyed": True,
        "hint": None,
    }


def enforce_retry_integrity(
    memory: Any, decision_id: str, *, force: bool = False
) -> None:
    """Raise ``RetryAuthorityError`` unless keyed-journal verification succeeds."""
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
