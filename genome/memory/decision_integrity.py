"""Signatures that make an altered decision record detectable.

The signature covers the record id, its tenant (user_id, agent_id), its content
and all of its metadata, so an edit made directly in the database file, or a
record copied to another id or tenant, no longer verifies.

- **With a key** (``Memory(decision_key=...)``, else the journal's key) it is an
  HMAC-SHA256. Someone who can write to the store but does not hold the key
  cannot produce a valid one.
- **Without a key** it is a plain SHA-256 digest. That detects accidental
  corruption and careless edits. It does NOT detect a deliberate rewrite, because
  anyone can recompute it.

**The id names the protection.** Signed records are ``dec_hmac_...`` and digest
records ``dec_sha_...``. Everything inside the row can be rewritten, including the
signature field itself, so a row alone cannot prove it used to be signed. The id
a caller already holds can: deleting the signature or downgrading it to a digest
contradicts the id. Records written before signatures existed have ordinary
``mem_...`` ids; they stay readable, are checked against their ``snapshot_hash``
only, and are reported as ``unsigned``.

What this cannot detect: deletion of a whole record, or replacement of it with
an unsigned one under a new id. The journal covers those, and ``decision_audit``
checks it when there is one.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import os
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from genome.errors import GenomeError
from genome.memory.schema import MemoryRecord

SIGNATURE_FIELD = "signature"
SNAPSHOT_HASH_FIELD = "snapshot_hash"

DECISION_OPERATOR = "decision"
#: What admin_delete_decision leaves behind: who removed which decision, and why.
DECISION_DELETION_OPERATOR = "decision_deletion"
RETRY_REVOCATION_OPERATOR = "retry_revocation"
RETRY_REFUSAL_OPERATOR = "retry_refusal"
RETRY_REFUSAL_COUNT_OPERATOR = "retry_refusal_count"

#: Record types that no search returns. A refused caller causes some of these to be
#: written, so returning them would let that caller put text into an agent's recall.
UNSEARCHABLE_OPERATORS = frozenset({
    RETRY_REVOCATION_OPERATOR, RETRY_REFUSAL_OPERATOR, RETRY_REFUSAL_COUNT_OPERATOR,
})
#: Record types that hold a decision's place in its chain.
CHAIN_OPERATORS = frozenset({DECISION_OPERATOR, DECISION_DELETION_OPERATOR})
#: Record types that only the decision modules may write or remove.
PROTECTED_DECISION_OPERATORS = UNSEARCHABLE_OPERATORS | CHAIN_OPERATORS

_HMAC = "hmac-sha256"
_DIGEST = "sha256"
_ID_PREFIXES = {_HMAC: "dec_hmac_", _DIGEST: "dec_sha_"}
# The journal key also authenticates journal lines; the prefix keeps a value
# made for one purpose from being valid for the other.
_DOMAIN = b"genome-decision-v1\n"


class DecisionIntegrityError(GenomeError):
    """Raised when a decision record does not match its signature."""


@dataclass(frozen=True)
class DecisionIntegrity:
    """Outcome of checking one decision record.

    ``status`` is one of:

    - ``signed``: the HMAC verifies with a configured key.
    - ``digest``: the unkeyed digest matches (no deliberate-tamper protection).
    - ``unsigned``: written before signatures; only ``snapshot_hash`` matches.
    - ``unverifiable``: HMAC-signed, but this Memory has no key to check it with.
    - ``invalid``: the record was altered, or was signed with a different key.
    """

    status: str
    detail: str

    @property
    def is_readable(self) -> bool:
        return self.status in {"signed", "digest", "unsigned"}


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def snapshot_hash(metadata: dict[str, Any]) -> str:
    body = {
        k: v for k, v in metadata.items()
        if k not in {SNAPSHOT_HASH_FIELD, SIGNATURE_FIELD}
    }
    return hashlib.sha256(_canonical(body)).hexdigest()


def _signature(record: MemoryRecord, algorithm: str, key: bytes | None) -> str:
    payload = _DOMAIN + _canonical({
        "algorithm": algorithm,
        "id": record.id,
        "user_id": record.user_id,
        "agent_id": record.agent_id,
        "operator": record.operator,
        "content": record.content,
        "metadata": {k: v for k, v in record.metadata.items() if k != SIGNATURE_FIELD},
    })
    if key is None:
        return hashlib.sha256(payload).hexdigest()
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def _keys(memory: Any) -> list[bytes]:
    """Keys to verify with; the first one signs.

    The journal key stays valid after a decision_key is added, so records it
    signed earlier remain readable.
    """
    journal = getattr(getattr(memory, "store", None), "journal", None)
    candidates = (getattr(memory, "_decision_key", None), getattr(journal, "_key", None))
    return [key for key in candidates if key]


def decision_key_from_env() -> bytes | None:
    """The signing key in GENOME_DECISION_KEY, for the MCP and HTTP servers."""
    value = os.environ.get("GENOME_DECISION_KEY")
    return os.fsencode(value) if value else None


def new_signed_record(
    memory: Any,
    *,
    operator: str,
    content: str,
    embedding: np.ndarray,
    metadata: dict[str, Any],
    user_id: str | None,
    agent_id: str | None,
    purpose: str | None = None,
) -> MemoryRecord:
    """Build a record carrying the strongest signature this Memory can make.

    With ``purpose`` the id is derived from it instead of random, so the store can
    hold only one such record and ``find_by_purpose`` finds it without a scan.
    """
    keys = _keys(memory)
    algorithm = _HMAC if keys else _DIGEST
    record = MemoryRecord(
        id=_ID_PREFIXES[algorithm]
        + (uuid.uuid4().hex[:16] if purpose is None else _purpose_digest(purpose)),
        content=content,
        embedding=np.asarray(embedding, dtype=np.float32),
        user_id=user_id,
        agent_id=agent_id,
        operator=operator,
        metadata={**metadata, SNAPSHOT_HASH_FIELD: snapshot_hash(metadata)},
    )
    record.metadata[SIGNATURE_FIELD] = {
        "algorithm": algorithm,
        "value": _signature(record, algorithm, keys[0] if keys else None),
    }
    return record


def _purpose_digest(purpose: str) -> str:
    return hashlib.sha256(purpose.encode("utf-8")).hexdigest()[:32]


def find_by_purpose(memory: Any, purpose: str) -> MemoryRecord | None:
    """The record ``new_signed_record`` built for ``purpose``, signed or digest-only.

    Both ids are tried: the record may have been written with a key this Memory does
    not have, or before one was configured.
    """
    for prefix in _ID_PREFIXES.values():
        if (record := memory.store.get(prefix + _purpose_digest(purpose))) is not None:
            return record
    return None


def resigned_metadata(
    memory: Any, record: MemoryRecord, metadata: dict[str, Any]
) -> dict[str, Any]:
    """``metadata`` signed for an existing record, with the protection its id names.

    The caller has already verified ``record``; signing an altered one would hide it.
    """
    is_hmac = record.id.startswith(_ID_PREFIXES[_HMAC])
    algorithm = _HMAC if is_hmac else _DIGEST
    body = {**metadata, SNAPSHOT_HASH_FIELD: snapshot_hash(metadata)}
    body.pop(SIGNATURE_FIELD, None)
    unsigned = dataclasses.replace(record, metadata=body)
    value = _signature(unsigned, algorithm, _keys(memory)[0] if is_hmac else None)
    return {**body, SIGNATURE_FIELD: {"algorithm": algorithm, "value": value}}


def check_integrity(memory: Any, record: MemoryRecord) -> DecisionIntegrity:
    """Check one stored record. Reports the result; never raises on a mismatch."""
    promised = next(
        (alg for alg, prefix in _ID_PREFIXES.items() if record.id.startswith(prefix)),
        None,
    )
    signature = record.metadata.get(SIGNATURE_FIELD)
    if promised is None and signature is None:
        if record.metadata.get(SNAPSHOT_HASH_FIELD) != snapshot_hash(record.metadata):
            return DecisionIntegrity("invalid", "snapshot hash mismatch")
        return DecisionIntegrity(
            "unsigned", "written before signatures; only the snapshot hash was checked"
        )
    if not isinstance(signature, dict) or signature.get("algorithm") != promised:
        return DecisionIntegrity(
            "invalid", "signature is missing or not of the kind the record id names"
        )
    value = str(signature.get("value")).encode("utf-8")
    if promised == _DIGEST:
        if hmac.compare_digest(_signature(record, _DIGEST, None).encode(), value):
            return DecisionIntegrity(
                "digest", "unkeyed digest matches; a deliberate rewrite is not detectable"
            )
        return DecisionIntegrity("invalid", "digest mismatch")
    keys = _keys(memory)
    if not keys:
        return DecisionIntegrity(
            "unverifiable", "record is HMAC-signed but no key is configured"
        )
    if any(
        hmac.compare_digest(_signature(record, _HMAC, key).encode(), value) for key in keys
    ):
        return DecisionIntegrity("signed", "HMAC-SHA256 signature verified")
    return DecisionIntegrity(
        "invalid", "signature mismatch: record altered, or signed with another key"
    )


def require_integrity(memory: Any, record: MemoryRecord) -> DecisionIntegrity:
    """Check one stored record and raise unless its contents can be relied on."""
    integrity = check_integrity(memory, record)
    if not integrity.is_readable:
        raise DecisionIntegrityError(
            f"decision {record.id} failed verification: {integrity.detail}",
            hint=(
                "Pass the key it was signed with (decision_key or journal_key). If "
                "the key is right, the stored record was altered; "
                "decision_audit() shows it without trusting it."
            ),
        )
    return integrity


__all__ = [
    "CHAIN_OPERATORS",
    "DECISION_DELETION_OPERATOR",
    "DECISION_OPERATOR",
    "PROTECTED_DECISION_OPERATORS",
    "RETRY_REFUSAL_COUNT_OPERATOR",
    "RETRY_REFUSAL_OPERATOR",
    "RETRY_REVOCATION_OPERATOR",
    "UNSEARCHABLE_OPERATORS",
    "DecisionIntegrity",
    "DecisionIntegrityError",
    "check_integrity",
    "decision_key_from_env",
    "find_by_purpose",
    "new_signed_record",
    "require_integrity",
    "resigned_metadata",
]
