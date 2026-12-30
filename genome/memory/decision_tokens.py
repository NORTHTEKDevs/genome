"""The two secrets a decision can carry, and keeping them out of everything else.

A retry token lets its holder retry a decision; a revoke token lets its holder stop
retries. Each is random, returned once by the call that issued it, and stored only as
a hash inside the signed metadata. They are hashed under different labels, so one can
never pass for the other.

People and agents paste secrets into free text. ``redact_tokens`` replaces anything
shaped like a token, both before text is stored and again when it is shown, because
older records may already hold one.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from typing import Any

#: Metadata keys holding the hash of a decision's tokens.
RETRY_TOKEN_HASH_FIELD = "retry_token_hash"
REVOKE_TOKEN_HASH_FIELD = "revoke_token_hash"
TOKEN_HASH_FIELDS = frozenset({RETRY_TOKEN_HASH_FIELD, REVOKE_TOKEN_HASH_FIELD})

_LABELS = {
    RETRY_TOKEN_HASH_FIELD: b"genome-retry-token-v1\n",
    REVOKE_TOKEN_HASH_FIELD: b"genome-revoke-token-v1\n",
}
_PREFIXES = {RETRY_TOKEN_HASH_FIELD: "grt_", REVOKE_TOKEN_HASH_FIELD: "grv_"}
_PATTERN = re.compile(r"(grt|grv)_[A-Za-z0-9_-]{20,}")
_SHOWN_AS = {"grt": "[retry token]", "grv": "[revoke token]"}


def new_token(field: str) -> str:
    return _PREFIXES[field] + secrets.token_urlsafe(32)


def token_hash(token: str, field: str = RETRY_TOKEN_HASH_FIELD) -> str:
    # The token is 256 random bits, so it cannot be guessed from a fast hash the way
    # a password could; no salt or slow hash is needed.
    return hashlib.sha256(
        _LABELS[field] + token.encode("utf-8", "surrogatepass")
    ).hexdigest()


def token_matches(token: str, field: str, expected_hash: object) -> bool:
    return hmac.compare_digest(
        token_hash(token, field).encode(), str(expected_hash).encode()
    )


def redact_tokens(value: Any) -> Any:
    """``value`` with every token in its text replaced; containers are copied."""
    if isinstance(value, str):
        return _PATTERN.sub(lambda match: _SHOWN_AS[match.group(1)], value)
    if isinstance(value, dict):
        return {key: redact_tokens(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(redact_tokens(item) for item in value)
    return value


__all__ = [
    "RETRY_TOKEN_HASH_FIELD",
    "REVOKE_TOKEN_HASH_FIELD",
    "TOKEN_HASH_FIELDS",
    "new_token",
    "redact_tokens",
    "token_hash",
    "token_matches",
]
