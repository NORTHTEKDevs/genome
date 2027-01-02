"""Pydantic request/response models for the genome FastAPI server.

Kept at module level so FastAPI's type introspection resolves them correctly.
"""

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

from genome.memory.decisions import decision_to_dict, public_content, public_metadata

try:
    from pydantic import BaseModel, ConfigDict, Field
except ImportError:  # pragma: no cover
    BaseModel = object  # type: ignore[assignment,misc]
    ConfigDict = dict  # type: ignore[assignment,misc]

    def Field(*args, **kw):  # type: ignore[no-redef]
        return None


# Mirrors MemoryRecord.MAX_USER_ID_LEN / MAX_AGENT_ID_LEN. Enforce at the REST
# boundary so oversize ids surface as a 422 (Pydantic) instead of a 500
# (MemoryRecord rejecting deep in the stack with a generic "internal error").
_MAX_ID_LEN = 256
_MAX_CONTENT_LEN = 100_000  # mirrors MemoryRecord.MAX_CONTENT_LEN
_MAX_NOTE_LEN = 10_000  # outcomes, rationales and subject names


class AddRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=_MAX_CONTENT_LEN)
    user_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    agent_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    metadata: dict[str, Any] | None = None
    provenance: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    """Where this content came from: system, user, agent, tool, or web.

    Optional, and untagged writes behave exactly as before. Supplying it is what
    lets the trust policy quarantine low-trust origins and refuse a lower-trust
    source superseding a higher-trust memory. The facade strips a forged
    ``metadata["_provenance"]``, so this field is the only way to declare it.
    """


class UpdateRequest(BaseModel):
    content: str | None = Field(default=None, max_length=_MAX_CONTENT_LEN)
    metadata: dict[str, Any] | None = None
    re_embed: bool = True


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=_MAX_CONTENT_LEN)
    user_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    agent_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    limit: int = Field(default=10, ge=1, le=100)
    filter_parents: bool = True


class SynthesizeRequest(BaseModel):
    # Cap the fan-out: synthesize does one store.get() per id in a loop, so an
    # unbounded list is a cheap DoS within the 1 MiB body limit.
    memory_ids: list[str] = Field(..., min_length=2, max_length=100)
    operator: str = "uniform_crossover"
    user_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    agent_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    content: str | None = Field(default=None, max_length=_MAX_CONTENT_LEN)
    metadata: dict[str, Any] | None = None


class LinkRequest(BaseModel):
    from_id: str = Field(..., max_length=_MAX_ID_LEN)
    to_id: str = Field(..., max_length=_MAX_ID_LEN)
    relation: str = Field(..., min_length=1, max_length=_MAX_ID_LEN)
    weight: float = 1.0
    metadata: dict[str, Any] | None = None


class RecordOut(BaseModel):
    id: str
    content: str
    user_id: str | None
    agent_id: str | None
    created_at: float
    accessed_at: float
    access_count: int
    parents: list[str]
    operator: str | None
    metadata: dict[str, Any]

    @classmethod
    def from_record(cls, r) -> RecordOut:
        return cls(
            id=r.id,
            content=public_content(r),
            user_id=r.user_id,
            agent_id=r.agent_id,
            created_at=r.created_at,
            accessed_at=r.accessed_at,
            access_count=r.access_count,
            parents=r.parents,
            operator=r.operator,
            metadata=public_metadata(r),
        )


class SearchHit(BaseModel):
    id: str
    content: str
    score: float
    metadata: dict[str, Any]

    @classmethod
    def from_result(cls, r) -> SearchHit:
        return cls(
            id=r.id, content=public_content(r.record), score=r.score,
            metadata=public_metadata(r.record),
        )


class RecordDecisionRequest(BaseModel):
    outcome: str = Field(..., min_length=1, max_length=_MAX_NOTE_LEN)
    about: str | None = Field(default=None, max_length=_MAX_NOTE_LEN)
    """The person, company or thing decided on. Needed when ``facts`` are given."""
    facts: dict[str, str | int | float | bool] | None = Field(default=None, max_length=100)
    rationale: str | None = Field(default=None, max_length=_MAX_NOTE_LEN)
    decided_by: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    retry_authority: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    issue_retry_token: bool = False
    issue_revoke_token: bool = False
    supersedes: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    """An earlier decision this one replaces; its retries are revoked."""
    revoke_token: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    """The token of the decision named in ``supersedes``, if it has one."""
    user_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    agent_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)


class RetryDecisionRequest(BaseModel):
    outcome: str = Field(..., min_length=1, max_length=_MAX_NOTE_LEN)
    actor: str = Field(..., min_length=1, max_length=_MAX_ID_LEN)
    retry_token: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    facts: dict[str, str | int | float | bool] | None = Field(default=None, max_length=100)
    rationale: str | None = Field(default=None, max_length=_MAX_NOTE_LEN)
    user_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    agent_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)


class RetryExecutionCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(..., min_length=1, max_length=_MAX_ID_LEN)
    retry_token: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    user_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    agent_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)


class RetryExecutionCheckOut(BaseModel):
    allowed: bool
    reason: str | None = None
    journal_status: str | None = None
    journal_keyed: bool | None = None
    checkpoint_status: str | None = None
    hint: str | None = None


class ValidateClaimOut(BaseModel):
    valid: bool
    reason: str | None = None
    decision_id: str
    revises: str | None = None
    journal_status: str | None = None
    journal_keyed: bool | None = None
    checkpoint_status: str | None = None
    hint: str | None = None


class ClaimRetryRequest(RetryExecutionCheckRequest):
    outcome: str = Field(..., min_length=1, max_length=_MAX_NOTE_LEN)
    rationale: str | None = Field(default=None, max_length=_MAX_NOTE_LEN)


class RevokeRetryRequest(BaseModel):
    reason: str = Field(..., min_length=1, max_length=_MAX_NOTE_LEN)
    revoked_by: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    revoke_token: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    user_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    agent_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)


class RetryRevocationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    decision_id: str
    """The first decision of the chain, whichever one was named in the request."""
    reason: str
    revoked_by: str | None
    revoked_at: float


class DeleteDecisionRequest(BaseModel):
    reason: str = Field(..., min_length=1, max_length=_MAX_NOTE_LEN)
    deleted_by: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    user_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)
    agent_id: str | None = Field(default=None, max_length=_MAX_ID_LEN)


class DecisionDeletionOut(BaseModel):
    """The note left in place of a deleted decision."""
    model_config = ConfigDict(from_attributes=True)

    id: str
    decision_id: str
    reason: str
    deleted_by: str | None
    deleted_at: float


class JournalCheckOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    status: str
    """``verified``, ``failed``, ``inconclusive`` or ``not_configured``."""
    detail: str
    missing: int
    changed: int
    unexpected: int
    checkpoint_status: str = "not_configured"


class EvidenceOut(BaseModel):
    """One fact as it stood when a decision was recorded."""
    fact_id: str
    fact_type: str
    value: str
    valid_from: float
    valid_until: float | None
    believed_by: str | None
    source_memory_id: str | None
    confidence: float


class DecisionOut(BaseModel):
    id: str
    outcome: str
    decided_at: float
    decided_by: str | None
    retry_authority: str | None
    requires_retry_token: bool
    requires_revoke_token: bool
    entity_id: str | None
    valid_at: float | None
    known_at: float
    facts: list[EvidenceOut]
    rationale: str | None
    revises: str | None
    supersedes: str | None
    user_id: str | None
    agent_id: str | None
    integrity: str

    @classmethod
    def from_decision(cls, decision, **extra) -> DecisionOut:
        return cls(**decision_to_dict(decision), **extra)


class RecordedDecisionOut(DecisionOut):
    """The answer to recording a decision: the only one that carries its tokens."""
    retry_token: str | None
    revoke_token: str | None


class FactOut(BaseModel):
    fact_id: str
    entity_id: str
    fact_type: str
    value: str
    valid_from: float
    valid_until: float | None
    believed_by: str | None
    source_memory_id: str | None
    confidence: float
    recorded_at: float | None

    @classmethod
    def from_fact(cls, f) -> FactOut:
        return cls(
            fact_id=f.id,
            entity_id=f.entity_id,
            fact_type=f.fact_type,
            value=f.value,
            valid_from=f.valid_from,
            valid_until=f.valid_until,
            believed_by=f.believed_by,
            source_memory_id=f.source_memory_id,
            confidence=f.confidence,
            recorded_at=f.recorded_at,
        )


class HealthResponse(BaseModel):
    status: str
    memory_count: int
    cache_hits: int
    cache_misses: int
    cache_hit_rate: float
    version: str


class EdgeResponse(BaseModel):
    """Response shape for POST /v1/edges (link)."""
    model_config = ConfigDict(populate_by_name=True)

    edge_id: str
    from_id: str = Field(..., alias="from")
    to_id: str = Field(..., alias="to")
    relation: str


class DeleteResponse(BaseModel):
    """Response shape for DELETE /v1/memories/{id} and /v1/edges/{id}."""
    deleted: bool
    id: str


class ResetResponse(BaseModel):
    """Response shape for DELETE /v1/scope."""
    deleted: int


class CountResponse(BaseModel):
    """Response shape for GET /v1/count."""
    count: int


class ClearedResponse(BaseModel):
    """Response shape for DELETE /v1/errors."""
    cleared: bool


class ErrorGroup(BaseModel):
    """One row in GET /v1/errors?grouped=true."""
    fingerprint: str
    count: int
    error_type: str
    message: str
    last_seen: float
    tags: dict[str, str]


class ErrorRecent(BaseModel):
    """One row in GET /v1/errors?grouped=false."""
    timestamp: float
    error_type: str
    message: str
    fingerprint: str
    stack: str
    tags: dict[str, str]


class ErrorsResponse(BaseModel):
    """Union response for GET /v1/errors. Exactly one field is populated
    depending on the `grouped` query param."""
    groups: list[ErrorGroup] | None = None
    recent: list[ErrorRecent] | None = None


class MetricsSnapshot(BaseModel):
    """Loose response shape for GET /v1/metrics. Counters and histograms
    are arbitrarily-named, so the inner shape is dict-of-list."""
    counters: dict[str, list[dict[str, Any]]]
    histograms: dict[str, list[dict[str, Any]]]
