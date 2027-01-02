"""FastAPI server exposing genome Memory over HTTP.

Design goals:
- 1:1 mapping to Memory API (add/search/get/update/delete/reset/synthesize/link/related)
- Decisions and fact history, by subject name (see genome.memory.by_name)
- Auto-generated OpenAPI spec at /docs
- Health check at /health (touches the store)
- Configuration via env vars so Docker deployment is trivial

Env vars:
- GENOME_STORAGE             -- SQLite path, ":memory:", or postgresql:// DSN
- GENOME_EMBED_MODEL         -- sentence-transformers model name
- GENOME_CACHE_SIZE          -- response cache LRU capacity
- GENOME_API_KEY             -- if set, required in X-API-Key header on all endpoints
- GENOME_ALLOW_NO_AUTH       -- set to "1" to run WITHOUT an API key (local dev only).
                                Default-deny: with no GENOME_API_KEY and no opt-in,
                                every endpoint returns 503, so the server is never
                                accidentally exposed unauthenticated. The opt-in
                                serves only direct loopback clients (not proxied).
- GENOME_DECISION_KEY        -- if set, signs decision records (HMAC-SHA256). Keep it:
                                decisions signed with it cannot be read without it
- GENOME_JOURNAL             -- if set, a file recording every change to the store. Audits
                                and GET /v1/journal/verify check the store against it
- GENOME_JOURNAL_KEY         -- if set, makes the journal unforgeable (HMAC-SHA256). Keep it
- GENOME_RETRY_INTEGRITY     -- "auto" (default: gate retries when keyed journal is set),
                                "warn" (report only), or "require" (always require keyed journal)
- GENOME_REQUIRE_SCOPE       -- set to "1" to require user_id/agent_id on every data
                                operation and disable the global (all-tenant) reset.
                                Enforces per-tenant isolation at the API boundary.
- GENOME_MAX_REQUEST_BYTES   -- request body size limit (default 1 MiB)
- GENOME_LAZY_INIT           -- if set to "1", build Memory on first request
                                 (recommended for uvicorn --reload)

Example (local, loopback default):
    GENOME_STORAGE=memories.db python -m genome.server

To expose beyond localhost you MUST set an API key (the API is destructive):
    GENOME_STORAGE=memories.db GENOME_HOST=0.0.0.0 \\
    GENOME_API_KEY=$(openssl rand -hex 32) python -m genome.server
"""

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hmac
import os
import time
from contextlib import contextmanager
from typing import Any

# With `from __future__ import annotations`, FastAPI resolves a dependency's type
# hints against the module globals. require_api_key is annotated `request: Request`,
# so Request must be importable here (not only locally inside create_app), else
# FastAPI treats `request` as a query param and every endpoint 422s. fastapi/
# starlette are optional deps, but app.py only loads when the server is in use.
try:
    from starlette.requests import Request
    from starlette.responses import Response
except ImportError:  # pragma: no cover - create_app raises a friendly error first
    Request = Any  # type: ignore[assignment,misc]
    Response = Any  # type: ignore[assignment,misc]

import genome
from genome.errors import MemoryNotFoundError
from genome.journal import journal_from_env
from genome.memory.by_name import (
    decisions_about,
    facts_known_about,
    record_decision_about,
    retry_decision_with_facts,
)
from genome.memory.decision_integrity import (
    DecisionIntegrityError,
    decision_key_from_env,
)
from genome.memory.decisions import DecisionProtectedError, RetryAuthorityError
from genome.memory.facade import Memory
from genome.memory.retry_integrity import retry_integrity_from_env
from genome.observability import get_error_capture, get_metrics
from genome.server.models import (
    _MAX_ID_LEN,
    _MAX_NOTE_LEN,
    AddRequest,
    ClaimRetryRequest,
    ClearedResponse,
    CountResponse,
    DecisionDeletionOut,
    DecisionOut,
    DeleteDecisionRequest,
    DeleteResponse,
    EdgeResponse,
    ErrorsResponse,
    FactOut,
    HealthResponse,
    JournalCheckOut,
    LinkRequest,
    MetricsSnapshot,
    RecordDecisionRequest,
    RecordedDecisionOut,
    RecordOut,
    ResetResponse,
    RetryDecisionRequest,
    RetryExecutionCheckOut,
    RetryExecutionCheckRequest,
    RetryRevocationOut,
    RevokeRetryRequest,
    SearchHit,
    SearchRequest,
    SynthesizeRequest,
    UpdateRequest,
    ValidateClaimOut,
)


def _require_fastapi():
    try:
        from fastapi import FastAPI  # noqa: F401
        from pydantic import BaseModel  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "genome.server requires fastapi + pydantic. "
            "Install: pip install \"genome-memory[fastapi]\""
        ) from e


def validate_env_config() -> list[str]:
    """Validate server env vars at startup. Returns a list of issue strings.

    Called from `_build_memory_from_env` before any heavy init. Fails fast on
    misconfiguration so operators see the error at startup rather than on the
    first request hours later.
    """
    issues: list[str] = []
    storage = os.environ.get("GENOME_STORAGE", ":memory:")

    # Postgres DSN sanity
    if storage.startswith(("postgresql://", "postgres://")):
        if "@" not in storage or "/" not in storage.split("@", 1)[-1]:
            issues.append(
                f"GENOME_STORAGE looks malformed (expected "
                f"postgresql://user:pass@host:port/dbname): {storage}"
            )

    # Numeric config: must parse
    for name in ("GENOME_CACHE_SIZE", "GENOME_MAX_REQUEST_BYTES", "GENOME_PORT"):
        v = os.environ.get(name)
        if v is not None and v != "":
            try:
                n = int(v)
                if n <= 0:
                    issues.append(f"{name} must be positive, got {n}")
            except ValueError:
                issues.append(f"{name} must be an integer, got {v!r}")

    # The firewall knob. A typo here would silently leave the deployment with no
    # quarantine at all, which is the failure mode a security control must never
    # have, so it is a startup error rather than a shrug.
    raw_trust = os.environ.get("GENOME_RECALL_MIN_TRUST")
    if raw_trust is not None and raw_trust != "":
        try:
            level = int(raw_trust)
        except ValueError:
            issues.append(
                f"GENOME_RECALL_MIN_TRUST must be an integer trust tier "
                f"(0=web, 1=tool, 2=agent, 3=user, 4=system), got {raw_trust!r}"
            )
        else:
            if not 0 <= level <= 4:
                issues.append(
                    f"GENOME_RECALL_MIN_TRUST must be between 0 and 4 "
                    f"(0=web, 1=tool, 2=agent, 3=user, 4=system), got {level}"
                )

    # API key presence warning: if the server listens on 0.0.0.0 without an
    # API key, that's almost certainly a misconfiguration. We warn but don't
    # refuse (e.g. local dev on localhost is fine).
    # Default matches the actual bind default in genome/server/__main__.py so the
    # check sees the real effective host, not a phantom "". Any non-loopback bind
    # without an API key is flagged (the API is destructive and would be open).
    host = os.environ.get("GENOME_HOST", "127.0.0.1")
    if host not in ("127.0.0.1", "localhost", "::1") and not os.environ.get(
        "GENOME_API_KEY"
    ):
        issues.append(
            f"GENOME_HOST={host!r} binds a non-loopback interface but "
            "GENOME_API_KEY is not set. This exposes the memory layer "
            "unauthenticated. Set GENOME_API_KEY or bind to 127.0.0.1."
        )

    return issues


def _build_memory_from_env() -> Memory:
    # Fail fast on bad config before doing expensive init (model download etc).
    issues = validate_env_config()
    if issues:
        from genome.errors import ConfigError
        raise ConfigError(
            "invalid env configuration:\n  - " + "\n  - ".join(issues),
            hint="Fix the env vars above and restart. See docs/troubleshooting.md.",
        )

    storage = os.environ.get("GENOME_STORAGE", ":memory:")
    cache_size = int(os.environ.get("GENOME_CACHE_SIZE", "1024"))
    trust_policy = _trust_policy_from_env()

    if storage.startswith(("postgresql://", "postgres://")):
        from genome.embeddings import EmbeddingProvider
        from genome.memory.postgres_store import PostgresMemoryStore
        model = os.environ.get(
            "GENOME_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        provider = EmbeddingProvider(model_name=model)
        store = PostgresMemoryStore(
            dsn=storage,
            embedding_dim=provider.dim,
        )
        return Memory(
            storage=store,
            embedding_provider=provider,
            cache_size=cache_size,
            trust_policy=trust_policy,
            decision_key=decision_key_from_env(),
            **journal_from_env(),
            **retry_integrity_from_env(),
        )
    return Memory(
        storage=storage,
        cache_size=cache_size,
        trust_policy=trust_policy,
        decision_key=decision_key_from_env(),
        **journal_from_env(),
        **retry_integrity_from_env(),
    )


def _trust_policy_from_env():
    """Build the trust policy, or None when the firewall is not armed.

    Off by default: turning quarantine on for an existing deployment changes what
    search returns, so it is an explicit decision. `validate_env_config` has
    already rejected a malformed value by the time this runs.
    """
    raw = os.environ.get("GENOME_RECALL_MIN_TRUST")
    if raw is None or raw == "":
        return None
    from genome.firewall import TrustPolicy

    return TrustPolicy(recall_min_trust=int(raw))


def _constant_time_api_key_eq(provided: str | None, expected: str) -> bool:
    """Timing-safe API key comparison using hmac.compare_digest.

    Protects against timing oracles that could reveal the secret one byte at
    a time. The fleet-wide FrostByte review-patterns crystal flags this in
    every Next.js sibling repo (FROST, FORGE, APEX, SCOUT, NEXUS); matching the
    secure pattern here so genome doesn't inherit that class.
    """
    if not expected:
        return True  # no key configured == no auth
    if provided is None:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _is_local_client(request) -> bool:
    """True only if the request's peer address is loopback. Confines the
    GENOME_ALLOW_NO_AUTH escape hatch to genuinely local connections, so it holds
    even when the process is bound to a public interface by a launcher that skips
    the bind guard in __main__.py (e.g. `uvicorn --host 0.0.0.0`). Checks the
    actual peer address, which the app can see, not the bind arg, which it can't."""
    import ipaddress
    client = getattr(request, "client", None)
    host = getattr(client, "host", None)
    if host is None:
        return False
    if host == "testclient":  # Starlette TestClient's synthetic host; a real ASGI
        return True           # server (uvicorn/gunicorn) never emits this for a peer.
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


_PROXY_HEADERS = (
    # Standard forwarding headers.
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-forwarded-port",
    "x-real-ip",
    "forwarded",
    "via",
    # Common CDN/load-balancer client-IP headers.
    "cf-connecting-ip",
    "true-client-ip",
    "fastly-client-ip",
    "x-cluster-client-ip",
    "x-client-ip",
)


def _has_proxy_headers(request) -> bool:
    """True if the request carries forwarding headers, i.e. it arrived through a
    reverse proxy. In that case the loopback peer is the proxy, not a genuine
    local client, so the GENOME_ALLOW_NO_AUTH keyless opt-in must not serve it --
    the peer-address check cannot see the real client behind the proxy. Denying
    here only ever refuses more; it can never grant access, so it is a strictly
    safe tightening that closes the same-host-reverse-proxy caveat."""
    headers = getattr(request, "headers", None)
    if headers is None:
        return False
    try:
        return any(h in headers for h in _PROXY_HEADERS)
    except TypeError:
        return False


def create_app(memory: Memory | None = None):
    """Create the FastAPI app. Accepts an optional pre-built Memory for testing."""
    _require_fastapi()
    from fastapi import Depends, FastAPI, Header, HTTPException, Query
    from fastapi.encoders import jsonable_encoder
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    # Lazy memory: wrap in a box so the first request builds it and subsequent
    # requests reuse. Avoids the ~45s embedding-model load at module import.
    _mem_box: dict[str, Memory | None] = {"mem": memory}

    def _memory() -> Memory:
        if _mem_box["mem"] is None:
            _mem_box["mem"] = _build_memory_from_env()
        return _mem_box["mem"]  # type: ignore[return-value]

    app = FastAPI(
        title="genome",
        description=(
            "DNA-inspired memory layer with recombination, graph, and "
            "hierarchical summaries"
        ),
        version=genome.__version__,
    )

    # Opt-in CORS via GENOME_CORS_ORIGINS. Comma-separated list, or "*" for any.
    # Off by default so server-to-server deployments don't pay the cost.
    cors_origins = os.environ.get("GENOME_CORS_ORIGINS", "").strip()
    if cors_origins:
        from fastapi.middleware.cors import CORSMiddleware
        origins = ["*"] if cors_origins == "*" else [
            o.strip() for o in cors_origins.split(",") if o.strip()
        ]
        if origins == ["*"] and os.environ.get("GENOME_API_KEY"):
            import warnings
            warnings.warn(
                "GENOME_CORS_ORIGINS='*' with header-based auth (GENOME_API_KEY) "
                "lets any origin drive the API from a browser. Set explicit origins "
                "instead of '*'.",
                stacklevel=2,
            )
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    API_KEY = os.environ.get("GENOME_API_KEY", "")
    # Default-deny: with no API key configured, the server refuses to serve
    # (503) unless the operator explicitly opts into unauthenticated local dev
    # with GENOME_ALLOW_NO_AUTH=1. This closes the case where the app is bound
    # to a public interface by a launcher (e.g. `uvicorn --host 0.0.0.0`) that
    # bypasses the bind guard in genome/server/__main__.py.
    ALLOW_NO_AUTH = os.environ.get("GENOME_ALLOW_NO_AUTH", "").strip().lower() in (
        "1", "true", "yes", "on"
    )
    # Strict tenant isolation: when set, every data operation must carry a
    # user_id or agent_id, and the global (all-tenant) reset is disabled. Closes
    # the single-global-key footgun where a key holder that omits the scope can
    # read/mutate across all tenants. Default off preserves single-user use.
    REQUIRE_SCOPE = os.environ.get("GENOME_REQUIRE_SCOPE", "").strip().lower() in (
        "1", "true", "yes", "on"
    )
    MAX_REQUEST_BYTES = int(os.environ.get("GENOME_MAX_REQUEST_BYTES", 1 << 20))
    ERROR_CAPTURE = get_error_capture()
    METRICS = get_metrics()

    @app.exception_handler(Exception)
    async def _capture_unhandled(request, exc):  # type: ignore[no-untyped-def]
        """Capture every unhandled exception to the genome-native ErrorCapture
        before letting FastAPI convert it to a 500. HTTPExceptions are handled
        by FastAPI's own machinery and are not captured (they're expected
        client-error signals, not faults)."""
        from fastapi.exceptions import HTTPException as _HTTPExc
        if isinstance(exc, _HTTPExc):
            raise exc
        ERROR_CAPTURE.capture(
            exc, tags={"path": request.url.path, "method": request.method},
        )
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    @app.exception_handler(RequestValidationError)
    async def _refuse_malformed_request(request, exc):  # type: ignore[no-untyped-def]
        """FastAPI's own reply repeats the body, which can hold a retry or revoke token."""
        errors = exc.errors()
        if request.url.path.startswith("/v1/decisions"):
            errors = [{k: v for k, v in e.items() if k not in {"input", "ctx"}} for e in errors]
        return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})

    @app.exception_handler(DecisionProtectedError)
    async def _refuse_decision_change(request, exc):  # type: ignore[no-untyped-def]
        """PATCH/DELETE on a decision record is a client error, not a fault."""
        return JSONResponse(
            status_code=409, content={"detail": "decision records are immutable"}
        )

    def require_api_key(
        request: Request, x_api_key: str | None = Header(default=None)
    ) -> None:
        if API_KEY:
            if not _constant_time_api_key_eq(x_api_key, API_KEY):
                raise HTTPException(
                    status_code=401, detail="invalid or missing X-API-Key"
                )
            return
        # No key configured: serve only when the operator opted in AND the request
        # comes from a loopback peer that did NOT arrive via a proxy. The loopback
        # check keys off the actual peer address (which the app can see), not the
        # bind arg (which it can't), so it holds even when a launcher binds 0.0.0.0
        # directly (uvicorn/gunicorn --host, docker --entrypoint override) and skips
        # __main__.py's bind gate. The proxy-header check closes the residual where
        # a same-host reverse proxy makes the peer loopback: any forwarding header
        # means the real client is remote, so the keyless opt-in refuses it.
        if ALLOW_NO_AUTH and _is_local_client(request) and not _has_proxy_headers(
            request
        ):
            return
        raise HTTPException(
            status_code=503,
            detail=(
                "server refuses to serve unauthenticated: set GENOME_API_KEY, or "
                "set GENOME_ALLOW_NO_AUTH=1 and connect directly from localhost "
                "(local dev; not served through a proxy)."
            ),
        )

    def _require_scope(user_id: str | None, agent_id: str | None) -> None:
        """When GENOME_REQUIRE_SCOPE is set, every data operation must be scoped to
        a tenant. Blocks the single-global-key case where a caller holding the key
        but omitting user_id/agent_id reads or mutates across all tenants."""
        if (
            REQUIRE_SCOPE
            and not (user_id or "").strip()
            and not (agent_id or "").strip()
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "GENOME_REQUIRE_SCOPE=1: this request must include a non-blank "
                    "user_id or agent_id (per-tenant isolation is enforced)."
                ),
            )

    @app.middleware("http")
    async def limit_request_size(request: Request, call_next):
        """Refuse requests larger than GENOME_MAX_REQUEST_BYTES (default 1 MiB).

        Pydantic's input validators cap individual field lengths but the HTTP
        layer can still buffer the whole body before Pydantic sees it. Refusing
        early prevents a cheap DoS.
        """
        from fastapi.responses import JSONResponse
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > MAX_REQUEST_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "detail": (
                                f"request body exceeds {MAX_REQUEST_BYTES} bytes"
                            ),
                        },
                    )
            except ValueError:
                pass  # malformed header, let handlers deal with it
        return await call_next(request)

    @app.get("/health", response_model=HealthResponse, dependencies=[Depends(require_api_key)])
    def health():
        mem = _memory()
        total = mem.count()
        stats = mem.cache_stats
        return HealthResponse(
            status="ok",
            memory_count=total,
            cache_hits=stats.hits if stats else 0,
            cache_misses=stats.misses if stats else 0,
            cache_hit_rate=stats.hit_rate if stats else 0.0,
            version=genome.__version__,
        )

    @app.post(
        "/v1/memories", response_model=list[RecordOut], status_code=201,
        dependencies=[Depends(require_api_key)],
    )
    def add_memory(req: AddRequest):
        _require_scope(req.user_id, req.agent_id)
        mem = _memory()
        try:
            records = mem.add(
                req.text,
                user_id=req.user_id,
                agent_id=req.agent_id,
                metadata=req.metadata,
                provenance=req.provenance,
            )
        except ValueError as exc:
            # An unknown provenance name is a client mistake, not a server fault:
            # answer with the valid sources rather than a 500 the caller cannot act on.
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return [RecordOut.from_record(r) for r in records]

    @app.get(
        "/v1/memories/{memory_id}", response_model=RecordOut,
        dependencies=[Depends(require_api_key)],
    )
    def get_memory(
        memory_id: str,
        user_id: str | None = Query(default=None),
        agent_id: str | None = Query(default=None),
    ):
        _require_scope(user_id, agent_id)
        r = _memory().get(memory_id, user_id=user_id, agent_id=agent_id)
        if r is None:
            raise HTTPException(status_code=404, detail="memory not found")
        return RecordOut.from_record(r)

    @app.patch(
        "/v1/memories/{memory_id}", response_model=RecordOut,
        dependencies=[Depends(require_api_key)],
    )
    def update_memory(
        memory_id: str,
        req: UpdateRequest,
        user_id: str | None = Query(default=None),
        agent_id: str | None = Query(default=None),
    ):
        _require_scope(user_id, agent_id)
        r = _memory().update(
            memory_id,
            content=req.content,
            metadata=req.metadata,
            re_embed=req.re_embed,
            user_id=user_id,
            agent_id=agent_id,
        )
        if r is None:
            raise HTTPException(status_code=404, detail="memory not found")
        return RecordOut.from_record(r)

    @app.delete(
        "/v1/memories/{memory_id}", response_model=DeleteResponse,
        dependencies=[Depends(require_api_key)],
    )
    def delete_memory(
        memory_id: str,
        erase: bool = Query(default=False),
        user_id: str | None = Query(default=None),
        agent_id: str | None = Query(default=None),
    ):
        """Delete a memory. A deleted fact stays visible to `GET /v1/facts` for
        times before the deletion; `erase=true` keeps nothing, and also works on a
        fact that was already deleted."""
        _require_scope(user_id, agent_id)
        ok = _memory().delete(
            memory_id, erase=erase, user_id=user_id, agent_id=agent_id
        )
        if not ok:
            raise HTTPException(status_code=404, detail="memory not found")
        return DeleteResponse(deleted=True, id=memory_id)

    @app.post(
        "/v1/search", response_model=list[SearchHit],
        dependencies=[Depends(require_api_key)],
    )
    def search(req: SearchRequest):
        _require_scope(req.user_id, req.agent_id)
        results = _memory().search(
            req.query,
            user_id=req.user_id,
            agent_id=req.agent_id,
            limit=req.limit,
            filter_parents=req.filter_parents,
        )
        return [SearchHit.from_result(r) for r in results]

    @app.post(
        "/v1/search/quarantined", response_model=list[SearchHit],
        dependencies=[Depends(require_api_key)],
    )
    def search_quarantined(req: SearchRequest):
        """The memories the trust policy is holding out of normal recall.

        Quarantine has to be inspectable or it is indistinguishable from data
        loss: this is how an operator sees what untrusted-origin content is being
        withheld and decides whether any of it should be re-ingested at a higher
        trust. Empty when no policy is configured - nothing is being withheld.
        """
        _require_scope(req.user_id, req.agent_id)
        results = _memory().search_quarantined(
            req.query,
            user_id=req.user_id,
            agent_id=req.agent_id,
            limit=req.limit,
        )
        return [SearchHit.from_result(r) for r in results]

    @app.post(
        "/v1/synthesize", response_model=RecordOut,
        dependencies=[Depends(require_api_key)],
    )
    def synthesize(req: SynthesizeRequest):
        _require_scope(req.user_id, req.agent_id)
        try:
            r = _memory().synthesize(
                memory_ids=req.memory_ids,
                operator=req.operator,
                user_id=req.user_id,
                agent_id=req.agent_id,
                content=req.content,
                metadata=req.metadata,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return RecordOut.from_record(r)

    @app.post(
        "/v1/edges", response_model=EdgeResponse,
        dependencies=[Depends(require_api_key)],
    )
    def link(req: LinkRequest):
        try:
            e = _memory().link(
                req.from_id, req.to_id, req.relation,
                weight=req.weight, metadata=req.metadata,
            )
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        return EdgeResponse.model_validate(
            {"edge_id": e.id, "from": e.from_id, "to": e.to_id, "relation": e.relation}
        )

    @app.delete(
        "/v1/edges/{edge_id}", response_model=DeleteResponse,
        dependencies=[Depends(require_api_key)],
    )
    def unlink(
        edge_id: str,
        user_id: str | None = Query(default=None),
        agent_id: str | None = Query(default=None),
    ):
        _require_scope(user_id, agent_id)
        ok = _memory().unlink(edge_id, user_id=user_id, agent_id=agent_id)
        if not ok:
            raise HTTPException(status_code=404, detail="edge not found")
        return DeleteResponse(deleted=True, id=edge_id)

    @app.get(
        "/v1/memories/{memory_id}/related",
        response_model=list[RecordOut],
        dependencies=[Depends(require_api_key)],
    )
    def related(
        memory_id: str,
        relation: str | None = None,
        direction: str = "out",
        user_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
        agent_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
    ):
        _require_scope(user_id, agent_id)
        # A bad `direction` is client error (400), not a server fault (500).
        # Mirrors the try/except pattern used by synthesize/link.
        try:
            recs = _memory().related(
                memory_id, relation=relation, direction=direction,
                user_id=user_id, agent_id=agent_id,
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return [RecordOut.from_record(r) for r in recs]

    @contextmanager
    def _decision_errors():
        """Turn the library's refusals into status codes. Order matters: every one
        of these is a ValueError."""
        try:
            yield
        except MemoryNotFoundError:
            raise HTTPException(status_code=404, detail="decision not found") from None
        except RetryAuthorityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from None
        except DecisionIntegrityError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.post(
        "/v1/decisions", response_model=RecordedDecisionOut, status_code=201,
        dependencies=[Depends(require_api_key)],
    )
    def record_decision(req: RecordDecisionRequest, response: Response):
        """Record a decision permanently, with the facts it was based on.

        `facts` need `about`, and are also remembered as currently true. With
        `issue_retry_token`, the answer carries a `retry_token` that every retry must
        present, and with `issue_revoke_token` a `revoke_token` that `/revoke` must. Each
        is returned this once; only a hash is stored.

        `supersedes` replaces an earlier decision that cannot be retried: retries of it
        end for good, and the audits of both show the link. If it was recorded with a
        revoke token, pass that as `revoke_token`, or the answer is 403.
        """
        _require_scope(req.user_id, req.agent_id)
        with _decision_errors():
            decision = record_decision_about(_memory(), **req.model_dump())
        response.headers["Cache-Control"] = "no-store"
        return RecordedDecisionOut.from_decision(
            decision,
            retry_token=decision.retry_token,
            revoke_token=decision.revoke_token,
        )

    @app.get(
        "/v1/decisions", response_model=list[DecisionOut],
        dependencies=[Depends(require_api_key)],
    )
    def list_decisions(
        about: str | None = Query(default=None, max_length=_MAX_NOTE_LEN),
        limit: int = Query(default=50, ge=1, le=500),
        user_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
        agent_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
    ):
        """Decisions in scope, newest first, optionally about one subject.

        A retry names its original in `revises`. An altered record is listed with
        `integrity: "invalid"`. `about` matches the exact user_id and agent_id it was
        recorded with.
        """
        _require_scope(user_id, agent_id)
        scope = {"user_id": user_id, "agent_id": agent_id, "limit": limit}
        decisions = (
            _memory().list_decisions(**scope) if about is None
            else decisions_about(_memory(), about, **scope)
        )
        return [DecisionOut.from_decision(d) for d in decisions]

    @app.get(
        "/v1/decisions/{decision_id}", response_model=DecisionOut,
        dependencies=[Depends(require_api_key)],
    )
    def get_decision(
        decision_id: str,
        user_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
        agent_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
    ):
        """One decision as recorded. 409 if the stored record was altered."""
        _require_scope(user_id, agent_id)
        with _decision_errors():
            decision = _memory().get_decision(
                decision_id, user_id=user_id, agent_id=agent_id
            )
            if decision is None:
                raise MemoryNotFoundError(decision_id)
        return DecisionOut.from_decision(decision)

    @app.get(
        "/v1/decisions/{decision_id}/audit", dependencies=[Depends(require_api_key)]
    )
    def audit_decision(
        decision_id: str,
        user_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
        agent_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
    ) -> dict[str, Any]:
        """Explain a decision: its evidence, what has changed since, who disagrees,
        its full revision chain, what it replaced or was replaced by, revoked and refused
        retries, and whether the record is intact and the journal agrees. Also takes the
        id of a deleted decision or of its deletion note."""
        _require_scope(user_id, agent_id)
        with _decision_errors():
            return _memory().decision_audit(
                decision_id, user_id=user_id, agent_id=agent_id
            )

    @app.post(
        "/v1/decisions/{decision_id}/retry", response_model=DecisionOut, status_code=201,
        dependencies=[Depends(require_api_key)],
    )
    def retry_decision(decision_id: str, req: RetryDecisionRequest):
        """Decide again. The original is kept, and the new decision links to it.

        403 unless `actor` is the original's `retry_authority` (when it names one) and
        `retry_token` is right (when one was issued), and always once retry permission
        was revoked, the subject was deleted, or this decision was already retried. In
        that last case the detail names the decision to retry instead. A refusal saves nothing but a note of the attempt for the audit.
        """
        _require_scope(req.user_id, req.agent_id)
        with _decision_errors():
            decision = retry_decision_with_facts(
                _memory(), decision_id, **req.model_dump()
            )
        return DecisionOut.from_decision(decision)

    @app.post(
        "/v1/decisions/{decision_id}/retry-check",
        response_model=RetryExecutionCheckOut,
        dependencies=[Depends(require_api_key)],
    )
    def check_retry_execution(decision_id: str, req: RetryExecutionCheckRequest):
        """Read-only check combining retry authority, keyed-journal, and checkpoint integrity.

        Always strict: requires a verified keyed journal (and any configured external
        checkpoint) regardless of GENOME_RETRY_INTEGRITY. Uses POST so retry_token
        stays out of URLs/logs. Does not reserve the retry; call /retry-claim to
        record the retry and /validate-claim immediately before an external action.
        """
        _require_scope(req.user_id, req.agent_id)
        with _decision_errors():
            result = _memory().check_retry_execution(decision_id, **req.model_dump())
        return RetryExecutionCheckOut.model_validate(result)

    @app.post(
        "/v1/decisions/{decision_id}/validate-claim",
        response_model=ValidateClaimOut,
        dependencies=[Depends(require_api_key)],
    )
    def validate_claim(decision_id: str, req: RetryExecutionCheckRequest):
        """Read-only execution-time check for an already-claimed retry.

        Confirms in one locked read that the claimed decision exists, is still
        current, has not been revoked, and passes keyed-journal and configured
        external-checkpoint verification. Uses POST so retry_token stays out of
        URLs/logs. A revocation can still land between this check and the external
        action; an idempotency key only prevents duplicate execution.
        """
        _require_scope(req.user_id, req.agent_id)
        with _decision_errors():
            result = _memory().validate_claim(decision_id, **req.model_dump())
        return ValidateClaimOut.model_validate(result)

    @app.post(
        "/v1/decisions/{decision_id}/retry-claim",
        response_model=DecisionOut,
        status_code=201,
        dependencies=[Depends(require_api_key)],
    )
    def claim_retry(decision_id: str, req: ClaimRetryRequest):
        """Atomically verify retry authority + keyed-journal (and checkpoint) and record one retry.

        Always strict: 403 unless the caller holds retry authority (and token) AND the
        keyed journal (and any configured external checkpoint) verifies. Only one
        concurrent caller can claim a decision's retry. Treat the claim as provisional
        until /validate-claim returns valid=true right before acting. Pass the
        returned decision id as an idempotency key to prevent duplicate execution
        (it does not detect a revocation between claim and execution).
        """
        _require_scope(req.user_id, req.agent_id)
        with _decision_errors():
            decision = _memory().claim_retry(decision_id, **req.model_dump())
        return DecisionOut.from_decision(decision)

    @app.post(
        "/v1/decisions/{decision_id}/revoke", response_model=RetryRevocationOut,
        dependencies=[Depends(require_api_key)],
    )
    def revoke_retry(decision_id: str, req: RevokeRetryRequest):
        """Withdraw retry permission for good, for a decision and every retry of it.

        `decision_id` is any decision in the chain. Revoking again changes nothing and
        returns the first revocation. 403 without the right `revoke_token` when the
        decision was recorded with one. Otherwise anyone with the API key may call this,
        and `revoked_by` is recorded as given: check who is asking before you forward it.
        """
        _require_scope(req.user_id, req.agent_id)
        with _decision_errors():
            revocation = _memory().revoke_retry(decision_id, **req.model_dump())
        return RetryRevocationOut.model_validate(revocation)

    @app.post(
        "/v1/decisions/{decision_id}/delete", response_model=DecisionDeletionOut,
        dependencies=[Depends(require_api_key)],
    )
    def delete_decision(decision_id: str, req: DeleteDecisionRequest):
        """PERMANENTLY delete one decision, with the evidence copied into it.

        There is no undo. A signed note stays, with `reason` and `deleted_by`, and the
        audit still finds it by the decision's id. Retries of the decision are kept, each
        with its own copy of the evidence. Anyone with the API key may call this, and
        `deleted_by` is recorded as given: check who is asking before you forward it.
        """
        _require_scope(req.user_id, req.agent_id)
        with _decision_errors():
            deletion = _memory().admin_delete_decision(decision_id, **req.model_dump())
        return DecisionDeletionOut.model_validate(deletion)

    @app.get(
        "/v1/journal/verify", response_model=JournalCheckOut,
        dependencies=[Depends(require_api_key)],
    )
    def verify_journal():
        """Whether the journal is unbroken and the store still matches it.

        `status` is `verified`, `failed`, `inconclusive` or `not_configured`; the answer
        is 200 for all of them. Covers the whole store, every tenant included, and
        replays the whole journal.
        """
        return JournalCheckOut.model_validate(_memory().verify_journal())

    @app.get(
        "/v1/facts", response_model=list[FactOut],
        dependencies=[Depends(require_api_key)],
    )
    def facts_known_at(
        about: str | None = Query(default=None, max_length=_MAX_NOTE_LEN),
        entity_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
        known_at: float | None = Query(default=None),
        valid_at: float | None = Query(default=None),
        user_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
        agent_id: str | None = Query(default=None, max_length=_MAX_ID_LEN),
    ):
        """The facts on file about one subject as of `known_at` (Unix seconds,
        default now), newest first.

        Facts learned later are left out; facts deleted since are included. `valid_at`
        narrows the answer to facts true at that time. Name the subject with either
        `about` or `entity_id`.
        """
        _require_scope(user_id, agent_id)
        if (about is None) == (entity_id is None):
            raise HTTPException(
                status_code=400, detail="pass exactly one of about or entity_id"
            )
        when = {
            "known_at": time.time() if known_at is None else known_at,
            "valid_at": valid_at,
            "user_id": user_id,
            "agent_id": agent_id,
        }
        with _decision_errors():
            facts = (
                facts_known_about(_memory(), about, **when) if about is not None
                else _memory().facts_known_at(entity_id, **when)
            )
        return [FactOut.from_fact(f) for f in facts]

    @app.delete(
        "/v1/scope", response_model=ResetResponse,
        dependencies=[Depends(require_api_key)],
    )
    def reset_scope(
        user_id: str | None = Query(default=None),
        agent_id: str | None = Query(default=None),
        confirm: bool = Query(default=False),
    ):
        """Reset a scope. If both user_id and agent_id are omitted, requires
        `confirm=true` as a guardrail against accidental global wipe. Deletes
        everything in the scope, decision records and fact history included. When
        GENOME_REQUIRE_SCOPE is set, the global (all-tenant) reset is disabled
        entirely -- a scope is mandatory.
        """
        if user_id is None and agent_id is None:
            if REQUIRE_SCOPE:
                raise HTTPException(
                    status_code=403,
                    detail=(
                        "GENOME_REQUIRE_SCOPE=1: global reset (all tenants) is "
                        "disabled. Pass user_id or agent_id."
                    ),
                )
            if not confirm:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "global reset requires ?confirm=true. Pass user_id or "
                        "agent_id to scope, or explicitly confirm to wipe all "
                        "memories."
                    ),
                )
        count = _memory().reset(user_id=user_id, agent_id=agent_id)
        return ResetResponse(deleted=count)

    @app.get(
        "/v1/count", response_model=CountResponse,
        dependencies=[Depends(require_api_key)],
    )
    def count(user_id: str | None = None, agent_id: str | None = None):
        _require_scope(user_id, agent_id)
        return CountResponse(count=_memory().count(user_id=user_id, agent_id=agent_id))

    @app.get(
        "/v1/metrics", response_model=MetricsSnapshot,
        dependencies=[Depends(require_api_key)],
    )
    def metrics():
        """Snapshot of in-process metrics (counters + histograms).

        Includes built-in `memory.add.*`, `memory.search.*` counters/timings.
        Forward to Prometheus/OTel via `get_metrics().set_sink(...)`.
        """
        return MetricsSnapshot.model_validate(METRICS.snapshot())

    @app.get(
        "/v1/errors", response_model=ErrorsResponse,
        dependencies=[Depends(require_api_key)],
    )
    def errors(
        grouped: bool = Query(default=True),
        limit: int = Query(default=50, ge=1, le=500),
    ):
        """Captured errors (genome-native, no external service required).

        - `grouped=true` (default): returns deduped fingerprints with counts
          and a sample message -- like Sentry's "Issues" view.
        - `grouped=false`: returns the most recent N raw captures with stacks.
        """
        if grouped:
            return ErrorsResponse.model_validate({"groups": ERROR_CAPTURE.grouped()})
        recents = ERROR_CAPTURE.recent(limit=limit)
        return ErrorsResponse.model_validate(
            {
                "recent": [
                    {
                        "timestamp": e.timestamp,
                        "error_type": e.error_type,
                        "message": e.message,
                        "fingerprint": e.fingerprint,
                        "stack": e.stack,
                        "tags": dict(e.tags),
                    }
                    for e in recents
                ],
            }
        )

    @app.delete(
        "/v1/errors", response_model=ClearedResponse,
        dependencies=[Depends(require_api_key)],
    )
    def clear_errors():
        """Reset the captured-error buffer."""
        ERROR_CAPTURE.reset()
        return ClearedResponse(cleared=True)

    app.state.memory_provider = _memory
    return app


def _get_default_app():
    """Build the ASGI app. If GENOME_LAZY_INIT=1, defer Memory build to first
    request -- lets uvicorn start fast without loading the embedding model.
    """
    if os.environ.get("GENOME_LAZY_INIT", "") == "1":
        return create_app()
    try:
        return create_app()
    except ImportError:
        return None


# Default ASGI app for `uvicorn genome.server.app:app`
app: Any = _get_default_app()
