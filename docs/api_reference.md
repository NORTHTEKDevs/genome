# API Reference

Complete reference for the public genome API.

## `genome.Memory`

The primary synchronous memory layer.

### Constructor

```python
Memory(
    *,
    # Storage and embedding
    storage: str | Path | MemoryStore = ":memory:",
    embedding_provider: EmbeddingProvider | None = None,
    # Extraction
    llm_call: LLMCallFn | None = None,
    extractor: FactExtractor | None = None,
    # Response cache
    cache_size: int = 1024,
    enable_cache: bool = True,
    # Conflict resolution (opt-in; costs LLM calls)
    resolve_conflicts: bool = False,
    conflict_llm: LLMCallFn | None = None,
    conflict_topk: int = 3,
    conflict_skip_unrelated: bool = False,
    # Entity + temporal fact extraction (opt-in; costs LLM calls)
    auto_extract_entities: bool = False,
    auto_fact_confidence_threshold: float = 0.7,
    # Auto-consolidation (opt-in)
    auto_consolidate_threshold: int | None = None,
    auto_consolidate_target: int = 150,
    auto_consolidate_synthesize: bool = True,
    auto_consolidate_operator: str = "frequency_crossover",
    # Retrieval
    reranker: Reranker | None = None,
    # Shutdown
    close_drain_timeout_seconds: float = 30.0,
)
```

**Storage and embedding**

- `storage`: SQLite file path (`"memories.db"`), `":memory:"` for ephemeral, or a pre-built `MemoryStore` instance for Postgres / custom backends.
- `embedding_provider`: defaults to `EmbeddingProvider()` (loads `all-MiniLM-L6-v2` locally). This is the default write path: no network, no LLM.

**Extraction**

- `llm_call`: optional sync callable `(prompt: str) -> str` for auto fact-extraction. If provided, wraps into `LLMExtractor`.
- `extractor`: explicit `FactExtractor` overriding both the default and `llm_call`.

> The default extractor is `IdentityExtractor` - it stores text as-is. Supplying
> `llm_call` or `extractor` is what makes `add()` call an LLM. **Everything below marked
> "opt-in" is off by default precisely because it costs LLM calls**, which is the cost
> GENOME exists to avoid. Turn them on deliberately.

**Response cache**

- `cache_size`: response-cache LRU capacity.
- `enable_cache`: if `False`, no cache at all.

**Conflict resolution** (opt-in - costs LLM calls)

- `resolve_conflicts`: when `True`, each extracted fact is compared against existing memories in the same scope and an LLM decides ADD / UPDATE / DELETE / NONE.
- `conflict_llm`: the callable used for that decision. Falls back to `llm_call`.
- `conflict_topk`: how many existing memories are offered to the LLM as candidates.
- `conflict_skip_unrelated`: skip the LLM call when no candidate is semantically close, trading a little recall for fewer calls.

**Entity and temporal facts** (opt-in - costs LLM calls)

- `auto_extract_entities`: extract entities and record temporal facts on every `add()`.
- `auto_fact_confidence_threshold`: minimum confidence `[0, 1]` before a detected fact is recorded.

**Auto-consolidation** (opt-in)

> **Warning (measured):** auto-consolidation is a lossy compression knob, not a
> free win. In a controlled test at an aggressive cap (threshold 300, default
> target 150, evidence-dense conversation), answer accuracy collapsed roughly
> five-fold (0.454 to 0.09, p < 0.0001) and the synthesis operator did not
> repair the loss. Size the threshold well above the working set your workload's
> questions actually need, and measure before enabling. Full result:
> [`../benchmarks/consolidation_scale_result.txt`](../benchmarks/consolidation_scale_result.txt).

- `auto_consolidate_threshold`: when a scope exceeds this many memories, consolidate it automatically. `None` disables it.
- `auto_consolidate_target`: the number of **episodic** memories to keep. Entities, temporal facts, RAPTOR summaries, and agent core-memory blocks are structural and are never pruned.
- `auto_consolidate_synthesize`: recombine pairs of low-fitness memories into hybrids before deleting the originals, compressing forward instead of forgetting.
- `auto_consolidate_operator`: which recombination operator to use (see `genome.operators`).

**Retrieval**

- `reranker`: optional `Reranker` (e.g. `CrossEncoderReranker`) applied to the candidate pool in `search()`. Local and free; see [`../README.md`](../README.md) for the measured effect.

**Shutdown**

- `close_drain_timeout_seconds`: how long `close()` waits for in-flight background work before giving up.

### Core methods

| Method | Description |
|---|---|
| `add(text, *, user_id, agent_id, metadata) -> list[MemoryRecord]` | Extract + store one or more atomic memories |
| `get(memory_id) -> MemoryRecord \| None` | Fetch by id; touches accessed_at |
| `update(memory_id, *, content, metadata, re_embed) -> MemoryRecord \| None` | Modify in place (re-embeds if content changes) |
| `delete(memory_id) -> bool` | Delete + cascade edges. True if deleted. `update` and `delete` raise `DecisionProtectedError` for decision records |
| `search(query, *, user_id, agent_id, limit, filter_parents, exclude_ids, use_cache) -> list[SearchResult]` | Cosine search; parents filtered by default |
| `count(*, user_id, agent_id) -> int` | Count within scope |
| `list_all(*, user_id, agent_id) -> list[MemoryRecord]` | Dump all in scope |
| `reset(*, user_id, agent_id) -> int` | Delete everything in scope, decision records included; returns count. This is the full erasure call; a journal, if configured, keeps its history |

### Synthesis

| Method | Description |
|---|---|
| `synthesize(memory_ids, *, operator, user_id, agent_id, content, metadata, **operator_kwargs) -> MemoryRecord` | Recombine 2+ parents into a hybrid |

Operators available: `simple_average`, `weighted_sum`, `uniform_crossover`, `frequency_crossover`, `attention_weighted_crossover`, `uniform_crossover_with_mutation`, `single_point_crossover`, `multi_point_crossover`, `concat_project` (baseline).

### Graph

| Method | Description |
|---|---|
| `link(from_id, to_id, relation, *, weight, metadata) -> MemoryEdge` | Create typed directed edge |
| `unlink(edge_id) -> bool` | Delete edge |
| `related(memory_id, relation, *, direction) -> list[MemoryRecord]` | Fetch linked memories (`direction` in `"out"`, `"in"`, `"both"`) |
| `edges_of(memory_id, relation, direction) -> list[MemoryEdge]` | Fetch raw edges |

Relation constants: `SUPERSEDES`, `CONTRADICTS`, `DERIVED_FROM`, `RELATES_TO`, `CAUSES` (any free string also works).

### Consolidation

| Method | Description |
|---|---|
| `consolidate(*, user_id, agent_id, max_memories, half_life_days, synthesize_before_prune, synthesis_operator) -> ConsolidationResult` | LRU + fitness prune |

### Temporal facts, knowledge time, and decisions

| Method | Description |
|---|---|
| `record_fact(entity_id, fact_type, value, *, valid_from, believed_by, ...)` | Record a domain-time fact. A late fact splits any overlapping closed interval for the same believer, and ends where that interval ended if it had been invalidated. With a trust policy, a fact is capped at the next higher-trust fact and refused (`FactTrustError`) if it starts inside one. `invalidate_previous=False` lets values coexist. |
| `invalidate_fact(fact_id, *, at)` | End a fact at `at` (default now). Only ever shortens it: a no-op at or after its current end, `GenomeError` before its start. `at=fact.valid_from` retires it. |
| `repair_timelines(*, dry_run=True, user_id, agent_id, entity_id, fact_types, exclude_fact_types)` | Fix overlapping windows saved by 1.3.3 and earlier. Returns a `RepairReport`. See below. |
| `facts_valid_at(entity_id, timestamp, ...)` | Facts true at a **domain** time, using everything the store knows now. |
| `facts_known_at(entity_id, *, known_at, known_at_seq, valid_at, ...)` | Facts as the store **knew** them at a wall-clock instant or journal sequence. Pass exactly one of `known_at` or `known_at_seq`. Optional `valid_at` filters that reconstructed view to a domain time. |
| `record_decision(outcome, *, entity_id, valid_at, decided_by, retry_authority, revises, fact_ids, ...)` | Immutable, signed snapshot of a decision and the facts it relied on. `fact_ids` must be facts in the same tenant and about the same entity. `revises=<id>` works like `retry_decision`, with `decided_by` as the actor: same checks, same errors. |
| `get_decision(decision_id, ...)` | Load the original snapshot. Later facts do not change it. Raises `DecisionIntegrityError` if it was altered. |
| `explain_decision(decision_id, *, revised=False, ...)` | Original evidence, or (`revised=True`) what is now known about the decision's own point in time. The record is unchanged either way. |
| `retry_decision(decision_id, outcome, *, actor, fact_ids, ...)` | New decision linked to the original. Only `retry_authority` may retry; anyone else gets `RetryAuthorityError`. The recommended way to revise a decision. |
| `may_retry_decision(decision_id, *, actor, user_id, agent_id) -> bool` | Whether `actor` holds retry authority. False outside the given scope. |
| `decision_audit(decision_id, ...) -> dict` | JSON-serializable report: evidence, changes since, each agent's account, revision chain, signature status. |
| `admin_delete_decision(decision_id, *, reason, deleted_by, ...)` | Delete one decision and leave a signed record of who and why. |

#### Decisions over MCP

| Tool | Arguments (bold = required) |
|---|---|
| `record_decision` | **`outcome`**, `about`, `facts`, `rationale`, `decided_by`, `retry_authority`, `user_id` |
| `retry_decision` | **`decision_id`**, **`outcome`**, **`actor`**, `facts`, `rationale`, `user_id` |
| `audit_decision` | **`decision_id`**, `user_id` |

`about` names the entity, found or created in the user's scope. `facts` is a flat
object, recorded on that entity as true from now and believed by `decided_by` (or
`actor`); a value already on file is not repeated. The decision then cites everything
currently known about the entity, not only `facts`. A retry that is given `facts` is
evaluated at the present time. `audit_decision` returns the `decision_audit` report as
JSON. Errors come back as text. `user_id` defaults to `"default"`, and another user's
decision is reported as not found. `user_id` and `actor` are not authenticated.

#### Decision signatures

Set `Memory(decision_key=<bytes>)`, or use a keyed journal, whose key is then used.
Keep the key outside the database.

| `integrity` | Meaning |
|---|---|
| `signed` | HMAC-SHA256 verified. Edits by someone without the key are detected. |
| `digest` | No key was configured when it was recorded. Detects corruption, **not** a deliberate rewrite. |
| `unsigned` | Recorded before signatures existed. Checked against `snapshot_hash` only. |
| `unverifiable` | Signed, but this `Memory` has no key. Reading it raises; `decision_audit` reports it. |
| `invalid` | Altered, or signed with another key. Reading it raises; `decision_audit` reports it. |

The record id names its protection (`dec_hmac_...`, `dec_sha_...`), so removing the
signature from a signed record is detected too. Deleting a whole record from the
database file is not; a keyed journal and `verify_journal` cover that. There is no
key rotation: records verify only with `decision_key` or the journal's key.

#### Repairing old timelines

```bash
genome-repair memories.db                                  # dry run
genome-repair memories.db --exclude-fact-type hobby --apply
```

Back up the file and stop other writers first. Pass `--journal` (and
`--journal-key-env NAME`) for a journaled store, or its journal will no longer match
it. Only `valid_until` changes, and only to an earlier time. A fact ends where the
next one in its slot starts; believers are repaired separately, and a higher-trust
fact is never changed because of a lower-trust one. A late fact that ran past an
invalidated window keeps its open end, since the stored data cannot show that it
should have ended; close it with `invalidate_fact` if so. Facts saved by 1.3.3 and earlier
with `invalidate_previous=False` look the same as damage, so check the dry run for
multi-valued attributes and exclude them.

`explain_belief` (in `genome.memory.belief`) returns each value's window, source, and `believed_by`.

Returns `ConsolidationResult(user_id, agent_id, kept, pruned, synthesized, before)`.

### RAPTOR

| Method | Description |
|---|---|
| `build_raptor_tree(*, user_id, agent_id, branching_factor, max_levels, llm_call) -> RaptorBuildResult` | Cluster + summarize recursively |
| `search_at_level(query, *, user_id, agent_id, level, limit) -> list[SearchResult]` | Search at a specific tree level (0 = atomic) |

### Entity graph

| Method | Description |
|---|---|
| `extract_entities(memory_id, *, extractor, llm_call) -> EntityPersistResult` | Extract entities from a memory's content; create MENTIONS edges |
| `list_entities(*, user_id, agent_id, entity_type) -> list[MemoryRecord]` | List entity records |
| `memories_mentioning(entity_id) -> list[MemoryRecord]` | Inverse of MENTIONS |

### Introspection

| Method | Description |
|---|---|
| `cache_stats` (property) | `CacheStats(hits, misses, size, hit_rate)` or None if cache disabled |
| `clear_cache()` | Manually clear response cache |
| `close()` | Release DB connections; safe to call multiple times |

### Context manager

```python
with Memory(storage="m.db") as m:
    m.add("hello", user_id="alice")
# auto-closes on exit
```

---

## `genome.AsyncMemory`

Same API as `Memory` but every method is a coroutine. Accepts sync OR async `llm_call`. Concurrency-safe via `asyncio.to_thread`.

```python
async with AsyncMemory(storage="m.db") as m:
    await m.add(...)
    await m.search(...)
```

---

## `MemoryRecord`

```python
@dataclass
class MemoryRecord:
    content: str                       # up to 100 KB
    embedding: np.ndarray               # 1-D float32
    id: str                             # "mem_<hex>"
    user_id: str | None                 # up to 256 chars
    agent_id: str | None
    created_at: float                   # unix timestamp
    accessed_at: float
    access_count: int
    parents: list[str]                  # provenance ids
    operator: str | None                # recombination op name
    metadata: dict[str, Any]            # up to 100 keys
```

Helpers: `.is_synthesized` (bool), `.age_seconds` (float).

## `SearchResult`

```python
@dataclass
class SearchResult:
    record: MemoryRecord
    score: float            # cosine similarity [-1, 1]

    # shortcuts:
    content -> record.content
    id      -> record.id
```

## `MemoryEdge`

```python
@dataclass
class MemoryEdge:
    from_id: str
    to_id: str
    relation: str
    id: str                             # "edge_<hex>"
    weight: float                       # in [0, 1]
    created_at: float
    metadata: dict[str, Any]
```

---

## `genome.memory.store.MemoryStore` (ABC)

Implement all abstract methods to ship a new backend. See `SQLiteMemoryStore` and `PostgresMemoryStore` for references.

Methods: `add`, `get`, `update`, `delete`, `search`, `list_by_scope`, `count`, `touch`, `close`, `add_edge`, `get_edge`, `delete_edge`, `edges_from`, `edges_to`, `delete_edges_touching`.

---

## `genome.server.app.create_app`

Builds a FastAPI ASGI app. Call with a pre-built `Memory` for tests; without args to build from env vars.

Environment variables:
- `GENOME_STORAGE`: SQLite path or `postgresql://` DSN
- `GENOME_EMBED_MODEL`: sentence-transformers model name
- `GENOME_CACHE_SIZE`: response cache LRU capacity
- `GENOME_API_KEY`: if set, required in `X-API-Key` header
- `GENOME_RECALL_MIN_TRUST`: arms the memory firewall. An integer trust tier
  (`0`=web, `1`=tool, `2`=agent, `3`=user, `4`=system); memories below it are
  held out of `/v1/search` and readable only through `/v1/search/quarantined`.
  Unset means no policy and no quarantine, which is the pre-1.2.0 behaviour.
  A malformed value is a startup error, never a silently disarmed firewall.

REST endpoints:
- `GET /health` -- readiness + cache stats
- `POST /v1/memories` -- add (optional `provenance`: `system|user|agent|tool|web`;
  an unknown source is a 400 naming the valid ones)
- `GET /v1/memories/{id}` -- get
- `PATCH /v1/memories/{id}` -- update
- `DELETE /v1/memories/{id}` -- delete
- `POST /v1/search` -- cosine search
- `POST /v1/search/quarantined` -- what the trust policy is withholding, so
  quarantine is inspectable rather than indistinguishable from data loss
- `POST /v1/synthesize` -- recombine
- `POST /v1/edges` -- link
- `DELETE /v1/edges/{id}` -- unlink
- `GET /v1/memories/{id}/related` -- fetch linked memories
- `DELETE /v1/scope` -- reset scope (`?user_id=&agent_id=`)
- `GET /v1/count` -- count in scope

OpenAPI spec at `/docs`.

---

## Errors

All errors inherit from `genome.errors.GenomeError` which in turn inherits from `ValueError` for backward compatibility.

| Class | When raised |
|---|---|
| `MemoryNotFoundError(memory_id)` | Any operation on a missing memory |
| `SynthesisError` | `synthesize()` with <2 parents or bad op |
| `OperatorError` | Recombination operator failure |
| `InvalidEmbeddingError` | Wrong shape/dtype embedding |
| `ScopeError` | Cross-scope op without explicit opt-in |
| `ConfigError` | Bad DSN, missing env, etc |
| `CorruptedStoreError` | Store invariants violated |

Every error carries `.hint` with a specific next step.

---

## Observability

```python
from genome.observability import configure_logging, get_metrics

configure_logging(level="INFO", json_output=True)
metrics = get_metrics()
metrics.set_sink(lambda name, value, tags: forward_to_otel(...))

# Snapshot for /metrics endpoint
snap = metrics.snapshot()   # {"counters": {...}, "histograms": {...}}
```

Memory emits:
- `memory.add.count` (counter) + `memory.add.duration` (histogram)
- `memory.search.count` + `memory.search.duration` + `memory.search.cache_hit`

All tagged with `user_id`.
