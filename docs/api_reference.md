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
| `delete(memory_id, *, erase=False, user_id, agent_id) -> bool` | Delete + cascade edges. True if deleted. Facts and entities stay in history unless `erase=True`; see [Deleting and erasing](#deleting-and-erasing). `update` and `delete` raise `DecisionProtectedError` for decision records |
| `search(query, *, user_id, agent_id, limit, filter_parents, exclude_ids, use_cache) -> list[SearchResult]` | Cosine search; parents filtered by default |
| `count(*, user_id, agent_id) -> int` | Count within scope |
| `list_all(*, user_id, agent_id) -> list[MemoryRecord]` | Dump all in scope |
| `reset(*, user_id, agent_id) -> int` | Delete everything in scope, decision records and fact history included; returns count. This is the full erasure call; a journal, if configured, keeps its history |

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
| `facts_known_at(entity_id, *, known_at, known_at_seq, valid_at, ...)` | Facts as the store **knew** them at a wall-clock instant or journal sequence. Pass exactly one of `known_at` or `known_at_seq`. Optional `valid_at` filters that reconstructed view to a domain time. Facts deleted since are included; erased ones are not. |
| `record_decision(outcome, *, entity_id, valid_at, decided_by, retry_authority, issue_retry_token, issue_revoke_token, revises, retry_token, supersedes, revoke_token, fact_ids, ...)` | Immutable, signed snapshot of a decision and the facts it relied on. `fact_ids` must be facts in the same tenant and about the same entity. `revises=<id>` works like `retry_decision`, with `decided_by` as the actor: same checks, same errors. `supersedes=<id>` [replaces](#replacing-a-decision) a decision. |
| `get_decision(decision_id, ...)` | Load the original snapshot. Later facts do not change it. Raises `DecisionIntegrityError` if it was altered. |
| `list_decisions(*, entity_id, user_id, agent_id, limit)` | Decisions in scope, newest first. A retry names its original in `revises`. An altered record is listed with `integrity="invalid"` and none of its contents. |
| `explain_decision(decision_id, *, revised=False, ...)` | Original evidence, or (`revised=True`) what is now known about the decision's own point in time. The record is unchanged either way. |
| `retry_decision(decision_id, outcome, *, actor, retry_token, fact_ids, ...)` | New decision linked to the original. Only `retry_authority` may retry, with the [retry token](#retry-tokens) if there is one; anyone else gets `RetryAuthorityError`. A decision can be [retried once](#one-retry-per-decision). The recommended way to revise a decision. |
| `may_retry_decision(decision_id, *, actor, retry_token, user_id, agent_id) -> bool` | Whether `actor` may retry, with that token if one is needed. False outside the given scope, once it has been retried, once its subject is deleted, or when `retry_integrity` blocks it. |
| `check_retry_execution(decision_id, *, actor, retry_token, user_id, agent_id) -> dict` | Read-only snapshot combining retry authority, keyed-journal, and external checkpoint verification. Always strict. Does not reserve the retry. |
| `claim_retry(decision_id, outcome, *, actor, retry_token, rationale, valid_at, fact_ids, ...)` | Atomically verify retry authority + keyed journal (and checkpoint) and record one retry. Always strict. Treat as provisional until `validate_claim` passes right before acting; pass `id` as an idempotency key to prevent duplicate execution (it does not detect revocation between claim and execution). |
| `validate_claim(decision_id, *, actor, retry_token, user_id, agent_id) -> dict` | Read-only execution-time check for an existing claimed retry. Confirms in one locked read that the claim exists, is still current, is not revoked, and passes keyed-journal and external checkpoint verification. Identity/token checked first. |
| `publish_journal_checkpoint() -> JournalCheckpoint \| None` | Publish the current journal head to the configured external checkpoint store (useful when enabling checkpoints on an existing store). |
| `revoke_retry(decision_id, *, reason, revoked_by, revoke_token, user_id, agent_id)` | Permanently stop retries of a decision and of every retry of it. Returns a `RetryRevocation`. [Details](#revoking-retries). |
| `decision_audit(decision_id, ...) -> dict` | JSON-serializable report: a `summary` in plain sentences (for reading, not parsing), evidence, changes since, each agent's account, revision chain, [revoked and refused retries](#refused-retries), `splits`, `supersedes` and `superseded_by`, signature status, and the [journal check](#checking-the-journal). Also takes the id of a deleted decision, or of its deletion note, and then `deletion` says who deleted it and why. |
| `admin_delete_decision(decision_id, *, reason, deleted_by, ...)` | **Permanently** delete one decision with its evidence, and leave a signed note of who and why. Other decisions in the chain keep their own copies. |
| `verify_journal() -> JournalCheck` | Whether the store still matches its journal. [Details](#checking-the-journal). |

#### Deleting and erasing

| Call | Current queries | `facts_known_at` before the deletion |
|---|---|---|
| `delete(fact_id)`, MCP `forget`, `DELETE /v1/memories/{id}`, a DELETE by conflict resolution | gone | still shown |
| `delete(entity_id)` by any of those | the entity and its facts are gone | still shown |
| `invalidate_fact(fact_id)` | ended, not deleted | still shown |
| `delete(id, erase=True)`, MCP `forget(erase=true)`, `DELETE ...?erase=true` | gone | gone |
| `reset(...)`, MCP `reset_memories`, `DELETE /v1/scope` | everything in the scope is gone, decisions included | gone |

- The deletion time is recorded when you delete, on the same clock as a fact's
  `recorded_at` and interval history. From that instant on, the fact is unknown.
- `erase` works on a fact or entity that was already deleted. Erasing an entity also
  erases facts of it that were deleted earlier.
- **Erasing a fact does not remove the copies in decision evidence.** Every decision that
  relied on it still shows it. Use `admin_delete_decision` on each of them, or `reset`; MCP
  `forget(erase=true)` names them. One value cannot be blanked out: the record would have
  to be signed again, and then its signature would no longer show that the evidence is what
  the decision was based on.
- `erase` does not reach the memory a fact was extracted from either, or a
  journal file, which is append-only. `facts_known_at` does not read erased facts back
  out of a journal, but `replay_journal` can. Destroy the journal if it must go too.
- Only facts and entities have a history. Any other memory is deleted outright.
- `repair_timelines` and new facts ignore deleted facts. `decision_audit` lists a
  cited fact that was deleted with its `removed_at`, or None if it was erased.
- History is kept in the `retired_memories` table and is not pruned automatically.
  Facts deleted by 1.3.3 and earlier were not kept.

#### One retry per decision

A decision can be retried once, so a chain has one latest answer. To change the outcome
again, retry the retry.

- A second retry raises `RetryAuthorityError` with `reason == "already_retried"`, is saved
  as a refusal, and carries the id to retry instead in `latest_decision_id` and the message.
- This also holds for `record_decision(revises=...)`, between threads, and between processes
  sharing a SQLite or Postgres database.
- A deleted retry still counts. Use `supersedes` if the latest decision was deleted.
- A chain split by an earlier release stays readable. `splits` in the audit lists each
  decision with more than one retry, `summary` says so, and so does
  `audit_decision(about=...)` over MCP.
- Once the subject (`entity_id`) is deleted, a retry is refused with
  `reason == "subject_deleted"`. Record a new decision instead.

#### Retry tokens

`retry_authority` is a name, and any caller can claim a name. With
`issue_retry_token=True` the decision also gets a random secret, returned once as
`retry_token` on the result of `record_decision`:

- Every retry must pass it, through `retry_decision` or `record_decision(revises=...)`,
  **and** act as `retry_authority` if one was named. With no name set, the token alone
  is enough.
- A retry keeps the same token: the new decision needs it too. It cannot be changed or
  added later, and a lost token cannot be recovered; [replace](#replacing-a-decision) the
  decision instead.
- A token pasted into an outcome, rationale, reason or name is stored as `[retry token]` or
  `[revoke token]`, and audits hide any that an earlier release stored.
- Only a SHA-256 hash is stored, as `retry_token_hash` in the signed metadata. MCP,
  HTTP, `decision_audit` and `DecisionRecord` report `requires_retry_token` and never
  the hash. Code holding the `Memory` object can read it from the raw record.
- Set a `decision_key` as well. Without one, someone who can write to the database file
  can remove the hash and recompute the digest.

#### Revoking retries

```python
m.revoke_retry(decision.id, reason="case closed", revoked_by="legal")
```

- It applies to the whole chain: name the first decision or any retry of it. After it
  returns, `retry_decision` and `record_decision(revises=...)` raise `RetryAuthorityError`
  (`reason == "revoked"`) for all of them, even with the right actor and token, and
  `may_retry_decision` is False.
- The revocation is a signed record of its own. No decision is changed.
- It is permanent. Calling it again changes nothing and returns the first revocation,
  with its original reason and author. If a new choice is needed,
  [replace](#replacing-a-decision) the decision.
- **To limit who may revoke, record the decision with `issue_revoke_token=True`.** The secret
  is returned once, in `revoke_token`. `revoke_retry` and `supersedes` then need it for every
  decision in the chain, and raise `RetryAuthorityError` (`missing_revoke_token` or
  `wrong_revoke_token`) without it. It is separate from the retry token, and neither works
  as the other. Only its hash is stored; APIs report `requires_revoke_token`.
- A retry that is under way when permission is revoked is refused. The check and the
  write are one transaction on SQLite and Postgres, so this also holds between
  processes that share a database. A custom `MemoryStore` needs to implement
  `exclusive()` for that; without it, it holds within one `Memory` object.
  Upgrade every process that shares the database: earlier releases do not check
  revocations.
- **Without a revoke token, your application decides who may revoke.** GENOME checks that
  the decision is in the `user_id`/`agent_id` given, and records `revoked_by` without
  checking it. Over HTTP, anyone with the API key can revoke; over MCP, any client of the
  server can. If your end users reach either one, authenticate them first and set
  `revoked_by` yourself. The same goes for `admin_delete_decision`, which takes no token.
- A chain with an altered record in it raises `DecisionIntegrityError` for a retry or a
  revocation. Altering the revocation itself does not restore permission, but deleting
  its row from the database file does. With a keyed [journal](#checking-the-journal), the
  audit of the decision then says so.

#### Replacing a decision

```python
m.record_decision("refund half", supersedes=old.id, revoke_token=token,
                  retry_authority="manager")
```

- Use it when a decision cannot be retried: it is final, revoked, its token is lost, or its
  subject is gone. If it can be retried, `retry_decision` is the better call.
- In one step it permanently stops retries of the whole old chain and links both sides. The
  audit of the new decision shows `supersedes`, the audit of the old one `superseded_by`.
- The new decision starts a chain of its own, with its own retry authority and tokens.
- `revoke_token` is needed if the old chain has one, even when it is already revoked. An
  existing revocation is kept as it was.
- Both decisions must be in the same `user_id`/`agent_id`.
- A chain has one replacement. A second raises `RetryAuthorityError` with
  `reason == "already_superseded"` and names the current one in `latest_decision_id`.

#### Refused retries

A retry refused with `RetryAuthorityError` is noted, whichever call or server it came
through, and appears in the audit of every decision in the chain:

```json
"retry_revocation": {"id": "dec_hmac_...", "reason": "case closed", "revoked_by": "legal",
                     "revoked_at": 1798500000.0, "integrity": {"status": "signed", "...": "..."}},
"refused_retries": {
  "saved": [{"id": "dec_hmac_...", "decision_id": "dec_hmac_...", "actor": "eve",
             "reason": "wrong_actor", "refused_at": 1798500001.0, "integrity": {"...": "..."}}],
  "not_saved": {"count": 7, "by_reason": {"wrong_actor": 7}, "count_is_capped": false, "...": "..."}
}
```

- `reason` is `not_granted` (nobody may retry this decision), `wrong_actor`,
  `missing_token`, `wrong_token`, `revoked`, `already_retried` or `subject_deleted`. `actor` is what the caller claimed, cut to
  200 characters. The token is never stored, and neither is its hash.
- The first 20 refusals of a chain are saved as separate signed records. Later ones raise
  the count in one further record, which stops at 1000 (`count_is_capped`). The first are
  kept rather than the latest, so an attempt cannot be pushed out by repeating it.
- Only retries are noted, not refused revocations or replacements.
- Asking with `may_retry_decision` is not an attempt. Neither is a decision outside the
  caller's scope, which is reported as not found.
- The caller gets the same error whether or not the note could be saved.
- `update`, `delete`, `forget` and consolidation leave these records and revocations
  alone, search and `recall` do not return them, and `reset` erases them. They count in
  `count()`. `admin_delete_decision` removes a decision but not these; use `reset` to
  erase the names in them.

#### Decisions over MCP

| Tool | Arguments (bold = required) |
|---|---|
| `record_decision` | **`outcome`**, `about`, `facts`, `rationale`, `decided_by`, `retry_authority`, `issue_retry_token`, `issue_revoke_token`, `supersedes`, `revoke_token`, `user_id` |
| `retry_decision` | **`decision_id`**, **`outcome`**, **`actor`**, `facts`, `rationale`, `retry_token`, `user_id` |
| `revoke_retry` | **`decision_id`**, **`reason`**, `revoked_by`, `revoke_token`, `user_id` |
| `audit_decision` | `decision_id` to explain one decision, deleted ones included, or `about` to list a subject's; `user_id` |
| `admin_delete_decision` | **`decision_id`**, **`reason`**, `deleted_by`, `user_id`. Permanent |
| `facts_known_at` | **`about`**, `known_at` (ISO date or time, UTC unless it has an offset; empty means now), `user_id` |

`about` names the entity, found or created in the user's scope. `facts` is a flat
object, recorded on that entity as true from now and believed by `decided_by` (or
`actor`); a value already on file is not repeated. The decision then cites everything
currently known about the entity, not only `facts`. A retry that is given `facts` is
evaluated at the present time. `audit_decision` returns the `decision_audit` report as
JSON, or with `about` a text list of that subject's newest 20 decisions, each with its id
and who may retry it. Errors come back as text, with the next step where there is one.
The server also sends instructions that explain the whole flow, and offers one MCP prompt,
`review_decisions(about, user_id)`. For a walk-through see
[Using decisions with an AI agent](../README.md#using-decisions-with-an-ai-agent). `user_id` defaults to `"default"`, and another user's
decision is reported as not found. `user_id` and `actor` are not authenticated; a
[retry token](#retry-tokens) is what proves the right to retry.

#### Decision signatures

Set `Memory(decision_key=<bytes>)`, or use a keyed journal, whose key is then used.
Keep the key outside the database. The MCP and HTTP servers read it from
`GENOME_DECISION_KEY`.

| `integrity` | Meaning |
|---|---|
| `signed` | HMAC-SHA256 verified. Edits by someone without the key are detected. |
| `digest` | No key was configured when it was recorded. Detects corruption, **not** a deliberate rewrite. |
| `unsigned` | Recorded before signatures existed. Checked against `snapshot_hash` only. |
| `unverifiable` | Signed, but this `Memory` has no key. Reading it raises; `decision_audit` reports it. |
| `invalid` | Altered, or signed with another key. Reading it raises; `decision_audit` reports it. |

The record id names its protection (`dec_hmac_...`, `dec_sha_...`), so removing the
signature from a signed record is detected too. Deleting a whole record from the
database file is not; a keyed [journal](#checking-the-journal) covers that. There is no
key rotation: records verify only with `decision_key` or the journal's key.

#### Checking the journal

`Memory(journal=path, journal_key=<bytes>)` writes down every change to the store. The MCP
and HTTP servers read `GENOME_JOURNAL` and `GENOME_JOURNAL_KEY`. `verify_journal()` replays
it, without loading a model, and compares the result with the store:

| `status` | Meaning |
|---|---|
| `verified` | The journal is unbroken and the store matches it. |
| `failed` | The journal was altered, or records were changed or removed outside GENOME. A crash in the middle of a write can also cause it. |
| `inconclusive` | Both are empty, the journal's oldest lines date from before lines were chained, or the store was being written to during every attempt. |
| `not_configured` | There is no journal. |

`detail` explains it; `missing`, `changed` and `unexpected` count the records that differ,
over all tenants. `decision_audit` runs the same check and returns it as `journal`, with the
records of that decision's own chain in `affected`. If it fails, `summary` says so.

- **Retry integrity gate (`retry_integrity`).** `Memory(..., retry_integrity="auto" | "warn" | "require")`
  (or `GENOME_RETRY_INTEGRITY` on the MCP/HTTP servers) controls whether retries fail closed on
  journal problems. Under `auto` (default), configuring a keyed journal enforces the gate on
  `retry_decision`, `record_decision(revises=...)`, `authorize_retry`, and `may_retry_decision`,
  refusing with `RetryAuthorityError(reason="journal_integrity_failed")` and saving the refusal.
  Caller identity and `retry_token` are checked first so unauthorized callers do not learn journal
  status. Reads, `decision_audit`, and `revoke_retry` stay available. Under `require`, retries also
  refuse with `reason="journal_key_missing"` if no keyed journal is configured (use `require` when
  mandatory, because `auto` cannot detect a store reopened without `journal=...`). Under `warn`,
  retries behave as warning-only. `check_retry_execution` and `claim_retry` are always strict.
- **External actions, `validate_claim`, and locking.** `claim_retry` checks authority + keyed
  journal (and any configured external checkpoint) and writes the retry inside `chain_lock`, so
  only one concurrent caller succeeds. Treat the claim as provisional and call `validate_claim`
  immediately before acting. Passing the claimed decision `id` as an idempotency key prevents
  duplicate execution at the external system, **not** a revocation between claim and execution; a
  revocation can still land between `validate_claim` returning and the external call executing. On
  SQLite, `exclusive()` blocks all other writers; on Postgres, the advisory transaction lock
  excludes other `exclusive()` blocks, not plain writes. Because `verify_journal()` checks the
  entire store, any mismatch blocks retries across all tenants until repaired.
- **External checkpoint hook (`journal_checkpoint` / `GENOME_JOURNAL_CHECKPOINT`).** Pass a
  `FileCheckpointStore` path (must live outside the store/journal trust boundary),
  `CallbackCheckpointStore(publish=..., load=...)`, or custom `JournalCheckpointStore`. Each
  journal append fsyncs locally and publishes `(seq, line_hash)` externally before the inner DB
  write commits; strict checks verify that the saved entry is still in journal history and fail
  closed with `checkpoint_missing`, `checkpoint_mismatch`, or `checkpoint_unreachable`. A crash
  or outage between local journal fsync and DB commit leaves the journal one line ahead and fails
  closed until repaired. When no checkpoint is configured, default behavior is unchanged
  (`checkpoint_status="not_configured"`).
- Without a key, someone who can write to the journal can recompute it.
- Without an external checkpoint, cutting lines off the end of the journal and removing the same
  records from the database together is not detected.
- Start the journal with a new store. One added to an existing store reports `failed`,
  because it never saw the earlier records.
- It reads the whole journal each time, so an audit gets slower as the journal grows.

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
| `find_or_create_entity(name, *, user_id, agent_id) -> MemoryRecord` | The entity with this name in exactly this scope, created if there is none |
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

Same API as `Memory` but every method is a coroutine, including facts, history, decisions and `repair_timelines`. Accepts sync OR async `llm_call`. Concurrency-safe via `asyncio.to_thread`.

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

Optional, to keep deleted facts in history: set `keeps_history = True` and implement `retire`, `get_retired` and `list_retired`; `delete` must then remove a retired record too. Without them, deleting a fact keeps nothing.

---

## `genome.server.app.create_app`

Builds a FastAPI ASGI app. Call with a pre-built `Memory` for tests; without args to build from env vars.

Environment variables:
- `GENOME_STORAGE`: SQLite path or `postgresql://` DSN
- `GENOME_EMBED_MODEL`: sentence-transformers model name
- `GENOME_CACHE_SIZE`: response cache LRU capacity
- `GENOME_API_KEY`: if set, required in `X-API-Key` header
- `GENOME_DECISION_KEY`: if set, signs decision records. Decisions signed with it
  cannot be read without it.
- `GENOME_JOURNAL`: path of a file that records every change, which audits and
  `/v1/journal/verify` [check the store against](#checking-the-journal)
- `GENOME_JOURNAL_KEY`: if set, makes that file unforgeable. An error without `GENOME_JOURNAL`.
- `GENOME_RETRY_INTEGRITY`: operator-only retry gate policy: `auto` (default: enforce when
  keyed journal is configured), `warn` (report only), or `require` (always require keyed journal)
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
- `DELETE /v1/memories/{id}` -- delete; a fact stays in history unless `?erase=true`
- `POST /v1/search` -- cosine search
- `POST /v1/search/quarantined` -- what the trust policy is withholding, so
  quarantine is inspectable rather than indistinguishable from data loss
- `POST /v1/synthesize` -- recombine
- `POST /v1/edges` -- link
- `DELETE /v1/edges/{id}` -- unlink
- `GET /v1/memories/{id}/related` -- fetch linked memories
- `POST /v1/decisions` -- record a decision: `outcome` (required), `about`, `facts`,
  `rationale`, `decided_by`, `retry_authority`, `issue_retry_token`, `issue_revoke_token`,
  `supersedes`, `revoke_token`
- `POST /v1/decisions/{id}/retry` -- decide again: `outcome` and `actor` (required),
  `retry_token`, `facts`, `rationale`. `403` without the authority or token, once
  revoked, already retried, when the subject was deleted, or when `retry_integrity` blocks it
- `POST /v1/decisions/{id}/retry-check` -- read-only strict check combining retry authority,
  keyed-journal, and external checkpoint integrity (`actor`, optional `retry_token`). Always
  strict; uses POST so tokens stay out of URLs
- `POST /v1/decisions/{id}/retry-claim` -- atomic strict verify-and-record (`outcome`, `actor`,
  optional `retry_token`, `rationale`). `201` with the new decision (treat as provisional until
  `/validate-claim` passes; pass `id` as an idempotency key to prevent duplicate execution, not
  revocation between claim and execution), `403` on refusal
- `POST /v1/decisions/{id}/validate-claim` -- read-only execution-time check for an existing
  claimed retry (`actor`, optional `retry_token`). Confirms the claim exists, is still current,
  is not revoked, and passes keyed-journal and checkpoint verification
- `POST /v1/decisions/{id}/revoke` -- [stop all further retries](#revoking-retries):
  `reason` (required), `revoked_by`, `revoke_token`
- `POST /v1/decisions/{id}/delete` -- **permanently delete** a decision with its evidence:
  `reason` (required), `deleted_by`. Returns the signed note that stays
- `GET /v1/decisions` -- newest first (`?about=&limit=`)
- `GET /v1/decisions/{id}` -- one decision. `409` if the stored record was altered
- `GET /v1/decisions/{id}/audit` -- the `decision_audit` report: a plain-language `summary`, then
  the detail, revision chain included. Works for a deleted decision too
- `GET /v1/journal/verify` -- the [journal check](#checking-the-journal). `200` whatever the
  result: read `status`. Covers every tenant, so it takes no scope
- `GET /v1/facts` -- facts on file about `?about=` or `?entity_id=`, as of `known_at`
  (Unix seconds, default now), optionally only those true at `valid_at`
- `DELETE /v1/scope` -- reset scope (`?user_id=&agent_id=`)
- `GET /v1/count` -- count in scope

The other decision and fact endpoints take `user_id` and `agent_id` like the others, in the
body of a POST and the query of a GET. `about` finds only subjects recorded with exactly
the same pair.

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
