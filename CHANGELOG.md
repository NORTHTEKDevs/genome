# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.5.0] - 2027-01-02

### Added

- **Execution-time claim validation (`validate_claim`)** across Python (sync/async),
  MCP (`validate_claim`), HTTP (`POST /v1/decisions/{id}/validate-claim`), and the
  TypeScript SDK (`validateClaim`). Confirms in one locked read that an existing
  claimed retry still exists, is still current, has not been revoked, and passes
  keyed-journal and configured external-checkpoint verification (checking identity
  and retry token first).
- **Optional external journal checkpoint hook** (`JournalCheckpoint`,
  `JournalCheckpointStore`, `CallbackCheckpointStore`, `FileCheckpointStore`,
  `Memory(..., journal_checkpoint=...)`, `Memory.publish_journal_checkpoint()`,
  and `GENOME_JOURNAL_CHECKPOINT` on the MCP/HTTP servers). Publishes
  `(seq, line_hash)` externally after local journal fsync and before the inner DB
  write commits, and verifies history membership on every strict check. Fails closed
  with `checkpoint_missing`, `checkpoint_mismatch`, or `checkpoint_unreachable`,
  and surfaces `checkpoint_status` in `check_retry_execution`, `validate_claim`,
  MCP `claim_retry`, `decision_audit`, and `verify_journal`. Default behavior is
  unchanged when no checkpoint is configured.
- **Standalone retry-integrity example and regression tests**
  (`examples/retry_integrity_cases.py` and
  `tests/test_claim_validation_and_checkpoints.py`) covering concurrent claim/revoke
  races, revoke-after-claim, changed digests, absent/unreachable checkpoints, and
  joint database + journal rollback.

### Changed

- Clarified across docstrings, MCP tool descriptions, HTTP docs, TypeScript SDK,
  and README that passing a claimed decision `id` as an idempotency key only
  prevents duplicate execution at the external system and does not detect a
  revocation between claim and execution; a revocation can also still land between
  `validate_claim` returning and the external call executing.

## [1.4.0] - 2027-01-01

### Added

- **Knowledge-time queries** (`facts_known_at`): ask what the store showed at a
  recorded wall-clock instant or journal sequence, distinct from
  `facts_valid_at`, which answers what was true at a domain time using
  everything known now. Journal lines now carry `ts` as well as `seq`.
- **Immutable decision records** (`record_decision`, `get_decision`,
  `explain_decision`, `retry_decision`): a decision snapshots the facts and
  beliefs it relied on. Later facts do not rewrite that snapshot; a revised
  explanation can still be produced from current facts. Retry authority is a
  separate grant and is not inferred from any agent's belief.
- **Decision records are signed.** With a key (`Memory(decision_key=...)`, or the
  journal's key) the signature is an HMAC-SHA256 over the record's id, tenant,
  text and metadata, so an edit made directly in the database file is detected,
  including one that recomputes `snapshot_hash`, strips the signature, or moves
  the record to another tenant. `get_decision`, `explain_decision` and
  `retry_decision` raise `DecisionIntegrityError` on a mismatch. Without a key it
  is a plain digest, which detects corruption but not a deliberate rewrite.
  Decisions saved before signatures existed stay readable and are reported as
  `unsigned`.
- **`Memory.admin_delete_decision(id, reason=...)`** is the one way to delete a
  single decision. It leaves a signed record of who removed it and why.
- **`Memory.decision_audit(id)`** returns a JSON-serializable report: the original
  evidence, what has changed about it since, each agent's account and where they
  conflict, every retry in the revision chain, and signature status.
- **`Memory.repair_timelines()` and the `genome-repair` command** fix overlapping
  fact windows saved by 1.3.3 and earlier. Dry run by default. Each change is
  logged on the fact, in its interval history, and in the journal if there is one.
  Opening a store never rewrites it. Facts recorded with
  `invalidate_previous=False` are now marked so the repair skips them; ones saved
  by earlier releases are not marked, so review the dry run and use
  `--exclude-fact-type` for multi-valued attributes.
- `Memory.may_retry_decision(...)`, and `fact_ids` on `retry_decision`.
- **Retry tokens.** `record_decision(..., issue_retry_token=True)` returns a random
  secret once, in `retry_token`, and every retry of that decision must then present
  it, so knowing the `retry_authority` name is no longer enough. Retries keep
  requiring the same token. Only a hash is stored, the decision signature covers it,
  and no API returns it. Decisions recorded without a token are unchanged.
- **Retry permission can be revoked.** `Memory.revoke_retry(id, reason=..., revoked_by=...)`
  stops every later retry of a decision and of all its retries, even with the right
  actor and token. It is stored as its own signed record, so no decision changes, and it
  is permanent. Revoking again returns the first revocation. A retry already in progress
  when permission is revoked is refused, including one in another process on the same
  SQLite or Postgres database. MCP `revoke_retry`, `POST /v1/decisions/{id}/revoke`,
  TypeScript `revokeRetry`, `AsyncMemory.revoke_retry`.
- **Refused retries are recorded**: which decision, the claimed actor, the reason and the
  time, never the token. The first 20 per chain are saved as signed records; later ones
  are only counted, up to 1000. `may_retry_decision` records nothing. The caller still
  gets the same error, which now also has a `reason`.
- `decision_audit` reports both, for any decision in the chain, as `retry_revocation` and
  `refused_retries`. Neither kind of record is returned by search or `recall`.
- **Decisions are easier to use from an AI agent.** The MCP server now sends instructions
  for the whole flow, describes every tool parameter, and offers a `review_decisions`
  prompt. `audit_decision(about="order 1042")` lists a subject's decisions with their ids
  and who may retry each. `recall` shows that too. Replies and errors say what to do next.
- `decision_audit` starts with `summary`: the main points in plain sentences, with
  readable times. Also in the HTTP audit and the TypeScript type.
- `MemoryStore.exclusive()`, a transaction that keeps other processes out. Custom stores
  work without it, but then only calls through one `Memory` are kept apart.
- **Deleted facts stay in history without a journal.** After `Memory.delete` on a
  fact, or on an entity and so its facts, current queries no longer show it, but
  `facts_known_at` still does for times before the deletion. The records are kept in
  a separate `retired_memories` table, created when a store is opened.
- **`Memory.delete(id, erase=True)`** is the privacy delete: it keeps no history, and
  also erases a fact or entity that was already deleted. HTTP `?erase=true`, MCP
  `forget(erase=true)`. `reset` erases history too.
- **Decisions and fact history over HTTP**: `POST /v1/decisions`,
  `POST /v1/decisions/{id}/retry`, `GET /v1/decisions`, `GET /v1/decisions/{id}`,
  `GET /v1/decisions/{id}/audit` and `GET /v1/facts`. Same API key, scope and retry
  checks as the rest of the API; subjects are named in plain words, as over MCP.
- MCP tool `facts_known_at(about, known_at)`, which lists the facts on file about
  something, now or at a past moment.
- `Memory.list_decisions(...)` and `Memory.find_or_create_entity(name, ...)`.
- `AsyncMemory` gained the fact, history, decision and repair methods of `Memory`.
- The TypeScript SDK gained `recordDecision`, `retryDecision`, `listDecisions`,
  `getDecision`, `auditDecision`, `factsKnownAt`, and `erase` on `delete`.
- `GENOME_DECISION_KEY` signs decision records in the MCP and HTTP servers, which had
  no way to set a key.
- **Revoke tokens.** `record_decision(..., issue_revoke_token=True)` returns a second secret
  once, in `revoke_token`. `revoke_retry`, and replacing the decision, then need it. Only a
  hash is stored. Decisions without one can be revoked as before.
- **Decisions can be replaced.** `record_decision(..., supersedes=<id>)` stops retries of the
  old decision's whole chain and links the two, in one step. Both audits and summaries show
  it. For a decision that is final, revoked, or whose retry token is lost.
- **Retry integrity gate and atomic pre-execution claims.** `Memory(..., retry_integrity="auto" | "warn" | "require")`
  and `GENOME_RETRY_INTEGRITY` (MCP/HTTP servers) gate retries on keyed-journal verification.
  Under `auto` (default), configuring a keyed journal refuses retries with
  `RetryAuthorityError(reason="journal_integrity_failed")` (and saves the refusal) when
  verification fails or is inconclusive; `require` also refuses with `journal_key_missing` if
  no keyed journal is configured. Added strict `check_retry_execution` (read-only) and
  `claim_retry` (atomic verify-and-record, returning the new decision id as an idempotency key)
  across Python (sync + async), MCP tools, HTTP (`POST /v1/decisions/{id}/retry-check` and
  `/retry-claim`), and TypeScript (`checkRetryExecution`, `claimRetry`).
- **`decision_audit` checks the journal**, if there is one, and its `summary` says so when the
  check fails, so a revocation deleted from the database file is noticed. The check alone is
  `Memory.verify_journal()`, `GET /v1/journal/verify` and TypeScript `verifyJournal`.
  `GENOME_JOURNAL` and `GENOME_JOURNAL_KEY` turn the journal on in the MCP and HTTP servers.
- **`admin_delete_decision` over MCP, HTTP** (`POST /v1/decisions/{id}/delete`) **and
  TypeScript** (`adminDeleteDecision`). It is permanent.
- `decision_audit` accepts the id of a deleted decision or of its deletion note.
- MCP `forget(erase=true)` names the decisions that still hold a copy of what it erased.
- **Decisions over MCP**: `record_decision`, `retry_decision` and
  `audit_decision`. Evidence is given in plain words (`about="order 1042"`,
  `facts={"status": "damaged"}`), so no entity or fact ids are needed. Each tool
  is confined to its `user_id`, and a refused retry saves none of its facts. `recall` now
  shows the `decision_id` of any decision it lists.
- `Memory.record_decision(revises=...)`, which was only on the module function.
- `genome.memory.entities.find_or_create_entity(memory, name, ...)`.

### Fixed

- **A decision could be retried twice**, leaving two contradicting outcomes that the audit
  did not point out. Now the second retry is refused, also between processes, and the error
  names the latest decision. Splits already stored are reported in the audit, its summary
  and `audit_decision(about=...)`.
- **A decision could be retried after its subject was deleted.** That is now refused, and
  the refusal is saved.
- **A token pasted into a decision's text was stored and shown.** It is now replaced by a
  placeholder, and hidden in audits of older records.
- **A keyed journal could be forged without its key.** Removing the `line_hash` of one line
  made `verify_journal` skip every line after it. Such a line now fails the check with a key,
  and anywhere but at the start of an old journal without one.
- A change that was rolled back stayed in the journal, so `verify_journal` failed from then
  on. It is now cancelled there.
- HTTP `422` replies from the decision endpoints no longer repeat the request, which could
  hold a token.
- The README said a decision without a `retry_authority` is final. It is not if it has a
  retry token: whoever holds that may retry.
- `decision_audit` no longer fails when a linked decision was altered to have an
  unreadable date. It is shown as altered, like any other.
- **Decision records could be lost or rewritten** by consolidation, conflict
  resolution, `Memory.update`/`delete`, and the MCP `forget` tool. All of them now
  leave decisions alone; `update` and `delete` raise `DecisionProtectedError`
  (HTTP 409 on the REST server).
- **Retry authority could be bypassed** with `record_decision(revises=...)`. It
  now makes the same checks as `retry_decision`, with `decided_by` as the actor:
  `RetryAuthorityError` unless `decided_by` holds the original's retry authority.
  The revision keeps the original's tenant, entity and retry authority.
  `retry_decision` is still the recommended call. `may_retry_decision`
  accepts `user_id`/`agent_id` and is False outside them.
- **A decision could cite another tenant's or another entity's facts.** `fact_ids`
  are now validated, with a clear error for ids that are missing or not facts.
- **A revised explanation used today's facts** instead of the facts at the time
  the decision was about. It now reads the decision's own `valid_at`.
- **A late fact ran past the end of an invalidated window.** It now ends where the
  invalidated window ended.
- **`invalidate_fact` could reopen a closed fact or invert its window.** At or
  after the current end it is a no-op; before the start it raises.
- **A low-trust fact could overlap a high-trust one** when a trust policy is set.
- **Late facts split closed intervals.** Recording a fact whose `valid_from`
  lands inside an already closed window now shortens the earlier fact instead
  of leaving two contradictory values valid for the same believer. Different
  believers still keep their own timelines.
- **`explain_belief` reports `believed_by`**, so an audit trail names which
  agent held each value.

### Changed

- **Documented: erasing a fact does not remove the copies in decision evidence.** Delete the
  decision with `admin_delete_decision`, or `reset` the user.
- `verify_journal` replays without computing embeddings, so it needs no model.
- **Deleting an entity now removes its facts.** They used to stay behind: absent from
  timelines, since the entity was gone, but still returned by search. Facts left by
  earlier deletes are not touched.
- `Memory.reset` counts the deleted facts it erases from history in its result.
- **Resetting a scope is documented as the full erasure call.** `Memory.reset`,
  `AsyncMemory.reset`, MCP `reset_memories`, `DELETE /v1/scope` and the adapters'
  `clear()`/`reset()` delete everything in the scope, decision records included,
  as they always have.
- The LlamaIndex adapter's `set()` replaces the chat history without deleting
  decision records, and `get()` no longer returns them as chat messages.
- With a trust policy, `record_fact` raises `FactTrustError` when a lower-trust
  fact would start inside a higher-trust one. It used to store both. Record it
  under its own `believed_by` to keep the dissenting value.
- The install canary also runs on macOS, Apple Silicon (`macos-latest`) and
  Intel (`macos-15-intel`). On macOS and Linux it makes a second MCP round trip
  that starts the server from `genome-mcp --print-config` with only the system
  directories on PATH.
- Fact records now store `recorded_at` and `interval_history` so knowledge-time
  reconstruction works without a journal. Existing facts and journals without
  those fields remain readable.

## [1.3.3] - 2026-12-19

### Added

- **`genome-mcp --print-config` prints a client config that starts the server
  wherever GENOME is installed.** The README's `{"command": "genome-mcp"}`
  works only when `genome-mcp` is on the PATH the client starts servers with.
  Installed in a virtual environment, which Homebrew's Python requires on a
  Mac, it is not: measured with Claude Desktop 19 on macOS, servers get the
  login shell's PATH, on which Homebrew's `uvx` is found and a venv's
  `genome-mcp` is not. The new flag prints the `mcpServers` block
  with the interpreter GENOME is installed in, by absolute path, run as
  `python -P -m genome.mcp.server`; `-P` stops a stray `mcp.py` in the
  client's working directory from shadowing the SDK. Run under uvx, it prints
  the uvx command by absolute path instead, since uvx environments live in
  uv's cache and `uv cache clean` deletes them. A relative `GENOME_MCP_DB` is
  written out as an absolute path. A test starts the printed entry with only
  the system directories on PATH, from a directory holding an `mcp.py`, and
  completes the MCP handshake. README and docs/troubleshooting.md cover it.

### Fixed

- **A cached embedding model loads with no network call on every
  sentence-transformers release GENOME allows.** Since 1.3.0 the local
  backend loads from the cache first (`local_files_only=True`), but that only
  held for the releases CI installs. sentence-transformers 5.4 to 5.7 do not
  pass the flag on to `AutoProcessor`, which under transformers 4.x then asks
  the Hub for `processor_config.json`, a file the model does not have: with the
  network blocked, the cache-first load raised and startup went to the network
  anyway. 3.0 to 3.4.0 make one Hub request of their own (3.3.0 fails the load),
  and 2.x has no `local_files_only` at all, so the cache-first load raised
  `TypeError` and fell through to a normal load. A default install was never
  affected: it resolves sentence-transformers 6 with transformers 5. pip picks
  5.4 to 5.7 whenever something holds transformers below 5, which an Intel Mac
  always does. GENOME now requires sentence-transformers 3.4.1 or later and
  excludes 5.4 to 5.7. Measured with every socket blocked, on transformers
  4.57 (5.27 for 6.x): 3.4.1, 4.0, 4.1, 5.0 to 5.3, 6.0 and 6.3 make no network
  call; 3.0.0 to 3.4.0, 5.4.0 and 5.7.0 each make one. The existing test
  (`test_the_cached_default_model_loads_with_the_network_blocked`) fails on 5.7
  and on 3.2.1 with transformers 4.57, and passes on 3.4.1 and 5.3.0.
- **`genome-memory` installs and runs on Intel Macs.** PyTorch publishes no
  macOS x86_64 wheel after 2.2.2, so pip paired torch 2.2.2 with NumPy 2 and
  transformers 5, which it cannot run with. The install reported success and
  `Memory()` then failed with `NameError: name 'nn' is not defined`. With the
  `mcp` extra the install failed outright: mcp needs cryptography, whose
  releases from 49.0.0 have no Intel Mac wheel, and building it needs Rust and
  OpenSSL. On Intel Macs only, GENOME now requires `numpy<2`,
  `transformers<5` and `sentence-transformers<6`, and the `mcp`, `dev` and
  `all` extras require `cryptography<49`. Every other platform resolves exactly
  as before (compared for Python 3.11 to 3.14 on macOS arm64, Linux and
  Windows, with the `mcp` extra and with all extras). Verified on x86_64
  Python 3.12 and 3.11 under Rosetta 2, installed with pip: embeddings match
  Apple Silicon's to 1.6e-7, and the install canary passes. Intel Macs need
  Python 3.11 or 3.12, since torch 2.2.2 has no wheel for 3.13 or newer.
- Loading the embedding model no longer prints `FutureWarning: The
  get_sentence_embedding_dimension method has been renamed to
  get_embedding_dimension` on sentence-transformers 6. The provider uses the
  new name when the model has it (5.4 and later) and the old one before.
- ruff no longer warns about a malformed `# noqa` in `tests/memory/test_temporal.py`.
- `AsyncMemory` with an async LLM callable no longer emits
  `DeprecationWarning: 'asyncio.iscoroutinefunction' is deprecated and slated
  for removal in Python 3.16` on Python 3.14. It uses
  `inspect.iscoroutinefunction`, which gives the same answer on 3.11 to 3.14
  for every kind of callable compared.

### Changed

- CI runs the embedding tests with transformers 4.x on the sentence-transformers
  floor (3.4.1) and on the release pip picks there (5.3.0 today).
- The test matrix has an Intel Mac leg (`macos-15-intel`, Python 3.12).
- `genome-mcp` warns about arguments it does not recognise and starts anyway,
  as before. It used to ignore them silently.
- The mcp 1.x CI job also runs the `--print-config` tests, one of which starts
  the server from the printed config.
- README and docs/troubleshooting.md cover installing on a Mac: there is no
  `pip` command, Homebrew's Python refuses with `externally-managed-environment`,
  and Homebrew's `python3` (3.15) is outside the supported range, which pip
  reports only as `No matching distribution found`. The troubleshooting entry
  saying torch has no Python 3.14 wheels is gone; the 3.14 install passes with
  torch 2.15. The classifiers list Python 3.14, like `requires-python`. The
  journal docstring says what identical replay means across devices: bitwise on
  one device, within 2.2e-7 between Apple Silicon's GPU and its CPU, measured.

## [1.3.2] - 2026-11-02

### Fixed

- **`genome-memory[mcp]` now requires mcp 1.21.1 or later** (was 1.2). mcp
  1.21.0 and older import a pydantic internal that pydantic 2.14 removed, so
  with pydantic 2.14 or newer installed, `genome-mcp` failed at startup with
  `ImportError: cannot import name 'eval_type_backport'`. Their metadata
  allows pydantic 2.14, so pip could pick that pairing whenever something held
  mcp back. 1.21.1 is the first release that imports with pydantic 2.14, and
  GENOME's MCP tests pass on it with pydantic 2.14.2. The `dev` and `all`
  extras carry the same floor. An environment pinned to an older mcp has to
  move to 1.21.1 or later to install this release. For anyone who hits the
  error on an older GENOME, docs/troubleshooting.md now covers it.

### Changed

- CI runs the mcp 1.x tests on 1.21.1 (the new floor) and the newest 1.x, and
  checks that both got pydantic 2.14 or newer, in place of the 1.2.0 and
  1.13.1 runs that needed pydantic below 2.14.

## [1.3.1] - 2026-11-01

### Fixed

- **The MCP server now reports GENOME's version to clients.** The initialize
  handshake's `serverInfo.version` was the mcp SDK's own version on mcp 1.x
  (for example `1.27.0`) and an empty string on mcp 2.x, because the server
  never passed its version to the SDK. It now reports `genome.__version__` on
  both lines: mcp 2.x takes it as a constructor argument, and on mcp 1.x it is
  set on the lowlevel server, since FastMCP has no such argument (it silently
  drops one up to 1.12.2 and raises `TypeError` from 1.12.3).
- **The MCP server starts on mcp 1.7 to 1.13.** Those releases call
  `issubclass()` on each tool parameter's annotation, and the module's
  `from __future__ import annotations` turned every annotation into a string,
  so importing `genome.mcp.server` raised `TypeError: issubclass() arg 1 must
  be a class`. The future import is removed. Verified on mcp 1.2.0, 1.6.0,
  1.7.0, 1.12.2, 1.12.3, 1.13.1, 1.14.0, 1.27.0, 1.30.0, 2.0.0 and 2.3.0.
  Separately, mcp 1.21.0 and older cannot be imported at all with pydantic
  2.14 or newer (they use a pydantic internal that 2.14 removed); with those
  mcp releases, keep pydantic below 2.14.

### Changed

- CI now also runs the MCP server tests on mcp 1.x: 1.2.0 and 1.13.1 (with
  pydantic below 2.14, see above) and the newest 1.x. A default install
  resolves mcp 2.x, so the 1.x path had no CI coverage.

## [1.3.0] - 2026-11-01

### Fixed

- **A cached embedding model now loads with no network calls.** GENOME runs
  offline, but `SentenceTransformer(name)` asked the Hugging Face Hub for
  metadata on every load even when the model was already on disk. With the
  network down, startup failed outright behind an unreachable proxy
  (`ProxyError` after ~76 s) or stalled for ~5 minutes of retries before using
  the cache, so `genome-mcp` looked broken to any MCP client with a startup
  timeout. The local sentence-transformers backend now loads from the cache
  first (`local_files_only=True`) and goes to the network only when the model
  is not on disk yet. Measured on a warm cache: 7 s with the network blocked,
  where it used to fail or take 297 s. Side effect, intended: the model no
  longer silently updates to a newer Hub revision, which would have changed
  the vectors next to already-stored embeddings. To pick up a new revision,
  re-download it (`huggingface-cli download <model>`). Pinned by a test that
  builds the provider in a fresh process with every socket blocked.
- Two REST config tests (`test_firewall_api.py`) loaded the real embedding
  model, and through it the network, to check the trust policy. They now use
  the fake embedder; one of them failed intermittently on a network blip.

### Changed

- The MCP server (`genome-mcp`) now supports mcp 2.x as well as 1.x. The `mcp`
  requirement is widened from `>=1.2,<2` to `>=1.2,<3`. mcp 2.x renamed
  `FastMCP` to `MCPServer`; the server imports whichever the installed SDK
  provides. Tool names, arguments and outputs are unchanged.
- The `sentence-transformers` requirement is widened from `>=2.7,<6.0` to
  `>=2.7,<7.0`, so a fresh install can get 6.x. CI for this release ran the
  full suite on sentence-transformers 6.2.0.
- New `tests/test_mcp_server.py` checks the tools a client actually sees
  (names, argument schemas, required fields) rather than calling the Python
  functions directly.

## [1.2.1] - 2026-09-03

### Fixed

Four findings from an external code review (2026-08-29), each pinned by a test.

- **Journal is now write-ahead and fsync'd.** The journal line was appended
  AFTER the store committed and was flushed but never fsync'd, so a crash or a
  power loss could leave committed mutations with no journal record. The line
  is now made durable (`os.fsync`) before the store mutates, and a mutation
  that fails after its line is durable is cancelled by a reversing line, so
  replay still reproduces the live store. Every append now pays one fsync.
- **Journal lock can no longer be stolen from a slow holder.** The sidecar
  lock broke a "stale" lock after a fixed spin count, so on Linux a holder
  whose critical section outlasted it lost the mutex mid-section and two
  processes appended concurrently. It is now an OS advisory lock (`flock` on
  POSIX, `msvcrt.locking` on Windows) with no timeout; the kernel releases it
  when the holder exits or dies. The `<journal>.lock` sidecar is now permanent.
- **MCP `forget` no longer deletes an unrelated memory.** It deleted the
  nearest neighbour of any query unconditionally. It now refuses below a
  relevance floor (`min_score`, default 0.5) and reports the best candidate.
- **Docker image can write its SQLite volume.** `/data` was not created in the
  image, so Docker created the mount point root-owned and the non-root server
  (uid 1001) could not open the database. The image now creates and owns it.

## [1.2.0] - 2026-08-25

The firewall reaches the HTTP server, which was the one entry point 1.1.0 missed.

1.1.0 shipped provenance tiers and quarantine, and the red team's standing lesson
from that release was that a security control absent from an entry point is not a
control there - the same gap was found and closed once already on `AsyncMemory`,
the path the LangChain and LlamaIndex integrations use. The REST server was the
third entry point: it built its `Memory` with no trust policy and had no field to
declare provenance, so every HTTP write was untagged, nothing could ever be
quarantined, and the firewall was unreachable for anyone running GENOME as a
service or through the TypeScript SDK.

### Added

- `POST /v1/memories` accepts `provenance` (`system`, `user`, `agent`, `tool`,
  `web`). An unknown source is a 400 naming the valid ones, not a 500. Putting a
  tag in `metadata` still does not work - the facade strips a forged
  `_provenance`, so this field is the only way to declare an origin.
- `POST /v1/search/quarantined` returns what the trust policy is holding out of
  normal recall. Quarantine that cannot be inspected is indistinguishable from
  data loss; this is how an operator sees what is being withheld and decides
  whether to re-ingest any of it at a higher trust. Empty when no policy is
  configured, and scope-enforced like every other read.
- `GENOME_RECALL_MIN_TRUST` arms the firewall for a deployment (an integer tier,
  0=web through 4=system). Off by default, because turning quarantine on changes
  what search returns for an existing deployment. A malformed value fails at
  startup rather than leaving the firewall silently disarmed.

### TypeScript SDK 1.1.0

- `add({ provenance })` and `searchQuarantined()` mirror the two endpoints above,
  with a `Provenance` union type so a typo is a compile error rather than a 400.

## [1.1.0] - 2026-08-25

Security-hardening release. Every feature below was put through an adversarial
code review, an executable red team (attack scripts that actually ran), a
re-attack pass aimed at the fixes themselves, and a final hostile pass told to
assume nothing had been fixed. Every confirmed exploit is fixed and pinned by a
regression test that reproduces the original attack. See
`tests/test_bshr_fixes.py`.

### Added

- **Memory firewall** (`genome.firewall`, exported from `genome`): provenance-tagged
  writes with trust tiers, recall quarantine for low-trust origins, and origin-bound
  authority - a lower-trust source can never UPDATE/DELETE a higher-trust memory
  through conflict resolution, even when the resolver LLM is fooled into asking for
  it. Quarantine is enforced on **every** read path (dense/hybrid/graph search,
  `list_all`, `related`, `memories_mentioning`) and low-trust content cannot be
  laundered into a trusted record via `synthesize()` or auto-consolidation: a hybrid
  inherits the **minimum** trust of its parents.
- **Explainable recall** (`genome.explain.explain_search`): per-candidate dense
  score, BM25 rank, fused score, and the exact exclusion reason. Deterministic,
  cache-bypassing, never touches access statistics.
- **Journal + deterministic replay** (`genome.journal`): record every store
  mutation, reproduce the store provably (`verify_journal`), roll back
  (`until_seq`), or branch into different storage. Journals sit after
  extraction, so replay is deterministic even with an LLM extractor. Each line
  commits to its predecessor with a hash, so `verify_journal_integrity` detects a
  removed or edited line even when the deletion cancels out in final state.
- **Keyed (tamper-proof) journals**: `Journal(path, key=...)` /
  `Memory(journal=path, journal_key=...)` makes the line chain an HMAC instead of a
  bare hash. Unkeyed, the chain is tamper-*evident* - it catches removed/edited lines
  but an attacker with write access can recompute the whole chain, since SHA-256
  needs no secret. Keyed, they cannot forge it at all. Verification with the wrong
  key, or no key, fails closed rather than degrading silently.
- **Multi-agent belief attribution**: `record_fact(..., believed_by=...)` with
  believer-aware invalidation (agents never clobber each other's beliefs),
  `facts_believed_by`, and `belief_conflicts` for surfacing disagreements.
- **Neutral benchmark harness** (`benchmarks/neutral/`): N memory systems, same
  responder/judge/embedder, pairwise McNemar matrix, full-disclosure block, and
  documented adapter wiring for third-party systems.
- **`AsyncMemory` reaches parity with the sync facade**: `trust_policy`,
  `journal`/`journal_key`, `add(provenance=...)`, and `search_quarantined()`. The
  firewall was previously unreachable from the async path, which is the one the
  LangChain and LlamaIndex integrations use - a security control absent from the
  recommended entry point is not a control.

### Security

Found by the red team, fixed here, each with a regression test:

- Caller-supplied `metadata["_provenance"]` could forge a trust tier; it is now
  stripped and provenance comes only from the validated `provenance=` argument.
- `record_fact` now enforces tenant ownership of both the entity and the source
  memory, and refuses a lower-trust fact that would close a higher-trust one.
- `record_fact` rejects non-finite (`NaN`/`Inf`) confidence and validity times,
  which previously persisted silently and broke downstream serialization.
- An oversized journal record could push the last line outside a fixed tail-read
  window and restart the sequence, producing duplicate `seq` values.
- `AgentMemory.archival_insert` accepts `provenance` (defaulting to `agent`), so an
  agent storing retrieved web content can mark it untrusted.

Found by the later hostile and re-attack passes:

- **`get()` by id bypassed quarantine entirely** - and `add()` hands the caller
  that id, so the quarantine was one call away from being pointless.
- `explain_search`'s report printed the quarantined text it was excluding, which
  defeated the exclusion for anyone reading the explanation.
- **Cross-tenant temporal reads**: `entity_timeline`, `current_facts` and
  `facts_valid_at` had no `agent_id` parameter at all, so an agent-tenanted
  deployment could read another agent's facts.
- **Cross-tenant cache collision**: `ResponseCache` joined key parts with a raw
  `|`, so `("a|b", "c")` and `("a", "b|c")` hashed identically and one tenant was
  served another's cached search results without ever reaching a scope check.
  Keys are now JSON-encoded, which also keeps `None` distinct from `"None"`.
- **`consolidate()` spliced tenants together**: it paired adjacent low-fitness
  records with no scope check, so an unscoped call merged two tenants' plaintext
  into one hybrid written under a null scope. It now groups by scope and pairs
  only within a group.
- Content containing NUL bytes is rejected: a C-based downstream consumer
  truncates at the NUL, so the text a reviewer sees and the text a tool receives
  could differ. Lone UTF-16 surrogates are rejected too - they crashed the
  tokenizer from `Memory.add`.

### Fixed

- **`genome.__version__` lied.** Releases 1.0.4-1.0.6 self-reported "1.0.3": the
  module string was bumped by hand and forgotten while `pyproject.toml` moved on.
  The version is now derived from installed package metadata, so the module can
  never disagree with the release again, and the smoke test pins the invariant.
  The same test now also pins `server.json` (the MCP registry manifest), which is
  the other place the version is transcribed by hand.
- **A torn journal line killed the recovery path.** `Journal.read()` raised on a
  malformed line, and a torn final line is exactly what a crash mid-append
  produces - so the reader died on the case it exists for. A torn tail is now
  dropped with a warning; an interior malformed line still raises
  `JournalCorruptionError`, because silently skipping one would drop an operation
  from the replay.
- **An emptied journal verified as intact.** `verify_journal_integrity` walked
  zero lines and reported "journal intact: 0 line(s) chained", certifying the
  erased case. With no checkpoint to compare against it now says so instead; with
  `expect_last_seq` truncation was already detected.
- `_SidecarLock` caught only `FileExistsError`, so Windows lock contention
  (`WinError 5`) killed the writer thread and silently dropped journal records.

## [1.0.6] - 2026-08-17

### Fixed

- **The MCP server's first `remember`/`recall` hung forever on Windows.** The
  embedding model (and its torch/sentence-transformers/sklearn/scipy import
  graph) loaded lazily inside the first tool call, which FastMCP executes in a
  worker thread; importing scipy/sklearn in that thread while the event loop
  runs deadlocks on Windows (import-lock deadlock). The server now loads the
  model on the main thread at startup, before the event loop starts. Side
  benefit on every platform: the first tool call answers in milliseconds
  instead of paying the model load. Found by the new `install-canary` CI
  workflow on its first run.

## [1.0.5] - 2026-08-16

### Added

- `server.json` and the `mcp-name` README marker so the MCP server is listed on the
  official MCP Registry (registry.modelcontextprotocol.io).
## [1.0.4] - 2026-08-16

### Fixed

- **`pip install "genome-memory[mcp]"` crashed on import with mcp 2.0.** The `mcp`
  extra was unbounded (`mcp>=1.2`); mcp 2.0.0 removed `mcp.server.fastmcp`, so a
  fresh install resolved 2.0.0 and `genome-mcp` failed at startup with
  `ModuleNotFoundError: No module named 'mcp.server.fastmcp'`. The `mcp` and `all`
  extras now pin `mcp>=1.2,<2`.
## [1.0.3] - 2026-08-03

### Fixed

- **Installable on Python 3.14.** `requires-python` was `>=3.11,<3.14`, so `pip install
  genome-memory` failed with "no matching distribution" on the current Python release
  while the README badge advertised "3.11+". The suite passes on 3.14; the cap was stale.
  Now `>=3.11,<3.15`, and CI covers 3.14.
- **`consolidate()` no longer deletes entity and temporal-fact records.** They were ranked
  by the same access/recency fitness as episodic memories and pruned as low scorers, so
  combining the knowledge graph with consolidation silently destroyed the entity graph and
  all fact history. Entities, entity facts, RAPTOR summaries, and agent core-memory blocks
  are now excluded from pruning; `max_memories` bounds episodic memories, which is the
  growth that needs bounding.
- **Response cache no longer invalidates across tenants.** `ScopeEpochs` incremented a
  global counter on every mutation and folded it into every scoped lookup, so any tenant's
  write invalidated every other tenant's cached queries. Scoped queries now read only their
  own counter; unscoped queries read the global one.
- **`search()` rejects a negative `limit`** instead of silently returning all-but-the-last
  result via Python slice semantics.
- **`add()` raises actionable errors** for a non-string `text`, a non-string `user_id` /
  `agent_id` (an integer ORM primary key is the common case), and non-dict `metadata`.
  These previously surfaced as bare `AttributeError` / `TypeError` from internal lines.
- Install instructions in five shipped code paths and the troubleshooting guide named the
  wrong package (`genome[postgres]`, `genome[fastapi]`); the correct name is
  `genome-memory[...]`.
- TypeScript SDK quickstart returned `503` on every call as written - the server is
  default-deny and the README marked `apiKey` "optional".
- `genome-verify` pointed at `pytest` and `benchmarks/*.py`, neither of which exists in a
  pip install. Now labelled as repo-only.
- Tutorial "Expected output" listed scores no run produces; regenerated from an actual run
  and reframed (the ranking is stable, the decimals are embedder-dependent).

### Added

- CI now covers Windows and macOS in addition to Linux, and Python 3.14.
- Regression tests for every fix above (`tests/memory/test_audit_regressions.py`).
- `CODE_OF_CONDUCT.md` and `SUPPORT.md`.

### Changed

- `docs/api_reference.md` now documents all 18 `Memory()` constructor parameters (it
  covered 6), grouped by concern and marking which are opt-in because they cost LLM calls.
- `benchmarks/RESULTS.md` states plainly that a `Source:` line names the script that
  regenerates a number rather than a file present in a fresh clone (`results/` is
  gitignored and the LoCoMo dataset is CC BY-NC and cannot be redistributed).
- Trademark policy rewritten to state permitted uses, not only prohibitions.
- Removed a stale internal release runbook from the public tree.

## [1.0.2] - 2026-07-17

### Changed
- Lighter core install: `matplotlib` moved to an optional `[viz]` extra (it was only ever used
  for benchmark charts). Core deps are now numpy + sentence-transformers + scikit-learn +
  rank-bm25.
- PEP 561 typing: added `genome/py.typed` so downstream type-checkers see GENOME's type hints.

### Docs
- Honest-framing pass on the benchmark docs: `python -m genome.verify` is now scoped explicitly
  to the cost/speed/offline claims (accuracy parity is a separate `benchmarks/head_to_head.py`
  check); non-significant results are phrased "nominally higher, not significant" (no "lead");
  automated self-checks are no longer described as "independent".
- New "Migrating from Mem0" guide (`docs/migrating_from_mem0.md`) and an honest
  dependency-footprint note in the README.

## [1.0.1] - 2026-07-17

### Added
- **One-command self-verification** (`genome-verify`, `python -m genome.verify`):
  reproduces the core claims locally with no API key - writes memories with all
  outbound sockets blocked and prints a pass/fail receipt (0 network, 0 LLM,
  single-digit-ms writes, retrieval works).
- **Head-to-head reproducer** (`benchmarks/head_to_head.py`): runs GENOME and Mem0
  on the same LoCoMo questions through the same responder/judge/embedder/top-k and
  prints the paired McNemar significance test - reproduce the accuracy-parity claim
  with your own key. Includes an offline `--smoke` plumbing test.
- **README "Run it as an HTTP API"** and **"Prove it yourself"** sections.

### Security
- REST server: the keyless `GENOME_ALLOW_NO_AUTH` opt-in is confined to direct
  loopback peers - it now refuses any request carrying proxy/forwarding headers
  (`X-Forwarded-For`, `X-Real-IP`, `Forwarded`, `Via`, CDN client-IP headers), so a
  same-host reverse proxy can't make a remote client look local.
- REST server: new `GENOME_REQUIRE_SCOPE=1` requires `user_id`/`agent_id` on every
  data operation and disables the global all-tenant reset (multi-tenant isolation).
- `docker-compose.yml`: Postgres published on `127.0.0.1` only; `POSTGRES_PASSWORD`
  and `GENOME_API_KEY` are required (fail-fast), no default weak credentials.

## [1.0.0] - 2026-07-13 - initial public release

First public release at [NORTHTEKDevs/genome](https://github.com/NORTHTEKDevs/genome),
under the Apache License 2.0.

### Added
- **MCP server** (`genome-mcp`, `genome/mcp/server.py`): fully-local persistent agent
  memory over the Model Context Protocol - `remember` / `recall` / `forget` /
  `reset_memories`, no API keys, no network. Install extra: `genome-memory[mcp]`.
- **Cross-encoder reranking** (`genome/memory/rerank.py`, `Memory(reranker=...)`):
  local, free retrieval reranking with RRF fusion against the dense order.
- **Bi-temporal belief-state layer** (`genome/memory/belief.py`): domain-time fact
  ingestion, point-in-time (`as-of`) answering, and the `explain_belief` audit surface.
- Honest benchmark suite and results: LoCoMo + LongMemEval within-harness comparisons
  vs Mem0 (`benchmarks/RESULTS.md`), measured ingest cost, local write-path proof
  (`benchmarks/local_writepath.py`), deployment TCO projection
  (`benchmarks/tco_project.py`), and the TempBelief bi-temporal benchmark.

### Changed
- License: Apache-2.0. Copyright Northtek (FrostByte Digital LLC).
- README rewritten around measured results (accuracy parity with Mem0; ~1,000× lower
  ingest cost; ~10 ms air-gapped local writes; point-in-time capability).

## [Pre-release] - locomo-readiness branch

### Changed
- **Behavior change**: `LLMExtractor` now defaults to `prompt_version="v2"`
  (an 80-line few-shot prompt with explicit fact categories) instead of
  the v1 zero-shot prompt. Existing callers can opt back via
  `LLMExtractor(llm_call, prompt_version="v1")`. This brings extraction
  quality to parity with Mem0/Letta on multi-session benchmarks like
  LoCoMo. Output format (one fact per `- ` line, `NO_FACTS` sentinel)
  is unchanged, so `_parse_facts` callers are unaffected.

### Added
- `FACT_EXTRACTION_PROMPT_V2` constant in `genome.memory.extraction`
  with 5 fact categories (preference / plan / relationship /
  professional / temporal), 5 few-shot examples, pronoun-resolution
  rule, and temporal-cue preservation rule.
- `prompt_version` parameter on `LLMExtractor.__init__`. Accepts `"v1"`
  or `"v2"`, raises `ValueError` otherwise.
- `rank-bm25>=0.2.2` runtime dependency for hybrid retrieval.
- **Hybrid retrieval (BM25 + dense via Reciprocal Rank Fusion)**: pass
  `mode="hybrid"` to `Memory.search()` for keyword-aware re-ranking.
  Cache key includes `mode` so dense / hybrid don't collide.
- `Memory(conflict_skip_unrelated=True)`: opt-in cost-aware variant of
  `resolve_conflicts` that skips the LLM call when the new fact has zero
  non-trivial word overlap with any candidate memory. Saves ~60% of
  conflict-resolution LLM calls on typical conversational benchmarks.
  Wired through `LocomoConfig.conflict_skip_unrelated`.
- `EmbeddingProvider("openai:text-embedding-3-small")` (or `-large`):
  polymorphic on `openai:` prefix; routes to OpenAI's embeddings API
  with exponential-backoff retry on 5xx / rate-limit / timeout errors,
  2048-input chunked batches, and an empty-text guard. Local
  sentence-transformers models remain the default.
- `LocomoConfig` fields: `embed_model`, `auto_extract_entities`,
  `resolve_conflicts`, `conflict_skip_unrelated`, `search_mode`. All are
  read by the default `memory_factory` so the corresponding architectural
  levers actually engage during the benchmark sweep.
- `DEFAULT_CONFIGS` expanded from 4 to 9 configs covering every
  architectural lever individually plus a `genome-full` and
  `genome-full-openai` headline.
- `scripts/locomo_calibrate.py`: 5-conversation x N-config sanity check
  that bails with a clear warning if any config drops below 0.20 mean
  score. Run before the full sweep to avoid wasting LLM budget.

### Fixed
- `SQLiteMemoryStore` now sniffs existing-row dim at `__init__` and
  rejects mismatched-dim writes/queries with a clear error (mirrors
  `PostgresMemoryStore._verify_schema_dim()`). Catches the case where a
  file-based store is reopened with a different `EmbeddingProvider`.
- `ConflictResolver` prompt now wraps memory content in
  `<existing_memories>` / `<new_fact>` data delimiters with delimiter
  scrub. Closes a prompt-injection vector where a memory's content
  could forge a closing tag and inject a fake `DECISION: DELETE` line.
- `Memory._parse_fact_detection`: empty `VALUE: ` lines now produce
  `value=None` and the auto-extract path early-returns instead of
  recording an empty-value fact that would silently pollute the KG.
- `_OpenAIBackend._call_with_retry()`: HTTP 5xx detection now uses
  numeric range comparison (`500 <= status < 600`) instead of substring
  match on the digit "5" (which would have matched 250, 150 etc).
- `PostgresMemoryStore._verify_schema_dim()`: tuple-unpacking instead
  of index access so the verification is robust to psycopg row_factory
  configuration.
- `genome/agent/memory.py` AgentMemory class docstring documents the
  orphaned core-block records that result from reusing one Memory
  across multiple (user_id, session_id) pairs and points at
  `Memory.reset(user_id=..., agent_id=...)` for cleanup.
- `temporal.facts_valid_at()` docstring now explicitly documents the
  SQL:2011 half-open `[valid_from, valid_until)` boundary semantics.
- `benchmarks/mini_locomo/run.py`: deterministic seed at the top of
  `main()` for reproducible embedding quantization and clustering.

### Tested
- 437+ Python tests passing across the matrix (Py 3.11 / 3.12 / 3.13);
  23 TypeScript SDK tests passing; 3 Postgres-skipped without DSN.
- New systematic regression test: `test_every_memory_flag_exposed_on_locomo_config`
  asserts every Memory constructor flag has a corresponding LocomoConfig
  field that the default memory_factory actually reads. Catches the
  silent-lever bug class that has shipped FOUR times already in this
  codebase.
- New regression test: `test_default_config_names_are_unique` -- two
  configs sharing a name silently shadow each other in result JSON.

### Added (R-night-3..6)
- Top-level `genome.*` exports for `ConflictResolver`, `ConflictDecision`,
  `EmbeddingProvider`. Previously required reaching into sub-modules.
- `--yes` / `-y` flag on the LOCOMO CLI to skip the cost-confirmation
  prompt for automated runs. Cost estimate (LLM calls + rough USD) now
  prints before the sweep starts; sweeps over 50k calls require an
  interactive confirmation by default.
- `genome-conflict-resolved-fast` config in `DEFAULT_CONFIGS`: applies
  conflict resolution with the cost-aware fast-path on (skips LLM call
  on zero-overlap facts; saves ~60% of conflict LLM cost).
- HybridScorer: defensive `["__empty__"]` placeholder when a corpus
  document has zero tokens. rank-bm25 raises ZeroDivisionError on an
  all-empty corpus; this guard keeps a single bad record from crashing
  the whole hybrid search.

### Fixed (R-night-3..6)
- Auto-consolidation: per-scope `threading.Lock` + busy-set so two
  concurrent `Memory.add()` calls in the same scope can no longer both
  fire `consolidate()` and double-prune. AsyncMemory + multi-thread
  workloads now serialize the trigger correctly.
- `MemoryRecord` validation rejects whitespace-only content (previously
  only rejected empty strings). Whitespace-only docs produced empty
  BM25 token sets that crashed hybrid search at scale.
- `_OpenAIBackend._call_with_retry`: HTTP 5xx detection now uses
  numeric range `500 <= status < 600` instead of substring `"5"` match
  on `str(status_code)`.

### Fixed (R-night-8..11)
- `Memory.close()` drains in-flight auto-extract LLM calls in addition
  to auto-consolidation. Without this drain, AsyncMemory + concurrent
  `add()` calls racing `close()` could tear down the SQLite connection
  while an LLM response was mid-callback, hitting `OperationalError`
  on the post-LLM `self.related()` / `self.record_fact()` calls.
- `Memory.close()` ALSO drains in-flight explicit `consolidate()`
  calls (third leg of the same race -- a worker thread firing
  `m.consolidate()` while the main thread calls `m.close()` could
  crash mid-prune on a closed connection).
- `HybridScorer` empty-corpus placeholder is now a per-call
  `__bm25_placeholder_<uuid>__` rather than the static string
  `__empty__`. The static placeholder could collide with real document
  content and silently corrupt rankings; the per-call UUID guarantees
  uniqueness.
- `ConflictResolver._has_any_overlap` stopwords list now includes
  `"user"` -- genome-extracted facts canonically start with "user X",
  so `"user"` was a chronic false-overlap that defeated the cost-aware
  fast-path.
- `ConflictResolver.decide_with_skip()` is now an opt-in API; the
  existing `decide()` always calls the LLM. This preserves the
  default-safe semantics callers expect.
- Memory's `close_drain_timeout_seconds` constructor parameter
  (default 30s, generous for slow LLM round-trips) makes the drain
  budget tunable. Previously the 5-second hardcoded budget could
  truncate slow-LLM auto-extract / explicit-consolidate completions.

### Fixed (R-night-12)
- **Lost-update race in `MemoryStore.update()`** (both SQLite and
  Postgres backends). Previously `update()` called `self.get()` for
  the current record OUTSIDE the write lock, then took the lock to
  issue the UPDATE statement. Two concurrent partial-patch updates
  against the same record (one patching `content`, one patching
  `metadata`) would each read the same `current` snapshot, then the
  second to commit would silently overwrite the first thread's patch.
  The entire read-modify-write is now under a single lock acquisition,
  with embedding-shape validation done outside the lock as a cheap
  fail-fast. Regression guard:
  `test_sqlite_update_no_lost_update_under_concurrent_partial_patches`.

### Fixed (R-night-13)
- **Timeline corruption race in `record_fact(invalidate_previous=True)`**.
  Two concurrent record_fact() calls for the same (entity_id, fact_type)
  could each find the same prior fact (valid_until=None), each close
  it, each add a new fact -- leaving TWO simultaneously-valid facts for
  the same slot and breaking the SQL:2011 half-open interval invariant
  current_facts() relies on. Memory now owns a `_fact_mutation_lock`
  acquired around the read-modify-write block in temporal.record_fact()
  (embedding generation stays outside the lock so slow encoders don't
  serialize all callers). Regression guard:
  `test_record_fact_concurrent_no_double_open_facts` (4 concurrent
  writers must collapse to exactly 1 current fact for the slot).

## [1.0.0] - 2026-04-25 - Initial release

Initial private release of the genome memory system.

### Components
- Memory facade (`genome.memory.Memory`) -- multi-tenant memory store with
  add / search / update / delete, scope isolation by `user_id` / `agent_id`.
- Async facade (`genome.memory.AsyncMemory`) -- asyncio-friendly wrapper.
- SQLite store (`genome.memory.sqlite_store`) -- zero-infra default backend.
- Postgres / pgvector store (`genome.memory.postgres_store`) -- production
  backend with HNSW vector index and dimension-mismatch verification.
- Recombination operators (`genome.operators`) -- uniform / frequency /
  single-point crossover, mutation, and parent-filtered retrieval.
- Hierarchical RAPTOR memory tree (`genome.memory.raptor`) -- tiered summaries
  for long-context retrieval.
- Typed memory-to-memory edge graph (`genome.memory.graph`) -- SUPERSEDES,
  CONTRADICTS, DERIVED_FROM, RELATES_TO, CAUSES.
- Temporal entity-fact knowledge graph (`genome.memory.temporal`) -- valid_from
  / valid_until windows, fact invalidation, point-in-time queries.
- Agent runtime (`genome.agent`) -- core (in-prompt) + archival memory with
  Anthropic / OpenAI tool schemas.
- LLM-extracted atomic facts (`genome.memory.extraction`) -- LLM-agnostic
  extraction pipeline.
- Memory consolidation (`genome.memory.consolidation`) -- fitness-based
  pruning with synthesis-before-prune.
- Response cache (`genome.memory.cache`) -- O(1) scope-epoch invalidation,
  thread-safe.
- LangChain + LlamaIndex adapters (`genome.adapters`).
- FastAPI REST server (`genome.server`) -- timing-safe API key, request
  size limit, structured logging, metrics.
- TypeScript SDK (`sdks/typescript/`) -- fetch-based REST client matching
  the Python Memory API.
- LOCOMO eval harness (`genome.evals.locomo`) -- conversation-replay
  evaluation with LLM-as-judge.

### Tests
- 357 tests passing, 3 skipped (Postgres tests skip without `POSTGRES_DSN`).
- ruff lint clean.
