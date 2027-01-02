# GENOME

**Open memory for AI agents. Same answer accuracy as Mem0 - but ~1,000× cheaper to store, runs fully offline, and keeps an auditable record.**

[![tests](https://github.com/NORTHTEKDevs/genome/actions/workflows/tests.yml/badge.svg)](https://github.com/NORTHTEKDevs/genome/actions/workflows/tests.yml)
[![install canary](https://github.com/NORTHTEKDevs/genome/actions/workflows/install-canary.yml/badge.svg)](https://github.com/NORTHTEKDevs/genome/actions/workflows/install-canary.yml)
[![PyPI](https://img.shields.io/pypi/v/genome-memory)](https://pypi.org/project/genome-memory/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](./LICENSE)
![Python 3.11-3.14](https://img.shields.io/badge/python-3.11--3.14-blue)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21987934.svg)](https://doi.org/10.5281/zenodo.21987934)

**Papers:** [Do Agents Need an LLM to Remember?](https://doi.org/10.5281/zenodo.21987934) (the core evaluation, 2026) and [What Does Each Memory Feature Buy?](https://doi.org/10.5281/zenodo.22002654) (a measured audit of all five optional features, wins and failures alike, 2026). PDFs in [`papers/`](./papers/); result tables in [`benchmarks/AUDIT-RESULTS.md`](./benchmarks/AUDIT-RESULTS.md).

Most agent-memory tools (like Mem0) call an LLM on **every message** to decide what to
remember. That's the slow, expensive part - and GENOME's bet is that you don't need it.
GENOME just embeds each message locally: no LLM, no API, no network in the write path.

Benchmarked honestly on public datasets (LoCoMo, LongMemEval), GENOME **answers just as
accurately as Mem0** - while storing memories for a tiny fraction of the cost and running
completely offline.

> **Honest up front:** on answer accuracy, GENOME *ties* Mem0 - we do **not** claim to beat
> it there (six independent benchmark configurations confirm parity, none significant in
> either direction). The advantage is cost, speed, offline operation, and a
> temporal/auditable record Mem0 can't produce.

## See it work

![GENOME storing a two-year timeline and answering point-in-time questions](docs/demo.gif)

Every frame is real output from [`examples/demo_timeline.py`](./examples/demo_timeline.py),
captured by [`tools/render_demo_gif.py`](./tools/render_demo_gif.py). Run it yourself,
no API key required:

```bash
python examples/demo_timeline.py
```

The interesting part is step 3. The same question gets three different correct answers
depending on *when* you ask about, because the store keeps when each fact became true
rather than overwriting it:

| Question | Answer |
|---|---|
| What was Priya's city in May 2023? | Boston [Mar 2023 - Jan 2024] |
| What was Priya's city in March 2024? | Seattle [Jan 2024 - Feb 2025] |
| What is Priya's city now? | Austin [Feb 2025 - present] |

The "thinking about maybe moving to Denver, nothing decided" turn is stored but never
becomes an answer: it is a plan, not a durable fact.

## How it works

The write path is deliberately dumb and cheap. All the intelligence happens at read time,
when there is a query to focus it.

```mermaid
flowchart LR
    M["incoming message"] --> E["local embedder<br/>all-MiniLM-L6-v2"]
    E --> S[("local store<br/>SQLite or Postgres")]
    M -. "optional, opt-in" .-> B["belief extraction<br/>(the only LLM call)"]
    B --> K[("bi-temporal<br/>fact log")]

    Q["query"] --> R["exact cosine search<br/>over this tenant's rows"]
    S --> R
    R --> RR["optional cross-encoder<br/>rerank"]
    RR --> A["context for the agent"]
    Q --> PIT["as-of resolution<br/>facts_valid_at(entity, T)"]
    K --> PIT
    PIT --> A

    style E fill:#0A84FF,color:#fff
    style S fill:#1c2530,color:#fff
    style K fill:#1c2530,color:#fff
    style B fill:#3a3a3a,color:#fff
```

Write: embed locally, store. About 10 ms, zero LLM calls, zero network calls. The
embedding is deterministic -- the same text always yields the same vector, with no
sampled extraction step deciding what matters -- so what gets stored is a function
of the input, and replaying a journal reproduces that store exactly. (Ids and
timestamps are stamped per write, so two independent ingests of the same
conversation agree on content and vectors, not on record ids.)

Read: exact cosine search within the tenant's scope (no ANN index to build or update),
with an optional local cross-encoder reranker.

Bi-temporal layer (opt-in): records each fact at its **domain time**, the moment it became
true in the world, not the moment it was ingested. That is what makes point-in-time
questions answerable even when facts arrive out of order.

### Why the record can be re-derived

```mermaid
flowchart TB
    subgraph LLM["LLM-extraction memory"]
        A1["message"] --> A2["LLM decides what matters<br/>(sampled, non-deterministic)"]
        A2 --> A3[("store")]
        A3 --> A4["replaying the same input<br/>can produce a different store"]
    end
    subgraph GEN["GENOME"]
        B1["message"] --> B2["local embedding<br/>(deterministic)"]
        B2 --> B3[("store")]
        B3 --> B4["replaying the same input<br/>reproduces the same store"]
    end
    style A4 fill:#5c1f1f,color:#fff
    style B4 fill:#1f4d33,color:#fff
```

A record that cannot be re-derived is difficult to audit. That property, not accuracy, is
the actual argument for this design.

## Don't believe it? Prove it yourself

The **cost, speed, and offline** claims need no API key - measure them on *your* machine in 60 seconds:

```bash
git clone https://github.com/NORTHTEKDevs/genome && cd genome
pip install -e . && python -m genome.verify
```

The **first** run downloads the local embedding model (~90 MB, one time) before printing
anything, so expect 30-120 seconds of apparent silence on a cold machine. Every run after
that is instant.

It writes memories with your **outbound network physically blocked** and prints a live
pass/fail receipt - 0 network calls, 0 LLM calls, single-digit-ms writes, retrieval that works:

```
  [PASS] Air-gapped write path: wrote 200 memories with every outbound socket blocked -> 0 network attempts, 0 LLM calls
  [PASS] Write latency: 7.1 ms/message  (Mem0's measured write path: ~2,055 ms + 1 LLM call/message)
  [PASS] Retrieval works: top hit score 0.598
```

That receipt covers the cost/speed/offline story only. The **accuracy-parity with Mem0** claim
is a separate, larger check that needs an LLM key - reproduce it head-to-head on the same
questions with your own key via `python benchmarks/head_to_head.py` (one OpenRouter key works;
see [`benchmarks/RESULTS.md`](./benchmarks/RESULTS.md) for the n=90 / n=205 runs, the paired
significance tests, and the published nulls). The full test suite runs in public CI (badge
above). The pitch isn't "trust me" - it's "run it."

## Add persistent memory to your agent in one line (MCP)

GENOME ships a **fully-local MCP server** - cross-session memory for Claude Desktop, Claude
Code, or Cursor with **no API key and no data leaving your machine**:

```bash
pip install "genome-memory[mcp]"
```

```json
{ "mcpServers": { "genome": { "command": "genome-mcp" } } }
```

Or zero-install via uv: `{ "command": "uvx", "args": ["--from", "genome-memory[mcp]", "genome-mcp"] }`

Installed in a virtual environment (as on a Mac, see [Install](#install)), `genome-mcp` is on
PATH only while that environment is active, so a client such as Claude Desktop cannot find it.
Run `genome-mcp --print-config` and paste what it prints instead: the same block with absolute
paths. [Details ↓](#use-it-as-an-mcp-server-fully-local-memory-for-any-agent)

Tools the agent gets: **`remember`**, **`recall`**, **`forget`**, **`reset_memories`**,
**`record_decision`**, **`retry_decision`**, **`revoke_retry`**, **`audit_decision`**,
**`admin_delete_decision`**, **`facts_known_at`**.
Memories persist locally in `~/.genome/memories.db`. [Full MCP details ↓](#use-it-as-an-mcp-server-fully-local-memory-for-any-agent)

## GENOME vs Mem0 at a glance

| | GENOME | Mem0 |
|---|---|---|
| **Answer accuracy** (LoCoMo, LongMemEval) | tied | tied |
| **LLM calls to store one message** | **0** | 1+ |
| **Write speed** | **~10 ms** | ~2,000 ms |
| **Runs offline / air-gapped** | **yes** | no (needs an LLM API) |
| **Ingest cost** (10k-user deployment) | **~$190 / yr** | $159k-$1.6M / yr |
| **"What was true in March?"** (point-in-time) | **yes** | no |
| **Deterministic, auditable memory** | **yes** | no |

Every number is measured within one harness - same responder, judge, embedder, and top-k;
only the memory layer changes - with paired significance tests. Full detail and per-number
provenance: [`benchmarks/RESULTS.md`](./benchmarks/RESULTS.md). Formatted report:
[`benchmarks/GENOME-LoCoMo-Report.pdf`](./benchmarks/GENOME-LoCoMo-Report.pdf).

## Why it's ~1,000× cheaper: it never calls an LLM to remember

Storing one message costs **one LLM call in Mem0, zero in GENOME** (just a local embedding).
That's not a benchmark you can argue with - it's arithmetic, and it holds no matter which
LLM you price it against. At 10,000 users × 50 messages/day (15M messages/month):

| Model Mem0 uses to extract | Mem0's yearly ingest bill | GENOME |
|---|---|---|
| Claude Haiku | $1,601,757 | **$190** |
| gpt-4o-mini | $238,596 | **$190** |
| cheapest hosted model | $159,064 | **$190** |

The gap survives the cheapest model and *grows* in production (Mem0 re-sends stored memories
to the LLM as the store fills). Reproduce: `python benchmarks/tco_project.py` (no API key).

## It runs air-gapped

GENOME's default embedder is local. We proved the write path is genuinely offline by
**blocking all network during writes** - they still succeed:

- **~10 ms/message, 0 network calls, 0 LLM calls** (`python benchmarks/local_writepath.py`)
- Mem0 can't do this - it needs an LLM API call to ingest.

That makes GENOME usable on-prem, in regulated environments, or fully offline. It's a yes/no
capability, not a price point.

## How it works

- **Write:** embed the message locally and store it. No LLM, no network. (~10 ms)
- **Read:** vector search over your memories, with an optional local cross-encoder reranker
  for harder queries.
- **Optional bi-temporal layer:** track how facts change over time and answer "what was true
  at time T" - see below.

## What determinism buys you

Because nothing on the write path interprets your content, GENOME can do things an
LLM-ingest memory system cannot do in principle:

- **Memory firewall** (`genome.firewall`): tag every write with where it came from
  (`user`, `agent`, `tool`, `web`), quarantine low-trust origins from recall, and
  enforce origin-bound authority - web content can never UPDATE or DELETE what your
  user said, even when a prompt-injected conflict resolver asks for it. There is
  also no extraction step for injected content to attack: the write path has no LLM.

  ```python
  from genome import Memory
  from genome.firewall import TrustPolicy

  m = Memory(trust_policy=TrustPolicy(recall_min_trust=1))
  m.add("I live in Anchorage", user_id="u1", provenance="user")
  m.add(scraped_page_text, user_id="u1", provenance="web")   # quarantined
  ```

- **Explainable recall** (`genome.explain`): `explain_search()` reports every
  candidate's dense score, BM25 rank, fused score, and - when it was not returned -
  the exact reason (parent-filtered, quarantined, beyond the limit). Two runs agree,
  so a recall bug can be committed as a regression test instead of a shrug.

- **Journal + replay** (`genome.journal`): record every mutation and provably
  reproduce the store - `verify_journal()` replays the history and compares
  canonical hashes. Replay a prefix to roll back; replay into different storage to
  branch a memory for a what-if run. The journal sits after extraction, so replay
  is deterministic even if you configured an LLM extractor. Each line chains to its
  predecessor, so a removed or edited line is detected even when the change cancels
  out in the final state.

  ```python
  # Tamper-EVIDENT by default. Pass a key (kept outside the journal's directory)
  # to make it tamper-PROOF: an unkeyed chain can be recomputed by anyone with
  # write access, an HMAC chain cannot.
  m = Memory(journal="mem.journal", journal_key=os.environb[b"GENOME_JOURNAL_KEY"])
  ```

- **Multi-agent belief attribution** (`record_fact(..., believed_by="agent-a")`):
  agents sharing a store keep their own belief timelines - agent B disagreeing does
  not clobber agent A's fact - and `belief_conflicts()` surfaces disagreements for
  deliberate resolution instead of silently picking a winner. `explain_belief()`
  names the believer on each value.

- **Knowledge time vs domain time.** `facts_valid_at(entity, T)` answers what was
  true at domain time T using everything known now, including late corrections.
  `facts_known_at(entity, known_at=K)` (or `known_at_seq=N`) answers what the
  store showed at recorded instant K, so a later fact does not rewrite an earlier
  decision's evidence. `record_decision()` stores that evidence immutably;
  `retry_decision()` requires a separate retry-authority grant, as does
  `record_decision(revises=...)`.

- **Deleting keeps history; erasing does not.** `delete(fact_id)` hides a fact from
  every current query, while `facts_known_at` still shows it for the time before. No
  journal is needed. `delete(fact_id, erase=True)` and `reset(user_id=...)` keep
  nothing ([which call does what](./docs/api_reference.md#deleting-and-erasing)).
  **One exception: a decision keeps its own copy of the facts it relied on, even after
  you erase them.** To remove that copy, delete the decision with
  `admin_delete_decision(decision_id, reason=...)`, which is permanent, or `reset` the user.

- **Decisions you can audit.** Consolidation, `forget`, `update` and `delete`
  leave decision records alone, and `decision_audit()` reports the original
  evidence, what has changed since, each agent's account, and every retry. Pass a
  key to sign them; without one, a deliberate rewrite of the database file is not
  detectable. Add a [journal](./docs/api_reference.md#checking-the-journal) and the audit
  also says when a record was deleted from the file. `reset(user_id=...)` erases a user
  completely, decisions included.
  Agents get the same features [over MCP](#decisions-over-mcp).

  ```python
  m = Memory(storage="mem.db", decision_key=os.environb[b"GENOME_DECISION_KEY"])
  ```

- **Retries that need a secret, not just a name.** `retry_authority="manager"` stops
  mistakes, but anyone can claim to be the manager. A retry token cannot be claimed:

  ```python
  decision = m.record_decision("approve refund", retry_authority="manager",
                               issue_retry_token=True)
  token = decision.retry_token      # returned once; only a hash is stored
  retry = m.retry_decision(decision.id, "deny refund", actor="manager", retry_token=token)
  ```

  Each decision can be retried once, so there is always one current answer. To change it
  again, retry the latest one; a second retry of the first is refused and names it.

- **Retries you can stop.** One call withdraws the permission for a decision and every
  retry of it, for good, even from someone holding the token. The audit shows who
  stopped them, and who tried and was refused:

  ```python
  m.revoke_retry(decision.id, reason="case closed", revoked_by="legal")
  m.decision_audit(decision.id)["refused_retries"]
  ```

  Record with `issue_revoke_token=True` and stopping retries needs a secret of its own.

- **Decisions you can replace.** When a decision can no longer be retried, record the new
  one with `supersedes`. That stops retries of the old one and links the two in both audits:

  ```python
  m.record_decision("refund half", supersedes=decision.id, retry_authority="manager")
  ```

- **A neutral benchmark harness** (`benchmarks/neutral/`): run GENOME, Mem0, and a
  full-context baseline through the same responder, judge, and embedder, with a
  pairwise McNemar matrix and a full-disclosure block. GENOME is one row in the
  table, not the house.

## Install

```bash
pip install genome-memory
```

**On a Mac**, that line can fail three ways: there is no `pip` command (only `pip3`), Homebrew's
Python refuses to install outside a virtual environment (`externally-managed-environment`), and
Homebrew's `python3` can be newer than GENOME supports (3.11-3.14), which pip reports only as
`No matching distribution found`. A virtual environment on Python 3.12 avoids all three:

```bash
python3.12 -m venv .venv && source .venv/bin/activate   # brew install python@3.12 if missing
pip install genome-memory                                # or "genome-memory[mcp]"
```

With uv: `uv venv -p 3.12 && source .venv/bin/activate && uv pip install genome-memory`.

**Intel Macs** need Python 3.11 or 3.12: PyTorch's last Intel Mac release (2.2.2) has no wheels
for 3.13 or newer. There, GENOME installs NumPy 1.x and transformers 4.x, the newest releases
torch 2.2.2 runs with.

The default embedder is local (`sentence-transformers/all-MiniLM-L6-v2`) - no API key,
works offline; the first run downloads the ~90 MB model once. OpenAI embeddings are
optional for higher-dimensional retrieval.

**Dependency footprint, honestly:** the core install is `numpy`, `sentence-transformers`,
`scikit-learn`, and `rank-bm25`. Local embeddings run on PyTorch (pulled in by
sentence-transformers), so it isn't a tiny install - that's the deliberate tradeoff for
offline, zero-cost embedding. Plotting/benchmark-chart deps live in an optional `[viz]`
extra, not the core. Migrating from Mem0? See
**[docs/migrating_from_mem0.md](docs/migrating_from_mem0.md)**.

## Quickstart (fully local, no API key)

```python
from genome import Memory

mem = Memory(storage="genome.db")   # local embedder by default; ":memory:" for ephemeral

# Store a message -- embedded locally, no LLM call, no network
mem.add("Ada met Lin at the robotics summit in Berlin.", user_id="u1")
mem.add("They are collaborating on an open-source planning library.", user_id="u1")

# Retrieve the most relevant memories
for hit in mem.search("Where did Ada meet Lin?", user_id="u1", limit=5):
    print(f"{hit.score:.3f}  {hit.content}")
```

`Memory` mirrors Mem0's API (`add` / `search` / `get` / `delete` / `reset`) - a near
drop-in swap. To use OpenAI embeddings instead (set `OPENAI_API_KEY`):

```python
from genome import Memory, EmbeddingProvider
mem = Memory(storage="genome.db",
             embedding_provider=EmbeddingProvider(model_name="openai:text-embedding-3-small"))
```

## Use it as an MCP server (fully-local memory for any agent)

GENOME ships an MCP server, so any MCP client (Claude Desktop, Claude Code, Cursor, ...) gets
persistent cross-session memory that runs **entirely on the local machine** - no LLM calls,
no API keys, no data leaves the box. Most memory MCPs can't say that.

Install with the `mcp` extra, then add it to your client's config:

```bash
pip install "genome-memory[mcp]"
```

```json
{
  "mcpServers": {
    "genome": { "command": "genome-mcp" }
  }
}
```

That works when `genome-mcp` is on the PATH the client starts servers with. **Installed in a
virtual environment** (which Homebrew's Python requires on a Mac), it is on PATH only while
that environment is active in a terminal, so a client such as Claude Desktop does not find it
and the server never starts. Print a config with absolute paths instead:

```bash
genome-mcp --print-config
```

```json
{
  "mcpServers": {
    "genome": {
      "command": "/Users/you/genome/.venv/bin/python",
      "args": ["-P", "-m", "genome.mcp.server"]
    }
  }
}
```

It names the interpreter GENOME is installed in, so it is right for a venv, pipx, Homebrew or
a system install, on every OS; run under uvx, it prints the `uvx` entry by absolute path
instead. If `GENOME_MCP_DB` is set, the entry carries it as an absolute path. Paste the block
into `~/Library/Application Support/Claude/claude_desktop_config.json` (Claude Desktop:
Settings > Developer > Edit Config) and restart the app.

Tools the agent gets: **`remember`** (store a fact/preference, local + 0 LLM), **`recall`**
(semantic search), **`forget`** (delete the memory matching a query; `erase=true` keeps no
history), **`reset_memories`** (erase everything stored for a user, decisions included), and
[six decision and history tools](#decisions-over-mcp).
Memories persist in `~/.genome/memories.db` (override with the
`GENOME_MCP_DB` env var). Run standalone with `genome-mcp` or `python -m genome.mcp.server`.

### Decisions over MCP

| Tool | What it does |
|---|---|
| `record_decision(outcome, about, facts, rationale, decided_by, retry_authority, issue_retry_token, issue_revoke_token, supersedes, revoke_token)` | Save a decision and the facts behind it. Only `outcome` is required. Returns a `decision_id`, and any token asked for. `supersedes` names an earlier decision this one replaces. |
| `retry_decision(decision_id, outcome, actor, facts, rationale, retry_token)` | Decide again, once per decision. Only the decision's `retry_authority` may, with its token if it has one; the original is kept. |
| `revoke_retry(decision_id, reason, revoked_by, revoke_token)` | Permanently stop retries of a decision and of every retry of it. |
| `audit_decision(about)` | Find decisions: every one about something, newest first, with its id and who may retry it. |
| `audit_decision(decision_id)` | Explain one: a plain-language `summary`, then a JSON report with the original evidence, what has changed since, who disagrees, every retry, and any that were stopped or refused. Works for a deleted decision too. |
| `admin_delete_decision(decision_id, reason, deleted_by)` | **Permanently delete** one decision and the evidence in it. A signed note of who and why stays. |
| `facts_known_at(about, known_at)` | The facts on file about something, now or at a past date, including ones forgotten since. |

```text
record_decision(outcome="approve refund", about="order 1042", facts={"status": "damaged"},
                decided_by="support-bot", retry_authority="manager")
retry_decision(decision_id="dec_...", outcome="deny refund", actor="manager",
               facts={"status": "used"})
revoke_retry(decision_id="dec_...", reason="case closed", revoked_by="legal")
audit_decision(about="order 1042")
audit_decision(decision_id="dec_...")
facts_known_at(about="order 1042", known_at="2026-12-01")
```

#### Using decisions with an AI agent

The server explains this flow to the agent when it connects, so you can ask in your own words:

1. **"What have we decided about order 1042?"** The agent calls `audit_decision(about=...)`. In
   clients that show MCP prompts, `review_decisions` asks for the same thing in one step.
2. **"Approve the refund, and record why. Only Dana may change it."** It calls
   `record_decision` with `retry_authority="Dana"`. Name that person now: it cannot be added
   later. With neither a `retry_authority` nor `issue_retry_token`, the decision is final;
   with only the token, whoever holds it may retry. The reply gives the `decision_id`.
3. **"Why did we do that?"** `audit_decision(decision_id=...)` starts with a `summary`: what was
   decided, by whom and when, what has changed since, and who may still change it.
4. **"Dana wants to deny it instead."** `retry_decision` records a new decision and keeps the
   first one. Each decision can be retried once; to change it again, retry the latest. A
   refused retry says who may do it, and what to do instead.
5. **"Case closed, no more changes."** `revoke_retry` is permanent, for that decision and every
   retry of it. Nobody can undo it.
6. **"We have to decide that one again after all."** `record_decision(supersedes=...)` makes a
   new decision that replaces it, and both audits show the link.
7. **"A customer wants their data gone."** `forget(erase=true)` removes a fact but **not** the
   copies inside decisions; the reply names the decisions that still have one.
   `admin_delete_decision` removes a decision for good, and `reset_memories` everything.

Use the same subject name each time ("order 1042", capital letters do not matter). If you asked
for a `retry_token` or `revoke_token`, save it yourself: it is shown once and cannot be
recovered. A token pasted into a decision's text is replaced by a placeholder.

Each tool also takes `user_id` and never sees another user's decisions. `recall` shows the
`decision_id` of any decision it finds, what it is about, and who may retry it. `forget` will not delete a decision;
`reset_memories` erases a user completely. The names in `actor` and `user_id` are taken at
the client's word, so these checks guard against mistakes, not against a hostile client. For
retries, `issue_retry_token=true` closes that gap: the token appears once in the reply, so
keep it away from agents that should not retry. Any client of the server can call
`revoke_retry`, which cannot be undone, unless the decision was recorded with
`issue_revoke_token=true`. Any client can also call `admin_delete_decision`, which has no
token, so remove that tool in your client if an agent should not have it.

Set `GENOME_DECISION_KEY` to sign decisions. Set `GENOME_JOURNAL` to a file path, and
`GENOME_JOURNAL_KEY`, and every audit also checks the database against a record of all
changes and warns if anything was altered or deleted behind GENOME's back. Start the journal
with a new database; one added later cannot vouch for what was already there.

### Retry integrity gate and pre-execution claims

When a keyed journal is configured (`Memory(journal=..., journal_key=...)`, or `GENOME_JOURNAL`
and `GENOME_JOURNAL_KEY` on the MCP/HTTP servers), retries are gated by default
(`retry_integrity="auto"`): if journal verification fails or is inconclusive, `retry_decision`
and `record_decision(revises=...)` refuse with `RetryAuthorityError(reason="journal_integrity_failed")`
and save the refusal for `decision_audit`. Set `retry_integrity="require"` (or
`GENOME_RETRY_INTEGRITY=require`) to refuse retries even if the journal or key is omitted,
or `"warn"` to keep warning-only behavior. Only the operator can set this policy.

Before taking an external action on a retry, use `check_retry_execution` (read-only),
`claim_retry` (atomic verify-and-record, always strict), and `validate_claim` (read-only
execution-time check for an already-claimed retry). All three are available in Python
(sync/async), MCP, HTTP (`POST /v1/decisions/{id}/retry-check`, `/retry-claim`, and
`/validate-claim`), and the TypeScript SDK. `claim_retry` verifies retry authority, the
keyed journal, and any configured external checkpoint inside the same write transaction
that records the retry, so only one concurrent caller succeeds.

To detect rolling back both the database file and the journal tail together, configure an
optional external checkpoint store via `Memory(..., journal_checkpoint=...)` (a
`FileCheckpointStore` path outside the store's trust boundary, `CallbackCheckpointStore`,
or a custom `JournalCheckpointStore`) or `GENOME_JOURNAL_CHECKPOINT` on the MCP/HTTP
servers. Every journal append publishes `(seq, line_hash)` externally before the inner DB
write commits, and strict checks verify that the saved entry is still present in journal
history (failing closed with `checkpoint_missing`, `checkpoint_mismatch`, or
`checkpoint_unreachable`). See `examples/retry_integrity_cases.py` for a runnable demo.

Honest limits:

- Treat a claimed retry as provisional until `validate_claim` succeeds right before acting.
  Pass the claimed decision `id` as an idempotency key to prevent duplicate execution — an
  idempotency key does **not** detect a revocation between claim and execution, and a
  revocation can still land in the window between `validate_claim` returning and the
  external system executing the call.
- Without an external checkpoint configured, rolling back both the database file and the tail
  of the journal together cannot be detected. When using `FileCheckpointStore`, the file must
  live outside the database/journal trust boundary.
- If a process crashes or the external checkpoint store is unreachable after local journal
  fsync and before the DB write commits, the local journal is one line ahead of the DB and
  strict checks fail closed until repaired.
- The journal check covers the whole store, so a mismatch in any tenant blocks retries for all
  tenants until repaired.
- `retry_integrity="auto"` cannot tell that a store previously had a journal if reopened without
  `journal=...`; use `"require"` when the gate is mandatory.
- SQLite's `exclusive()` blocks all other database writers; Postgres's advisory lock excludes
  other `exclusive()` blocks, not plain writes.

## Run it as an HTTP API

Prefer HTTP? GENOME ships a FastAPI server that mirrors the library 1:1 (`add` / `search` /
`get` / `update` / `delete` / `reset` / `synthesize`), with an auto-generated OpenAPI spec at
`/docs`.

```bash
pip install "genome-memory[fastapi]"
```

**Try it locally** (keyless, loopback only - one flag makes the "no auth" intent explicit):

```bash
GENOME_ALLOW_NO_AUTH=1 python -m genome.server        # serves on 127.0.0.1:8080
```

```bash
curl -X POST localhost:8080/v1/memories \
  -H 'Content-Type: application/json' \
  -d '{"text": "Ada met Lin at the robotics summit in Berlin.", "user_id": "u1"}'

curl -X POST localhost:8080/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "Where did Ada meet Lin?", "user_id": "u1", "limit": 5}'
```

Decisions and fact history work as they do [over MCP](#decisions-over-mcp):

```bash
curl -X POST localhost:8080/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{"outcome": "approve refund", "about": "order 1042", "facts": {"status": "damaged"},
       "retry_authority": "manager", "issue_retry_token": true, "user_id": "u1"}'

curl -X POST localhost:8080/v1/decisions/DECISION_ID/retry \
  -H 'Content-Type: application/json' \
  -d '{"outcome": "deny refund", "actor": "manager", "retry_token": "grt_...", "user_id": "u1"}'

curl 'localhost:8080/v1/decisions/DECISION_ID/audit?user_id=u1'
curl localhost:8080/v1/journal/verify
curl 'localhost:8080/v1/facts?about=order+1042&known_at=1796083200&user_id=u1'
```

**Safe by default.** The server refuses to serve unauthenticated unless you opt in as
above, and it will not bind a non-loopback interface without a key. To expose it, set an
API key (sent as `X-API-Key`) - required to bind beyond localhost:

```bash
GENOME_API_KEY=$(openssl rand -hex 32) GENOME_HOST=0.0.0.0 python -m genome.server
# then add:  -H "X-API-Key: $GENOME_API_KEY"  to every request
```

For multi-tenant deployments, set `GENOME_REQUIRE_SCOPE=1` to require `user_id`/`agent_id` on
every call and disable the global reset. Docker: `docker-compose up` (needs `GENOME_API_KEY`
and `POSTGRES_PASSWORD`; Postgres is published on loopback only). Full guide, including the
Postgres backend and every env var: [`docs/tutorial_quickstart.md`](./docs/tutorial_quickstart.md).

### TypeScript / JavaScript client

[`@northtek/genome-memory`](https://www.npmjs.com/package/@northtek/genome-memory) mirrors the
Python `Memory` API shape against this server (ESM, Node 20+ or browser):

```bash
npm install @northtek/genome-memory
```

```ts
import { Memory } from "@northtek/genome-memory";

const mem = new Memory({ baseUrl: "http://localhost:8080" });
await mem.add({ text: "Ada met Lin in Berlin.", userId: "u1" });
const hits = await mem.search({ query: "Where did Ada meet Lin?", userId: "u1" });
```

Full client docs: [`sdks/typescript/README.md`](./sdks/typescript/README.md).

## The honest results

Same responder + judge + embedder for every system; only the memory layer changes.

| What we measured | Result | Verdict |
|---|---|---|
| Answer accuracy, in-window (LoCoMo) | GENOME 0.851 vs Mem0 0.855 (p > 0.23) | **Tied** |
| Answer accuracy, harder bench (LongMemEval, n=90 & n=205) | directionally ahead, not significant (p = 0.14-0.19) | **Tied** |
| Accuracy when history overflows the context window | **+0.409** at 80× less context (p = 8e-10) | **Win** |
| Cost to store a message | 0 LLM calls vs 1+; **837-8,433× cheaper** | **Win** |
| Write path | **~10 ms, air-gapped**, 0 network calls | **Win** |
| Point-in-time ("what was true at T") | belief-state **0.870** vs Mem0 0.676 (synthetic data) | **Win, with caveat** |
| Retrieval hit-rate with reranking | improves hit@10 (up to 0.943); local + free | **Win** |

### What we tested that *didn't* help (so you don't have to)

We publish our nulls - it's how you know the wins are real:
- **Synthesis / consolidation:** accuracy-neutral at equal token budget (p = 0.86).
- **Hybrid (BM25 + dense) and graph retrieval:** hybrid underperformed plain dense on LoCoMo;
  graph was not validated here.
- **Reranking's accuracy gain is embedder-dependent:** it reliably improves *retrieval
  hit-rate*, but its effect on final *answer accuracy* depends on the embedder - treat it as a
  retrieval-quality tool, not a guaranteed accuracy win.

## Bi-temporal memory: "what was true at time T"

GENOME can track how facts change over time and answer point-in-time questions - something
overwrite-based memory structurally can't do (it only keeps the latest value):

```python
from genome.memory.belief import ingest_belief_turn, answer_belief_context

mem = Memory(storage="genome.db", llm_call=my_llm_fn)

# facts land at their DOMAIN time (parsed from the text), not wall-clock ingest time
ingest_belief_turn(mem, "In March 2024, Jordan moved to Seattle.", session_time=t0, user_id="u")
ingest_belief_turn(mem, "Jordan just moved to Austin.", session_time=t2, user_id="u")

answer_belief_context(mem, "Where does Jordan live now?", user_id="u")            # -> Austin
answer_belief_context(mem, "Where did Jordan live in early 2024?", user_id="u")   # -> Seattle
answer_belief_context(mem, "List every city Jordan has lived in.", user_id="u")   # -> Seattle; Austin
```

`facts_valid_at` answers domain time with current knowledge. `facts_known_at` answers what the store showed at a recorded instant or journal sequence, which is the view a past decision actually used.

Upgrading a store that recorded late facts with 1.3.3 or earlier? Run `genome-repair memories.db`
to see any overlapping fact windows, then add `--apply` to fix them
([details](./docs/api_reference.md#repairing-old-timelines)).

On the TempBelief benchmark it answers as-of queries at **0.870** vs Mem0's 0.676, with the
knowledge graph audited at 0.97 precision / 0.96 recall. **Caveat:** TempBelief is synthetic
text with explicit dates; the edge shrinks on natural speech. Real capability, bounded proof.

## Optional features

Opt-in; the default path stays LLM-free and local at ingest.

```python
mem = Memory(
    storage="genome.db",
    llm_call=my_llm_fn,             # LLM-based fact extraction on add()
    resolve_conflicts=True,         # ADD/UPDATE/DELETE vs existing memories
    auto_extract_entities=True,     # entity graph for graph retrieval
    auto_consolidate_threshold=200, # summarize-or-prune when a scope grows past N
)
mem.search("...", user_id="u1", mode="hybrid")   # modes: "dense" (default), "hybrid", "graph"
```

Reranking (local, free, no API):

```python
from genome.memory.rerank import CrossEncoderReranker
mem = Memory(storage="genome.db", reranker=CrossEncoderReranker())   # lazy-loaded
mem.search("Where did the user go on vacation?", user_id="u1", limit=5)  # reranked
```

## Reproduce the benchmarks

The LoCoMo and LongMemEval datasets are **not bundled** (they carry their own licenses - 
LoCoMo is CC BY-NC 4.0). See [`benchmarks/data/README.md`](./benchmarks/data/README.md) to
download them. The first two lines need no dataset and no API keys:

```bash
python benchmarks/local_writepath.py        # local write path: ~10ms/msg, 0 network
python benchmarks/tco_project.py            # deployment cost projection
python benchmarks/verdict.py                # in-window accuracy + McNemar
python benchmarks/haystack_report.py        # overflow / context-window crossover
python benchmarks/ingest_cost.py --n 80     # measured ingestion cost vs Mem0
python benchmarks/lme_qa.py --n 90          # LongMemEval head-to-head vs Mem0
python benchmarks/tempbelief_run.py --convs 6   # bi-temporal point-in-time vs baselines
```

## Support and commercial tier

Bugs and questions: [issues](https://github.com/NORTHTEKDevs/genome/issues) and
[discussions](https://github.com/NORTHTEKDevs/genome/discussions). Community support is
best-effort - see [SUPPORT.md](./SUPPORT.md).

**GENOME Enterprise** is a separate commercial product for regulated and on-premise buyers
who have to answer to an auditor for what an AI system knew and when: a tamper-evident
hash-chained audit record, point-in-time reconstruction, compliance reports, retention with
erasure proofs, RBAC and SSO. Self-hosted and licensed per deployment - there is no hosted
version, deliberately, because the value is that your data never leaves. That tier is what
funds this one. Evaluating it, or want commercial support on the open core?
**info@northtek.io**

## License

**Apache License 2.0** - see [LICENSE](./LICENSE) and [NOTICE](./NOTICE).

GENOME is free and open source: read it, modify it, self-host it, and embed it in your own
applications - commercial use included - under the terms of Apache 2.0. There is no
"open core bait and switch" planned: the core stays Apache-2.0.

The Apache-2.0 grant covers the code, not the name - see
[TRADEMARKS.md](./TRADEMARKS.md), which leads with what you may do without asking.
Questions: info@northtek.io.

Copyright 2026 Northtek (FrostByte Digital LLC).
mcp-name: io.github.NORTHTEKDevs/genome
