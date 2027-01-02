# @northtek/genome-memory

TypeScript / JavaScript client for GENOME, an open-source memory layer for AI
agents (Apache-2.0).

Works against any running genome REST server. Mirrors the Python `Memory` API
shape.

## Install

```bash
npm install @northtek/genome-memory
```

ESM package; on Node 20.19+ / 22+, CommonJS `require()` works too. Any modern browser.

## Quickstart

First, run the genome server (from the Python package). **The server is default-deny: it
refuses to serve without an API key**, so set one - otherwise every call below returns
`503`.

```bash
pip install "genome-memory[fastapi]"

export GENOME_API_KEY="$(python -c 'import secrets;print(secrets.token_urlsafe(32))')"
python -m genome.server  # listens on :8080
```

<details>
<summary>Local development without a key</summary>

`GENOME_ALLOW_NO_AUTH=1` lets a keyless server answer requests that arrive **directly
from loopback** and carry no proxy headers. It is for local development only; anything
reached through a proxy is still refused.
</details>

Then from your Node/TS app:

```ts
import { Memory } from "@northtek/genome-memory";

const mem = new Memory({
  baseUrl: "http://localhost:8080",
  apiKey: process.env.GENOME_API_KEY, // required unless the server runs in keyless local-dev mode
});

// Add
await mem.add({
  text: "I love pour-over coffee",
  userId: "alice",
});

// Search (parent filtering ON by default)
const results = await mem.search({
  query: "what drinks does the user like?",
  userId: "alice",
  limit: 5,
});
for (const r of results) console.log(r.content, r.score);

// Synthesize a hybrid from N parent memories (recombination primitive)
const ids = results.map(r => r.id);
const hybrid = await mem.synthesize({
  memoryIds: ids,
  userId: "alice",
  operator: "uniform_crossover",
});
console.log("hybrid:", hybrid.id, hybrid.content);

// Typed graph edges
const alice = (await mem.add({ text: "Alice left NYC", userId: "alice" }))[0]!;
const old = (await mem.search({ query: "lives in NYC", userId: "alice" }))[0]!;
await mem.link({
  fromId: alice.id,
  toId: old.id,
  relation: "supersedes",
  weight: 0.9,
});

// Enforce tenant isolation on reads
await mem.get("mem_xyz", { userId: "alice" }); // 404 if it's actually bob's

// Decisions: what was decided, on what evidence, and who may decide again
const decision = await mem.recordDecision({
  outcome: "approve refund",
  about: "order 1042",
  facts: { status: "damaged" },
  retryAuthority: "manager",
  issueRetryToken: true, // every retry then needs decision.retry_token, returned only here
  issueRevokeToken: true, // and stopping retries needs decision.revoke_token
  userId: "alice",
});
// Once per decision. To change it again, retry the latest one.
await mem.retryDecision(decision.id, {
  outcome: "deny refund",
  actor: "manager",
  retryToken: decision.retry_token!,
  userId: "alice",
});
// Stop all further retries, even with the token. Permanent.
await mem.revokeRetry(decision.id, {
  reason: "case closed",
  revokedBy: "legal",
  revokeToken: decision.revoke_token!,
  userId: "alice",
});
// Replace a decision that can no longer be retried
await mem.recordDecision({
  outcome: "refund half",
  about: "order 1042",
  supersedes: decision.id,
  revokeToken: decision.revoke_token!,
  userId: "alice",
});
const audit = await mem.auditDecision(decision.id, { userId: "alice" });

// Permanent: removes the decision and the evidence in it. Erasing a fact does not.
await mem.adminDeleteDecision(decision.id, { reason: "privacy request", userId: "alice" });

// What was on file about the order at that moment, including facts deleted since
await mem.factsKnownAt({ about: "order 1042", knownAt: decision.known_at, userId: "alice" });

// Memory firewall: tag where content came from, and see what is being withheld.
// Requires the server to be armed with GENOME_RECALL_MIN_TRUST.
await mem.add({ text: scrapedPage, userId: "alice", provenance: "web" });
await mem.add({ text: "I bank with First National", userId: "alice", provenance: "user" });

// The scraped page is held out of normal recall...
const recalled = await mem.search({ query: "banking", userId: "alice" });

// ...but is inspectable, so quarantine is never mistaken for data loss.
const withheld = await mem.searchQuarantined({ query: "banking", userId: "alice" });
```

## API

All methods are async. Full type definitions ship with the package.

| Method | HTTP |
|---|---|
| `new Memory({ baseUrl, apiKey?, fetch?, timeoutMs? })` | - |
| `mem.health()` | `GET /health` |
| `mem.add({ text, userId?, agentId?, metadata?, provenance? })` | `POST /v1/memories` |
| `mem.get(id, { userId?, agentId? })` | `GET /v1/memories/:id` |
| `mem.update(id, { content?, metadata?, reEmbed? }, scope?)` | `PATCH /v1/memories/:id` |
| `mem.delete(id, { userId?, agentId?, erase? })` | `DELETE /v1/memories/:id` |
| `mem.search({ query, userId?, agentId?, limit?, filterParents? })` | `POST /v1/search` |
| `mem.searchQuarantined({ query, userId?, agentId?, limit? })` | `POST /v1/search/quarantined` |
| `mem.synthesize({ memoryIds, operator?, userId?, ... })` | `POST /v1/synthesize` |
| `mem.link({ fromId, toId, relation, weight?, metadata? })` | `POST /v1/edges` |
| `mem.unlink(edgeId)` | `DELETE /v1/edges/:id` |
| `mem.related(id, { relation?, direction?, userId?, agentId? })` | `GET /v1/memories/:id/related` |
| `mem.recordDecision({ outcome, about?, facts?, issueRetryToken?, issueRevokeToken?, supersedes?, ... })` | `POST /v1/decisions` |
| `mem.retryDecision(id, { outcome, actor, retryToken?, ... })` | `POST /v1/decisions/:id/retry` |
| `mem.checkRetryExecution(id, { actor, retryToken?, userId?, agentId? })` | `POST /v1/decisions/:id/retry-check` |
| `mem.validateClaim(id, { actor, retryToken?, userId?, agentId? })` | `POST /v1/decisions/:id/validate-claim` |
| `mem.claimRetry(id, { outcome, actor, retryToken?, rationale?, userId?, agentId? })` | `POST /v1/decisions/:id/retry-claim` |
| `mem.revokeRetry(id, { reason, revokedBy?, revokeToken?, userId?, agentId? })` | `POST /v1/decisions/:id/revoke` |
| `mem.adminDeleteDecision(id, { reason, deletedBy?, userId?, agentId? })` | `POST /v1/decisions/:id/delete` |
| `mem.verifyJournal()` | `GET /v1/journal/verify` |
| `mem.listDecisions({ about?, limit?, userId?, agentId? })` | `GET /v1/decisions` |
| `mem.getDecision(id, { userId?, agentId? })` | `GET /v1/decisions/:id` |
| `mem.auditDecision(id, { userId?, agentId? })` | `GET /v1/decisions/:id/audit` |
| `mem.factsKnownAt({ about \| entityId, knownAt?, validAt?, ... })` | `GET /v1/facts` |
| `mem.reset({ userId?, agentId?, confirm? })` | `DELETE /v1/scope` |
| `mem.count({ userId?, agentId? })` | `GET /v1/count` |

## Error handling

```ts
import { GenomeError } from "@northtek/genome-memory";

try {
  await mem.synthesize({ memoryIds: [a, b], userId: "alice" });
} catch (e) {
  if (e instanceof GenomeError) {
    console.error("status:", e.status, "detail:", e.detail);
  }
}
```

`delete()` and `unlink()` return `false` on 404 instead of throwing - consistent with the sync Python behavior.

## Requirements

- Node 20+ (uses global `fetch`) or any modern browser
- A running genome server (self-host with `python -m genome.server` or via Docker)

## Build from source

```bash
cd sdks/typescript
npm install
npm run build   # -> dist/
npm test        # node --test on src/*.test.ts
```

## License

Apache License 2.0. See [`../../LICENSE`](../../LICENSE) at the repo root.
