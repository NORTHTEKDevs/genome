/*
 * Copyright 2026 Northtek (FrostByte Digital LLC)
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * genome TypeScript SDK
 *
 * REST client for a genome server. Mirrors the Python `Memory` API shape.
 *
 * @example
 * ```ts
 * import { Memory } from "@northtek/genome-memory";
 *
 * const mem = new Memory({ baseUrl: "http://localhost:8080" });
 * await mem.add({ text: "I love pour-over coffee", userId: "alice" });
 * const results = await mem.search({
 *   query: "what drinks does the user like?",
 *   userId: "alice",
 *   limit: 5,
 * });
 * for (const r of results) console.log(r.content, r.score);
 * ```
 */

// ---------- types ----------

export interface MemoryRecord {
  id: string;
  content: string;
  user_id: string | null;
  agent_id: string | null;
  created_at: number;
  accessed_at: number;
  access_count: number;
  parents: string[];
  operator: string | null;
  metadata: Record<string, unknown>;
}

export interface SearchHit {
  id: string;
  content: string;
  score: number;
  metadata: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  memory_count: number;
  cache_hits: number;
  cache_misses: number;
  cache_hit_rate: number;
  version: string;
}

export interface MemoryEdge {
  edge_id: string;
  from: string;
  to: string;
  relation: string;
}

// ---------- client options ----------

export interface MemoryOptions {
  /** Genome server base URL (e.g. "http://localhost:8080"). */
  baseUrl: string;
  /** Optional X-API-Key value (set on server via GENOME_API_KEY). */
  apiKey?: string;
  /** Optional fetch implementation (defaults to globalThis.fetch). */
  fetch?: typeof fetch;
  /** Timeout per request, ms (default 30s). */
  timeoutMs?: number;
}

// ---------- request types ----------

/** Where content came from, highest trust to lowest. */
export type Provenance = "system" | "user" | "agent" | "tool" | "web";

export interface AddRequest {
  text: string;
  userId?: string;
  agentId?: string;
  metadata?: Record<string, unknown>;
  /**
   * Origin of this content. Optional; untagged writes behave as before.
   * Tagging is what lets the server's trust policy hold low-trust origins out
   * of recall and refuse a lower-trust source superseding a higher-trust
   * memory. Putting it in `metadata` does not work: the server strips a forged
   * `_provenance` key, so this field is the only way to declare it.
   */
  provenance?: Provenance;
}

export interface SearchRequest {
  query: string;
  userId?: string;
  agentId?: string;
  limit?: number;
  filterParents?: boolean;
}

export interface UpdateRequest {
  content?: string;
  metadata?: Record<string, unknown>;
  reEmbed?: boolean;
}

export interface SynthesizeRequest {
  memoryIds: string[];
  operator?: string;
  userId?: string;
  agentId?: string;
  content?: string;
  metadata?: Record<string, unknown>;
}

export interface LinkRequest {
  fromId: string;
  toId: string;
  relation: string;
  weight?: number;
  metadata?: Record<string, unknown>;
}

// ---------- decisions and fact history ----------

export interface Scope {
  userId?: string;
  agentId?: string;
}

export interface RecordDecisionRequest extends Scope {
  outcome: string;
  /** The person, company or thing decided on. Needed when `facts` are given. */
  about?: string;
  /** Facts relied on, e.g. `{ status: "damaged" }`. Also remembered as true now. */
  facts?: Record<string, string | number | boolean>;
  rationale?: string;
  decidedBy?: string;
  /** The only name allowed to retry. Cannot be added later. */
  retryAuthority?: string;
  /** Also require a secret for every retry; it is returned once, as `retry_token`. */
  issueRetryToken?: boolean;
  /** Require a second secret to revoke or replace it; returned once, as `revoke_token`. */
  issueRevokeToken?: boolean;
  /**
   * An earlier decision this one replaces, for when that one cannot be retried.
   * Permanently ends retries of it and of every decision linked to it.
   */
  supersedes?: string;
  /** With `supersedes`: the old decision's `revoke_token`, if it was recorded with one. */
  revokeToken?: string;
}

export interface RetryDecisionRequest extends Scope {
  outcome: string;
  actor: string;
  /** The secret issued with the original decision, if there was one. */
  retryToken?: string;
  facts?: Record<string, string | number | boolean>;
  rationale?: string;
}

export interface RetryExecutionCheckRequest extends Scope {
  actor: string;
  /** The secret issued with the original decision, if there was one. */
  retryToken?: string;
}

export interface RetryExecutionCheck {
  allowed: boolean;
  reason: string | null;
  journal_status: string | null;
  journal_keyed: boolean | null;
  checkpoint_status: string | null;
  hint: string | null;
}

export type ValidateClaimRequest = RetryExecutionCheckRequest;

export interface ValidateClaimResult {
  valid: boolean;
  reason: string | null;
  decision_id: string;
  revises: string | null;
  journal_status: string | null;
  journal_keyed: boolean | null;
  checkpoint_status: string | null;
  hint: string | null;
}

export interface ClaimRetryRequest extends RetryExecutionCheckRequest {
  outcome: string;
  rationale?: string;
}

export interface RevokeRetryRequest extends Scope {
  reason: string;
  /** Recorded as given; the server does not check it. */
  revokedBy?: string;
  /** Needed when the first decision was recorded with `issueRevokeToken`. */
  revokeToken?: string;
}

export interface AdminDeleteDecisionRequest extends Scope {
  reason: string;
  /** Recorded as given; the server does not check it. */
  deletedBy?: string;
}

/** The note left in place of a deleted decision. */
export interface DecisionDeletion {
  id: string;
  decision_id: string;
  reason: string;
  deleted_by: string | null;
  deleted_at: number;
}

/** Whether the server's store still matches its journal, for every tenant. */
export interface JournalCheck {
  status: "verified" | "failed" | "inconclusive" | "not_configured";
  detail: string;
  /** Records in the journal but not in the store, different there, or only there. */
  missing: number;
  changed: number;
  unexpected: number;
  checkpoint_status?: string;
}

/** The withdrawal of retry permission for a decision and every retry of it. */
export interface RetryRevocation {
  id: string;
  /** The chain's first decision, whichever one was named in the call. */
  decision_id: string;
  reason: string;
  revoked_by: string | null;
  revoked_at: number;
}

/** One fact as it stood when a decision was recorded. Times are Unix seconds. */
export interface DecisionEvidence {
  fact_id: string;
  fact_type: string;
  value: string;
  valid_from: number;
  valid_until: number | null;
  believed_by: string | null;
  source_memory_id: string | null;
  confidence: number;
}

export interface Decision {
  id: string;
  outcome: string;
  decided_at: number;
  decided_by: string | null;
  retry_authority: string | null;
  requires_retry_token: boolean;
  requires_revoke_token: boolean;
  entity_id: string | null;
  valid_at: number | null;
  known_at: number;
  facts: DecisionEvidence[];
  rationale: string | null;
  /** The decision this one retries, if any. */
  revises: string | null;
  /** The decision this one replaces, if any. */
  supersedes: string | null;
  user_id: string | null;
  agent_id: string | null;
  /** "signed", "digest", "unsigned", "unverifiable" or "invalid" (altered). */
  integrity: string;
}

export interface RecordedDecision extends Decision {
  /** Set only here, and only with `issueRetryToken`. It cannot be fetched again. */
  retry_token: string | null;
  /** Set only here, and only with `issueRevokeToken`. It cannot be fetched again. */
  revoke_token: string | null;
}

export interface DecisionAudit {
  /** The main points in plain sentences, for people. The wording may change. */
  summary: string[];
  report_version: number;
  generated_at: number;
  decision_id: string;
  integrity: { status: string; detail: string };
  /** Null for a deleted decision; see `deletion`. */
  decision: Record<string, unknown> | null;
  /** Who deleted the decision, when and why, if it was deleted. */
  deletion: Record<string, unknown> | null;
  changes: Record<string, unknown> | null;
  agents: Record<string, unknown> | null;
  revision_chain: Array<Record<string, unknown>>;
  /** Decisions retried more than once, so that their retries may contradict each other. */
  splits: Array<{ decision_id: string; retries: string[] }>;
  /** What this decision's chain replaced, and what replaced it. */
  supersedes: Record<string, unknown> | null;
  superseded_by: Array<Record<string, unknown>>;
  /** Set once retry permission was revoked for the chain. */
  retry_revocation: Record<string, unknown> | null;
  /** Refused attempts: the first ones in full, and a count of the rest. */
  refused_retries: {
    saved: Array<Record<string, unknown>>;
    not_saved: Record<string, unknown> | null;
  };
  /** The journal check, and which of this decision's records it found wrong. */
  journal: {
    status: JournalCheck["status"];
    detail: string;
    affected: Array<{ id: string; kind: string; problem: string }>;
  };
}

export interface Fact extends DecisionEvidence {
  entity_id: string;
  recorded_at: number | null;
}

/** Name the subject with exactly one of `about` or `entityId`. */
export interface FactsKnownAtRequest extends Scope {
  about?: string;
  entityId?: string;
  /** Unix seconds; default now. */
  knownAt?: number;
  /** Only facts true at this time. */
  validAt?: number;
}

// ---------- observability ----------

export interface MetricsSnapshot {
  counters: Record<string, Array<{ tags: Record<string, string>; value: number }>>;
  histograms: Record<
    string,
    Array<{
      tags: Record<string, string>;
      count: number;
      sum: number;
      mean: number;
      mean_recent: number;
      max_recent: number;
    }>
  >;
}

export interface ErrorGroup {
  fingerprint: string;
  count: number;
  error_type: string;
  message: string;
  last_seen: number;
  tags: Record<string, string>;
}

export interface ErrorRecent {
  timestamp: number;
  error_type: string;
  message: string;
  fingerprint: string;
  stack: string;
  tags: Record<string, string>;
}

export interface ErrorsResponse {
  groups?: ErrorGroup[];
  recent?: ErrorRecent[];
}

// ---------- error ----------

export class GenomeError extends Error {
  status: number;
  detail: unknown;

  constructor(status: number, detail: unknown, message?: string) {
    super(message ?? `genome server returned ${status}: ${JSON.stringify(detail)}`);
    this.name = "GenomeError";
    this.status = status;
    this.detail = detail;
  }
}

// ---------- main client ----------

export class Memory {
  private baseUrl: string;
  private apiKey?: string;
  private fetch: typeof fetch;
  private timeoutMs: number;

  constructor(options: MemoryOptions) {
    this.baseUrl = options.baseUrl.replace(/\/$/, "");
    this.apiKey = options.apiKey;
    this.fetch = options.fetch ?? globalThis.fetch;
    this.timeoutMs = options.timeoutMs ?? 30_000;
    if (!this.fetch) {
      throw new Error(
        "No fetch implementation available. Pass one via options.fetch " +
        "or run on Node >= 18 / modern browser.",
      );
    }
  }

  private async request<T>(
    method: string,
    path: string,
    options: { body?: unknown; query?: Record<string, string | number | boolean | undefined> } = {},
  ): Promise<T> {
    const url = new URL(this.baseUrl + path);
    if (options.query) {
      for (const [k, v] of Object.entries(options.query)) {
        if (v !== undefined) url.searchParams.set(k, String(v));
      }
    }
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      Accept: "application/json",
    };
    if (this.apiKey) headers["X-API-Key"] = this.apiKey;

    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const res = await this.fetch(url.toString(), {
        method,
        headers,
        body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
        signal: controller.signal,
      });
      if (!res.ok) {
        let detail: unknown = null;
        try {
          detail = await res.json();
        } catch {
          detail = await res.text();
        }
        throw new GenomeError(res.status, detail);
      }
      if (res.status === 204) return undefined as T;
      return (await res.json()) as T;
    } finally {
      clearTimeout(timeout);
    }
  }

  // ---------- public API ----------

  /** Get server health + cache stats. */
  async health(): Promise<HealthResponse> {
    return this.request<HealthResponse>("GET", "/health");
  }

  /** Add one memory (may be split into multiple atomic records by server-side extractor). */
  async add(req: AddRequest): Promise<MemoryRecord[]> {
    return this.request<MemoryRecord[]>("POST", "/v1/memories", {
      body: {
        text: req.text,
        user_id: req.userId,
        agent_id: req.agentId,
        metadata: req.metadata,
        provenance: req.provenance,
      },
    });
  }

  /** Get a memory by id; optionally scope-enforced. */
  async get(
    memoryId: string,
    opts: { userId?: string; agentId?: string } = {},
  ): Promise<MemoryRecord> {
    return this.request<MemoryRecord>("GET", `/v1/memories/${encodeURIComponent(memoryId)}`, {
      query: { user_id: opts.userId, agent_id: opts.agentId },
    });
  }

  /** Update a memory's content or metadata. */
  async update(
    memoryId: string,
    req: UpdateRequest,
    opts: { userId?: string; agentId?: string } = {},
  ): Promise<MemoryRecord> {
    return this.request<MemoryRecord>("PATCH", `/v1/memories/${encodeURIComponent(memoryId)}`, {
      body: {
        content: req.content,
        metadata: req.metadata,
        re_embed: req.reEmbed,
      },
      query: { user_id: opts.userId, agent_id: opts.agentId },
    });
  }

  /**
   * Delete a memory. Returns true if deleted.
   *
   * A deleted fact stays visible to `factsKnownAt` for times before the deletion.
   * `erase: true` keeps nothing, and also works on an already deleted fact.
   */
  async delete(
    memoryId: string,
    opts: { userId?: string; agentId?: string; erase?: boolean } = {},
  ): Promise<boolean> {
    try {
      await this.request<{ deleted: boolean }>(
        "DELETE", `/v1/memories/${encodeURIComponent(memoryId)}`,
        { query: { user_id: opts.userId, agent_id: opts.agentId, erase: opts.erase } },
      );
      return true;
    } catch (e) {
      if (e instanceof GenomeError && e.status === 404) return false;
      throw e;
    }
  }

  /** Cosine-similarity search within scope. Parent filtering ON by default. */
  async search(req: SearchRequest): Promise<SearchHit[]> {
    return this.request<SearchHit[]>("POST", "/v1/search", {
      body: {
        query: req.query,
        user_id: req.userId,
        agent_id: req.agentId,
        limit: req.limit ?? 10,
        filter_parents: req.filterParents ?? true,
      },
    });
  }

  /**
   * The memories the server's trust policy is holding out of normal recall.
   *
   * Quarantine has to be inspectable or it is indistinguishable from data loss.
   * Use this to see what untrusted-origin content is being withheld and decide
   * whether any of it should be re-ingested at a higher trust. Returns an empty
   * list when the server has no trust policy configured: nothing is withheld.
   */
  async searchQuarantined(req: SearchRequest): Promise<SearchHit[]> {
    return this.request<SearchHit[]>("POST", "/v1/search/quarantined", {
      body: {
        query: req.query,
        user_id: req.userId,
        agent_id: req.agentId,
        limit: req.limit ?? 10,
      },
    });
  }

  /** Recombine 2+ parent memories into a hybrid. Parents must share scope. */
  async synthesize(req: SynthesizeRequest): Promise<MemoryRecord> {
    return this.request<MemoryRecord>("POST", "/v1/synthesize", {
      body: {
        memory_ids: req.memoryIds,
        operator: req.operator ?? "uniform_crossover",
        user_id: req.userId,
        agent_id: req.agentId,
        content: req.content,
        metadata: req.metadata,
      },
    });
  }

  /** Create a typed directed edge between two memories in the same scope. */
  async link(req: LinkRequest): Promise<MemoryEdge> {
    return this.request<MemoryEdge>("POST", "/v1/edges", {
      body: {
        from_id: req.fromId,
        to_id: req.toId,
        relation: req.relation,
        weight: req.weight ?? 1.0,
        metadata: req.metadata,
      },
    });
  }

  /**
   * Delete an edge.
   *
   * Pass `userId`/`agentId` to enforce tenant scope: the deletion is refused
   * (returns false) if the edge's `from` endpoint does not match the given
   * scope. Mirrors the Python `Memory.unlink()` signature so a TS caller
   * can't accidentally bypass the cross-tenant defense by guessing edge ids.
   */
  async unlink(
    edgeId: string,
    opts: { userId?: string; agentId?: string } = {},
  ): Promise<boolean> {
    try {
      await this.request<{ deleted: boolean }>(
        "DELETE", `/v1/edges/${encodeURIComponent(edgeId)}`,
        {
          query: {
            user_id: opts.userId,
            agent_id: opts.agentId,
          },
        },
      );
      return true;
    } catch (e) {
      if (e instanceof GenomeError && e.status === 404) return false;
      throw e;
    }
  }

  /** Get memories linked to/from this one via typed edges. */
  async related(
    memoryId: string,
    opts: {
      relation?: string;
      direction?: "out" | "in" | "both";
      userId?: string;
      agentId?: string;
    } = {},
  ): Promise<MemoryRecord[]> {
    return this.request<MemoryRecord[]>(
      "GET",
      `/v1/memories/${encodeURIComponent(memoryId)}/related`,
      {
        query: {
          relation: opts.relation,
          direction: opts.direction ?? "out",
          user_id: opts.userId,
          agent_id: opts.agentId,
        },
      },
    );
  }

  /** Record a decision permanently, with the facts it was based on. */
  async recordDecision(req: RecordDecisionRequest): Promise<RecordedDecision> {
    return this.request<RecordedDecision>("POST", "/v1/decisions", {
      body: {
        outcome: req.outcome,
        about: req.about,
        facts: req.facts,
        rationale: req.rationale,
        decided_by: req.decidedBy,
        retry_authority: req.retryAuthority,
        issue_retry_token: req.issueRetryToken,
        issue_revoke_token: req.issueRevokeToken,
        supersedes: req.supersedes,
        revoke_token: req.revokeToken,
        user_id: req.userId,
        agent_id: req.agentId,
      },
    });
  }

  /**
   * Decide again; the original is kept. Throws `GenomeError` with status 403 when
   * `actor` or `retryToken` is not the one the original requires, when retry
   * permission was revoked, or when this decision was already retried. A decision can be
   * retried once; the error names the latest one, to retry instead.
   */
  async retryDecision(decisionId: string, req: RetryDecisionRequest): Promise<Decision> {
    return this.request<Decision>(
      "POST", `/v1/decisions/${encodeURIComponent(decisionId)}/retry`,
      {
        body: {
          outcome: req.outcome,
          actor: req.actor,
          retry_token: req.retryToken,
          facts: req.facts,
          rationale: req.rationale,
          user_id: req.userId,
          agent_id: req.agentId,
        },
      },
    );
  }

  /**
   * Read-only check combining retry authority, keyed-journal, and checkpoint integrity.
   * Always strict: requires a verified keyed journal (and any configured external
   * checkpoint) regardless of server policy. Does not reserve the retry; call
   * `claimRetry` to record the retry, then `validateClaim` right before acting.
   */
  async checkRetryExecution(
    decisionId: string,
    req: RetryExecutionCheckRequest,
  ): Promise<RetryExecutionCheck> {
    return this.request<RetryExecutionCheck>(
      "POST", `/v1/decisions/${encodeURIComponent(decisionId)}/retry-check`,
      {
        body: {
          actor: req.actor,
          retry_token: req.retryToken,
          user_id: req.userId,
          agent_id: req.agentId,
        },
      },
    );
  }

  /**
   * Read-only execution-time check for an already-claimed retry.
   * Confirms in one locked read that the claimed decision exists, is still current,
   * has not been revoked, and passes keyed-journal and external checkpoint
   * verification. Call right before acting and stop unless `valid` is true.
   * A revocation can still land between this check and the external action.
   */
  async validateClaim(
    decisionId: string,
    req: ValidateClaimRequest,
  ): Promise<ValidateClaimResult> {
    return this.request<ValidateClaimResult>(
      "POST", `/v1/decisions/${encodeURIComponent(decisionId)}/validate-claim`,
      {
        body: {
          actor: req.actor,
          retry_token: req.retryToken,
          user_id: req.userId,
          agent_id: req.agentId,
        },
      },
    );
  }

  /**
   * Atomically verify retry authority + keyed-journal (and checkpoint) and record one retry.
   * Always strict. Throws `GenomeError` with status 403 on refusal (including
   * `journal_integrity_failed`, `journal_key_missing`, or `checkpoint_*`).
   * Treat the claim as provisional until `validateClaim` returns `valid: true`
   * right before acting. Pass the returned decision's `id` as an idempotency key
   * to prevent duplicate execution (it does not detect a revocation between claim
   * and execution).
   */
  async claimRetry(decisionId: string, req: ClaimRetryRequest): Promise<Decision> {
    return this.request<Decision>(
      "POST", `/v1/decisions/${encodeURIComponent(decisionId)}/retry-claim`,
      {
        body: {
          outcome: req.outcome,
          actor: req.actor,
          retry_token: req.retryToken,
          rationale: req.rationale,
          user_id: req.userId,
          agent_id: req.agentId,
        },
      },
    );
  }

  /**
   * Withdraw retry permission for good, for a decision and every retry of it.
   * Revoking again changes nothing and returns the first revocation. Throws
   * `GenomeError` with status 403 when `revokeToken` is needed and missing or wrong.
   */
  async revokeRetry(decisionId: string, req: RevokeRetryRequest): Promise<RetryRevocation> {
    return this.request<RetryRevocation>(
      "POST", `/v1/decisions/${encodeURIComponent(decisionId)}/revoke`,
      {
        body: {
          reason: req.reason,
          revoked_by: req.revokedBy,
          revoke_token: req.revokeToken,
          user_id: req.userId,
          agent_id: req.agentId,
        },
      },
    );
  }

  /**
   * PERMANENTLY delete one decision, with the evidence copied into it. There is no undo.
   * A signed note of who and why stays, and `auditDecision` still finds it by the
   * decision's id. Retries of the decision are kept, with their own copies.
   */
  async adminDeleteDecision(
    decisionId: string, req: AdminDeleteDecisionRequest,
  ): Promise<DecisionDeletion> {
    return this.request<DecisionDeletion>(
      "POST", `/v1/decisions/${encodeURIComponent(decisionId)}/delete`,
      {
        body: {
          reason: req.reason,
          deleted_by: req.deletedBy,
          user_id: req.userId,
          agent_id: req.agentId,
        },
      },
    );
  }

  /** Whether the server's journal is unbroken and its store still matches it. */
  async verifyJournal(): Promise<JournalCheck> {
    return this.request<JournalCheck>("GET", "/v1/journal/verify");
  }

  /** Decisions in scope, newest first, optionally about one subject. */
  async listDecisions(
    opts: Scope & { about?: string; limit?: number } = {},
  ): Promise<Decision[]> {
    return this.request<Decision[]>("GET", "/v1/decisions", {
      query: {
        about: opts.about,
        limit: opts.limit,
        user_id: opts.userId,
        agent_id: opts.agentId,
      },
    });
  }

  /** One decision as recorded. Status 409 if the stored record was altered. */
  async getDecision(decisionId: string, opts: Scope = {}): Promise<Decision> {
    return this.request<Decision>("GET", `/v1/decisions/${encodeURIComponent(decisionId)}`, {
      query: { user_id: opts.userId, agent_id: opts.agentId },
    });
  }

  /**
   * Explain a decision: evidence, what changed since, disagreements, every retry. Also
   * takes the id of a deleted decision, or of the note its deletion left.
   */
  async auditDecision(decisionId: string, opts: Scope = {}): Promise<DecisionAudit> {
    return this.request<DecisionAudit>(
      "GET", `/v1/decisions/${encodeURIComponent(decisionId)}/audit`,
      { query: { user_id: opts.userId, agent_id: opts.agentId } },
    );
  }

  /** The facts on file about a subject as of `knownAt`, including ones deleted since. */
  async factsKnownAt(req: FactsKnownAtRequest): Promise<Fact[]> {
    return this.request<Fact[]>("GET", "/v1/facts", {
      query: {
        about: req.about,
        entity_id: req.entityId,
        known_at: req.knownAt,
        valid_at: req.validAt,
        user_id: req.userId,
        agent_id: req.agentId,
      },
    });
  }

  /** Reset a scope. If both userId and agentId are omitted, pass confirm=true. */
  async reset(
    opts: { userId?: string; agentId?: string; confirm?: boolean } = {},
  ): Promise<number> {
    const res = await this.request<{ deleted: number }>("DELETE", "/v1/scope", {
      query: {
        user_id: opts.userId,
        agent_id: opts.agentId,
        confirm: opts.confirm,
      },
    });
    return res.deleted;
  }

  /** Count memories in a scope. */
  async count(opts: { userId?: string; agentId?: string } = {}): Promise<number> {
    const res = await this.request<{ count: number }>("GET", "/v1/count", {
      query: { user_id: opts.userId, agent_id: opts.agentId },
    });
    return res.count;
  }

  /**
   * Snapshot of in-process metrics (counters + histograms) from the server's
   * MetricsRegistry. Forward to Prometheus / OTel via the Python-side
   * `get_metrics().set_sink(...)` if you need long-term storage.
   */
  async metrics(): Promise<MetricsSnapshot> {
    return this.request<MetricsSnapshot>("GET", "/v1/metrics");
  }

  /**
   * Captured server-side errors. Genome's built-in Sentry-equivalent.
   *
   * - `grouped: true` (default) returns deduped fingerprints with counts --
   *   like Sentry's "Issues" view.
   * - `grouped: false` returns the most recent N raw captures with stacks.
   */
  async errors(
    opts: { grouped?: boolean; limit?: number } = {},
  ): Promise<ErrorsResponse> {
    return this.request<ErrorsResponse>("GET", "/v1/errors", {
      query: {
        grouped: opts.grouped ?? true,
        limit: opts.limit ?? 50,
      },
    });
  }

  /** Reset the captured-error buffer. Returns true if cleared. */
  async clearErrors(): Promise<boolean> {
    const res = await this.request<{ cleared: boolean }>("DELETE", "/v1/errors");
    return res.cleared;
  }
}

// Re-export for convenience
export default Memory;
