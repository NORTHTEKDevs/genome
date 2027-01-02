# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""GENOME MCP server -- fully-local, zero-LLM agent memory over the Model Context
Protocol.

Every tool runs entirely on the local machine: memories are embedded with a local
model and stored in a local SQLite file. No LLM calls, no API keys, no network, no
data leaves the machine. Add it to any MCP client (Claude Desktop, Claude Code,
Cursor, ...) and the agent gets persistent memory across sessions.

Storage: `$GENOME_MCP_DB` if set, else `~/.genome/memories.db` (created on first use).
Run:     `genome-mcp`  (stdio transport)  or  `python -m genome.mcp.server`
Config:  `genome-mcp --print-config` prints the client config for this install
Signing: `$GENOME_DECISION_KEY`, if set, signs decision records (HMAC-SHA256)
Journal: `$GENOME_JOURNAL`, if set, is a file recording every change, which audits are
         checked against; `$GENOME_JOURNAL_KEY`, if set, makes it unforgeable
"""
# No `from __future__ import annotations` in this module: mcp 1.7-1.13 call
# issubclass() on every tool parameter's annotation, the strings that import
# produces make it raise TypeError, and the server could not start there.

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import Field

try:  # mcp >= 2: FastMCP was renamed MCPServer; decorators and run() are unchanged
    from mcp.server.mcpserver import MCPServer

    _MCP2 = True
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

    _MCP2 = False

from genome import Memory, __version__
from genome.errors import MemoryNotFoundError
from genome.journal import journal_from_env
from genome.mcp.decision_replies import (
    INSTRUCTIONS,
    decisions_listed,
    deleted_decision,
    evidence_copies,
    explained,
    no_decision,
    recall_details,
    review_prompt,
    saved_decision,
)
from genome.memory.by_name import (
    facts_known_about,
    record_decision_about,
    retry_decision_with_facts,
)
from genome.memory.decision_integrity import decision_key_from_env
from genome.memory.decision_summary import readable_time
from genome.memory.decisions import (
    DECISION_DELETION_OPERATOR,
    DECISION_OPERATOR,
    PROTECTED_DECISION_OPERATORS,
    RetryAuthorityError,
    decision_to_dict,
    public_content,
)
from genome.memory.entities import ENTITY_OPERATOR
from genome.memory.retry_control import retry_blocker
from genome.memory.retry_integrity import retry_integrity_from_env
from genome.memory.schema import SearchResult
from genome.memory.temporal import FACT_OPERATOR


def _new_server(version: str) -> MCPServer:
    """The MCP server, reporting `version` to clients as serverInfo.version.

    mcp 2.x takes the version as a constructor argument. FastMCP (mcp 1.x) has
    none: it silently drops an unknown `version=` up to 1.12.2 and raises
    TypeError from 1.12.3. Its lowlevel server puts a plain `version` attribute
    into the initialization options FastMCP builds when it starts serving, on
    every release from 1.2.0. Left unset, clients saw the SDK's own version on
    1.x and an empty string on 2.x.
    """
    if _MCP2:
        return MCPServer("genome-memory", version=version, instructions=INSTRUCTIONS)
    server = MCPServer("genome-memory", instructions=INSTRUCTIONS)
    server._mcp_server.version = version
    return server


mcp = _new_server(__version__)

_mem: Memory | None = None

UserId = Annotated[str, Field(
    description="Whose memory to use. Each user_id is separate, so use the same one every time."
)]
DecisionId = Annotated[str, Field(
    description='The id from record_decision, recall or audit_decision(about=...), e.g. "dec_sha_..."'
)]
Facts = dict[str, str | int | float | bool] | None


def _db_path() -> str:
    p = os.environ.get("GENOME_MCP_DB")
    if p:
        return p
    home = Path.home() / ".genome"
    home.mkdir(parents=True, exist_ok=True)
    return str(home / "memories.db")


def memory() -> Memory:
    """Lazily open the persistent local store (local embedder, no network)."""
    global _mem
    if _mem is None:
        _mem = Memory(
            storage=_db_path(),
            decision_key=decision_key_from_env(),
            **journal_from_env(),
            **retry_integrity_from_env(),
        )
    return _mem


@mcp.tool()
def remember(
    content: Annotated[str, Field(description="The fact, preference or note to remember.")],
    user_id: UserId = "default",
) -> str:
    """Store a fact or note in long-term memory.

    Fully local -- embeds the text with a local model and writes it to a local
    SQLite file. No LLM call, no network. Use this whenever the user tells you
    something worth remembering across sessions, such as a preference or a fact. For
    a decision that may need explaining later, use record_decision instead.
    """
    content = (content or "").strip()
    if not content:
        return "Nothing to remember: `content` was empty."
    memory().add(content, user_id=user_id)
    return f"Remembered (user={user_id}): {content}"


@mcp.tool()
def recall(
    query: Annotated[str, Field(description="What to look for: a question or topic.")],
    limit: Annotated[int, Field(description="Most memories to return, 1 to 50.")] = 5,
    user_id: UserId = "default",
) -> str:
    """Search long-term memory for information relevant to a query.

    Read-only, fully local semantic search. Call this before answering when the
    user refers to past context, preferences, or previously-shared facts.
    A decision is listed with its decision_id, what it is about, and who may retry it.
    To see every decision about one thing, use audit_decision(about=...) instead.
    """
    query = (query or "").strip()
    if not query:
        return "Provide a non-empty `query` to search memory."
    limit = max(1, min(int(limit), 50))
    hits = memory().search(query, user_id=user_id, limit=limit)
    if not hits:
        return f"No relevant memories found for '{query}' (user={user_id})."
    lines = [
        f"- {public_content(h.record)}  (relevance {h.score:.2f}"
        + (f", {recall_details(memory(), h.record)})"
           if h.record.operator == DECISION_OPERATOR else ")")
        for h in hits
    ]
    if any(h.record.operator == DECISION_OPERATOR for h in hits):
        lines.append(
            "Next: pass a decision's id to audit_decision to explain it, and to see "
            "whether a newer decision replaced it."
        )
    if any(h.record.operator == DECISION_DELETION_OPERATOR for h in hits):
        lines.append(
            "Next: audit_decision also takes the id of a deleted decision, and shows who "
            "deleted it and why."
        )
    return "\n".join(lines)


def _closest_in_history(query: str, user_id: str) -> SearchResult | None:
    """The best match among facts and subjects that were already forgotten."""
    q = memory().embed.encode(query)
    scored = [
        SearchResult(record=rec, score=float(rec.embedding @ q) / norm)
        for rec in memory().store.list_retired(user_id=user_id)
        if rec.embedding.shape == q.shape
        and (norm := float(np.linalg.norm(rec.embedding) * np.linalg.norm(q)))
    ]
    return max(scored, key=lambda hit: hit.score, default=None)


@mcp.tool()
def forget(
    query: Annotated[str, Field(description="Describes the one memory to remove.")],
    user_id: UserId = "default",
    min_score: Annotated[float, Field(
        description="How relevant the match must be, -1 to 1. Lower it only once the "
        "reported candidate is confirmed to be the memory meant."
    )] = 0.5,
    erase: Annotated[bool, Field(
        description="Remove it permanently, keeping no history. Also finds facts that were "
        "forgotten earlier. It does NOT remove the copies inside decisions that relied on "
        "the fact; the reply names those decisions."
    )] = False,
) -> str:
    """Delete the single memory most relevant to `query`, if it is relevant enough.

    Destructive. Finds the best-matching memory and removes it only when its
    relevance (cosine similarity, -1..1) reaches `min_score`. Below the floor
    nothing is deleted and the best candidate is reported so the query can be
    sharpened. Without the floor, any query against a non-empty memory deletes
    its nearest neighbour, however unrelated.

    Decision records are protected. When one is the best match, nothing is
    deleted; the next-best memory is not deleted in its place.

    A forgotten fact no longer shows up in recall, but facts_known_at still knows it
    was on file before. Forgetting the subject of facts forgets those facts too. For
    a privacy request use `erase`, then admin_delete_decision for each decision that
    still quotes the fact, or reset_memories to erase the user completely.
    """
    query = (query or "").strip()
    if not query:
        return "Provide a non-empty `query` describing what to forget."
    hits = memory().search(query, user_id=user_id, limit=1)
    top = hits[0] if hits else None
    if erase:
        past = _closest_in_history(query, user_id)
        if past is not None and (top is None or past.score > top.score):
            top = past
    if top is None:
        return f"Nothing to forget: no memory matched '{query}' (user={user_id})."
    if top.score < min_score:
        return (
            f"Not forgetting: the closest memory to '{query}' scored only "
            f"{top.score:.2f} (min_score {min_score:.2f}): {public_content(top.record)}. "
            "Sharpen the query so it names that memory, or if this is the one "
            "meant, call forget again with a lower min_score."
        )
    if top.record.operator in PROTECTED_DECISION_OPERATORS:
        return (
            f"Not forgetting: the closest memory to '{query}' is a protected "
            f"decision record ({top.id}), and nothing else was deleted. If another "
            "memory was meant, sharpen the query so it names that one."
        )
    facts, erased = 0, {top.id}
    if erase and top.record.operator == ENTITY_OPERATOR:
        store = memory().store
        erased |= {
            rec.id for rec in (
                *store.list_by_operator({FACT_OPERATOR}, user_id=user_id, agent_id=None),
                *store.list_retired(user_id=user_id),
            )
            if rec.metadata.get("entity_id") == top.id
        }
    if top.record.operator == ENTITY_OPERATOR:
        facts = len(memory().entity_timeline(top.id, user_id=user_id))
    if not memory().delete(top.id, erase=erase, user_id=user_id):
        return f"Could not delete the matched memory ({top.id})."
    reply = f"{'Erased' if erase else 'Forgot'}: {top.content}"
    if facts:
        reply += f", with the {facts} fact(s) recorded about it"
    if erase:
        left = memory().store.list_retired(user_id=user_id)
        if any(rec.content == top.content for rec in left):
            reply += (
                ". Another record with the same text is still in history; repeat this "
                "call to erase it too"
            )
        reply += evidence_copies(memory(), top.record, erased)
    elif top.record.operator in {ENTITY_OPERATOR, FACT_OPERATOR}:
        reply += ". facts_known_at still shows it for earlier times; erase=true removes that too"
    return reply


@mcp.tool()
def reset_memories(
    user_id: Annotated[str, Field(
        description="Whose memory to erase. No other user_id is touched."
    )] = "default",
) -> str:
    """Delete EVERYTHING stored for a user. Destructive and irreversible.

    This is the full erasure: memories, facts, the history of forgotten facts and
    decision records all go, including the decisions that forget refuses to delete.
    """
    n = memory().reset(user_id=user_id)
    return f"Cleared {n} memories for user '{user_id}', including any decision records."


@mcp.tool()
def record_decision(
    outcome: Annotated[str, Field(
        description='What was decided, e.g. "approve the refund".'
    )],
    about: Annotated[str, Field(
        description='The person, company or thing it concerns, e.g. "order 1042". Set it '
        "whenever there is one: decisions are found by it, and everything known about it "
        "now is saved as evidence."
    )] = "",
    facts: Annotated[Facts, Field(
        description='Facts relied on, e.g. {"status": "damaged"}. Needs about. They are '
        "also remembered as true from now, according to decided_by."
    )] = None,
    rationale: Annotated[str, Field(description="Why, in a sentence.")] = "",
    decided_by: Annotated[str, Field(
        description="Who decided: a person's or agent's name."
    )] = "",
    retry_authority: Annotated[str, Field(
        description="The only name that may change this decision later. It cannot be added "
        "afterwards. Leave it empty to make the decision final, unless issue_retry_token "
        "is set: then whoever has the token may."
    )] = "",
    issue_retry_token: Annotated[bool, Field(
        description="Also require a secret for every retry, because a name can be claimed by "
        "anyone. The secret is in the reply, once. Give it only to whoever may retry."
    )] = False,
    issue_revoke_token: Annotated[bool, Field(
        description="Also require a second secret before anyone can stop retries of this "
        "decision with revoke_retry, or replace it. It is in the reply, once."
    )] = False,
    supersedes: Annotated[str, Field(
        description="The decision_id of an earlier decision this one replaces, when that one "
        "cannot be retried. Permanently ends retries of it and of every decision linked to "
        "it. To change a decision that can be retried, use retry_decision."
    )] = "",
    revoke_token: Annotated[str, Field(
        description="Only with supersedes: the revoke_token of the decision being replaced, "
        "if it was recorded with one."
    )] = "",
    user_id: UserId = "default",
) -> str:
    """Record a decision permanently, with the facts it was based on.

    Use this, not remember, when a choice may need explaining later. The record cannot
    be edited, and later facts do not change its evidence. It keeps its own copy of
    those facts, even if they are erased later. The reply has the decision_id, says who
    may retry the decision, and what to do next.
    """
    try:
        decision = record_decision_about(
            memory(),
            outcome,
            about=about,
            facts=facts,
            rationale=rationale,
            decided_by=decided_by,
            retry_authority=retry_authority,
            issue_retry_token=issue_retry_token,
            issue_revoke_token=issue_revoke_token,
            supersedes=supersedes,
            revoke_token=revoke_token,
            user_id=user_id,
        )
    except MemoryNotFoundError:
        return f"Decision not recorded. {no_decision(supersedes.strip(), user_id)}"
    except ValueError as exc:  # GenomeError is a ValueError
        return f"Decision not recorded: {explained(exc)}"
    return saved_decision(memory(), decision, "Decision recorded")


@mcp.tool()
def retry_decision(
    decision_id: DecisionId,
    outcome: Annotated[str, Field(
        description='The new decision, e.g. "deny the refund".'
    )],
    actor: Annotated[str, Field(
        description="Who is deciding now. Must be the decision's retry_authority, if it "
        "names one. Only give a name you are acting for."
    )],
    facts: Annotated[Facts, Field(
        description='New facts relied on, e.g. {"status": "repaired"}. Only for a decision '
        "recorded with about."
    )] = None,
    rationale: Annotated[str, Field(
        description="Why the decision is being made again."
    )] = "",
    retry_token: Annotated[str, Field(
        description="The secret issued with the first decision, if there was one. Every "
        "later retry needs the same one."
    )] = "",
    user_id: UserId = "default",
) -> str:
    """Change a decision: record a new one linked to the original, which is kept.

    Only the decision's retry_authority may, with its retry_token if one was issued,
    and nobody can after revoke_retry. Each decision can be retried once: to change it
    again, retry the newest one, which the refusal names. A refusal changes nothing, says why and what to
    do instead, and is shown by audit_decision. Never pass a name you are not acting
    for to get past one.
    """
    decision_id = decision_id.strip()
    try:
        decision = retry_decision_with_facts(
            memory(),
            decision_id,
            outcome,
            actor=actor,
            facts=facts,
            rationale=rationale,
            retry_token=retry_token,
            user_id=user_id,
        )
    except MemoryNotFoundError:
        return no_decision(decision_id, user_id)
    except RetryAuthorityError as exc:
        return f"Retry refused, nothing was changed: {explained(exc)}"
    except ValueError as exc:
        return f"Decision not retried: {explained(exc)}"
    return saved_decision(memory(), decision, f"Retry of {decision_id} recorded")


@mcp.tool()
def check_retry_execution(
    decision_id: DecisionId,
    actor: Annotated[str, Field(
        description="Who wants to retry. Must be the decision's retry_authority, if it "
        "names one. Only give a name you are acting for."
    )],
    retry_token: Annotated[str, Field(
        description="The secret issued with the first decision, if there was one."
    )] = "",
    user_id: UserId = "default",
) -> str:
    """Check retry permission, keyed-journal, and external checkpoint integrity without changing anything.

    Read-only and always strict: requires a verified keyed journal (and any
    configured external checkpoint) even when GENOME_RETRY_INTEGRITY is "warn".
    Returns JSON with allowed, reason, journal_status, journal_keyed,
    checkpoint_status, and hint. Does not reserve the retry; call claim_retry to
    record the retry, then validate_claim right before acting.
    """
    decision_id = decision_id.strip()
    actor = actor.strip()
    if not actor:
        return json.dumps({
            "allowed": False,
            "reason": "invalid_actor",
            "hint": "Provide actor, the name of whoever is requesting the retry.",
        })
    try:
        result = memory().check_retry_execution(
            decision_id,
            actor=actor,
            retry_token=retry_token.strip() or None,
            user_id=user_id,
        )
    except MemoryNotFoundError:
        return no_decision(decision_id, user_id)
    except ValueError as exc:
        return json.dumps({"allowed": False, "error": explained(exc)}, ensure_ascii=False)
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def claim_retry(
    decision_id: DecisionId,
    outcome: Annotated[str, Field(
        description='The new decision, e.g. "issue replacement shipment".'
    )],
    actor: Annotated[str, Field(
        description="Who is retrying. Must be the decision's retry_authority, if it "
        "names one. Only give a name you are acting for."
    )],
    retry_token: Annotated[str, Field(
        description="The secret issued with the first decision, if there was one."
    )] = "",
    rationale: Annotated[str, Field(
        description="Why the decision is being retried."
    )] = "",
    user_id: UserId = "default",
) -> str:
    """Atomically verify retry permission + keyed-journal (and checkpoint) integrity and record one retry.

    Always strict: requires a verified keyed journal and any configured external
    checkpoint. Only one concurrent caller can succeed. Treat the returned claim as
    provisional: call validate_claim on the returned decision id immediately before
    acting and stop unless valid=true. Pass idempotency_key to prevent duplicate
    execution; an idempotency key does NOT detect a revocation between claim and
    execution. If refused, stop and follow hint.
    """
    decision_id = decision_id.strip()
    actor = actor.strip()
    if not actor or not outcome.strip():
        return json.dumps({
            "allowed": False,
            "error": "outcome and actor are both required.",
            "hint": "Provide both the new outcome and the actor name you are acting for.",
        })
    try:
        decision = memory().claim_retry(
            decision_id,
            outcome.strip(),
            actor=actor,
            retry_token=retry_token.strip() or None,
            rationale=rationale.strip() or None,
            user_id=user_id,
        )
    except MemoryNotFoundError:
        return no_decision(decision_id, user_id)
    except RetryAuthorityError as exc:
        cp_status = (
            exc.reason.removeprefix("checkpoint_")
            if exc.reason in ("checkpoint_missing", "checkpoint_mismatch", "checkpoint_unreachable")
            else None
        )
        return json.dumps(
            {
                "allowed": False,
                "reason": exc.reason,
                "checkpoint_status": cp_status,
                "error": explained(exc),
                "hint": exc.hint,
            },
            ensure_ascii=False,
        )
    except ValueError as exc:
        return json.dumps({"allowed": False, "error": explained(exc)}, ensure_ascii=False)
    journal = getattr(memory().store, "journal", None)
    cp_status = (
        "verified"
        if journal is not None and getattr(journal, "_checkpoint", None) is not None
        else "not_configured"
    )
    return json.dumps(
        {
            "allowed": True,
            "idempotency_key": decision.id,
            "checkpoint_status": cp_status,
            "decision": decision_to_dict(decision),
            "next_step": (
                f"Call validate_claim(decision_id={decision.id!r}, actor={actor!r}) "
                "immediately before acting and stop unless valid=true. Pass "
                f"idempotency_key {decision.id!r} to prevent duplicate execution "
                "(it does not detect a revocation between claim and execution). "
                f"Inspect later with audit_decision(decision_id={decision.id!r})."
            ),
        },
        ensure_ascii=False,
        default=str,
    )


@mcp.tool()
def validate_claim(
    decision_id: DecisionId,
    actor: Annotated[str, Field(
        description="Who holds the claim. Must match the decision's retry_authority, if it "
        "names one. Only give a name you are acting for."
    )],
    retry_token: Annotated[str, Field(
        description="The secret issued with the first decision, if there was one."
    )] = "",
    user_id: UserId = "default",
) -> str:
    """Validate an already-claimed retry right before performing an external action.

    Read-only and always strict: confirms in one locked read that decision_id exists,
    is a claimed retry (not an initial decision), is still current, has not been
    revoked, and passes keyed-journal and configured external-checkpoint verification.
    Call this immediately before acting and STOP unless valid=true. Note: a revocation
    can still land between this check and the external action; an idempotency key only
    prevents duplicate execution.
    """
    decision_id = decision_id.strip()
    actor = actor.strip()
    if not actor:
        return json.dumps({
            "valid": False,
            "reason": "invalid_actor",
            "hint": "Provide actor, the name of whoever holds the claimed retry.",
        })
    try:
        result = memory().validate_claim(
            decision_id,
            actor=actor,
            retry_token=retry_token.strip() or None,
            user_id=user_id,
        )
    except MemoryNotFoundError:
        return no_decision(decision_id, user_id)
    except ValueError as exc:
        return json.dumps({"valid": False, "error": explained(exc)}, ensure_ascii=False)
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def revoke_retry(
    decision_id: DecisionId,
    reason: Annotated[str, Field(description="Why retries are being stopped.")],
    revoked_by: Annotated[str, Field(
        description="Who asked for it: a person's or agent's name."
    )] = "",
    revoke_token: Annotated[str, Field(
        description="The secret issued with the first decision by issue_revoke_token, if "
        "there was one. Not the retry_token."
    )] = "",
    user_id: UserId = "default",
) -> str:
    """PERMANENTLY stop a decision from being changed. This can never be undone.

    Applies to the original decision and every retry of it, whichever one is named,
    and even to someone who has the retry_token. The decisions themselves are kept.
    A decision recorded with a revoke_token cannot be revoked without it.
    Only do this when the user, or whoever is responsible for the decision, asks.
    """
    decision_id = decision_id.strip()
    try:
        stored = memory().store.get(decision_id)
        already = stored is not None and retry_blocker(memory(), stored) == "revoked"
        revocation = memory().revoke_retry(
            decision_id,
            reason=reason.strip(),
            revoked_by=revoked_by.strip() or None,
            revoke_token=revoke_token.strip() or None,
            user_id=user_id,
        )
    except MemoryNotFoundError:
        return no_decision(decision_id, user_id)
    except ValueError as exc:
        return f"Retry permission not revoked: {explained(exc)}"
    return (
        f"Retry permission {'was already' if already else 'is now'} permanently revoked for decision "
        f"{revocation.decision_id} and every retry of it, since "
        f"{readable_time(revocation.revoked_at)}"
        + (f" by {revocation.revoked_by}" if revocation.revoked_by else "")
        + f": {revocation.reason}\n"
        "Next: the decisions are kept, and audit_decision still explains them. If a new "
        "choice is needed, use record_decision with supersedes."
    )


@mcp.tool()
def admin_delete_decision(
    decision_id: DecisionId,
    reason: Annotated[str, Field(
        description="Why it must be deleted. Kept in the note, so leave private details out."
    )],
    deleted_by: Annotated[str, Field(
        description="Who asked for it: a person's or agent's name."
    )] = "",
    user_id: UserId = "default",
) -> str:
    """PERMANENTLY delete one decision, with the evidence stored in it. DESTRUCTIVE.

    There is no undo. This is for a privacy request or a record made by mistake, never
    for changing a decision (use retry_decision) or stopping retries (use revoke_retry).
    Only do this when the user, or whoever is responsible for the records, asks.

    Its outcome, rationale and evidence are removed. A signed note stays, with who
    deleted it and why. Other decisions linked to it are kept, each with its own copy of
    the evidence; the reply names them.
    """
    decision_id = decision_id.strip()
    try:
        deletion = memory().admin_delete_decision(
            decision_id,
            reason=reason.strip(),
            deleted_by=deleted_by.strip() or None,
            user_id=user_id,
        )
    except MemoryNotFoundError:
        return no_decision(decision_id, user_id)
    except ValueError as exc:
        return f"Decision not deleted: {explained(exc)}"
    return deleted_decision(memory(), deletion, user_id)


@mcp.tool()
def audit_decision(
    decision_id: Annotated[str, Field(
        description="The one decision to explain; a deleted one, or its deletion note, works "
        "too. Leave it empty to list decisions by about."
    )] = "",
    user_id: UserId = "default",
    about: Annotated[str, Field(
        description='List every decision about this person, company or thing, e.g. "order '
        '1042". Ignored when decision_id is given.'
    )] = "",
) -> str:
    """Find decisions by subject, or explain one decision in full. Read-only.

    With `about`: a list of the decisions about it, newest first, each with its
    decision_id and who may retry it.

    With `decision_id`: a JSON report. Start with `summary`, which says in plain
    sentences what was decided and why, what has changed since, whether a newer
    decision replaced it, and who may still retry it. The detail is in `decision`
    (outcome, rationale and original evidence),
    `changes` (how that evidence reads with what is known now), `agents` (who
    believed what, and where they disagree), `revision_chain` (every retry),
    `splits` (decisions that were retried twice, so their retries may contradict each
    other), `supersedes` and `superseded_by` (what it replaced, or was replaced by),
    `retry_revocation` and `refused_retries` (whether retries were stopped, and who
    was refused), `deletion` (who deleted it and why), `integrity` (whether the record
    still matches its signature) and `journal` (whether records were removed from or
    changed in the database). Tell the user about any WARNING in `summary`.
    Times are readable in `summary` and Unix seconds in the detail.
    """
    decision_id = decision_id.strip()
    if not decision_id:
        if about.strip():
            return decisions_listed(memory(), about.strip(), user_id)
        return (
            "Provide the `decision_id` of a decision to explain it, or `about` to list the "
            'decisions about something, e.g. about="order 1042".'
        )
    try:
        report = memory().decision_audit(decision_id, user_id=user_id)
    except MemoryNotFoundError:
        return no_decision(decision_id, user_id)
    except ValueError as exc:
        return f"Could not audit: {explained(exc)}"
    return json.dumps(report, indent=2, ensure_ascii=False)


def _epoch(moment: str) -> float:
    """Unix seconds from an ISO date or time (UTC unless it says otherwise), or a number."""
    try:
        epoch = float(moment)
    except ValueError:
        parsed = datetime.fromisoformat(moment)
        return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).timestamp()
    if not math.isfinite(epoch):
        raise ValueError(f"{moment} is not a time")
    return epoch


@mcp.tool()
def facts_known_at(
    about: Annotated[str, Field(
        description="The person, company or thing, as named in record_decision."
    )],
    known_at: Annotated[str, Field(
        description='The moment to look back to: "2026-12-01" (the start of that day) or '
        '"2026-12-01T15:30:00Z". UTC unless it has an offset. Empty means now.'
    )] = "",
    user_id: UserId = "default",
) -> str:
    """List the facts on file about something, now or as they stood at a past moment.

    Read-only. Answers "what did we know about this at the time?": facts learned
    later are left out, and facts forgotten since are included.
    """
    about, known_at = about.strip(), known_at.strip()
    if not about:
        return "Provide `about`, the thing to list facts for."
    now = time.time()
    try:
        moment = _epoch(known_at) if known_at else now
    except (OSError, OverflowError, ValueError):
        return (
            f"Could not read known_at '{known_at}'.\n"
            'Next: use a date like "2026-12-01", which means the start of that day, or a '
            'time like "2026-12-01T15:30:00Z", or leave it empty for now. It is '
            f"{readable_time(now)}."
        )
    try:
        facts = facts_known_about(memory(), about, known_at=moment, user_id=user_id)
    except ValueError as exc:
        return f"Could not look that up: {explained(exc)}"
    if not facts:
        reply = (
            f"No facts were on file about '{about}' at {readable_time(moment)} "
            f"(user={user_id}).\nNext: "
        )
        current = facts_known_about(memory(), about, known_at=now, user_id=user_id)
        if current:
            return reply + f"there are {len(current)} on file now; leave known_at empty."
        return reply + (
            "check the name, which must be the one used in record_decision, or search "
            "with recall."
        )
    return "\n".join(
        f"- {f.fact_type} = {f.value}"
        + (f" (per {f.believed_by})" if f.believed_by else "")
        + f", true from {readable_time(f.valid_from)}"
        + (f" until {readable_time(f.valid_until)}" if f.valid_until is not None else "")
        for f in facts
    )


@mcp.prompt()
def review_decisions(
    about: Annotated[str, Field(
        description='The person, company or thing to review, e.g. "order 1042".'
    )],
    user_id: UserId = "default",
) -> str:
    """Explain in plain language what was decided about something, and why."""
    return review_prompt(about, user_id)


def _uv_cache_env() -> str | None:
    """The uv executable, when this interpreter is a uvx environment in uv's cache.

    uvx runs tools from environments under `uv cache dir`, which `uv cache clean`
    deletes, so an absolute path into one stops working without warning. uv sets
    `UV` to its own executable for everything it runs.
    """
    uv = os.environ.get("UV")
    if not uv:
        return None
    try:
        cache = subprocess.run(
            [uv, "cache", "dir"], capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if cache and Path(sys.prefix).resolve().is_relative_to(Path(cache).resolve()):
        return uv
    return None


def client_config() -> dict:
    """The `mcpServers` entry that starts this install of the server.

    Every path is absolute. A client starts the server with its own PATH, which
    holds a virtual environment's bin directory only while that environment is
    active in a terminal, so `genome-mcp` installed in a venv is not found by
    name and the server never starts. (Measured with Claude Desktop 19 on macOS:
    it passes servers the login shell's PATH, on which Homebrew's `uvx` is found
    and a venv's `genome-mcp` is not.) `sys.executable` is the interpreter GENOME
    is installed in, so `<it> -P -m genome.mcp.server` starts the same server
    under any PATH, from a venv, pipx, Homebrew or a system install, on every OS.
    A uvx environment is the exception (see `_uv_cache_env`): for it the entry
    runs uvx itself, by absolute path, on the same Python version.

    `-P` (Python 3.11+) keeps `-m` from putting the working directory first on
    sys.path: started from a directory holding an `mcp.py`, the server imported
    that file instead of the SDK and exited.
    """
    uv = _uv_cache_env()
    if uv:
        uvx = Path(uv).with_name("uvx" + Path(uv).suffix)
        command, prefix = (str(uvx), []) if uvx.exists() else (uv, ["tool", "run"])
        python = f"{sys.version_info.major}.{sys.version_info.minor}"
        server = {
            "command": command,
            "args": [*prefix, "--python", python, "--from", "genome-memory[mcp]", "genome-mcp"],
        }
    else:
        server = {"command": sys.executable, "args": ["-P", "-m", "genome.mcp.server"]}
    # A client starts the server in its own working directory (often `/`), and
    # without these variables unless the config carries them.
    env = {
        name: str(Path(value).expanduser().resolve())
        for name in ("GENOME_MCP_DB", "GENOME_JOURNAL", "GENOME_JOURNAL_CHECKPOINT")
        if (value := os.environ.get(name))
    }
    if policy := os.environ.get("GENOME_RETRY_INTEGRITY"):
        env["GENOME_RETRY_INTEGRITY"] = policy
    if env:
        server["env"] = env
    return {"mcpServers": {"genome": server}}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="genome-mcp",
        description="GENOME MCP server: fully-local agent memory over stdio.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the mcpServers JSON that starts this install, with absolute paths, and exit",
    )
    # Arguments were ignored before this parser existed, so an unknown one in a
    # client config warns instead of stopping a server that used to start.
    args, unknown = parser.parse_known_args(argv)
    if args.print_config:
        print(json.dumps(client_config(), indent=2))
        # Keys are not printed into the config, which people paste into chats and issues.
        for name, without in (
            ("GENOME_DECISION_KEY", "decisions it signed cannot be read"),
            ("GENOME_JOURNAL_KEY", "the journal check in every audit fails"),
        ):
            if os.environ.get(name):
                print(
                    f"genome-mcp: {name} is set here but left out of the config; "
                    f"add it to `env` yourself, or {without}",
                    file=sys.stderr,
                )
        return
    if unknown:
        print(f"genome-mcp: ignoring unknown arguments: {' '.join(unknown)}", file=sys.stderr)

    # Load the embedder and its full import graph (torch, sentence-transformers,
    # sklearn, scipy) on the MAIN thread before the event loop starts. FastMCP
    # (and MCPServer in mcp 2.x) runs sync tools in a worker thread, and importing scipy/sklearn inside
    # that thread deadlocks on Windows (import-lock deadlock: the first
    # remember/recall hangs forever). Eager init also means the first tool call
    # answers in milliseconds instead of paying the model load.
    print("genome-mcp: loading local embedding model...", file=sys.stderr, flush=True)
    memory().search("warmup", user_id="__warmup__", limit=1)
    print("genome-mcp: ready", file=sys.stderr, flush=True)
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()
