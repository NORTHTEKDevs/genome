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
"""
# No `from __future__ import annotations` in this module: mcp 1.7-1.13 call
# issubclass() on every tool parameter's annotation, the strings that import
# produces make it raise TypeError, and the server could not start there.

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

try:  # mcp >= 2: FastMCP was renamed MCPServer; decorators and run() are unchanged
    from mcp.server.mcpserver import MCPServer

    _MCP2 = True
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

    _MCP2 = False

from genome import Memory, __version__
from genome.errors import MemoryNotFoundError
from genome.memory.by_name import (
    facts_known_about,
    record_decision_about,
    retry_decision_with_facts,
)
from genome.memory.decision_integrity import decision_key_from_env
from genome.memory.decisions import (
    DECISION_OPERATOR,
    PROTECTED_DECISION_OPERATORS,
    RetryAuthorityError,
)
from genome.memory.entities import ENTITY_OPERATOR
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
        return MCPServer("genome-memory", version=version)
    server = MCPServer("genome-memory")
    server._mcp_server.version = version
    return server


mcp = _new_server(__version__)

_mem: Memory | None = None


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
        _mem = Memory(storage=_db_path(), decision_key=decision_key_from_env())
    return _mem


@mcp.tool()
def remember(content: str, user_id: str = "default") -> str:
    """Store a fact or note in long-term memory.

    Fully local -- embeds the text with a local model and writes it to a local
    SQLite file. No LLM call, no network. Use this whenever the user tells you
    something worth remembering across sessions (preferences, facts, decisions).

    Args:
        content: The text to remember (a fact, preference, or note).
        user_id: Namespace to store under (default "default"). Use per-end-user.
    """
    content = (content or "").strip()
    if not content:
        return "Nothing to remember: `content` was empty."
    memory().add(content, user_id=user_id)
    return f"Remembered (user={user_id}): {content}"


@mcp.tool()
def recall(query: str, limit: int = 5, user_id: str = "default") -> str:
    """Search long-term memory for information relevant to a query.

    Read-only, fully local semantic search. Call this before answering when the
    user refers to past context, preferences, or previously-shared facts.
    A recorded decision is listed with its decision_id, for retry_decision and
    audit_decision.

    Args:
        query: What to look for (a question or topic).
        limit: Max memories to return (1-50, default 5).
        user_id: Namespace to search (default "default").
    """
    query = (query or "").strip()
    if not query:
        return "Provide a non-empty `query` to search memory."
    limit = max(1, min(int(limit), 50))
    hits = memory().search(query, user_id=user_id, limit=limit)
    if not hits:
        return f"No relevant memories found for '{query}' (user={user_id})."
    return "\n".join(
        f"- {h.content}  (relevance {h.score:.2f}"
        + (f", decision_id {h.id})" if h.record.operator == DECISION_OPERATOR else ")")
        for h in hits
    )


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
    query: str, user_id: str = "default", min_score: float = 0.5, erase: bool = False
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
    a privacy request use `erase`, or reset_memories to erase the user completely.

    Args:
        query: Describes the memory to remove.
        user_id: Namespace to delete from (default "default").
        min_score: Relevance floor (default 0.5). Lower it only when the
            reported candidate is confirmed to be the memory meant.
        erase: Remove it permanently, keeping no history. Also finds facts that
            were forgotten earlier. Decision records keep their copy of a fact.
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
            f"{top.score:.2f} (min_score {min_score:.2f}): {top.content}. "
            "Sharpen the query so it names that memory, or if this is the one "
            "meant, call forget again with a lower min_score."
        )
    if top.record.operator in PROTECTED_DECISION_OPERATORS:
        return (
            f"Not forgetting: the closest memory to '{query}' is a protected "
            f"decision record ({top.id}), and nothing else was deleted. If another "
            "memory was meant, sharpen the query so it names that one."
        )
    facts = 0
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
    elif top.record.operator in {ENTITY_OPERATOR, FACT_OPERATOR}:
        reply += ". facts_known_at still shows it for earlier times; erase=true removes that too"
    return reply


@mcp.tool()
def reset_memories(user_id: str = "default") -> str:
    """Delete EVERYTHING stored for a user. Destructive and irreversible.

    This is the full erasure: memories, facts, the history of forgotten facts and
    decision records all go, including the decisions that forget refuses to delete.

    Args:
        user_id: Namespace to clear (default "default"). This never clears other
            users' namespaces.
    """
    n = memory().reset(user_id=user_id)
    return f"Cleared {n} memories for user '{user_id}', including any decision records."


def _decision_summary(decision, heading: str) -> str:
    evidence = "; ".join(
        f"{f.fact_type} = {f.value}" + (f" (per {f.believed_by})" if f.believed_by else "")
        for f in decision.facts
    )
    if decision.requires_retry_token:
        who = f"{decision.retry_authority or 'anyone'}, with the retry_token"
    else:
        who = decision.retry_authority or "nobody (retry_authority was not set)"
    summary = (
        f"{heading}: {decision.outcome}\n"
        f"decision_id: {decision.id}\n"
        f"evidence: {evidence or 'none recorded'}\n"
        f"may be retried by: {who}"
    )
    if decision.retry_token:
        summary += (
            f"\nretry_token: {decision.retry_token}\n"
            "Keep this token: it is shown only once, and every retry needs it."
        )
    return summary


def _no_decision(decision_id: str, user_id: str) -> str:
    return (
        f"No decision '{decision_id}' found for user '{user_id}'. "
        "Use recall to look up the decision_id."
    )


@mcp.tool()
def record_decision(
    outcome: str,
    about: str = "",
    facts: dict[str, str | int | float | bool] | None = None,
    rationale: str = "",
    decided_by: str = "",
    retry_authority: str = "",
    issue_retry_token: bool = False,
    user_id: str = "default",
) -> str:
    """Record a decision permanently, with the facts it was based on.

    Use this when a choice may need explaining later. The record cannot be edited,
    and later facts do not change its evidence. Only `outcome` is required.
    Returns the decision_id that retry_decision and audit_decision take.

    Args:
        outcome: What was decided, e.g. "approve the refund".
        about: The person, company or thing it concerns, e.g. "order 1042".
            Everything known about it now is saved as evidence.
        facts: Facts relied on, e.g. {"status": "damaged"}. Needs `about`. They
            are also remembered as currently true, according to `decided_by`.
        rationale: Why, in a sentence.
        decided_by: Who decided (a person or agent name).
        retry_authority: The only name allowed to retry this decision. It cannot
            be added later; leave it empty to make the decision final.
        issue_retry_token: Also require a secret for every retry, so that knowing
            a name is not enough. The secret is returned once. Give it only to
            whoever may retry.
        user_id: Namespace to store under (default "default").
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
            user_id=user_id,
        )
    except ValueError as exc:  # GenomeError is a ValueError
        return f"Decision not recorded: {exc}"
    return _decision_summary(decision, "Decision recorded")


@mcp.tool()
def retry_decision(
    decision_id: str,
    outcome: str,
    actor: str,
    facts: dict[str, str | int | float | bool] | None = None,
    rationale: str = "",
    retry_token: str = "",
    user_id: str = "default",
) -> str:
    """Decide again. Records a new decision linked to the original, which is kept.

    Refused unless `actor` is the original's `retry_authority`, and `retry_token` is
    right if one was issued, and always after revoke_retry. Refused attempts are shown
    by audit_decision. Never pass a name you are not acting for in order to get
    past a refusal.

    Args:
        decision_id: The decision to retry, from record_decision or recall.
        outcome: The new decision.
        actor: Who is retrying (a person or agent name).
        facts: New facts relied on, e.g. {"status": "repaired"}. Only for a
            decision recorded with `about`.
        rationale: Why the decision is being made again.
        retry_token: The secret issued with the original decision, if there was
            one. The new decision needs the same token.
        user_id: Namespace the decision belongs to (default "default").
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
        return _no_decision(decision_id, user_id)
    except RetryAuthorityError as exc:
        return f"Retry refused, nothing was changed: {exc}"
    except ValueError as exc:
        return f"Decision not retried: {exc}"
    return _decision_summary(decision, f"Retry of {decision_id} recorded")


@mcp.tool()
def revoke_retry(
    decision_id: str, reason: str, revoked_by: str = "", user_id: str = "default"
) -> str:
    """Permanently stop a decision from being retried. Cannot be undone.

    Applies to the original decision and every retry of it, whichever one is named,
    and even to someone who has the retry_token. The decisions themselves are kept.
    Only do this when the user, or whoever is responsible for the decision, asks.

    Args:
        decision_id: Any decision in the chain, from record_decision or recall.
        reason: Why retries are being stopped.
        revoked_by: Who asked for it (a person or agent name).
        user_id: Namespace the decision belongs to (default "default").
    """
    decision_id = decision_id.strip()
    try:
        revocation = memory().revoke_retry(
            decision_id,
            reason=reason.strip(),
            revoked_by=revoked_by.strip() or None,
            user_id=user_id,
        )
    except MemoryNotFoundError:
        return _no_decision(decision_id, user_id)
    except ValueError as exc:
        return f"Retry permission not revoked: {exc}"
    return (
        f"Retry permission is revoked for decision {revocation.decision_id} and every "
        f"retry of it, since {_iso(revocation.revoked_at)}"
        + (f" by {revocation.revoked_by}" if revocation.revoked_by else "")
        + f": {revocation.reason}"
    )


@mcp.tool()
def audit_decision(decision_id: str, user_id: str = "default") -> str:
    """Explain a decision: why it was made, and what has changed since. Read-only.

    Returns a JSON report: `decision` (outcome, rationale and original evidence),
    `changes` (how that evidence reads with what is known now), `agents` (who
    believed what, and where they disagree), `revision_chain` (every retry),
    `retry_revocation` and `refused_retries` (whether retries were stopped, and who
    was refused) and `integrity` (whether the record still matches its signature). Times are Unix
    seconds.

    Args:
        decision_id: The decision to explain, from record_decision or recall.
        user_id: Namespace the decision belongs to (default "default").
    """
    decision_id = decision_id.strip()
    if not decision_id:
        return "Provide the `decision_id` to audit."
    try:
        report = memory().decision_audit(decision_id, user_id=user_id)
    except MemoryNotFoundError:
        return _no_decision(decision_id, user_id)
    except ValueError as exc:
        return f"Could not audit: {exc}"
    return json.dumps(report, indent=2, ensure_ascii=False)


def _epoch(moment: str) -> float:
    """Unix seconds from an ISO date or time (UTC unless it says otherwise), or a number."""
    try:
        return float(moment)
    except ValueError:
        parsed = datetime.fromisoformat(moment)
    return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).timestamp()


def _iso(epoch: float) -> str:
    try:
        return datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds")
    except (OverflowError, OSError, ValueError):  # outside the years datetime covers
        return str(epoch)


@mcp.tool()
def facts_known_at(about: str, known_at: str = "", user_id: str = "default") -> str:
    """List the facts on file about something, now or as they stood at a past moment.

    Read-only. Answers "what did we know about this at the time?": facts learned
    later are left out, and facts forgotten since are included.

    Args:
        about: The person, company or thing, as named in record_decision.
        known_at: The moment to look back to, e.g. "2026-12-01" or
            "2026-12-01T15:30:00Z" (UTC if no offset). Empty means now.
        user_id: Namespace to look in (default "default").
    """
    about, known_at = about.strip(), known_at.strip()
    if not about:
        return "Provide `about`, the thing to list facts for."
    try:
        moment = _epoch(known_at) if known_at else time.time()
        facts = facts_known_about(memory(), about, known_at=moment, user_id=user_id)
    except ValueError as exc:
        return f"Could not look that up: {exc}"
    if not facts:
        return f"No facts were on file about '{about}' at {_iso(moment)} (user={user_id})."
    return "\n".join(
        f"- {f.fact_type} = {f.value}"
        + (f" (per {f.believed_by})" if f.believed_by else "")
        + f", true from {_iso(f.valid_from)}"
        + (f" until {_iso(f.valid_until)}" if f.valid_until is not None else "")
        for f in facts
    )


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
    db = os.environ.get("GENOME_MCP_DB")
    if db:
        # A client starts the server in its own working directory (often `/`),
        # and without the variable unless the config carries it.
        server["env"] = {"GENOME_MCP_DB": str(Path(db).expanduser().resolve())}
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
        if os.environ.get("GENOME_DECISION_KEY"):
            # Not printed into the config, which people paste into chats and issues.
            print(
                "genome-mcp: GENOME_DECISION_KEY is set here but left out of the config; "
                "add it to `env` yourself, or decisions it signed cannot be read",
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
