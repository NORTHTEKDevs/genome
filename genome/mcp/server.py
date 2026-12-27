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
"""
# No `from __future__ import annotations` in this module: mcp 1.7-1.13 call
# issubclass() on every tool parameter's annotation, the strings that import
# produces make it raise TypeError, and the server could not start there.

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

try:  # mcp >= 2: FastMCP was renamed MCPServer; decorators and run() are unchanged
    from mcp.server.mcpserver import MCPServer

    _MCP2 = True
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

    _MCP2 = False

from genome import Memory, __version__
from genome.memory.decisions import PROTECTED_DECISION_OPERATORS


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
        _mem = Memory(storage=_db_path())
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
    return "\n".join(f"- {h.content}  (relevance {h.score:.2f})" for h in hits)


@mcp.tool()
def forget(query: str, user_id: str = "default", min_score: float = 0.5) -> str:
    """Delete the single memory most relevant to `query`, if it is relevant enough.

    Destructive. Finds the best-matching memory and removes it only when its
    relevance (cosine similarity, -1..1) reaches `min_score`. Below the floor
    nothing is deleted and the best candidate is reported so the query can be
    sharpened. Without the floor, any query against a non-empty memory deletes
    its nearest neighbour, however unrelated.

    Decision records are protected. When one is the best match, nothing is
    deleted; the next-best memory is not deleted in its place.

    Args:
        query: Describes the memory to remove.
        user_id: Namespace to delete from (default "default").
        min_score: Relevance floor (default 0.5). Lower it only when the
            reported candidate is confirmed to be the memory meant.
    """
    query = (query or "").strip()
    if not query:
        return "Provide a non-empty `query` describing what to forget."
    hits = memory().search(query, user_id=user_id, limit=1)
    if not hits:
        return f"Nothing to forget: no memory matched '{query}' (user={user_id})."
    top = hits[0]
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
    ok = memory().delete(top.id, user_id=user_id)
    return f"Forgot: {top.content}" if ok else f"Could not delete the matched memory ({top.id})."


@mcp.tool()
def reset_memories(user_id: str = "default") -> str:
    """Delete ALL memories for a user. Destructive and irreversible.

    Decision records are kept, and the reply says how many. Removing those takes
    the Python API: Memory.reset(user_id=..., include_decisions=True).

    Args:
        user_id: Namespace to clear (default "default"). This never clears other
            users' namespaces.
    """
    n = memory().reset(user_id=user_id)
    kept = memory().count(user_id=user_id)
    note = f" Kept {kept} protected decision records." if kept else ""
    return f"Cleared {n} memories for user '{user_id}'.{note}"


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
