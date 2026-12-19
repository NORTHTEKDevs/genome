# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""`genome-mcp --print-config` must print a client config that starts the server
when the install is not on PATH.

A client starts the server with its own PATH, which holds a virtual
environment's bin directory only while that environment is active in a
terminal. With GENOME in a venv (which Homebrew's Python requires on a Mac), the
README's `"command": "genome-mcp"` names nothing the client can find. The last
test starts the printed command with only the system directories on PATH and
talks to it.
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from genome.mcp import server

# System directories only: no virtual environment, no Homebrew, no user bin.
_SYSTEM_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"


@pytest.fixture
def no_uv_no_db(monkeypatch):
    monkeypatch.delenv("UV", raising=False)
    monkeypatch.delenv("GENOME_MCP_DB", raising=False)


def test_the_config_runs_this_interpreter_by_absolute_path(no_uv_no_db):
    entry = server.client_config()["mcpServers"]["genome"]
    assert entry == {"command": sys.executable, "args": ["-P", "-m", "genome.mcp.server"]}
    assert Path(entry["command"]).is_absolute()


def test_print_config_prints_valid_json_and_starts_nothing(no_uv_no_db, monkeypatch, capsys):
    monkeypatch.setattr(server, "memory", lambda: pytest.fail("loaded the model"))
    monkeypatch.setattr(server.mcp, "run", lambda: pytest.fail("started the server"))
    server.main(["--print-config"])
    assert json.loads(capsys.readouterr().out) == server.client_config()


def test_a_relative_db_path_is_made_absolute(no_uv_no_db, monkeypatch, tmp_path):
    # The client starts the server in its own working directory, often `/`.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GENOME_MCP_DB", "memories.db")
    entry = server.client_config()["mcpServers"]["genome"]
    assert entry["env"] == {"GENOME_MCP_DB": str((tmp_path / "memories.db").resolve())}


def _fake_uv(monkeypatch, tmp_path, cache: Path, with_uvx: bool = True) -> Path:
    uv = tmp_path / ("uv.exe" if sys.platform == "win32" else "uv")
    uv.touch()
    if with_uvx:
        uv.with_name("uvx" + uv.suffix).touch()
    monkeypatch.setenv("UV", str(uv))
    monkeypatch.setattr(
        server.subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(stdout=f"{cache}\n"),
    )
    return uv


def test_a_uvx_environment_gets_uvx_not_a_path_into_the_cache(monkeypatch, tmp_path):
    # `uv cache clean` deletes uvx environments, so a path into one would rot.
    monkeypatch.delenv("GENOME_MCP_DB", raising=False)
    uv = _fake_uv(monkeypatch, tmp_path, cache=Path(sys.prefix).parent)
    entry = server.client_config()["mcpServers"]["genome"]
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    assert entry == {
        "command": str(uv.with_name("uvx" + uv.suffix)),
        "args": ["--python", python, "--from", "genome-memory[mcp]", "genome-mcp"],
    }


def test_without_uvx_next_to_uv_the_config_uses_uv_tool_run(monkeypatch, tmp_path):
    monkeypatch.delenv("GENOME_MCP_DB", raising=False)
    uv = _fake_uv(monkeypatch, tmp_path, cache=Path(sys.prefix).parent, with_uvx=False)
    entry = server.client_config()["mcpServers"]["genome"]
    assert entry["command"] == str(uv)
    assert entry["args"][:2] == ["tool", "run"]


def test_uv_run_in_a_project_venv_keeps_the_interpreter_path(monkeypatch, tmp_path):
    # `uv run` sets UV too, but a project's .venv is not in uv's cache and stays.
    monkeypatch.delenv("GENOME_MCP_DB", raising=False)
    _fake_uv(monkeypatch, tmp_path, cache=tmp_path / "uv-cache")
    assert server.client_config()["mcpServers"]["genome"]["command"] == sys.executable


def test_unknown_arguments_warn_and_the_server_still_starts(no_uv_no_db, monkeypatch, capsys):
    # They were silently ignored before --print-config existed; a client config
    # that passes one must not stop starting the server.
    started = []
    monkeypatch.setattr(server, "memory", lambda: types.SimpleNamespace(search=lambda *a, **k: []))
    monkeypatch.setattr(server.mcp, "run", lambda: started.append(True))
    server.main(["--stdio"])
    assert started == [True]
    assert "ignoring unknown arguments: --stdio" in capsys.readouterr().err


def _read_until(proc, lines: queue.Queue, rpc_id: int, timeout_s: float) -> dict | None:
    """The reply to `rpc_id`, or None once the server has exited or time is up."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            line = lines.get(timeout=0.2)
        except queue.Empty:
            if proc.poll() is not None:
                return None
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("id") == rpc_id:
            return msg
    return None


@pytest.mark.skipif(
    sys.platform == "win32", reason="the system-directories PATH below is a POSIX one"
)
def test_the_printed_config_starts_the_server_without_the_install_on_path(no_uv_no_db, tmp_path):
    """The real thing: launch the printed entry the way a client does, with only
    the system directories on PATH and the entry's env, and complete the handshake.
    From a directory holding an `mcp.py`, which plain `python -m` would import
    in place of the SDK."""
    entry = server.client_config()["mcpServers"]["genome"]
    (tmp_path / "mcp.py").write_text("raise SystemExit('imported the shadowing mcp.py')\n")
    env = {
        "HOME": str(Path.home()),  # the cached embedding model lives under it
        "PATH": _SYSTEM_PATH,
        "GENOME_MCP_DB": str(tmp_path / "memories.db"),
    }
    proc = subprocess.Popen(
        [entry["command"], *entry["args"]],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=tmp_path,
    )
    lines: queue.Queue = queue.Queue()
    threading.Thread(target=lambda: [lines.put(x) for x in proc.stdout], daemon=True).start()
    err: list[str] = []
    threading.Thread(target=lambda: [err.append(x) for x in proc.stderr], daemon=True).start()

    def send(msg):
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()

    try:
        send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "print-config-test", "version": "0"},
                },
            }
        )
        resp = _read_until(proc, lines, 1, timeout_s=600)  # loads the embedding model first
        assert resp, f"no initialize reply; stderr:\n{''.join(err)[-2000:]}"
        assert resp["result"]["serverInfo"]["name"] == "genome-memory"
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        resp = _read_until(proc, lines, 2, timeout_s=60)
        assert resp, f"no tools/list reply; stderr:\n{''.join(err)[-2000:]}"
        assert {"remember", "recall", "forget", "reset_memories"} <= {
            t["name"] for t in resp["result"]["tools"]
        }
    finally:
        proc.kill()
        proc.wait(timeout=30)
