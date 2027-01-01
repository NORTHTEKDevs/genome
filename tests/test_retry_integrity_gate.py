# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Tests for the keyed-journal retry integrity gate, check_retry_execution, and claim_retry."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from genome.errors import ConfigError
from genome.journal import JournalCheck
from genome.mcp import server
from genome.mcp.decision_replies import INSTRUCTIONS
from genome.memory.async_facade import AsyncMemory
from genome.memory.by_name import retry_decision_with_facts
from genome.memory.decisions import RetryAuthorityError
from genome.memory.facade import Memory
from genome.memory.retry_integrity import retry_integrity_from_env
from tests.memory._fake_embed import FakeEmbeddingProvider


@pytest.fixture
def opened(tmp_path, monkeypatch):
    memories = []
    monkeypatch.delenv("GENOME_RETRY_INTEGRITY", raising=False)

    def open_(mode="keyed", **kwargs):
        if mode != "none":
            kwargs.setdefault("journal", tmp_path / "m.journal")
        if mode == "keyed":
            kwargs.setdefault("journal_key", b"secret")
        m = Memory(
            storage=tmp_path / "m.db",
            embedding_provider=FakeEmbeddingProvider(dim=16),
            **kwargs,
        )
        memories.append(m)
        monkeypatch.setattr(server, "_mem", m)
        return m

    yield open_
    for m in memories:
        m.close()


def _sql(tmp_path, statement, *args):
    with sqlite3.connect(tmp_path / "m.db") as con:
        con.execute(statement, args)


def _deleted_revocation(m, tmp_path, **kwargs):
    d = m.record_decision("one", retry_authority="boss", user_id="alice", **kwargs)
    m.revoke_retry(d.id, reason="closed")
    _sql(tmp_path, "DELETE FROM memories WHERE operator = 'retry_revocation'")
    return d


@pytest.mark.parametrize("path", ["retry", "revises", "claim"])
def test_deleted_revocation_blocks_every_retry_path_and_saves_refusal(opened, tmp_path, path):
    m = opened()
    d = _deleted_revocation(m, tmp_path, issue_retry_token=True)
    before = (tmp_path / "m.journal").read_bytes()
    check = m.check_retry_execution(
        d.id, actor="boss", retry_token=d.retry_token, user_id="alice"
    )
    assert check["allowed"] is False
    assert check["reason"] == "journal_integrity_failed"
    assert check["journal_status"] == "failed"
    assert check["journal_keyed"] is True
    assert (tmp_path / "m.journal").read_bytes() == before
    assert not m.may_retry_decision(d.id, actor="boss", retry_token=d.retry_token)

    with pytest.raises(RetryAuthorityError) as exc:
        if path == "revises":
            m.record_decision("two", revises=d.id, decided_by="boss", retry_token=d.retry_token)
        elif path == "claim":
            m.claim_retry(d.id, "two", actor="boss", retry_token=d.retry_token)
        else:
            m.retry_decision(d.id, "two", actor="boss", retry_token=d.retry_token)
    assert exc.value.reason == "journal_integrity_failed"

    # Reads, audits, and revokes continue to work while the journal is broken.
    assert m.get_decision(d.id, user_id="alice") is not None
    audit = m.decision_audit(d.id, user_id="alice")
    saved = audit["refused_retries"]["saved"]
    assert [r["reason"] for r in saved] == ["journal_integrity_failed"]
    assert d.retry_token not in json.dumps(audit)
    assert audit["journal"]["status"] == "failed"
    assert not [x for x in m.list_decisions() if x.revises == d.id]
    assert m.revoke_retry(d.id, reason="re-revoke", user_id="alice").decision_id == d.id


def test_unauthorized_caller_checked_before_journal(opened, tmp_path):
    m = opened()
    d = _deleted_revocation(m, tmp_path, issue_retry_token=True)
    bad_actor = m.check_retry_execution(d.id, actor="eve", retry_token=d.retry_token)
    assert bad_actor["allowed"] is False
    assert bad_actor["reason"] == "wrong_actor"
    assert bad_actor["journal_status"] is None
    assert bad_actor["journal_keyed"] is None

    bad_token = m.check_retry_execution(d.id, actor="boss", retry_token="grt_wrong")
    assert bad_token["allowed"] is False
    assert bad_token["reason"] == "wrong_token"
    assert bad_token["journal_status"] is None

    with pytest.raises(RetryAuthorityError) as exc:
        m.claim_retry(d.id, "two", actor="eve", retry_token=d.retry_token)
    assert exc.value.reason == "wrong_actor"


def test_authorize_retry_blocks_before_saving_facts(opened, tmp_path):
    m = opened()
    e = m.find_or_create_entity("order 1042", user_id="alice")
    d = m.record_decision("approve", entity_id=e.id, retry_authority="boss", user_id="alice")
    m.revoke_retry(d.id, reason="closed", user_id="alice")
    _sql(tmp_path, "DELETE FROM memories WHERE operator = 'retry_revocation'")
    facts_before = m.current_facts(e.id, user_id="alice")
    with pytest.raises(RetryAuthorityError) as exc:
        retry_decision_with_facts(
            m, d.id, "deny", actor="boss", facts={"status": "tampered"}, user_id="alice"
        )
    assert exc.value.reason == "journal_integrity_failed"
    assert m.current_facts(e.id, user_id="alice") == facts_before


def test_clean_claim_is_read_only_until_claimed_and_only_once(opened):
    m = opened()
    d = m.record_decision("one", retry_authority="boss")
    assert m.check_retry_execution(d.id, actor="boss")["allowed"] is True
    assert m.check_retry_execution(d.id, actor="boss")["allowed"] is True
    second = m.claim_retry(d.id, "two", actor="boss")
    assert second.revises == d.id
    assert m.verify_journal().status == "verified"
    with pytest.raises(RetryAuthorityError) as exc:
        m.claim_retry(d.id, "three", actor="boss")
    assert exc.value.reason == "already_retried"
    assert m.claim_retry(second.id, "three", actor="boss").revises == second.id


@pytest.mark.parametrize("mode", ["none", "unkeyed"])
def test_missing_key_preserves_normal_retries_but_strict_calls_refuse(opened, mode):
    m = opened(mode)
    d = m.record_decision("one", retry_authority="boss")
    check = m.check_retry_execution(d.id, actor="boss")
    assert check["allowed"] is False and check["reason"] == "journal_key_missing"
    with pytest.raises(RetryAuthorityError) as exc:
        m.claim_retry(d.id, "two", actor="boss")
    assert exc.value.reason == "journal_key_missing"
    assert m.retry_decision(d.id, "two", actor="boss").revises == d.id


def test_operator_policy_require_and_warn(opened, tmp_path):
    m_req = opened("none", retry_integrity="require")
    d_req = m_req.record_decision("one", retry_authority="boss")
    assert not m_req.may_retry_decision(d_req.id, actor="boss")
    with pytest.raises(RetryAuthorityError) as exc:
        m_req.retry_decision(d_req.id, "two", actor="boss")
    assert exc.value.reason == "journal_key_missing"
    assert [r["reason"] for r in m_req.decision_audit(d_req.id)["refused_retries"]["saved"]] == [
        "journal_key_missing"
    ]

    with pytest.raises(ValueError, match="retry_integrity"):
        Memory(embedding_provider=FakeEmbeddingProvider(dim=16), retry_integrity="bogus")


def test_warn_restores_old_behavior_but_not_for_explicit_claims(opened, tmp_path):
    m = opened(retry_integrity="warn")
    d = _deleted_revocation(m, tmp_path)
    assert m.check_retry_execution(d.id, actor="boss")["allowed"] is False
    with pytest.raises(RetryAuthorityError) as exc:
        m.claim_retry(d.id, "two", actor="boss")
    assert exc.value.reason == "journal_integrity_failed"
    assert m.retry_decision(d.id, "two", actor="boss").revises == d.id


def test_retry_integrity_env_and_mcp_client_config(monkeypatch):
    monkeypatch.delenv("GENOME_RETRY_INTEGRITY", raising=False)
    assert retry_integrity_from_env() == {}
    monkeypatch.setenv("GENOME_RETRY_INTEGRITY", "REQUIRE")
    assert retry_integrity_from_env() == {"retry_integrity": "require"}
    cfg = server.client_config()["mcpServers"]["genome"]["env"]
    assert cfg["GENOME_RETRY_INTEGRITY"] == "REQUIRE"
    monkeypatch.setenv("GENOME_RETRY_INTEGRITY", "invalid")
    with pytest.raises(ConfigError):
        retry_integrity_from_env()


@pytest.mark.parametrize("damage", ["edit", "remove", "empty"])
def test_damaged_journal_blocks(opened, tmp_path, damage):
    m = opened()
    d = m.record_decision("one", retry_authority="boss")
    p = tmp_path / "m.journal"
    if damage == "edit":
        lines = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        lines[0]["line_hash"] = "0" * 64
        p.write_text(json.dumps(lines[0]) + "\n", encoding="utf-8")
    elif damage == "remove":
        p.unlink()
    else:
        p.write_text("", encoding="utf-8")
    with pytest.raises(RetryAuthorityError) as exc:
        m.retry_decision(d.id, "two", actor="boss")
    assert exc.value.reason == "journal_integrity_failed"


def test_wrong_key_blocks_claim(opened):
    m = opened(decision_key=b"decisions")
    d = m.record_decision("one", issue_retry_token=True)
    m.store.journal._key = b"wrong"
    with pytest.raises(RetryAuthorityError) as exc:
        m.claim_retry(d.id, "two", actor="boss", retry_token=d.retry_token)
    assert exc.value.reason == "journal_integrity_failed"


@pytest.mark.parametrize("raise_error", [False, True])
def test_inconclusive_or_exception_fails_closed(opened, monkeypatch, raise_error):
    import genome.journal as journal

    m = opened()
    d = m.record_decision("one", retry_authority="boss")

    def fake(_):
        if raise_error:
            raise OSError("unreadable")
        return JournalCheck("inconclusive", "busy"), []

    monkeypatch.setattr(journal, "check_journal", fake)
    with pytest.raises(RetryAuthorityError) as exc:
        m.retry_decision(d.id, "two", actor="boss")
    assert exc.value.reason == "journal_integrity_failed"


@pytest.mark.parametrize("change", ["tamper", "revoke"])
def test_change_before_locked_write_is_caught(opened, tmp_path, monkeypatch, change):
    import genome.memory.decisions as decisions

    m = opened()
    d = m.record_decision("one", retry_authority="boss")
    real = decisions._write_decision

    def before_write(*args, **kwargs):
        m.revoke_retry(d.id, reason="closed")
        if change == "tamper":
            _sql(tmp_path, "DELETE FROM memories WHERE operator = 'retry_revocation'")
        return real(*args, **kwargs)

    monkeypatch.setattr(decisions, "_write_decision", before_write)
    with pytest.raises(RetryAuthorityError) as exc:
        m.claim_retry(d.id, "two", actor="boss")
    assert exc.value.reason == ("journal_integrity_failed" if change == "tamper" else "revoked")


def test_concurrent_claims_allow_only_one(opened):
    m = opened()
    d = m.record_decision("one", retry_authority="boss")

    def claim(i):
        try:
            m.claim_retry(d.id, str(i), actor="boss")
            return True
        except RetryAuthorityError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(claim, range(4))) == 1
    assert m.verify_journal().status == "verified"


def test_separate_process_claims_on_sqlite_allow_only_one(tmp_path):
    db = tmp_path / "m.db"
    journal = tmp_path / "m.journal"
    with Memory(
        storage=db,
        embedding_provider=FakeEmbeddingProvider(dim=16),
        journal=journal,
        journal_key=b"secret",
    ) as m:
        d = m.record_decision("one", retry_authority="boss", user_id="alice")

    worker = """
import json, sys, time
from pathlib import Path
from genome.memory.decisions import RetryAuthorityError
from genome.memory.facade import Memory
from tests.memory._fake_embed import FakeEmbeddingProvider

db, journal, dec_id, idx = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
with Memory(
    storage=Path(db),
    embedding_provider=FakeEmbeddingProvider(dim=16),
    journal=Path(journal),
    journal_key=b"secret",
) as m:
    try:
        r = m.claim_retry(dec_id, f"proc-{idx}", actor="boss", user_id="alice")
        print(json.dumps({"ok": True, "id": r.id}))
    except RetryAuthorityError as exc:
        print(json.dumps({"ok": False, "reason": exc.reason}))
"""
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker, str(db), str(journal), d.id, str(i)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        for i in range(4)
    ]
    results = []
    for p in procs:
        out, err = p.communicate(timeout=30)
        assert p.returncode == 0, err
        results.append(json.loads(out.strip()))

    assert sum(1 for r in results if r["ok"]) == 1
    assert all(r["reason"] == "already_retried" for r in results if not r["ok"])
    with Memory(
        storage=db,
        embedding_provider=FakeEmbeddingProvider(dim=16),
        journal=journal,
        journal_key=b"secret",
    ) as m:
        assert m.verify_journal().status == "verified"
        retries = [x for x in m.list_decisions(user_id="alice") if x.revises == d.id]
        assert len(retries) == 1


def test_rollback_when_claim_write_fails_leaves_journal_verified(opened, monkeypatch):
    m = opened()
    d = m.record_decision("one", retry_authority="boss")
    real_add = m.store.inner.add

    def fail_once(record):
        monkeypatch.setattr(m.store.inner, "add", real_add)
        raise RuntimeError("disk full")

    monkeypatch.setattr(m.store.inner, "add", fail_once)
    with pytest.raises(RuntimeError, match="disk full"):
        m.claim_retry(d.id, "two", actor="boss")

    assert m.verify_journal().status == "verified"
    assert not [x for x in m.list_decisions() if x.revises == d.id]
    # Retry still succeeds cleanly once the transient write failure clears.
    claimed = m.claim_retry(d.id, "two", actor="boss")
    assert claimed.revises == d.id
    assert m.verify_journal().status == "verified"


def test_refusal_does_not_prevent_later_retry_after_repair(opened, tmp_path):
    m = opened()
    d = m.record_decision("one", retry_authority="boss")
    other = m.record_decision("other", user_id="bob")
    with sqlite3.connect(tmp_path / "m.db") as con:
        row = con.execute(
            "SELECT id, content FROM memories WHERE id = ?", (other.id,)
        ).fetchone()
        con.execute("UPDATE memories SET content = 'altered' WHERE id = ?", (row[0],))
    with pytest.raises(RetryAuthorityError):
        m.retry_decision(d.id, "two", actor="boss")
    _sql(tmp_path, "UPDATE memories SET content = ? WHERE id = ?", row[1], row[0])
    assert m.verify_journal().status == "verified"
    assert m.retry_decision(d.id, "two", actor="boss").revises == d.id


def test_async_facade_supports_keyed_journal_and_claim_retry(tmp_path):
    async def run():
        async with AsyncMemory(
            storage=tmp_path / "a.db",
            embedding_provider=FakeEmbeddingProvider(dim=16),
            journal=tmp_path / "a.journal",
            journal_key=b"secret",
            retry_integrity="require",
        ) as m:
            d = await m.record_decision("one", retry_authority="boss", user_id="alice")
            chk = await m.check_retry_execution(d.id, actor="boss", user_id="alice")
            assert chk["allowed"] is True
            claimed = await m.claim_retry(d.id, "two", actor="boss", user_id="alice")
            assert claimed.revises == d.id
            assert (await m.verify_journal()).status == "verified"

    asyncio.run(run())


def test_http_and_mcp(opened, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from genome.server.app import create_app

    assert "claim_retry" in INSTRUCTIONS
    m = opened()
    client = TestClient(create_app(memory=m))
    good = m.record_decision(
        "good", retry_authority="boss", user_id="alice", issue_retry_token=True
    )
    body = {"actor": "boss", "retry_token": good.retry_token, "user_id": "alice"}
    base = "/v1/decisions/" + good.id

    r_check = client.post(base + "/retry-check", json=body)
    assert r_check.status_code == 200
    assert r_check.json()["allowed"] is True
    assert client.post(base + "/retry-check", json={**body, "user_id": "bob"}).status_code == 404

    r_claim = client.post(base + "/retry-claim", json={**body, "outcome": "again"})
    assert r_claim.status_code == 201
    assert r_claim.json()["revises"] == good.id
    assert client.post(base + "/retry-claim", json={**body, "outcome": "again"}).status_code == 403

    mcp_dec = m.record_decision("mcp", retry_authority="boss", user_id="alice")
    mcp_chk = json.loads(server.check_retry_execution(mcp_dec.id, "boss", user_id="alice"))
    assert mcp_chk["allowed"] is True
    mcp_claim = json.loads(server.claim_retry(mcp_dec.id, "next", "boss", user_id="alice"))
    assert mcp_claim["allowed"] is True
    assert mcp_claim["idempotency_key"] == mcp_claim["decision"]["id"]

    bad = _deleted_revocation(m, tmp_path, issue_retry_token=True)
    body = {"actor": "boss", "retry_token": bad.retry_token, "user_id": "alice"}
    base = "/v1/decisions/" + bad.id
    r_bad_check = client.post(base + "/retry-check", json=body)
    assert r_bad_check.status_code == 200
    assert r_bad_check.json()["allowed"] is False
    assert r_bad_check.json()["reason"] == "journal_integrity_failed"
    assert client.post(base + "/retry-claim", json={**body, "outcome": "again"}).status_code == 403
    assert client.post(base + "/retry", json={**body, "outcome": "again"}).status_code == 403

    refused = json.loads(
        server.claim_retry(bad.id, "next", "boss", retry_token=bad.retry_token, user_id="alice")
    )
    assert refused["allowed"] is False and refused["reason"] == "journal_integrity_failed"
    legacy = server.retry_decision(
        bad.id, "next", "boss", retry_token=bad.retry_token, user_id="alice"
    )
    assert legacy.startswith("Retry refused")

    unauth = client.post(base + "/retry-check", json={"actor": "eve", "user_id": "alice"}).json()
    assert unauth["allowed"] is False
    assert unauth["reason"] == "wrong_actor"
    assert unauth["journal_status"] is None
