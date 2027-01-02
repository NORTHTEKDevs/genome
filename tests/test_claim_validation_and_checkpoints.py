# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for validate_claim, external journal checkpoints, and
claim/revoke race, revoke-after-claim, changed-digest, absent-checkpoint, and
joint DB+journal rollback cases."""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from genome.errors import ConfigError, MemoryNotFoundError
from genome.journal import (
    CallbackCheckpointStore,
    CheckpointError,
    FileCheckpointStore,
    Journal,
    JournalCheckpoint,
    journal_from_env,
    verify_journal_checkpoint,
)
from genome.memory.async_facade import AsyncMemory
from genome.memory.decisions import DecisionIntegrityError, RetryAuthorityError
from genome.memory.facade import Memory
from tests.memory._fake_embed import FakeEmbeddingProvider

KEY = b"test-journal-key"


def _sql(db: Path, statement: str, args: tuple = ()) -> None:
    con = sqlite3.connect(db)
    try:
        con.execute(statement, args)
        con.commit()
    finally:
        con.close()


def _open(
    tmp_path: Path,
    *,
    checkpoint=None,
    key: bytes | None = KEY,
    retry_integrity: str = "auto",
) -> Memory:
    return Memory(
        storage=tmp_path / "m.db",
        embedding_provider=FakeEmbeddingProvider(dim=16),
        journal=tmp_path / "m.journal",
        journal_key=key,
        journal_checkpoint=checkpoint,
        retry_integrity=retry_integrity,
    )


def _backup(tmp_path: Path) -> None:
    shutil.copy2(tmp_path / "m.db", tmp_path / "m.db.bak")
    shutil.copy2(tmp_path / "m.journal", tmp_path / "m.journal.bak")


def _restore(tmp_path: Path) -> None:
    for suffix in ("-wal", "-shm", "-journal"):
        Path(str(tmp_path / "m.db") + suffix).unlink(missing_ok=True)
    shutil.copy2(tmp_path / "m.db.bak", tmp_path / "m.db")
    shutil.copy2(tmp_path / "m.journal.bak", tmp_path / "m.journal")


# ---------------------------------------------------------------------------
# validate_claim
# ---------------------------------------------------------------------------


def test_validate_claim_succeeds_for_current_claim_and_fails_after_revoke(tmp_path):
    cp = tmp_path / "external" / "cp.json"
    with _open(tmp_path, checkpoint=cp) as m:
        orig = m.record_decision("approve", retry_authority="boss", issue_retry_token=True)
        claimed = m.claim_retry(orig.id, "retry", actor="boss", retry_token=orig.retry_token)

        res = m.validate_claim(claimed.id, actor="boss", retry_token=orig.retry_token)
        assert res["valid"] is True
        assert res["reason"] is None
        assert res["decision_id"] == claimed.id
        assert res["revises"] == orig.id
        assert res["journal_status"] == "verified"
        assert res["journal_keyed"] is True
        assert res["checkpoint_status"] == "verified"

        # Revoking either the original or the claimed id invalidates the claim.
        m.revoke_retry(claimed.id, reason="cancelled", revoked_by="boss")
        after = m.validate_claim(claimed.id, actor="boss", retry_token=orig.retry_token)
        assert after["valid"] is False
        assert after["reason"] == "revoked"
        assert after["journal_status"] == "verified"
        assert after["checkpoint_status"] == "verified"


def test_validate_claim_checks_identity_and_token_before_journal_and_checkpoint(tmp_path):
    cp = tmp_path / "external" / "cp.json"
    with _open(tmp_path, checkpoint=cp) as m:
        orig = m.record_decision("approve", retry_authority="boss", issue_retry_token=True)
        claimed = m.claim_retry(orig.id, "retry", actor="boss", retry_token=orig.retry_token)
        # Break both journal and checkpoint.
        (tmp_path / "m.journal").write_text("", encoding="utf-8")
        cp.unlink()

        for kwargs, expected_reason in (
            ({"actor": "eve", "retry_token": orig.retry_token}, "wrong_actor"),
            ({"actor": "boss", "retry_token": None}, "missing_token"),
            ({"actor": "boss", "retry_token": "grt_wrong"}, "wrong_token"),
        ):
            res = m.validate_claim(claimed.id, **kwargs)
            assert res["valid"] is False
            assert res["reason"] == expected_reason
            assert res["journal_status"] is None
            assert res["journal_keyed"] is None
            assert res["checkpoint_status"] is None


def test_validate_claim_rejects_initial_decision_superseded_claim_and_deleted_claim(tmp_path):
    with _open(tmp_path) as m:
        orig = m.record_decision("approve", retry_authority="boss")
        not_a_claim = m.validate_claim(orig.id, actor="boss")
        assert not_a_claim["valid"] is False
        assert not_a_claim["reason"] == "not_a_claim"
        assert not_a_claim["checkpoint_status"] is None

        first_claim = m.claim_retry(orig.id, "first", actor="boss")
        assert m.validate_claim(first_claim.id, actor="boss")["valid"] is True

        # Supersede first_claim with a newer retry -> first_claim is no longer current.
        second_claim = m.claim_retry(first_claim.id, "second", actor="boss")
        stale = m.validate_claim(first_claim.id, actor="boss")
        assert stale["valid"] is False
        assert stale["reason"] == "already_retried"
        assert m.validate_claim(second_claim.id, actor="boss")["valid"] is True

        # Deleting the claimed decision -> MemoryNotFoundError.
        m.admin_delete_decision(second_claim.id, reason="erased")
        with pytest.raises(MemoryNotFoundError):
            m.validate_claim(second_claim.id, actor="boss")


def test_validate_claim_detects_tampering_and_missing_key(tmp_path):
    with _open(tmp_path) as m:
        orig = m.record_decision("approve", retry_authority="boss")
        other = m.record_decision("unrelated")
        claimed = m.claim_retry(orig.id, "retry", actor="boss")
        _sql(tmp_path / "m.db", "UPDATE memories SET content = 'altered' WHERE id = ?", (other.id,))
        res = m.validate_claim(claimed.id, actor="boss")
        assert res["valid"] is False
        assert res["reason"] == "journal_integrity_failed"

    # Unkeyed journal fails closed with journal_key_missing.
    with Memory(
        storage=tmp_path / "unkeyed.db",
        embedding_provider=FakeEmbeddingProvider(dim=16),
        journal=tmp_path / "unkeyed.journal",
    ) as m:
        orig = m.record_decision("approve", retry_authority="boss")
        retried = m.retry_decision(orig.id, "retry", actor="boss")
        res = m.validate_claim(retried.id, actor="boss")
        assert res["valid"] is False
        assert res["reason"] == "journal_key_missing"


def test_validate_claim_async_http_and_mcp(tmp_path):
    cp = tmp_path / "external" / "cp.json"

    async def _run_async():
        async with AsyncMemory(
            storage=tmp_path / "a.db",
            embedding_provider=FakeEmbeddingProvider(dim=16),
            journal=tmp_path / "a.journal",
            journal_key=KEY,
            journal_checkpoint=cp,
        ) as m:
            d = await m.record_decision("one", retry_authority="boss", user_id="alice")
            c = await m.claim_retry(d.id, "two", actor="boss", user_id="alice")
            v = await m.validate_claim(c.id, actor="boss", user_id="alice")
            assert v["valid"] is True and v["checkpoint_status"] == "verified"

    asyncio.run(_run_async())

    # HTTP + MCP
    fastapi = pytest.importorskip("fastapi")
    assert fastapi is not None
    from fastapi.testclient import TestClient

    from genome.mcp import server as mcp_server
    from genome.server.app import create_app

    cp2 = tmp_path / "external" / "cp2.json"
    with _open(tmp_path, checkpoint=cp2) as m:
        app = create_app(memory=m)
        client = TestClient(app)
        d = m.record_decision("one", retry_authority="boss", user_id="alice")
        r = client.post(
            f"/v1/decisions/{d.id}/retry-claim",
            json={"outcome": "two", "actor": "boss", "user_id": "alice"},
        )
        assert r.status_code == 201
        claimed_id = r.json()["id"]

        v = client.post(
            f"/v1/decisions/{claimed_id}/validate-claim",
            json={"actor": "boss", "user_id": "alice"},
        )
        assert v.status_code == 200
        body = v.json()
        assert body["valid"] is True and body["checkpoint_status"] == "verified"

        # MCP
        prev = mcp_server._mem
        mcp_server._mem = m
        try:
            d2 = m.record_decision("mcp", retry_authority="boss", user_id="alice")
            claimed_mcp = json.loads(
                mcp_server.claim_retry(d2.id, "two", "boss", user_id="alice")
            )
            assert claimed_mcp["allowed"] is True
            assert claimed_mcp["checkpoint_status"] == "verified"
            assert "validate_claim" in claimed_mcp["next_step"]
            val_mcp = json.loads(
                mcp_server.validate_claim(
                    claimed_mcp["idempotency_key"], "boss", user_id="alice"
                )
            )
            assert val_mcp["valid"] is True
            assert val_mcp["checkpoint_status"] == "verified"
            m.revoke_retry(d2.id, reason="stop", user_id="alice")
            val_after = json.loads(
                mcp_server.validate_claim(
                    claimed_mcp["idempotency_key"], "boss", user_id="alice"
                )
            )
            assert val_after["valid"] is False and val_after["reason"] == "revoked"
        finally:
            mcp_server._mem = prev


# ---------------------------------------------------------------------------
# Case 1: Concurrent claim_retry and revoke_retry race
# ---------------------------------------------------------------------------


def test_concurrent_claim_retry_and_revoke_retry_race(tmp_path):
    cp = tmp_path / "external" / "cp.json"
    with _open(tmp_path, checkpoint=cp) as m1, _open(tmp_path, checkpoint=cp) as m2:
        for i in range(10):
            d = m1.record_decision("original", retry_authority="boss")
            barrier = threading.Barrier(2)
            out: dict[str, object] = {}

            def do_claim(b=barrier, did=d.id, res=out):
                b.wait()
                try:
                    c = m1.claim_retry(did, "retried", actor="boss")
                    res["claim"] = c.id
                except RetryAuthorityError as exc:
                    res["claim"] = exc.reason

            def do_revoke(b=barrier, did=d.id, res=out, step=i):
                b.wait()
                if step % 2 == 1:
                    time.sleep(0.01)
                m2.revoke_retry(did, reason="stop")
                res["retries_at_revoke"] = [
                    x.id for x in m2.list_decisions() if x.revises == did
                ]

            t1 = threading.Thread(target=do_claim)
            t2 = threading.Thread(target=do_revoke)
            t1.start()
            t2.start()
            t1.join(30)
            t2.join(30)
            assert not t1.is_alive() and not t2.is_alive()

            retries = [x.id for x in m1.list_decisions() if x.revises == d.id]
            assert retries == out["retries_at_revoke"]
            if out["claim"] == "revoked":
                assert retries == []
            else:
                assert retries == [out["claim"]]
                # Claim won before revoke; execution-time validate_claim now sees revoked.
                v = m1.validate_claim(str(out["claim"]), actor="boss")
                assert v["valid"] is False and v["reason"] == "revoked"
        assert m1.verify_journal().status == "verified"
        assert m1.verify_journal().checkpoint_status == "verified"


# ---------------------------------------------------------------------------
# Case 2: Revoke after claim (original and claimed ids)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["original", "claimed"])
def test_revoke_after_claim_original_and_new_decision(tmp_path, target):
    with _open(tmp_path) as m:
        orig = m.record_decision("original", retry_authority="boss")
        claimed = m.claim_retry(orig.id, "retried", actor="boss")
        first_id = orig.id if target == "original" else claimed.id
        other_id = claimed.id if target == "original" else orig.id

        rev = m.revoke_retry(first_id, reason="cancelled", revoked_by="boss")
        rev2 = m.revoke_retry(other_id, reason="again")
        assert rev.decision_id == orig.id
        assert rev2.id == rev.id
        assert m.get_decision(claimed.id).outcome == "retried"

        v = m.validate_claim(claimed.id, actor="boss")
        assert v["valid"] is False and v["reason"] == "revoked"
        with pytest.raises(RetryAuthorityError) as exc:
            m.claim_retry(claimed.id, "another", actor="boss")
        assert exc.value.reason == "revoked"


# ---------------------------------------------------------------------------
# Case 3: Changed digest
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["journal_line", "other_decision", "target_decision"])
def test_changed_digest_blocks_claim_and_validate(tmp_path, kind):
    with _open(tmp_path) as m:
        d = m.record_decision("original", retry_authority="boss")
        other = m.record_decision("other")
        if kind == "journal_line":
            jpath = tmp_path / "m.journal"
            lines = [json.loads(x) for x in jpath.read_text(encoding="utf-8").splitlines() if x]
            lines[-1]["line_hash"] = "0" * 64
            jpath.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        elif kind == "other_decision":
            _sql(tmp_path / "m.db", "UPDATE memories SET content = 'x' WHERE id = ?", (other.id,))
        else:
            _sql(tmp_path / "m.db", "UPDATE memories SET content = 'x' WHERE id = ?", (d.id,))

        chk = m.check_retry_execution(d.id, actor="boss")
        assert chk["allowed"] is False
        if kind == "target_decision":
            assert chk["reason"] == "decision_integrity_failed"
            with pytest.raises(DecisionIntegrityError):
                m.claim_retry(d.id, "retried", actor="boss")
        else:
            assert chk["reason"] == "journal_integrity_failed"
            with pytest.raises(RetryAuthorityError) as exc:
                m.claim_retry(d.id, "retried", actor="boss")
            assert exc.value.reason == "journal_integrity_failed"


# ---------------------------------------------------------------------------
# Case 4 & 5: External checkpoints, absent checkpoint, unreachable, joint rollback
# ---------------------------------------------------------------------------


def test_default_without_checkpoint_is_unchanged(tmp_path):
    with _open(tmp_path) as m:
        d = m.record_decision("original", retry_authority="boss")
        chk = m.check_retry_execution(d.id, actor="boss")
        assert chk["allowed"] is True
        assert chk["checkpoint_status"] == "not_configured"
        c = m.claim_retry(d.id, "retried", actor="boss")
        val = m.validate_claim(c.id, actor="boss")
        assert val["valid"] is True and val["checkpoint_status"] == "not_configured"
        assert m.verify_journal().checkpoint_status == "not_configured"


def test_configured_absent_checkpoint_fails_closed(tmp_path):
    cp_path = tmp_path / "external" / "cp.json"
    with _open(tmp_path, checkpoint=cp_path) as m:
        d = m.record_decision("original", retry_authority="boss")
        # Simulate external checkpoint missing / deleted.
        cp_path.unlink()

        jchk = m.verify_journal()
        assert jchk.status == "failed" and jchk.checkpoint_status == "missing"

        chk = m.check_retry_execution(d.id, actor="boss")
        assert chk["allowed"] is False
        assert chk["reason"] == "checkpoint_missing"
        assert chk["checkpoint_status"] == "missing"

        with pytest.raises(RetryAuthorityError) as exc:
            m.claim_retry(d.id, "retried", actor="boss")
        assert exc.value.reason == "checkpoint_missing"

        # Operator can re-publish after confirming integrity.
        published = m.publish_journal_checkpoint()
        assert published is not None and published.seq >= 1
        assert m.check_retry_execution(d.id, actor="boss")["allowed"] is True


def test_configured_unreachable_checkpoint_fails_closed(tmp_path):
    fail = False
    saved: list[JournalCheckpoint] = []

    def pub(cp: JournalCheckpoint) -> None:
        saved.append(cp)

    def load() -> JournalCheckpoint | None:
        if fail:
            raise OSError("checkpoint service unreachable")
        return saved[-1] if saved else None

    store = CallbackCheckpointStore(publish=pub, load=load)
    with _open(tmp_path, checkpoint=store) as m:
        d = m.record_decision("original", retry_authority="boss")
        c = m.claim_retry(d.id, "retried", actor="boss")
        fail = True

        chk = m.check_retry_execution(c.id, actor="boss")
        assert chk["allowed"] is False
        assert chk["reason"] == "checkpoint_unreachable"
        assert chk["checkpoint_status"] == "unreachable"

        val = m.validate_claim(c.id, actor="boss")
        assert val["valid"] is False
        assert val["reason"] == "checkpoint_unreachable"

        with pytest.raises(RetryAuthorityError) as exc:
            m.claim_retry(c.id, "again", actor="boss")
        assert exc.value.reason == "checkpoint_unreachable"


@pytest.mark.parametrize("after", ["revocation", "claim"])
def test_joint_rollback_of_db_and_journal_detected_by_external_checkpoint(tmp_path, after):
    cp_path = tmp_path / "external" / "cp.json"
    with _open(tmp_path, checkpoint=cp_path) as m:
        d = m.record_decision("original", retry_authority="boss")
    _backup(tmp_path)

    with _open(tmp_path, checkpoint=cp_path) as m:
        if after == "revocation":
            m.revoke_retry(d.id, reason="cancelled")
        else:
            m.claim_retry(d.id, "first claim", actor="boss")

    # Roll back BOTH database and journal tail, leaving external checkpoint intact.
    _restore(tmp_path)

    with _open(tmp_path, checkpoint=cp_path) as m:
        jchk = m.verify_journal()
        assert jchk.status == "failed" and jchk.checkpoint_status == "mismatch"

        chk = m.check_retry_execution(d.id, actor="boss")
        assert chk["allowed"] is False
        assert chk["reason"] == "checkpoint_mismatch"
        assert chk["checkpoint_status"] == "mismatch"

        with pytest.raises(RetryAuthorityError) as exc:
            m.claim_retry(d.id, "claim after rollback", actor="boss")
        assert exc.value.reason == "checkpoint_mismatch"

        audit = m.decision_audit(d.id)
        assert audit["journal"]["status"] == "failed"
        assert audit["journal"]["checkpoint_status"] == "mismatch"


def test_checkpoint_allows_later_appends_and_rejects_regression_and_fork(tmp_path):
    cp_path = tmp_path / "external" / "cp.json"
    cp_store = FileCheckpointStore(cp_path)
    jpath = tmp_path / "j.jsonl"
    j = Journal(jpath, key=KEY, checkpoint=cp_store)
    j.append({"op": "add", "id": "1"})
    cp1 = cp_store.load()
    assert cp1 is not None and cp1.seq == 1
    j.append({"op": "add", "id": "2"})
    cp2 = cp_store.load()
    assert cp2 is not None and cp2.seq == 2

    # History membership: cp1 is still valid even after seq 2 was appended!
    ok, _ = verify_journal_checkpoint(jpath, cp1, key=KEY)
    assert ok is True

    # Monotonic publish refuses regression and fork.
    with pytest.raises(CheckpointError):
        cp_store.publish(cp1)
    with pytest.raises(CheckpointError):
        cp_store.publish(JournalCheckpoint(seq=2, line_hash="f" * 64))
    # Idempotent re-publish of the same (seq, hash) succeeds.
    cp_store.publish(cp2)


def test_crash_during_checkpoint_publish_fails_closed(tmp_path):
    fail_publish = False
    saved: list[JournalCheckpoint] = []

    def pub(cp: JournalCheckpoint) -> None:
        if fail_publish:
            raise OSError("external store timeout")
        saved.append(cp)

    store = CallbackCheckpointStore(publish=pub, load=lambda: saved[-1] if saved else None)
    with _open(tmp_path, checkpoint=store) as m:
        d = m.record_decision("original", retry_authority="boss")
        fail_publish = True
        with pytest.raises(OSError, match="timeout"):
            m.add("uncommitted write")
        # Local journal is 1 line ahead of DB -> strict check fails closed!
        fail_publish = False
        assert m.verify_journal().status == "failed"
        chk = m.check_retry_execution(d.id, actor="boss")
        assert chk["allowed"] is False
        assert chk["reason"] == "journal_integrity_failed"


def test_journal_checkpoint_env_and_mcp_client_config(tmp_path, monkeypatch):
    monkeypatch.delenv("GENOME_JOURNAL", raising=False)
    monkeypatch.delenv("GENOME_JOURNAL_KEY", raising=False)
    monkeypatch.setenv("GENOME_JOURNAL_CHECKPOINT", str(tmp_path / "cp.json"))
    with pytest.raises(ConfigError):
        journal_from_env()

    monkeypatch.setenv("GENOME_JOURNAL", str(tmp_path / "m.journal"))
    cfg = journal_from_env()
    assert cfg["journal_checkpoint"] == str(tmp_path / "cp.json")

    from genome.mcp import server

    mcp_cfg = server.client_config()["mcpServers"]["genome"]["env"]
    assert mcp_cfg["GENOME_JOURNAL_CHECKPOINT"] == str((tmp_path / "cp.json").resolve())
