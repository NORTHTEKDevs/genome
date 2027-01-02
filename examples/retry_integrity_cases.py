#!/usr/bin/env python3
"""Standalone runnable demonstration of GENOME retry integrity cases.

Covers:
  1. Concurrent claim_retry and revoke_retry race (serialized on SQLite)
  2. Revoke after claim + execution-time validate_claim (and idempotency-key limit)
  3. Changed digest (tampered journal line or decision record)
  4. Absent external checkpoint (fails closed when configured)
  5. Joint rollback of database + journal tail (undetected locally, caught by external checkpoint)

Run:
    python examples/retry_integrity_cases.py

Uses a temporary directory and a local stub embedder (no model download needed).
"""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from genome.journal import FileCheckpointStore
from genome.memory.decisions import DecisionIntegrityError, RetryAuthorityError
from genome.memory.facade import Memory

KEY = b"example-journal-hmac-key"


class StubEmbedder:
    dim = 16
    model_name = "stub"

    def encode(self, text: str) -> np.ndarray:
        return np.ones(16, dtype=np.float32) / 4.0

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.encode(t) for t in texts])


def _open(root: Path, *, checkpoint: Path | None = None) -> Memory:
    return Memory(
        storage=root / "memory.db",
        embedding_provider=StubEmbedder(),
        journal=root / "journal.jsonl",
        journal_key=KEY,
        journal_checkpoint=FileCheckpointStore(checkpoint) if checkpoint else None,
    )


def _sql(db: Path, statement: str, args: tuple = ()) -> None:
    con = sqlite3.connect(db)
    try:
        con.execute(statement, args)
        con.commit()
    finally:
        con.close()


def case_1_claim_revoke_race() -> None:
    print("1. Concurrent claim_retry and revoke_retry")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cp = root / "external_boundary" / "checkpoint.json"
        outcomes: Counter[str] = Counter()
        with _open(root, checkpoint=cp) as m1, _open(root, checkpoint=cp) as m2:
            for i in range(10):
                d = m1.record_decision("original", retry_authority="boss")
                barrier = threading.Barrier(2)
                result: dict[str, object] = {}

                def claim(b=barrier, did=d.id, res=result):
                    b.wait()
                    try:
                        c = m1.claim_retry(did, "retried", actor="boss")
                        res["claim"] = c.id
                    except RetryAuthorityError as exc:
                        res["claim"] = f"refused:{exc.reason}"

                def revoke(b=barrier, did=d.id, res=result, step=i):
                    b.wait()
                    if step % 2:
                        time.sleep(0.01)
                    m2.revoke_retry(did, reason="stop")
                    res["at_revoke"] = [x.id for x in m2.list_decisions() if x.revises == did]

                t1, t2 = threading.Thread(target=claim), threading.Thread(target=revoke)
                t1.start()
                t2.start()
                t1.join(30)
                t2.join(30)
                retries = [x.id for x in m1.list_decisions() if x.revises == d.id]
                assert retries == result["at_revoke"]
                outcomes["refused" if str(result["claim"]).startswith("refused") else "claimed"] += 1
        print("  outcomes:", dict(outcomes))


def case_2_revoke_after_claim() -> None:
    print("2. Revoke after claim + execution-time validate_claim")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cp = root / "external_boundary" / "checkpoint.json"
        with _open(root, checkpoint=cp) as m:
            d = m.record_decision("original", retry_authority="boss", issue_retry_token=True)
            claimed = m.claim_retry(d.id, "retried", actor="boss", retry_token=d.retry_token)
            before = m.validate_claim(claimed.id, actor="boss", retry_token=d.retry_token)
            print("  validate_claim before revoke:", before["valid"], before["checkpoint_status"])
            assert before["valid"] is True

            m.revoke_retry(claimed.id, reason="cancelled", revoked_by="boss")
            after = m.validate_claim(claimed.id, actor="boss", retry_token=d.retry_token)
            print("  validate_claim after revoke:", after["valid"], after["reason"])
            assert after["valid"] is False and after["reason"] == "revoked"


def case_3_changed_digest() -> None:
    print("3. Changed digest (tampered journal or record)")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with _open(root) as m:
            d = m.record_decision("original", retry_authority="boss")
            other = m.record_decision("other")
            _sql(root / "memory.db", "UPDATE memories SET content = 'tampered' WHERE id = ?", (other.id,))
            chk = m.check_retry_execution(d.id, actor="boss")
            print("  check after DB edit:", chk["allowed"], chk["reason"])
            assert chk["allowed"] is False and chk["reason"] == "journal_integrity_failed"

        root2 = Path(tmp) / "target"
        root2.mkdir()
        with _open(root2) as m:
            d = m.record_decision("original", retry_authority="boss")
            _sql(root2 / "memory.db", "UPDATE memories SET content = 'tampered' WHERE id = ?", (d.id,))
            try:
                m.claim_retry(d.id, "retried", actor="boss")
            except DecisionIntegrityError:
                print("  claim after target edit: refused (DecisionIntegrityError)")
            else:
                raise AssertionError("expected DecisionIntegrityError")


def case_4_absent_checkpoint() -> None:
    print("4. Absent external checkpoint")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cp = root / "external_boundary" / "checkpoint.json"
        with _open(root, checkpoint=cp) as m:
            d = m.record_decision("original", retry_authority="boss")
            cp.unlink()
            chk = m.check_retry_execution(d.id, actor="boss")
            print("  check with absent checkpoint:", chk["allowed"], chk["reason"], chk["checkpoint_status"])
            assert chk["allowed"] is False and chk["reason"] == "checkpoint_missing"


def case_5_joint_rollback() -> None:
    print("5. Joint rollback of database + journal tail")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cp = root / "external_boundary" / "checkpoint.json"
        with _open(root, checkpoint=cp) as m:
            d = m.record_decision("original", retry_authority="boss")
        shutil.copy2(root / "memory.db", root / "memory.db.bak")
        shutil.copy2(root / "journal.jsonl", root / "journal.jsonl.bak")

        with _open(root, checkpoint=cp) as m:
            m.revoke_retry(d.id, reason="cancelled")

        # Restore both DB and journal tail; external checkpoint remains at seq 2.
        for suffix in ("-wal", "-shm", "-journal"):
            Path(str(root / "memory.db") + suffix).unlink(missing_ok=True)
        shutil.copy2(root / "memory.db.bak", root / "memory.db")
        shutil.copy2(root / "journal.jsonl.bak", root / "journal.jsonl")

        # Without checkpoint, local journal verifies; with external checkpoint, rollback is caught.
        with _open(root) as m_no_cp:
            print("  without external checkpoint:", m_no_cp.verify_journal().status)
            assert m_no_cp.verify_journal().status == "verified"

        with _open(root, checkpoint=cp) as m_with_cp:
            chk = m_with_cp.check_retry_execution(d.id, actor="boss")
            print("  with external checkpoint:", chk["allowed"], chk["reason"], chk["checkpoint_status"])
            assert chk["allowed"] is False and chk["reason"] == "checkpoint_mismatch"


def main() -> None:
    case_1_claim_revoke_race()
    case_2_revoke_after_claim()
    case_3_changed_digest()
    case_4_absent_checkpoint()
    case_5_joint_rollback()
    print("All 5 cases verified.")


if __name__ == "__main__":
    main()
