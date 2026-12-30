# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Noticing records that were removed from the database behind GENOME's back.

A revocation is one row. Without this check, deleting it brings retries back and the
audit still says everything is in order.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time

import pytest

from genome import journal as journal_module
from genome.errors import ConfigError
from genome.journal import journal_from_env
from genome.mcp import server
from genome.memory.async_facade import AsyncMemory
from genome.memory.facade import Memory
from tests.memory._fake_embed import FakeEmbeddingProvider


def _open(tmp_path, **kwargs) -> Memory:
    return Memory(
        storage=tmp_path / "m.db", embedding_provider=FakeEmbeddingProvider(dim=16),
        **{"journal": tmp_path / "m.journal", "journal_key": b"j", **kwargs},
    )


@pytest.fixture
def mem(tmp_path, monkeypatch):
    monkeypatch.setattr(journal_module, "_CHECK_PAUSE_SECONDS", 0.01)
    m = _open(tmp_path)
    monkeypatch.setattr(server, "_mem", m)
    yield m
    m.close()


def _sql(tmp_path, statement, *args) -> int:
    con = sqlite3.connect(tmp_path / "m.db")
    try:
        changed = con.execute(statement, args).rowcount
        con.commit()
        return changed
    finally:
        con.close()


def test_a_deleted_revocation_is_named_in_the_audit_of_its_chain_only(mem, tmp_path):
    first = mem.record_decision("one", retry_authority="boss", user_id="alice")
    second = mem.retry_decision(first.id, "two", actor="boss")
    other = mem.record_decision("other", user_id="bob")
    revocation = mem.revoke_retry(first.id, reason="closed")
    report = mem.decision_audit(second.id)
    assert report["journal"]["status"] == "verified" and report["journal"]["affected"] == []
    assert "Journal: verified" in "\n".join(report["summary"])

    assert _sql(tmp_path, "DELETE FROM memories WHERE operator = 'retry_revocation'") == 1
    check = mem.verify_journal()
    assert (check.status, check.missing, check.changed, check.unexpected) == ("failed", 1, 0, 0)
    for decision in (first, second):
        report = mem.decision_audit(decision.id)
        assert report["journal"]["affected"] == [
            {"id": revocation.id, "kind": "retry_revocation", "problem": "missing"}
        ]
        assert report["summary"][0].startswith("WARNING: the journal check failed")
        assert "revocation of its retries was removed" not in report["summary"][0]
        assert any(
            s.startswith("WARNING") and "was removed from the database" in s
            and revocation.id in s for s in report["summary"]
        )
    theirs = mem.decision_audit(other.id)
    assert theirs["journal"]["status"] == "failed" and theirs["journal"]["affected"] == []
    assert revocation.id not in json.dumps(theirs)
    shown = json.loads(server.audit_decision(second.id, user_id="alice"))
    assert shown["summary"][0].startswith("WARNING")


def test_edits_and_additions_are_told_apart(mem, tmp_path):
    decision = mem.record_decision("one")
    _sql(tmp_path, "UPDATE memories SET content = 'x' WHERE id = ?", decision.id)
    report = mem.decision_audit(decision.id)["journal"]
    assert [a["problem"] for a in report["affected"]] == ["changed"]
    mem.store.inner.add(Memory(embedding_provider=mem.embed).add("smuggled")[0])
    check = mem.verify_journal()
    assert (check.changed, check.unexpected) == (1, 1)


def test_every_kind_of_change_made_through_genome_verifies(mem):
    entity = mem.find_or_create_entity("order 1042")
    fact = mem.record_fact(entity.id, "status", "open")
    mem.record_fact(entity.id, "status", "shut")
    first = mem.record_decision("one", entity_id=entity.id, retry_authority="boss")
    second = mem.retry_decision(first.id, "two", actor="boss")
    with pytest.raises(ValueError):
        mem.retry_decision(first.id, "x", actor="boss")
    mem.record_decision("three", supersedes=second.id)
    mem.admin_delete_decision(first.id, reason="privacy")
    mem.delete(fact.id)
    mem.delete(fact.id, erase=True)
    a, b = mem.add("a")[0], mem.add("b")[0]
    mem.link(a.id, b.id, "knows")
    mem.update(a.id, content="c")
    assert mem.verify_journal().status == "verified"
    mem.reset()
    assert mem.verify_journal().status == "verified"


def test_a_tampered_journal_fails_without_its_path(mem, tmp_path):
    mem.record_decision("one")
    mem.record_decision("two")
    path = tmp_path / "m.journal"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[1:]), encoding="utf-8")
    check = mem.verify_journal()
    assert check.status == "failed" and "removed" in check.detail
    path.write_text("{broken\n" + "".join(lines), encoding="utf-8")
    check = mem.verify_journal()
    assert check.status == "failed" and str(tmp_path) not in check.detail
    path.write_text("", encoding="utf-8")
    assert mem.verify_journal().status == "failed"


def test_no_journal_and_an_unused_one_are_not_failures(tmp_path):
    with _open(tmp_path) as m:
        assert m.verify_journal().status == "inconclusive"
    with Memory(embedding_provider=FakeEmbeddingProvider(dim=16)) as m:
        decision = m.record_decision("one")
        assert m.verify_journal().status == "not_configured"
        report = m.decision_audit(decision.id)
        assert report["journal"]["status"] == "not_configured"
        assert "ournal" not in "\n".join(report["summary"])


def test_a_journal_started_late_says_so(tmp_path):
    with _open(tmp_path, journal=None, journal_key=None) as m:
        m.add("before")
    with _open(tmp_path) as m:
        m.add("after")
        check = m.verify_journal()
    assert check.status == "failed" and "started later" in check.detail


def test_writes_during_the_check_are_not_called_tampering(mem):
    stop = threading.Event()

    def write():
        n = 0
        while not stop.is_set():
            mem.add(f"note {n}")
            n += 1

    writer = threading.Thread(target=write)
    writer.start()
    try:
        seen = {mem.verify_journal().status for _ in range(3)}
    finally:
        stop.set()
        writer.join(10)
    assert "failed" not in seen
    assert mem.verify_journal().status == "verified"


def test_a_write_that_lands_after_its_journal_line_is_waited_for(mem, monkeypatch):
    mem.record_decision("one")
    states = [{"records": [], "edges": []}]
    real = journal_module._canonical_state

    def first_too_early(memory):
        if memory is mem and states:
            return states.pop()
        return real(memory)

    monkeypatch.setattr(journal_module, "_canonical_state", first_too_early)
    assert mem.verify_journal().status == "verified"


def test_async_verify(tmp_path):
    async def run():
        async with AsyncMemory(
            storage=tmp_path / "a.db", embedding_provider=FakeEmbeddingProvider(dim=16),
        ) as m:
            return await m.verify_journal()

    assert asyncio.run(run()).status == "not_configured"


def test_the_servers_take_a_journal_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("GENOME_JOURNAL", raising=False)
    monkeypatch.delenv("GENOME_JOURNAL_KEY", raising=False)
    assert journal_from_env() == {}
    monkeypatch.setenv("GENOME_JOURNAL_KEY", "k")
    with pytest.raises(ConfigError):
        journal_from_env()
    monkeypatch.setenv("GENOME_JOURNAL", str(tmp_path / "env.journal"))
    with _open(tmp_path, **journal_from_env()) as m:
        m.add("x")
        assert m.verify_journal().status == "verified"
    assert (tmp_path / "env.journal").exists()
    env = server.client_config()["mcpServers"]["genome"]["env"]
    assert env["GENOME_JOURNAL"] == str((tmp_path / "env.journal").resolve())
    assert "GENOME_JOURNAL_KEY" not in env


def _lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _rewrite(path, lines) -> None:
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def test_taking_the_hash_off_a_line_does_not_excuse_the_rest(mem, tmp_path):
    decision = mem.record_decision("one", retry_authority="boss")
    revocation = mem.revoke_retry(decision.id, reason="closed")
    mem.record_decision("later")
    path = tmp_path / "m.journal"
    lines = [line for line in _lines(path) if line["id"] != revocation.id]
    assert _sql(tmp_path, "DELETE FROM memories WHERE id = ?", revocation.id) == 1
    del lines[0]["line_hash"]
    _rewrite(path, lines)
    assert mem.verify_journal().status == "failed"
    assert mem.decision_audit(decision.id)["summary"][0].startswith("WARNING")


def test_only_the_start_of_an_unkeyed_journal_may_lack_hashes(tmp_path):
    path = tmp_path / "m.journal"
    with _open(tmp_path, journal_key=None) as m:
        for text in ("a", "b", "c"):
            m.add(text)
        lines = _lines(path)
        old = [{k: v for k, v in line.items() if k != "line_hash"} for line in lines]
        _rewrite(path, old)
        m.add("d")
        check = m.verify_journal()
        assert check.status == "inconclusive" and "the store matches it" in check.detail
        mixed = _lines(path)
        mixed[3]["content"] = "edited"
        _rewrite(path, mixed)
        assert m.verify_journal().status == "failed"
        _rewrite(path, [lines[0], old[1], lines[2]])
        assert m.verify_journal().status == "failed"


@pytest.mark.parametrize("junk", ["5", "[]", '"x"', "null"])
@pytest.mark.parametrize("at_end", [False, True])
def test_a_line_that_is_not_a_record_is_a_failure_not_a_crash(mem, tmp_path, junk, at_end):
    decision = mem.record_decision("one")
    path = tmp_path / "m.journal"
    text = path.read_text(encoding="utf-8")
    path.write_text(text + junk + "\n" if at_end else junk + "\n" + text, encoding="utf-8")
    assert mem.verify_journal().status == "failed"
    assert mem.decision_audit(decision.id)["journal"]["status"] == "failed"


def test_a_rolled_back_replacement_leaves_the_journal_right(mem, monkeypatch):
    first = mem.record_decision("one", retry_authority="boss")
    real = mem.store.inner.add

    def full(record):
        if record.operator == "retry_revocation":
            raise OSError("disk full")
        return real(record)

    monkeypatch.setattr(mem.store.inner, "add", full)
    with pytest.raises(OSError):
        mem.record_decision("two", supersedes=first.id)
    assert mem.verify_journal().status == "verified"
    monkeypatch.undo()
    mem.record_decision("two", supersedes=first.id)
    assert mem.verify_journal().status == "verified"


def test_everything_a_rolled_back_block_touched_is_restored_in_the_journal(mem):
    a, b, c = (mem.add(text)[0] for text in "abc")
    kept, cut = mem.link(a.id, b.id, "knows"), mem.link(b.id, c.id, "knows")
    entity = mem.find_or_create_entity("order 1")
    gone = mem.record_fact(entity.id, "status", "open")
    fact = mem.record_fact(entity.id, "size", "big")
    mem.delete(gone.id)
    with pytest.raises(RuntimeError), mem.store.exclusive():
        mem.store.update(a.id, content="changed")
        mem.store.delete_edge(cut.id)
        mem.store.delete(a.id)
        mem.store.retire(fact.id, at=1.0)
        mem.store.delete(gone.id)
        raise RuntimeError
    assert mem.store.get(a.id).content == "a" and mem.store.get_edge(kept.id) is not None
    assert mem.store.get_retired(gone.id) is not None
    check = mem.verify_journal()
    assert check.status == "verified", check


def test_a_number_stored_in_another_form_is_not_a_change(mem, tmp_path):
    note = mem.add("n", metadata={"sizes": [1e20, 0.5]})[0]
    for stored, status in (("[100000000000000000000, 0.5]", "verified"), ("[1e20, 0.6]", "failed")):
        text = '{"sizes": ' + stored + "}"
        assert _sql(tmp_path, "UPDATE memories SET metadata = ? WHERE id = ?", text, note.id) == 1
        assert mem.verify_journal().status == status


def test_an_open_transaction_is_waited_for(mem, tmp_path):
    mem.record_decision("one")
    line_written = threading.Event()

    def slow_write():
        other = _open(tmp_path)
        try:
            with other.store.exclusive():
                other.add("slow")
                line_written.set()
                time.sleep(0.6)
        finally:
            other.close()

    writer = threading.Thread(target=slow_write)
    writer.start()
    try:
        assert line_written.wait(10)
        assert mem.verify_journal().status == "verified"
    finally:
        writer.join(10)
