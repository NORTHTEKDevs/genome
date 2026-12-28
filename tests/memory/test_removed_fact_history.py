# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Deleted facts stay in knowledge-time history; erased ones do not."""

from __future__ import annotations

import sqlite3
import time

import pytest

from genome.errors import MemoryNotFoundError
from genome.journal import replay_journal, snapshot_hash, verify_journal
from genome.mcp import server
from genome.memory.facade import Memory
from genome.memory.sqlite_store import SQLiteMemoryStore
from genome.memory.store import MemoryStore
from tests.memory._fake_embed import FakeEmbeddingProvider


def _open(path=":memory:", **kwargs) -> Memory:
    return Memory(storage=path, embedding_provider=FakeEmbeddingProvider(dim=16), **kwargs)


@pytest.fixture(params=["store", "journal"])
def mem(request, tmp_path):
    """The same behavior is expected with and without a journal."""
    journal = tmp_path / "m.journal" if request.param == "journal" else None
    with _open(journal=journal) as m:
        yield m


def _tick() -> float:
    """An instant strictly between the writes around it."""
    time.sleep(0.03)
    now = time.time()
    time.sleep(0.03)
    return now


def _values(facts) -> list[str]:
    return sorted(f.value for f in facts)


@pytest.fixture
def lived(mem):
    """(memory, entity id, Tokyo fact, Oslo fact, an instant when both were on file)."""
    eid = mem.find_or_create_entity("Alice", user_id="u1").id
    tokyo = mem.record_fact(eid, "lives_in", "Tokyo", valid_from=100.0, user_id="u1")
    oslo = mem.record_fact(eid, "lives_in", "Oslo", valid_from=200.0, user_id="u1")
    return mem, eid, tokyo, oslo, _tick()


def test_a_deleted_fact_is_hidden_now_and_known_before(lived):
    mem, eid, _, oslo, before = lived
    assert mem.delete(oslo.id, user_id="u1")
    after = _tick()
    assert mem.current_facts(eid) == mem.facts_valid_at(eid, 250.0) == []
    assert _values(mem.entity_timeline(eid)) == ["Tokyo"]
    assert mem.get(oslo.id) is None
    assert oslo.id not in {r.id for r in mem.list_all()}
    assert oslo.id not in {h.id for h in mem.search("lives_in: Oslo", mode="hybrid")}
    assert _values(mem.facts_known_at(eid, known_at=before)) == ["Oslo", "Tokyo"]
    assert _values(mem.facts_known_at(eid, known_at=before, valid_at=250.0)) == ["Oslo"]
    assert _values(mem.facts_known_at(eid, known_at=after)) == ["Tokyo"]
    assert mem.delete(oslo.id) is False, "already deleted"


def test_history_keeps_the_window_as_it_was_known(mem):
    eid = mem.find_or_create_entity("Alice").id
    fact = mem.record_fact(eid, "lives_in", "Tokyo", valid_from=100.0)
    open_ended = _tick()
    mem.invalidate_fact(fact.id, at=150.0)
    closed = _tick()
    mem.delete(fact.id)
    assert mem.facts_known_at(eid, known_at=open_ended)[0].valid_until is None
    [known] = mem.facts_known_at(eid, known_at=closed)
    assert known.valid_until == 150.0
    assert not any("removed" in key for key in known.metadata)


def test_deleting_an_entity_takes_its_facts_with_it(lived):
    mem, eid, *_, before = lived
    other = mem.find_or_create_entity("Bob", user_id="u1").id
    mem.record_fact(other, "lives_in", "Rome", user_id="u1")
    assert mem.delete(eid)
    assert _values(mem.facts_known_at(eid, known_at=before, user_id="u1")) == ["Oslo", "Tokyo"]
    assert mem.facts_known_at(eid, known_at=before, user_id="u2") == []
    assert mem.facts_known_at(eid, known_at=time.time() + 1) == []
    assert {r.content for r in mem.list_all()} == {"Bob", "lives_in: Rome"}
    with pytest.raises(MemoryNotFoundError):
        mem.record_fact(eid, "lives_in", "Paris")


def test_a_deleted_fact_does_not_shape_later_ones(lived):
    mem, eid, _, oslo, _ = lived
    mem.delete(oslo.id)
    late = mem.record_fact(eid, "lives_in", "Rome", valid_from=150.0)
    assert late.valid_until == 200.0  # Tokyo's end, not a trace of Oslo
    assert mem.repair_timelines(dry_run=False).changes == ()


@pytest.mark.parametrize("deleted_first", [False, True])
def test_erase_leaves_no_history(lived, deleted_first):
    mem, eid, _, oslo, before = lived
    if deleted_first:
        mem.delete(oslo.id)
    assert mem.delete(oslo.id, erase=True, user_id="u2") is False, "other tenant"
    assert mem.delete(oslo.id, erase=True, user_id="u1") is True
    assert _values(mem.facts_known_at(eid, known_at=before)) == ["Tokyo"]
    assert mem.store.get_retired(oslo.id) is None
    assert mem.delete(oslo.id, erase=True) is False


@pytest.mark.parametrize("deleted_first", [False, True])
def test_erasing_an_entity_erases_facts_deleted_earlier(lived, deleted_first):
    mem, eid, tokyo, _, before = lived
    mem.delete(tokyo.id)
    if deleted_first:
        mem.delete(eid)
    assert mem.delete(eid, erase=True)
    assert mem.facts_known_at(eid, known_at=before) == []
    assert mem.store.list_retired() == [] and mem.count() == 0


def test_reset_erases_history_in_its_scope_only(lived):
    mem, eid, _, oslo, before = lived
    bob = mem.find_or_create_entity("Bob", user_id="u2").id
    bobs = mem.record_fact(bob, "lives_in", "Rome", user_id="u2")
    known_bob = _tick()
    mem.delete(oslo.id)
    mem.delete(bobs.id)
    assert mem.reset(user_id="u1") == 3  # the entity, Tokyo, and Oslo from history
    assert mem.facts_known_at(eid, known_at=before) == []
    assert mem.store.list_retired(user_id="u1") == []
    assert _values(mem.facts_known_at(bob, known_at=known_bob)) == ["Rome"]


def test_erased_text_is_gone_from_the_database(tmp_path):
    db = tmp_path / "m.db"
    with _open(db) as m:
        eid = m.find_or_create_entity("Alice", user_id="u1").id
        m.delete(m.record_fact(eid, "phone", "555-0199", user_id="u1").id)
        m.reset(user_id="u1")
    with sqlite3.connect(db) as conn:
        for table in ("memories", "retired_memories"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone() == (0,)
    conn.close()


def test_an_ordinary_memory_is_deleted_outright(mem):
    note = mem.add("just a note")[0]
    assert mem.delete(note.id)
    assert mem.store.list_retired() == []


def test_history_survives_reopening_and_a_store_from_before_it_existed(tmp_path):
    db = tmp_path / "old.db"
    with _open(db) as m:
        eid = m.find_or_create_entity("Alice").id
        fact = m.record_fact(eid, "lives_in", "Tokyo")
    with sqlite3.connect(db) as conn:
        conn.execute("DROP TABLE retired_memories")
    conn.close()
    before = _tick()
    with _open(db) as m:
        m.delete(fact.id)
    with _open(db) as m:
        assert _values(m.facts_known_at(eid, known_at=before)) == ["Tokyo"]


def test_conflict_resolution_keeps_the_fact_it_drops():
    target = None
    with _open(
        resolve_conflicts=True, conflict_llm=lambda _: f"DECISION: DELETE id={target}"
    ) as m:
        eid = m.find_or_create_entity("Alice").id
        target = m.record_fact(eid, "lives_in", "Tokyo").id
        before = _tick()
        m.add("Alice left Tokyo")
        assert m.current_facts(eid) == []
        assert _values(m.facts_known_at(eid, known_at=before)) == ["Tokyo"]


def test_the_journal_reproduces_history_and_its_erasure(tmp_path):
    journal = tmp_path / "m.journal"
    with _open(journal=journal) as m:
        eid = m.find_or_create_entity("Alice").id
        kept = m.record_fact(eid, "lives_in", "Tokyo")
        gone = m.record_fact(eid, "works_at", "Acme")
        empty = snapshot_hash(m)
        m.delete(kept.id)
        assert snapshot_hash(m) != empty
        assert verify_journal(journal, m)
        m.delete(gone.id)
        m.delete(gone.id, erase=True)
        assert verify_journal(journal, m)
        with replay_journal(journal, embedding_provider=m.embed) as copy:
            assert [r.id for r in copy.store.list_retired()] == [kept.id]


class _NoHistoryStore(SQLiteMemoryStore):
    """Stands in for a third-party store written before history existed."""

    keeps_history = False
    retire = MemoryStore.retire
    get_retired = MemoryStore.get_retired
    list_retired = MemoryStore.list_retired


def test_a_store_without_history_still_deletes(tmp_path):
    journal = tmp_path / "m.journal"
    with _open(_NoHistoryStore(), journal=journal) as m:
        eid = m.find_or_create_entity("Alice").id
        fact = m.record_fact(eid, "lives_in", "Tokyo")
        before = _tick()
        assert m.delete(fact.id)
        assert m.current_facts(eid) == []
        assert verify_journal(journal, m)
        assert _values(m.facts_known_at(eid, known_at=before)) == ["Tokyo"], "from the journal"


def test_decisions_keep_their_evidence_and_the_audit_dates_the_removal(lived):
    mem, eid, _, oslo, _ = lived
    decision = mem.record_decision("ship to Oslo", entity_id=eid, user_id="u1")
    mem.delete(oslo.id)
    assert _values(mem.get_decision(decision.id).facts) == ["Oslo"]
    assert mem.explain_decision(decision.id, revised=True).facts == ()
    [deleted] = mem.decision_audit(decision.id)["changes"]["deleted"]
    assert deleted["fact_id"] == oslo.id
    assert deleted["removed_at"] == pytest.approx(time.time(), abs=30)
    mem.delete(oslo.id, erase=True)
    [deleted] = mem.decision_audit(decision.id)["changes"]["deleted"]
    assert deleted["removed_at"] is None


# MCP


@pytest.fixture
def mcp(monkeypatch):
    with _open() as m:
        monkeypatch.setattr(server, "_mem", m)
        server.record_decision(
            "ship", about="Order 7", facts={"status": "paid"}, decided_by="bot", user_id="alice"
        )
        yield m


def test_mcp_forget_keeps_history_until_told_to_erase(mcp):
    before = str(_tick())
    reply = server.forget("status: paid", user_id="alice", min_score=0.9)
    assert reply.startswith("Forgot: status: paid") and "erase" in reply
    assert server.facts_known_at("order 7", user_id="alice").startswith("No facts")
    assert "status = paid (per bot)" in server.facts_known_at("order 7", before, user_id="alice")
    assert server.facts_known_at("order 7", before, user_id="bob").startswith("No facts")

    refused = server.forget("status: paid", user_id="bob", min_score=0.9, erase=True)
    assert refused.startswith("Nothing to forget")
    erased = server.forget("status: paid", user_id="alice", min_score=0.9, erase=True)
    assert erased.startswith("Erased: status: paid")
    assert server.facts_known_at("order 7", before, user_id="alice").startswith("No facts")


def test_mcp_forgetting_a_subject_says_its_facts_went_too(mcp):
    before = str(_tick())
    assert "1 fact(s)" in server.forget("Order 7", user_id="alice", min_score=0.9)
    assert "status = paid" in server.facts_known_at("order 7", before, user_id="alice")
    server.record_decision("ship again", about="order 7", facts={"status": "lost"}, user_id="alice")
    assert "paid" not in server.facts_known_at("order 7", user_id="alice")
    assert "paid" in server.facts_known_at("order 7", before, user_id="alice")


def test_mcp_facts_known_at_takes_dates(mcp):
    for old in ("2020-01-01", "2020-01-01T10:00:00Z", "1577836800"):
        reply = server.facts_known_at("order 7", old, user_id="alice")
        assert reply.startswith("No facts") and "2020-01-01" in reply
    assert "paid" in server.facts_known_at("order 7", "2999-01-01", user_id="alice")
    assert server.facts_known_at("order 7", "last tuesday").startswith("Could not")
    assert server.facts_known_at(" ").startswith("Provide")
