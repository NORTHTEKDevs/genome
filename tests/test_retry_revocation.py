# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Withdrawing retry permission, and the record kept of refused retries.

If these are wrong, someone whose permission was withdrawn can still overturn a
decision, or an attempt to do so leaves no trace.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import threading

import pytest

from genome.errors import MemoryNotFoundError
from genome.mcp import server
from genome.memory import retry_control
from genome.memory.async_facade import AsyncMemory
from genome.memory.decision_integrity import SIGNATURE_FIELD, DecisionIntegrityError
from genome.memory.decisions import DecisionProtectedError, RetryAuthorityError
from genome.memory.facade import Memory
from tests.memory._fake_embed import FakeEmbeddingProvider


def _open(path=":memory:", **kwargs) -> Memory:
    kwargs.setdefault("decision_key", b"key")
    return Memory(storage=path, embedding_provider=FakeEmbeddingProvider(dim=16), **kwargs)


@pytest.fixture
def mem(monkeypatch):
    m = _open()
    monkeypatch.setattr(server, "_mem", m)
    yield m
    m.close()


def _chain(mem, **scope):
    """A decision, a retry of it, and a retry of that."""
    first = mem.record_decision("approve", retry_authority="boss", **scope)
    second = mem.retry_decision(first.id, "deny", actor="boss")
    third = mem.retry_decision(second.id, "approve", actor="boss")
    return first, second, third


def _refuse(mem, decision_id, actor="eve", **kwargs):
    with pytest.raises(RetryAuthorityError) as caught:
        mem.retry_decision(decision_id, "x", actor=actor, **kwargs)
    return caught.value


def _refusals(mem, decision_id):
    return mem.decision_audit(decision_id)["refused_retries"]


# Revoking


@pytest.mark.parametrize("revoked", [0, 1, 2])
def test_revoking_any_decision_stops_retries_of_the_whole_chain(mem, revoked):
    chain = _chain(mem)
    assert mem.may_retry_decision(chain[2].id, actor="boss")
    revocation = mem.revoke_retry(chain[revoked].id, reason="case closed", revoked_by="legal")
    assert revocation.decision_id == chain[0].id
    assert (revocation.reason, revocation.revoked_by) == ("case closed", "legal")
    for decision in chain:
        assert not mem.may_retry_decision(decision.id, actor="boss")
        assert _refuse(mem, decision.id, "boss").reason == "revoked"
        with pytest.raises(RetryAuthorityError, match="revoked"):
            mem.record_decision("x", revises=decision.id, decided_by="boss")
    assert len(mem.list_decisions()) == 3


def test_the_right_token_does_not_help_after_revocation(mem):
    decision = mem.record_decision("approve", retry_authority="boss", issue_retry_token=True)
    mem.revoke_retry(decision.id, reason="token leaked")
    held = {"actor": "boss", "retry_token": decision.retry_token}
    assert not mem.may_retry_decision(decision.id, **held)
    assert _refuse(mem, decision.id, **held).reason == "revoked"


def test_revoking_changes_no_decision_and_no_other_chain(mem):
    decision = mem.record_decision("approve", retry_authority="boss")
    other = mem.record_decision("other", retry_authority="boss")
    before = mem.store.get(decision.id).metadata
    mem.revoke_retry(decision.id, reason="done")
    assert mem.store.get(decision.id).metadata == before
    assert mem.get_decision(decision.id).integrity == "signed"
    assert mem.retry_decision(other.id, "x", actor="boss").revises == other.id


def test_revoking_twice_keeps_the_first_revocation(mem):
    first, second, _ = _chain(mem)
    revocation = mem.revoke_retry(first.id, reason="one", revoked_by="a")
    count = mem.count()
    assert mem.revoke_retry(second.id, reason="two", revoked_by="b") == revocation
    assert mem.count() == count


@pytest.mark.parametrize("reason", ["", "  "])
def test_revoking_needs_a_reason_and_an_existing_decision(mem, reason):
    decision = mem.record_decision("approve", retry_authority="boss")
    with pytest.raises(ValueError, match="reason"):
        mem.revoke_retry(decision.id, reason=reason)
    with pytest.raises(MemoryNotFoundError):
        mem.revoke_retry("dec_hmac_nope", reason="x")
    with pytest.raises(ValueError, match="not a decision"):
        mem.revoke_retry(mem.add("a note")[0].id, reason="x")


@pytest.mark.parametrize("scope", [{"user_id": "u2"}, {"agent_id": "a2"}])
def test_another_tenant_can_neither_revoke_nor_leave_refusals(mem, scope):
    decision = mem.record_decision(
        "approve", retry_authority="boss", user_id="u1", agent_id="a1"
    )
    before = mem.count()
    with pytest.raises(MemoryNotFoundError):
        mem.revoke_retry(decision.id, reason="x", **scope)
    with pytest.raises(MemoryNotFoundError):
        mem.retry_decision(decision.id, "x", actor="eve", **scope)
    assert mem.count() == before
    assert mem.may_retry_decision(decision.id, actor="boss", user_id="u1", agent_id="a1")
    revocation = mem.revoke_retry(decision.id, reason="x", user_id="u1", agent_id="a1")
    rec = mem.store.get(revocation.id)
    assert (rec.user_id, rec.agent_id) == ("u1", "a1")


@pytest.mark.parametrize("deleted", [0, 1])
@pytest.mark.parametrize("revoke_first", [True, False])
def test_deleting_part_of_a_chain_does_not_detach_the_rest(mem, deleted, revoke_first):
    chain = _chain(mem)
    if revoke_first:
        mem.revoke_retry(chain[0].id, reason="done")
    mem.admin_delete_decision(chain[deleted].id, reason="privacy")
    if not revoke_first:
        mem.revoke_retry(chain[2].id, reason="done")
    for decision in chain:
        if decision is not chain[deleted]:
            assert not mem.may_retry_decision(decision.id, actor="boss")
    assert mem.decision_audit(chain[2].id)["retry_revocation"]["reason"] == "done"


def test_an_altered_revocation_still_revokes_and_is_reported(mem):
    decision = mem.record_decision("approve", retry_authority="boss")
    revocation = mem.revoke_retry(decision.id, reason="done")
    meta = {**mem.store.get(revocation.id).metadata, "reason": "never mind"}
    mem.store.update(revocation.id, metadata=meta)
    assert not mem.may_retry_decision(decision.id, actor="boss")
    report = mem.decision_audit(decision.id)["retry_revocation"]
    assert report["integrity"]["status"] == "invalid"


def test_editing_an_ancestor_does_not_get_around_a_revocation(mem):
    first, second, third = _chain(mem)
    mem.revoke_retry(first.id, reason="done")
    meta = {**mem.store.get(second.id).metadata, "revises": None}
    mem.store.update(second.id, metadata=meta)
    with pytest.raises(DecisionIntegrityError):
        mem.retry_decision(third.id, "x", actor="boss")


@pytest.mark.parametrize("keys", [(b"key", None), (None, b"key")])
def test_a_revocation_holds_when_the_signing_key_is_added_or_missing(tmp_path, keys):
    """The revocation's id depends on the key, so both possible ids must be checked."""
    db = tmp_path / "m.db"
    with _open(db, decision_key=None) as m:
        decision = m.record_decision("approve", retry_authority="boss")
    with _open(db, decision_key=keys[0]) as m:
        m.revoke_retry(decision.id, reason="done")
    with _open(db, decision_key=keys[1]) as m:
        assert not m.may_retry_decision(decision.id, actor="boss")


# Races


@pytest.mark.parametrize("separate_connection", [False, True])
def test_a_revocation_that_lands_mid_retry_wins(tmp_path, monkeypatch, separate_connection):
    db = tmp_path / "m.db"
    with _open(db) as mem, _open(db) as other:
        decision = mem.record_decision("approve", retry_authority="boss")
        encode = mem.embed.encode

        def revoke_then_encode(text):
            # Runs after the first permission check and before the write.
            (other if separate_connection else mem).revoke_retry(decision.id, reason="now")
            return encode(text)

        monkeypatch.setattr(mem.embed, "encode", revoke_then_encode)
        assert _refuse(mem, decision.id, "boss").reason == "revoked"
        assert len(mem.list_decisions()) == 1
        assert [r["reason"] for r in _refusals(mem, decision.id)["saved"]] == ["revoked"]


def test_a_reset_that_lands_mid_retry_leaves_nothing_behind(mem, monkeypatch):
    decision = mem.record_decision("approve", retry_authority="boss", user_id="u1")
    encode = mem.embed.encode

    def reset_then_encode(text):
        mem.reset(user_id="u1")
        return encode(text)

    monkeypatch.setattr(mem.embed, "encode", reset_then_encode)
    with pytest.raises(MemoryNotFoundError):
        mem.retry_decision(decision.id, "x", actor="boss", user_id="u1")
    assert mem.count() == 0


def test_no_retry_is_written_after_revoke_returns(tmp_path):
    db = tmp_path / "m.db"
    with _open(db) as mem, _open(db) as other:
        for _ in range(8):
            decision = mem.record_decision("approve", retry_authority="boss")
            start = threading.Barrier(4)

            def retry(who, decision_id=decision.id, start=start):
                start.wait()
                for _ in range(20):
                    try:
                        who.retry_decision(decision_id, "deny", actor="boss")
                    except RetryAuthorityError:
                        return

            threads = [threading.Thread(target=retry, args=(m,)) for m in (mem, mem, other)]
            for thread in threads:
                thread.start()
            start.wait()
            other.revoke_retry(decision.id, reason="stop")
            written = {d.id for d in other.list_decisions()}
            for thread in threads:
                thread.join(30)
                assert not thread.is_alive()
            assert {d.id for d in mem.list_decisions()} == written


def test_exclusive_blocks_other_connections_and_undoes_a_failure(tmp_path):
    db = tmp_path / "m.db"
    with _open(db) as mem, _open(db) as other:
        done = threading.Event()
        writer = threading.Thread(target=lambda: (other.add("theirs"), done.set()))
        with mem.store.exclusive():
            writer.start()
            assert not done.wait(0.3)
            mem.store.add(_open().add("mine")[0])
        writer.join(10)
        assert done.is_set() and mem.count() == 2
        with pytest.raises(RuntimeError), mem.store.exclusive():
            mem.store.add(_open().add("undone")[0])
            raise RuntimeError
        assert mem.count() == other.count() == 2
        assert mem.add("still writable")


# Refused retries


def test_each_refusal_is_saved_with_who_why_and_when(mem):
    first = mem.record_decision("approve", retry_authority="boss", issue_retry_token=True)
    token = first.retry_token
    second = mem.retry_decision(first.id, "deny", actor="boss", retry_token=token)
    _refuse(mem, first.id, "eve", retry_token=token)
    _refuse(mem, second.id, "boss")
    with pytest.raises(RetryAuthorityError):
        mem.record_decision("x", revises=first.id, decided_by="boss", retry_token="grt_bad")
    mem.revoke_retry(first.id, reason="done")
    _refuse(mem, second.id, "boss", retry_token=token)
    final = mem.record_decision("final")
    _refuse(mem, final.id, "boss")

    for subject in (first, second):
        report = _refusals(mem, subject.id)
        assert [(r["decision_id"], r["actor"], r["reason"]) for r in report["saved"]] == [
            (first.id, "eve", "wrong_actor"),
            (second.id, "boss", "missing_token"),
            (first.id, "boss", "wrong_token"),
            (second.id, "boss", "revoked"),
        ]
        assert all(r["integrity"]["status"] == "signed" for r in report["saved"])
        assert all(r["refused_at"] >= first.decided_at for r in report["saved"])
        assert report["not_saved"] is None
    assert [r["reason"] for r in _refusals(mem, final.id)["saved"]] == ["not_granted"]


def test_asking_whether_a_retry_is_allowed_records_nothing(mem):
    decision = mem.record_decision("approve", retry_authority="boss")
    before = mem.count()
    assert not mem.may_retry_decision(decision.id, actor="eve")
    assert mem.count() == before


def test_no_token_or_hash_is_ever_stored_by_a_refusal(tmp_path):
    db, journal = tmp_path / "m.db", tmp_path / "m.journal"
    presented = "grt_" + "guess" * 9
    with _open(db, journal=journal) as m:
        decision = m.record_decision("approve", retry_authority="boss", issue_retry_token=True)
        _refuse(m, decision.id, "boss", retry_token=presented)
        # A caller that mixes up its arguments must not leak the secret either.
        _refuse(m, decision.id, decision.retry_token)
        report = json.dumps(m.decision_audit(decision.id))
        assert "[retry token]" in report
        real_hash = m.store.get(decision.id).metadata["retry_token_hash"]
        assert real_hash not in report
    leaks = [presented, retry_control.token_hash(presented), decision.retry_token]
    for file in tmp_path.iterdir():
        assert not any(leak.encode() in file.read_bytes() for leak in leaks), file.name


def test_refusals_are_capped_then_counted_then_ignored(mem, monkeypatch):
    monkeypatch.setattr(retry_control, "MAX_SAVED_REFUSALS", 3)
    monkeypatch.setattr(retry_control, "MAX_COUNTED_REFUSALS", 4)
    decision = mem.record_decision("approve", retry_authority="boss", issue_retry_token=True)
    before = mem.count()
    for _ in range(5):
        _refuse(mem, decision.id, "eve")
    _refuse(mem, decision.id, "boss")
    assert mem.count() == before + 4
    report = _refusals(mem, decision.id)
    assert len(report["saved"]) == 3
    extra = report["not_saved"]
    assert (extra["count"], extra["count_is_capped"]) == (3, False)
    assert extra["by_reason"] == {"wrong_actor": 2, "missing_token": 1}
    assert extra["first_at"] <= extra["last_at"]
    assert extra["integrity"]["status"] == "signed"

    _refuse(mem, decision.id, "eve")
    [counter] = [r for r in mem.list_all() if r.operator == "retry_refusal_count"]
    _refuse(mem, decision.id, "eve")
    assert mem.store.get(counter.id).metadata == counter.metadata, "no more writes"
    extra = _refusals(mem, decision.id)["not_saved"]
    assert (extra["count"], extra["count_is_capped"]) == (4, True)


def test_the_cap_is_shared_by_the_whole_chain(mem, monkeypatch):
    monkeypatch.setattr(retry_control, "MAX_SAVED_REFUSALS", 2)
    chain = _chain(mem)
    for decision in chain:
        _refuse(mem, decision.id)
    report = _refusals(mem, chain[1].id)
    assert (len(report["saved"]), report["not_saved"]["count"]) == (2, 1)


def test_an_altered_count_is_reported_and_never_signed_again(mem, monkeypatch):
    monkeypatch.setattr(retry_control, "MAX_SAVED_REFUSALS", 0)
    decision = mem.record_decision("approve", retry_authority="boss")
    _refuse(mem, decision.id)
    [counter] = [r for r in mem.list_all() if r.operator == "retry_refusal_count"]
    mem.store.update(counter.id, metadata={**counter.metadata, "count": 0})
    _refuse(mem, decision.id)
    assert _refusals(mem, decision.id)["not_saved"]["integrity"]["status"] == "invalid"


@pytest.mark.parametrize("actor", ["x" * 5000, "nul\x00", "lone \ud800", None])
def test_awkward_actor_names_are_still_recorded_and_bounded(mem, actor):
    decision = mem.record_decision("approve", retry_authority="boss")
    with pytest.raises(RetryAuthorityError):
        mem.record_decision("x", revises=decision.id, decided_by=actor)
    [saved] = _refusals(mem, decision.id)["saved"]
    assert saved["integrity"]["status"] == "signed"
    assert saved["actor"] is None if actor is None else len(saved["actor"]) <= 200


def test_failing_to_save_a_refusal_does_not_change_the_error(mem, monkeypatch):
    decision = mem.record_decision("approve", retry_authority="boss")
    expected = str(_refuse(mem, decision.id))

    def broken(record):
        raise OSError("disk full")

    monkeypatch.setattr(mem.store, "add", broken)
    assert str(_refuse(mem, decision.id)) == expected


# Protection and erasure


def _with_records(mem, monkeypatch, **scope):
    """A decision with one of each kind of record attached; returns them all."""
    monkeypatch.setattr(retry_control, "MAX_SAVED_REFUSALS", 1)
    decision = mem.record_decision("approve", retry_authority="boss", **scope)
    _refuse(mem, decision.id)
    _refuse(mem, decision.id)
    mem.revoke_retry(decision.id, reason="done")
    records = [
        r for r in mem.list_all() if r.operator in {
            "retry_revocation", "retry_refusal", "retry_refusal_count",
        }
    ]
    assert len(records) == 3
    return decision, records


def test_ordinary_calls_leave_the_records_alone(mem, monkeypatch):
    decision, records = _with_records(mem, monkeypatch, user_id="u1")
    before = mem.decision_audit(decision.id)
    for rec in records:
        assert SIGNATURE_FIELD in rec.metadata
        with pytest.raises(DecisionProtectedError):
            mem.delete(rec.id)
        with pytest.raises(DecisionProtectedError):
            mem.delete(rec.id, erase=True)
        with pytest.raises(DecisionProtectedError):
            mem.update(rec.id, content="x")
    mem.add("a note", user_id="u1")
    mem.consolidate(user_id="u1", max_memories=1)
    server.forget(records[0].content, user_id="u1", min_score=-1)
    after = mem.decision_audit(decision.id)
    for part in ("retry_revocation", "refused_retries"):
        assert after[part] == before[part]


@pytest.mark.parametrize("scope", [{"user_id": "u1"}, {}])
def test_reset_erases_the_records(mem, monkeypatch, scope):
    _, records = _with_records(mem, monkeypatch, user_id="u1")
    mem.reset(**scope)
    assert mem.count() == 0
    assert all(mem.store.get(r.id) is None for r in records)


@pytest.mark.parametrize("mode", ["dense", "hybrid", "graph"])
@pytest.mark.parametrize("filter_parents", [True, False])
def test_the_records_never_show_up_in_search(mem, monkeypatch, mode, filter_parents):
    """Anyone can cause a refusal, so it must not reach an agent's recall."""
    decision, records = _with_records(mem, monkeypatch)
    for rec in records:
        hits = mem.search(rec.content, limit=1, mode=mode, filter_parents=filter_parents)
        assert [h.id for h in hits] == [decision.id]


def test_the_journal_replays_to_the_same_store(tmp_path, monkeypatch):
    from genome.journal import verify_journal

    monkeypatch.setattr(retry_control, "MAX_SAVED_REFUSALS", 1)
    path = tmp_path / "j"
    with _open(tmp_path / "m.db", journal=path) as m:
        decision = m.record_decision("approve", retry_authority="boss")
        for _ in range(3):
            _refuse(m, decision.id)
        m.revoke_retry(decision.id, reason="done")
        assert verify_journal(path, m)


# Audit, AsyncMemory and MCP


def test_the_audit_is_json_and_covers_every_decision_in_the_chain(mem):
    chain = _chain(mem)
    clean = mem.decision_audit(chain[0].id)
    assert clean["retry_revocation"] is None
    assert clean["refused_retries"] == {"saved": [], "not_saved": None}
    _refuse(mem, chain[1].id)
    revocation = mem.revoke_retry(chain[2].id, reason="done", revoked_by="legal")
    for decision in chain:
        report = json.loads(json.dumps(mem.decision_audit(decision.id)))
        shown = report["retry_revocation"]
        assert shown == {
            "id": revocation.id, "reason": "done", "revoked_by": "legal",
            "revoked_at": revocation.revoked_at, "integrity": shown["integrity"],
        }
        assert shown["integrity"]["status"] == "signed"
        assert len(report["refused_retries"]["saved"]) == 1


def test_async_revoke_matches_the_sync_call():
    assert inspect.signature(AsyncMemory.revoke_retry) == inspect.signature(Memory.revoke_retry)

    async def run():
        async with AsyncMemory(embedding_provider=FakeEmbeddingProvider(dim=16)) as m:
            decision = await m.record_decision("approve", retry_authority="boss")
            await m.revoke_retry(decision.id, reason="done")
            assert not await m.may_retry_decision(decision.id, actor="boss")

    asyncio.run(run())


def test_mcp_revoke_stops_retries_and_stays_in_its_namespace(mem):
    decision = mem.record_decision("approve", retry_authority="boss", user_id="alice")
    args = {"reason": "case closed", "revoked_by": "legal"}
    assert server.revoke_retry(decision.id, **args, user_id="bob").startswith("No decision")
    assert mem.may_retry_decision(decision.id, actor="boss")
    assert "not revoked" in server.revoke_retry(decision.id, reason=" ", user_id="alice")

    reply = server.revoke_retry(f" {decision.id} ", **args, user_id="alice")
    assert "revoked" in reply and "legal" in reply and "case closed" in reply
    again = server.revoke_retry(decision.id, reason="other", user_id="alice")
    assert "case closed" in again and "other" not in again
    refused = server.retry_decision(
        decision.id, "deny", actor="boss", user_id="alice"
    )
    assert refused.startswith("Retry refused") and "revoked" in refused
    report = json.loads(server.audit_decision(decision.id, user_id="alice"))
    assert report["retry_revocation"]["revoked_by"] == "legal"
    assert [r["reason"] for r in report["refused_retries"]["saved"]] == ["revoked"]
