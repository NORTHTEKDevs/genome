# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Decision records: protection, signatures, access checks, and the audit report."""

from __future__ import annotations

import json
import sqlite3
import time

import numpy as np
import pytest

from genome.errors import GenomeError, MemoryNotFoundError, ScopeError
from genome.journal import replay_journal, verify_journal
from genome.mcp import server as mcp_server
from genome.memory.async_facade import AsyncMemory
from genome.memory.decision_integrity import snapshot_hash
from genome.memory.decisions import (
    DECISION_DELETION_OPERATOR,
    DECISION_OPERATOR,
    DecisionIntegrityError,
    DecisionProtectedError,
    RetryAuthorityError,
)
from genome.memory.entities import ENTITY_OPERATOR
from genome.memory.facade import Memory
from genome.memory.schema import MemoryRecord
from tests._decision_counts import count_without_refusals
from tests.memory._fake_embed import FakeEmbeddingProvider

KEY = b"decision-key"


def _open(path=":memory:", **kwargs) -> Memory:
    return Memory(storage=path, embedding_provider=FakeEmbeddingProvider(dim=16), **kwargs)


def _entity(m, user_id="u1", agent_id=None, name="Job") -> str:
    rec = MemoryRecord(
        content=name,
        embedding=np.asarray(m.embed.encode(name), dtype=np.float32),
        user_id=user_id,
        agent_id=agent_id,
        operator=ENTITY_OPERATOR,
        metadata={"entity_type": "ORG", "entity_name": name},
    )
    m.store.add(rec)
    return rec.id


@pytest.fixture
def mem():
    m = _open(decision_key=KEY)
    yield m
    m.close()


@pytest.fixture
def decided(mem):
    """(memory, entity id, fact, decision) for one approved job in tenant u1."""
    eid = _entity(mem)
    fact = mem.record_fact(eid, "status", "open", valid_from=100.0, believed_by="a")
    decision = mem.record_decision(
        "approve", entity_id=eid, valid_at=150.0,
        decided_by="a", retry_authority="supervisor", rationale="looked fine",
    )
    return mem, eid, fact, decision


# Protection


def test_consolidation_never_prunes_decisions(decided):
    mem, *_, decision = decided
    for i in range(5):
        mem.add(f"note {i}", user_id="u1")
    mem.consolidate(user_id="u1", max_memories=0)
    assert mem.get_decision(decision.id).outcome == "approve"


def test_update_and_delete_refuse_a_decision(decided):
    mem, *_, decision = decided
    with pytest.raises(DecisionProtectedError):
        mem.update(decision.id, content="decision: reject")
    with pytest.raises(DecisionProtectedError):
        mem.update(decision.id, metadata={"outcome": "reject"}, user_id="u1")
    with pytest.raises(DecisionProtectedError):
        mem.delete(decision.id, user_id="u1")
    assert mem.get_decision(decision.id) == decision


def test_out_of_scope_calls_do_not_reveal_that_the_decision_exists(decided):
    mem, *_, decision = decided
    assert mem.update(decision.id, content="x", user_id="u2") is None
    assert mem.delete(decision.id, user_id="u2") is False


@pytest.mark.parametrize("verb", ["UPDATE", "DELETE", "NONE"])
def test_conflict_resolver_is_never_offered_a_decision(verb):
    decision_id = None

    def llm(prompt):
        return f"DECISION: {verb}" + ("" if verb == "NONE" else f" id={decision_id}")

    with _open(resolve_conflicts=True, conflict_llm=llm) as m:
        decision_id = m.record_decision("approve", user_id="u1").id
        assert len(m.add("decision: approve", user_id="u1")) == 1
        assert m.get_decision(decision_id).outcome == "approve"


def test_deleting_the_entity_and_facts_leaves_the_decision(decided):
    mem, eid, fact, decision = decided
    assert mem.delete(fact.id)
    assert mem.delete(eid)
    assert mem.explain_decision(decision.id).facts == decision.facts
    changes = mem.decision_audit(decision.id)["changes"]
    assert changes["entity_exists"] is False
    assert [f["fact_id"] for f in changes["deleted"]] == [fact.id]


def test_reset_erases_the_scope_decisions_included(decided):
    mem, *_, decision = decided
    other = mem.record_decision("keep", user_id="u2")
    second = mem.record_decision("ship", user_id="u1")
    mem.admin_delete_decision(second.id, reason="leaves a protected note")
    assert mem.reset(user_id="u1") == 4  # entity, fact, decision, deletion note
    assert mem.count(user_id="u1") == 0
    assert mem.get_decision(decision.id) is None
    assert mem.get_decision(other.id).outcome == "keep"


async def _async_reset() -> int:
    async with AsyncMemory(
        embedding_provider=FakeEmbeddingProvider(dim=16), decision_key=KEY
    ) as am:
        am._sync.record_decision("approve", user_id="u1")
        return await am.reset(user_id="u1")


def test_async_reset_erases_decisions_too():
    import asyncio

    assert asyncio.run(_async_reset()) == 1


def test_http_scope_delete_erases_decisions(monkeypatch):
    from fastapi.testclient import TestClient

    from genome.server.app import create_app

    monkeypatch.setenv("GENOME_API_KEY", "k")
    with _open() as m:
        m.record_decision("approve", user_id="u1")
        m.record_decision("approve", user_id="u2")
        client = TestClient(create_app(memory=m), headers={"X-API-Key": "k"})
        assert client.delete("/v1/scope", params={"user_id": "u1"}).json() == {"deleted": 1}
        assert client.delete("/v1/scope").status_code == 400
        assert m.count() == 1, "an unconfirmed global reset deletes nothing"
        assert client.delete("/v1/scope", params={"confirm": "true"}).json() == {"deleted": 1}


def test_admin_delete_requires_a_reason_and_records_it(decided):
    mem, *_, decision = decided
    with pytest.raises(ValueError, match="reason"):
        mem.admin_delete_decision(decision.id, reason="  ")
    with pytest.raises(MemoryNotFoundError):
        mem.admin_delete_decision(decision.id, reason="x", user_id="u2")

    deletion = mem.admin_delete_decision(
        decision.id, reason="erasure request 41", deleted_by="ops"
    )
    assert mem.get_decision(decision.id) is None
    record = mem.store.get(deletion.id)
    assert record.operator == DECISION_DELETION_OPERATOR
    assert record.metadata["reason"] == "erasure request 41"
    assert record.metadata["deleted_by"] == "ops"
    assert "approve" not in json.dumps(record.metadata) + record.content
    with pytest.raises(DecisionProtectedError):
        mem.delete(deletion.id)


def test_admin_delete_refuses_other_records(decided):
    mem, eid, *_ = decided
    with pytest.raises(ValueError, match="not a decision"):
        mem.admin_delete_decision(eid, reason="x")


def test_mcp_forget_leaves_decisions(monkeypatch):
    with _open() as m:
        monkeypatch.setattr(mcp_server, "_mem", m)
        m.add("an ordinary note", user_id="u1")
        m.record_decision("approve", user_id="u1")
        out = mcp_server.forget("decision: approve", user_id="u1", min_score=0.0)
        assert "protected decision record" in out
        assert m.count(user_id="u1") == 2, "the runner-up is not deleted instead"


def test_agent_tool_reports_the_refusal():
    from genome.agent.memory import AgentMemory

    with _open() as m:
        agent = AgentMemory(m, user_id="u1", session_id="s")
        decision = m.record_decision("approve", user_id="u1", agent_id="s")
        result = agent.handle_tool_call("archival_delete", {"memory_id": decision.id})
        assert result["ok"] is False and "protected" in result["error"]


def test_http_change_to_a_decision_is_a_conflict(monkeypatch):
    from fastapi.testclient import TestClient

    from genome.server.app import create_app

    monkeypatch.setenv("GENOME_API_KEY", "k")
    with _open() as m:
        decision = m.record_decision("approve", user_id="u1")
        client = TestClient(create_app(memory=m), headers={"X-API-Key": "k"})
        url = f"/v1/memories/{decision.id}"
        assert client.delete(url).status_code == 409
        assert client.patch(url, json={"content": "x"}).status_code == 409


# Signatures


def _edit(path, record_id, **columns):
    """Change a row the way someone with the database file would."""
    with sqlite3.connect(path) as conn:
        for column, value in columns.items():
            conn.execute(f"UPDATE memories SET {column} = ? WHERE id = ?", (value, record_id))
    conn.close()


def _forged(meta: dict, **changes) -> dict:
    """Edited metadata with the unkeyed snapshot_hash recomputed to match."""
    forged = {**meta, **changes}
    forged["snapshot_hash"] = snapshot_hash(forged)
    return forged


@pytest.fixture
def on_disk(tmp_path):
    path = tmp_path / "m.db"
    with _open(path, decision_key=KEY) as m:
        decision = m.record_decision(
            "approve", user_id="u1", agent_id="x", retry_authority="supervisor"
        )
        meta = m.store.get(decision.id).metadata
    return path, decision.id, meta


def _assert_rejected(path, decision_id, **scope):
    with _open(path, decision_key=KEY) as m:
        with pytest.raises(DecisionIntegrityError):
            m.get_decision(decision_id, **scope)
        with pytest.raises(DecisionIntegrityError):
            m.explain_decision(decision_id, **scope)
        with pytest.raises(DecisionIntegrityError):
            m.retry_decision(decision_id, "hold", actor="supervisor", **scope)
        assert m.decision_audit(decision_id, **scope)["integrity"]["status"] == "invalid"


def test_a_signed_decision_survives_reopening(on_disk):
    path, decision_id, _ = on_disk
    with _open(path, decision_key=KEY) as m:
        assert m.get_decision(decision_id).integrity == "signed"


def test_edit_that_recomputes_the_snapshot_hash_is_detected(on_disk):
    path, decision_id, meta = on_disk
    _edit(path, decision_id, metadata=json.dumps(_forged(meta, outcome="reject")))
    _assert_rejected(path, decision_id)


def test_moving_a_decision_to_another_tenant_is_detected(on_disk):
    path, decision_id, _ = on_disk
    _edit(path, decision_id, user_id="u2")
    _assert_rejected(path, decision_id, user_id="u2")


def test_copying_a_decision_to_another_id_is_detected(on_disk):
    path, decision_id, _ = on_disk
    _edit(path, decision_id, id="dec_hmac_copy")
    _assert_rejected(path, "dec_hmac_copy")


def test_editing_the_searchable_text_is_detected(on_disk):
    path, decision_id, _ = on_disk
    _edit(path, decision_id, content="decision: reject")
    _assert_rejected(path, decision_id)


def test_stripping_the_signature_does_not_pass_as_a_legacy_record(on_disk):
    path, decision_id, meta = on_disk
    stripped = _forged(meta, outcome="reject")
    del stripped["signature"]
    _edit(path, decision_id, metadata=json.dumps(stripped))
    _assert_rejected(path, decision_id)


def test_downgrading_to_an_unkeyed_digest_is_detected(on_disk):
    path, decision_id, meta = on_disk
    downgraded = _forged(meta, signature={"algorithm": "sha256", "value": "0" * 64})
    _edit(path, decision_id, metadata=json.dumps(downgraded))
    _assert_rejected(path, decision_id)


def test_wrong_or_missing_key_fails_loudly(on_disk):
    path, decision_id, _ = on_disk
    with _open(path, decision_key=b"other") as m, pytest.raises(DecisionIntegrityError):
        m.get_decision(decision_id)
    with _open(path) as m:
        with pytest.raises(DecisionIntegrityError, match="no key"):
            m.get_decision(decision_id)
        assert m.decision_audit(decision_id)["integrity"]["status"] == "unverifiable"


def test_journal_key_signs_and_keeps_verifying_after_a_decision_key_is_added(tmp_path):
    db, journal = tmp_path / "m.db", tmp_path / "m.journal"
    with _open(db, journal=journal, journal_key=KEY) as m:
        decision = m.record_decision("approve", user_id="u1")
        assert decision.integrity == "signed"
        assert verify_journal(journal, m, key=KEY)
    with _open(db, journal=journal, journal_key=KEY, decision_key=b"new") as m:
        assert m.get_decision(decision.id).integrity == "signed"
        assert m.record_decision("ship", user_id="u1").integrity == "signed"
    with replay_journal(
        journal, embedding_provider=FakeEmbeddingProvider(dim=16), decision_key=KEY
    ) as replayed:
        assert replayed.get_decision(decision.id).outcome == "approve"


def test_without_a_key_only_careless_edits_are_detected(tmp_path):
    path = tmp_path / "m.db"
    with _open(path) as m:
        decision = m.record_decision("approve", user_id="u1")
        assert decision.integrity == "digest"
        meta = m.store.get(decision.id).metadata
    _edit(path, decision.id, metadata=json.dumps(_forged(meta, outcome="reject")))
    with _open(path) as m, pytest.raises(DecisionIntegrityError, match="digest"):
        m.get_decision(decision.id)


def _legacy_decision(m, **changes) -> str:
    """A record shaped like the first version of record_decision wrote it."""
    meta = {
        "outcome": "approve", "decided_at": 10.0, "decided_by": "a",
        "retry_authority": "supervisor", "entity_id": None, "journal_seq": None,
        "known_at": 10.0, "valid_at": None, "facts": [], "rationale": None,
        "revises": None, **changes,
    }
    meta["snapshot_hash"] = snapshot_hash(meta)
    rec = MemoryRecord(
        content="decision: approve",
        embedding=np.asarray(m.embed.encode("decision"), dtype=np.float32),
        user_id="u1", operator=DECISION_OPERATOR, metadata=meta,
    )
    m.store.add(rec)
    return rec.id


def test_legacy_unsigned_decision_is_readable_and_reported(mem):
    legacy = _legacy_decision(mem)
    assert mem.get_decision(legacy).integrity == "unsigned"
    assert mem.decision_audit(legacy)["integrity"]["status"] == "unsigned"
    retried = mem.retry_decision(legacy, "hold", actor="supervisor")
    assert (retried.revises, retried.integrity) == (legacy, "signed")

    rec = mem.store.get(legacy)
    mem.store.update(legacy, metadata={**rec.metadata, "outcome": "reject"})
    with pytest.raises(DecisionIntegrityError, match="snapshot hash mismatch"):
        mem.get_decision(legacy)


@pytest.mark.parametrize("key,error", [("text", TypeError), (b"", ValueError)])
def test_unusable_decision_keys_are_rejected(key, error):
    with pytest.raises(error):
        _open(decision_key=key)


# Retry and data access


def test_revises_behaves_like_retry_decision(decided):
    mem, eid, fact, decision = decided
    revision = mem.record_decision("reject", revises=decision.id, decided_by="supervisor")
    retried = mem.retry_decision(revision.id, "reject", actor="supervisor")
    for made, original in ((revision, decision), (retried, revision)):
        assert (made.revises, made.entity_id, made.user_id) == (original.id, eid, "u1")
        assert (made.decided_by, made.retry_authority) == ("supervisor", "supervisor")
        assert (made.valid_at, [f.fact_id for f in made.facts]) == (150.0, [fact.id])
    chain = mem.decision_audit(revision.id)["revision_chain"]
    assert [e["retry_was_authorized"] for e in chain] == [None, True, True]


def test_revises_works_through_the_module_function_with_matching_arguments(decided):
    from genome.memory.decisions import record_decision

    mem, eid, fact, decision = decided
    revision = record_decision(
        mem, "reject", revises=decision.id, decided_by="supervisor",
        entity_id=eid, retry_authority="supervisor", user_id="u1", fact_ids=[fact.id],
    )
    assert revision.revises == decision.id


@pytest.mark.parametrize("decided_by", [None, "", "a"])
def test_revises_needs_a_decided_by_with_retry_authority(decided, decided_by):
    mem, *_, decision = decided
    before = count_without_refusals(mem)
    with pytest.raises(RetryAuthorityError):
        # Naming yourself as the new authority does not grant it.
        mem.record_decision(
            "reject", revises=decision.id, decided_by=decided_by, retry_authority=decided_by
        )
    assert count_without_refusals(mem) == before


def test_revises_is_refused_when_nobody_was_granted_retry(mem):
    decision = mem.record_decision("approve", user_id="u1")
    with pytest.raises(RetryAuthorityError):
        mem.record_decision("reject", revises=decision.id)


@pytest.mark.parametrize("scope", [{"user_id": "u2"}, {"agent_id": "other"}])
def test_revises_does_not_cross_tenants(decided, scope):
    mem, *_, decision = decided
    with pytest.raises(MemoryNotFoundError):
        mem.record_decision("x", revises=decision.id, decided_by="supervisor", **scope)


def test_revises_needs_a_decision_on_the_same_entity_and_authority(decided):
    mem, eid, _, decision = decided

    def revise(target, **kwargs):
        return mem.record_decision("x", revises=target, decided_by="supervisor", **kwargs)

    with pytest.raises(MemoryNotFoundError):
        revise("dec_hmac_nope")
    with pytest.raises(ValueError, match="not a decision"):
        revise(eid)
    for user in ("u1", "u2"):
        with pytest.raises(GenomeError, match="is about entity"):
            revise(decision.id, entity_id=_entity(mem, user_id=user, name="Other"))
    with pytest.raises(GenomeError, match="cannot change the retry authority"):
        revise(decision.id, retry_authority="friend")


def test_retry_is_the_checked_way_to_revise(decided):
    mem, eid, fact, decision = decided
    with pytest.raises(RetryAuthorityError):
        mem.retry_decision(decision.id, "reject", actor="a")
    retried = mem.retry_decision(
        decision.id, "reject", actor="supervisor", fact_ids=[fact.id], user_id="u1"
    )
    assert (retried.revises, retried.entity_id, retried.user_id) == (decision.id, eid, "u1")
    assert [f.fact_id for f in retried.facts] == [fact.id]


def test_retry_needs_an_existing_decision(decided):
    mem, eid, *_ = decided
    with pytest.raises(MemoryNotFoundError):
        mem.retry_decision("dec_hmac_nope", "x", actor="supervisor")
    with pytest.raises(ValueError, match="not a decision"):
        mem.retry_decision(eid, "x", actor="supervisor")


@pytest.mark.parametrize("scope", [{"user_id": "u2"}, {"agent_id": "other"}])
def test_retry_authority_does_not_cross_tenants(decided, scope):
    mem, *_, decision = decided
    assert mem.may_retry_decision(decision.id, actor="supervisor", user_id="u1")
    assert mem.may_retry_decision(decision.id, actor="supervisor", **scope) is False
    with pytest.raises(MemoryNotFoundError):
        mem.retry_decision(decision.id, "x", actor="supervisor", **scope)


def test_cited_facts_must_be_this_tenants_facts_about_this_entity(mem):
    mine, sibling = _entity(mem), _entity(mem, name="Other")
    theirs = _entity(mem, user_id="u2")
    own = mem.record_fact(mine, "status", "open", valid_from=100.0)
    sibling_fact = mem.record_fact(sibling, "status", "open", valid_from=100.0)
    foreign = mem.record_fact(theirs, "status", "secret", valid_from=100.0)

    def cite(fact_id, **kwargs):
        return mem.record_decision("ok", fact_ids=[fact_id], **kwargs)

    with pytest.raises(ScopeError):
        cite(foreign.id, entity_id=mine)
    with pytest.raises(ScopeError):
        cite(foreign.id, user_id="u1")
    with pytest.raises(ScopeError):
        cite(foreign.id)
    with pytest.raises(GenomeError, match="is about entity"):
        cite(sibling_fact.id, entity_id=mine)
    with pytest.raises(GenomeError, match="not a fact"):
        cite(sibling, entity_id=mine)
    with pytest.raises(MemoryNotFoundError):
        cite("mem_nope", entity_id=mine)
    assert [f.fact_id for f in cite(own.id, entity_id=mine).facts] == [own.id]
    assert [f.fact_id for f in cite(own.id, user_id="u1").facts] == [own.id]


def test_a_fact_from_another_time_can_still_be_cited(mem):
    eid = _entity(mem)
    old = mem.record_fact(eid, "status", "draft", valid_from=50.0)
    mem.record_fact(eid, "status", "open", valid_from=100.0)
    decision = mem.record_decision("ok", entity_id=eid, valid_at=150.0, fact_ids=[old.id])
    assert [f.value for f in decision.facts] == ["draft"]


def test_non_finite_valid_at_is_rejected(mem):
    with pytest.raises(ValueError, match="finite"):
        mem.record_decision("ok", user_id="u1", valid_at=float("nan"))


# Explanation and audit


def test_revised_explanation_reads_the_decisions_own_time(decided):
    mem, eid, *_, decision = decided
    # Both arrive after the decision; only one is about the time it was made for.
    mem.record_fact(eid, "status", "paused", valid_from=120.0, believed_by="a")
    mem.record_fact(eid, "status", "closed", valid_from=1000.0, believed_by="a")
    revised = mem.explain_decision(decision.id, revised=True)
    assert [f.value for f in revised.facts] == ["paused"]


def test_revised_explanation_without_valid_at_uses_the_decision_time(mem):
    eid = _entity(mem)
    mem.record_fact(eid, "status", "open", valid_from=100.0)
    decision = mem.record_decision("approve", entity_id=eid)
    time.sleep(0.03)
    mem.record_fact(eid, "status", "closed")
    revised = mem.explain_decision(decision.id, revised=True)
    assert [f.value for f in revised.facts] == ["open"]


def test_audit_of_an_unchanged_decision(decided):
    mem, eid, *_, decision = decided
    # Ends the cited fact, but well after the time the decision was about.
    mem.record_fact(eid, "status", "closed", valid_from=1000.0, believed_by="a")
    report = mem.decision_audit(decision.id, user_id="u1")
    assert report["integrity"]["status"] == "signed"
    assert report["decision"]["facts"][0]["value"] == "open"
    assert report["changes"]["has_changed"] is False
    assert [p["now"]["valid_until"] for p in report["changes"]["ended_since"]] == [1000.0]
    assert [e["decision_id"] for e in report["revision_chain"]] == [decision.id]


def test_audit_reports_what_changed_and_who_disagrees(decided):
    mem, eid, fact, decision = decided
    mem.record_fact(eid, "status", "paused", valid_from=120.0, believed_by="a")
    mem.record_fact(eid, "status", "closed", valid_from=110.0, believed_by="b")
    report = json.loads(json.dumps(mem.decision_audit(decision.id)))

    changes = report["changes"]
    assert changes["evaluated_at"] == 150.0
    assert changes["has_changed"] is True
    assert [p["at_decision"]["fact_id"] for p in changes["no_longer_valid"]] == [fact.id]
    assert {f["value"] for f in changes["learned_later"]} == {"paused", "closed"}

    accounts = {a["believed_by"]: a for a in report["agents"]["accounts"]}
    assert [f["value"] for f in accounts["a"]["at_decision"]] == ["open"]
    assert [f["value"] for f in accounts["a"]["now"]] == ["paused"]
    assert accounts["b"]["at_decision"] == []
    assert report["agents"]["conflicts_at_decision"] == []
    [conflict] = report["agents"]["conflicts_now"]
    assert {p["believed_by"]: p["value"] for p in conflict["positions"]} == {
        "a": "paused", "b": "closed",
    }


def test_audit_separates_uncited_facts_from_later_ones(mem):
    eid = _entity(mem)
    cited = mem.record_fact(eid, "status", "open", valid_from=100.0)
    known = mem.record_fact(eid, "budget", "low", valid_from=100.0)
    decision = mem.record_decision("ok", entity_id=eid, valid_at=150.0, fact_ids=[cited.id])
    changes = mem.decision_audit(decision.id)["changes"]
    assert [f["fact_id"] for f in changes["not_cited"]] == [known.id]
    assert changes["has_changed"] is False


def test_audit_lists_every_retry_from_any_starting_point(decided):
    mem, *_, first = decided
    second = mem.retry_decision(first.id, "hold", actor="supervisor", rationale="new info")
    third = mem.retry_decision(second.id, "reject", actor="supervisor")
    mem.admin_delete_decision(second.id, reason="contained personal data")

    for start in (first, third):
        chain = mem.decision_audit(start.id)["revision_chain"]
        assert [e["decision_id"] for e in chain] == [first.id, second.id, third.id]
        assert [e["status"] for e in chain] == ["recorded", "deleted", "recorded"]
        assert [e["is_subject"] for e in chain] == [e["decision_id"] == start.id for e in chain]
    assert chain[1]["reason"] == "contained personal data"
    assert (chain[2]["decided_by"], chain[2]["outcome"]) == ("supervisor", "reject")


def test_audit_flags_a_revision_that_bypassed_the_check(mem):
    """The first version let record_decision(revises=...) skip the permission check."""
    first = _legacy_decision(mem)
    bypass = _legacy_decision(mem, revises=first, decided_by="intruder", decided_at=11.0)
    good = _legacy_decision(mem, revises=first, decided_by="supervisor", decided_at=12.0)
    report = mem.decision_audit(first)
    chain = {e["decision_id"]: e for e in report["revision_chain"]}
    assert chain[bypass]["retry_was_authorized"] is False
    assert chain[good]["retry_was_authorized"] is True
    assert report["splits"] == [{"decision_id": first, "retries": [bypass, good]}]
    assert chain[first]["retry_was_authorized"] is None


def test_audit_does_not_follow_links_out_of_the_tenant(mem):
    theirs = mem.record_decision("their secret", user_id="u2", retry_authority="s")
    foreign_fact = mem.record_fact(_entity(mem, user_id="u2"), "status", "x", valid_from=1.0)
    snapshot = {
        "fact_id": foreign_fact.id, "fact_type": "status", "value": "x", "valid_from": 1.0,
    }
    legacy = _legacy_decision(mem, revises=theirs.id, facts=[snapshot])
    report = mem.decision_audit(legacy, user_id="u1")
    assert "their secret" not in json.dumps(report)
    assert report["revision_chain"][0]["status"] == "not_found"
    assert report["agents"]["accounts"][0]["now"] == []


def test_audit_of_an_unscoped_decision_does_not_list_tenant_decisions(mem):
    unscoped = mem.record_decision("shared")
    _legacy_decision(mem, revises=unscoped.id)  # in tenant u1
    chain = mem.decision_audit(unscoped.id)["revision_chain"]
    assert [e["decision_id"] for e in chain] == [unscoped.id]


def test_audit_survives_a_revision_cycle(mem):
    first = _legacy_decision(mem)
    second = _legacy_decision(mem, revises=first)
    rec = mem.store.get(first)
    mem.store.update(first, metadata={**rec.metadata, "revises": second})
    report = mem.decision_audit(first)
    assert {e["decision_id"] for e in report["revision_chain"]} == {first, second}


def test_audit_of_an_unreadable_record_says_so(on_disk):
    path, decision_id, _ = on_disk
    _edit(path, decision_id, metadata="{}")
    with _open(path, decision_key=KEY) as m:
        report = m.decision_audit(decision_id)
        assert report["integrity"]["status"] == "invalid"
        assert report["decision"] is None


def test_audit_respects_scope(decided):
    mem, *_, decision = decided
    with pytest.raises(MemoryNotFoundError):
        mem.decision_audit(decision.id, user_id="u2")
