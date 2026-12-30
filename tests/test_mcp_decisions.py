# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""The MCP decision tools: record, retry, audit, and full erasure."""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from genome.mcp import server
from genome.memory.entities import find_or_create_entity
from genome.memory.facade import Memory
from tests._decision_counts import count_without_refusals
from tests.memory._fake_embed import FakeEmbeddingProvider


@pytest.fixture
def mem(monkeypatch):
    m = Memory(storage=":memory:", embedding_provider=FakeEmbeddingProvider(dim=16))
    monkeypatch.setattr(server, "_mem", m)
    yield m
    m.close()


def _id(reply: str) -> str:
    match = re.search(r"decision_id: (\S+)", reply)
    assert match, reply
    return match.group(1)


def _refund(**kwargs) -> str:
    args = {
        "about": "order 1042", "facts": {"status": "damaged"}, "rationale": "photo shows it",
        "decided_by": "support-bot", "retry_authority": "manager", "user_id": "alice", **kwargs,
    }
    return _id(server.record_decision("approve refund", **args))


def _audit(decision_id, user_id="alice") -> dict:
    return json.loads(server.audit_decision(decision_id, user_id=user_id))


# Record


def test_only_the_outcome_is_required(mem):
    reply = server.record_decision("use Postgres")
    assert "evidence: none recorded" in reply and "nobody" in reply
    assert mem.get_decision(_id(reply), user_id="default").outcome == "use Postgres"


def test_facts_become_the_evidence(mem):
    decision = mem.get_decision(_refund(), user_id="alice")
    assert [(f.fact_type, f.value, f.believed_by) for f in decision.facts] == [
        ("status", "damaged", "support-bot")
    ]
    assert (decision.rationale, decision.decided_by) == ("photo shows it", "support-bot")


def test_the_same_subject_is_reused_and_unchanged_facts_are_not_repeated(mem):
    _refund()
    second = _refund(about=" Order 1042 ", facts={"status": "damaged", "amount": 40})
    [entity] = mem.list_entities(user_id="alice")
    assert len(mem.entity_timeline(entity.id)) == 2
    facts = mem.get_decision(second).facts
    assert {f.fact_type: f.value for f in facts} == {"status": "damaged", "amount": "40"}


def test_the_same_subject_name_is_separate_per_user_and_agent(mem):
    ids = {
        find_or_create_entity(mem, "Acme", user_id=u, agent_id=a).id
        for u, a in [("alice", None), ("bob", None), ("alice", "x"), (None, None)]
    }
    assert len(ids) == 4


@pytest.mark.parametrize("args", [
    {"outcome": "  "},
    {"outcome": "ok", "facts": {"status": "open"}},
    {"outcome": "ok", "about": "job", "facts": {"status": " "}},
])
def test_unusable_input_is_explained_and_writes_nothing(mem, args):
    assert re.match("Nothing recorded|Decision not recorded", server.record_decision(**args))
    assert mem.count() == 0


# Retry


def test_the_named_authority_can_retry_with_new_facts(mem):
    first = _refund()
    reply = server.retry_decision(
        first, "deny refund", actor="manager", facts={"status": "used"},
        rationale="inspection", user_id="alice",
    )
    retried = mem.get_decision(_id(reply), user_id="alice")
    assert (retried.revises, retried.decided_by, retried.outcome) == (
        first, "manager", "deny refund",
    )
    assert {(f.believed_by, f.value) for f in retried.facts} == {
        ("support-bot", "damaged"), ("manager", "used"),
    }
    assert mem.get_decision(first).outcome == "approve refund"


def test_new_facts_are_cited_even_when_the_original_was_about_the_past(mem):
    entity = find_or_create_entity(mem, "order 1042", user_id="alice")
    original = mem.record_decision(
        "approve", entity_id=entity.id, valid_at=150.0, retry_authority="manager"
    )
    reply = server.retry_decision(
        original.id, "deny", actor="manager", facts={"status": "used"}, user_id="alice"
    )
    assert "status = used (per manager)" in reply


@pytest.mark.parametrize("granted,actor", [("manager", "support-bot"), ("", "manager")])
def test_retry_without_authority_changes_nothing(mem, granted, actor):
    decision_id = _refund(retry_authority=granted)
    before = count_without_refusals(mem)
    reply = server.retry_decision(
        decision_id, "deny", actor=actor, facts={"status": "used"}, user_id="alice"
    )
    assert reply.startswith("Retry refused")
    assert count_without_refusals(mem) == before


def test_facts_on_a_decision_with_no_subject_are_refused(mem):
    decision_id = _refund(about="", facts=None)
    reply = server.retry_decision(
        decision_id, "deny", actor="manager", facts={"a": "b"}, user_id="alice"
    )
    assert "rationale" in reply and mem.count() == 1
    assert "recorded" in server.retry_decision(
        decision_id, "deny", actor="manager", user_id="alice"
    )


def test_retry_after_the_subject_is_deleted_says_why(mem):
    decision_id = _refund()
    mem.delete(mem.list_entities(user_id="alice")[0].id)
    reply = server.retry_decision(decision_id, "deny", actor="manager", user_id="alice")
    assert "has been deleted" in reply


# Audit


def test_audit_shows_the_original_evidence_and_the_retry(mem):
    first = _refund()
    second = _id(server.retry_decision(
        first, "deny", actor="manager", facts={"status": "used"}, user_id="alice"
    ))
    report = _audit(first)
    assert report["decision"]["facts"][0]["value"] == "damaged"
    assert report["decision"]["rationale"] == "photo shows it"
    assert [e["decision_id"] for e in report["revision_chain"]] == [first, second]
    assert report["revision_chain"][1]["retry_was_authorized"] is True


def test_audit_shows_what_is_now_known_about_the_same_moment(mem):
    decision_id = _refund()
    entity = mem.list_entities(user_id="alice")[0]
    mem.record_fact(entity.id, "status", "intact", valid_from=1.0, believed_by="warehouse")
    report = _audit(decision_id)
    assert report["changes"]["has_changed"] is True
    assert [f["value"] for f in report["changes"]["learned_later"]] == ["intact"]
    assert report["agents"]["conflicts_now"][0]["fact_type"] == "status"


def test_recall_gives_the_id_a_later_session_needs(mem):
    decision_id = _refund()
    server.remember("a plain note", user_id="alice")
    lines = server.recall("approve refund", user_id="alice").splitlines()
    assert [line for line in lines if "decision_id" in line] == [
        line for line in lines if decision_id in line
    ] != []


# Isolation


def test_another_user_cannot_read_retry_or_audit(mem):
    decision_id = _refund()
    before = mem.count()
    replies = [
        server.audit_decision(decision_id, user_id="bob"),
        server.audit_decision(decision_id),
        server.retry_decision(
            decision_id, "deny", actor="manager", facts={"status": "x"}, user_id="bob"
        ),
    ]
    for reply in replies:
        assert reply.startswith("No decision"), reply
        assert "refund" not in reply
    assert mem.count() == before


def test_recording_about_another_users_subject_does_not_see_their_facts(mem):
    _refund()
    reply = server.record_decision("approve", about="order 1042", user_id="bob")
    assert "evidence: none recorded" in reply


@pytest.mark.parametrize("bad_id", ["dec_sha_nope", " "])
def test_unknown_ids_get_a_message_not_a_traceback(mem, bad_id):
    assert "decision" in server.audit_decision(bad_id)
    assert "decision" in server.retry_decision(bad_id, "x", actor="manager")


def test_an_id_that_is_not_a_decision_gets_a_message(mem):
    note = mem.add("a note", user_id="alice")[0].id
    assert "not a decision" in server.audit_decision(note, user_id="alice")
    assert "not a decision" in server.retry_decision(
        note, "x", actor="manager", user_id="alice"
    )


def test_an_altered_record_is_not_retried_but_is_reported(mem):
    decision_id = _refund()
    meta = mem.store.get(decision_id).metadata
    mem.store.update(decision_id, metadata={**meta, "retry_authority": "intruder"})
    reply = server.retry_decision(decision_id, "deny", actor="intruder", user_id="alice")
    assert reply.startswith("Decision not retried")
    assert _audit(decision_id)["integrity"]["status"] == "invalid"


# Protection and erasure


def test_forget_and_consolidation_leave_decisions(mem):
    decision_id = _refund(about="", facts=None)
    reply = server.forget("decision: approve refund", user_id="alice", min_score=0.0)
    assert "protected decision record" in reply
    mem.consolidate(user_id="alice", max_memories=0)
    assert _audit(decision_id)["decision"]["outcome"] == "approve refund"


def test_reset_memories_erases_everything_for_that_user_only(mem):
    decision_id = _refund()
    server.retry_decision(decision_id, "deny", actor="manager", user_id="alice")
    mem.admin_delete_decision(decision_id, reason="cleanup")
    server.remember("a note", user_id="alice")
    bobs = _refund(user_id="bob")
    server.reset_memories(user_id="alice")
    assert mem.count(user_id="alice") == 0
    assert _audit(bobs, user_id="bob")["decision"]["outcome"] == "approve refund"


# Through the protocol


def test_the_tools_work_through_the_mcp_layer(mem):
    """Argument parsing is the SDK's, so a direct call does not cover it."""
    asyncio.run(server.mcp.call_tool("record_decision", {
        "outcome": "ship", "about": "release 2", "facts": {"tests": 753, "green": True},
    }))
    [decision] = [r for r in mem.list_all(user_id="default") if r.operator == "decision"]
    facts = {f["fact_type"]: f["value"] for f in decision.metadata["facts"]}
    assert facts == {"tests": "753", "green": "true"}
    reply = asyncio.run(server.mcp.call_tool("audit_decision", {"decision_id": decision.id}))
    assert "revision_chain" in str(reply)
