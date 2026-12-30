# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""What an agent is told while it works with decisions.

An agent has only these words to go by. If a reply claims a retry is possible when it
is not, or an error leaves out the way forward, the agent guesses, and the usual guess
is to try again under another name.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from genome.mcp import server
from genome.mcp.decision_replies import MAX_LISTED_DECISIONS
from genome.memory.facade import Memory
from tests.memory._fake_embed import FakeEmbeddingProvider
from tests.test_mcp_server import _schema, _tools


@pytest.fixture
def mem(monkeypatch):
    m = Memory(storage=":memory:", embedding_provider=FakeEmbeddingProvider(dim=16))
    monkeypatch.setattr(server, "_mem", m)
    yield m
    m.close()


def _record(outcome="approve refund", **kwargs) -> tuple[str, str]:
    """The new decision's id, and the whole reply."""
    reply = server.record_decision(outcome, **{"about": "order 1042", **kwargs})
    return re.search(r"decision_id: (\S+)", reply).group(1), reply


def _token(reply: str) -> str:
    return re.search(r"grt_\S+", reply).group(0)


# What a client shows before any call


def test_every_parameter_of_every_tool_is_described():
    for tool in _tools():
        for name, schema in _schema(tool)["properties"].items():
            assert schema.get("description"), f"{tool.name}.{name}"
        assert "Args:" not in tool.description, "parameters would be described twice"


def test_the_server_instructions_name_only_real_tools_and_arguments():
    text = server.mcp.instructions
    tools = {t.name: set(_schema(t)["properties"]) for t in _tools()}
    calls = re.findall(r"(\w+)\((\w*)", text)
    assert {"record_decision", "audit_decision"} <= {name for name, _ in calls}
    for name, argument in calls:
        assert name in tools
        assert not argument or argument in tools[name]
    assert "revoke_retry" in text and "permanent" in text


def test_remember_sends_decisions_to_record_decision():
    [remember] = [t for t in _tools() if t.name == "remember"]
    assert "record_decision" in remember.description


def test_the_review_prompt_carries_the_subject_and_user():
    [prompt] = asyncio.run(server.mcp.list_prompts())
    assert [(a.name, a.required) for a in prompt.arguments] == [
        ("about", True), ("user_id", False),
    ]
    shown = asyncio.run(
        server.mcp.get_prompt(prompt.name, {"about": "order 1042", "user_id": "alice"})
    )
    text = shown.messages[0].content.text
    assert 'audit_decision(about="order 1042", user_id="alice")' in text


# Replies that say what is possible next


def test_a_new_decision_says_how_to_explain_and_change_it(mem):
    decision_id, reply = _record(retry_authority="manager")
    assert f'audit_decision(decision_id="{decision_id}")' in reply
    assert "retry_decision" in reply and "revoke_retry" in reply


def test_a_final_decision_does_not_offer_a_retry(mem):
    _, reply = _record()
    assert "may be retried by: nobody" in reply
    assert "retry_decision" not in reply and "record_decision" in reply


def test_the_token_is_in_the_reply_that_issues_it_and_no_other(mem):
    decision_id, reply = _record(retry_authority="manager", issue_retry_token=True)
    token = _token(reply)
    stored = mem.store.get(decision_id).metadata["retry_token_hash"]
    later = [
        server.retry_decision(decision_id, "deny", actor="manager", retry_token=token),
        server.retry_decision(decision_id, "deny", actor="eve", retry_token=token),
        server.retry_decision(decision_id, "deny", actor=token, retry_token=token),
        server.retry_decision(decision_id, "deny", actor="manager", retry_token=token + "x"),
        server.recall("decision"),
        server.audit_decision(decision_id),
        server.audit_decision(about="order 1042"),
        server.revoke_retry(decision_id, reason="done"),
    ]
    for text in later:
        assert token not in text and stored not in text
    assert "same retry_token" in later[0]


def test_recall_says_what_a_decision_is_about_and_whether_it_can_be_retried(mem):
    first, _ = _record(retry_authority="manager")
    server.retry_decision(first, "deny refund", actor="manager")
    final, _ = _record("keep the box", about="")
    lines = {
        re.search(r"decision_id (\w+)", line).group(1): line
        for line in server.recall("decision", limit=20).splitlines() if "decision_id" in line
    }
    assert 'about "order 1042"' in lines[first]
    assert "may be retried by: nobody (it was already retried" in lines[first]
    assert "about" not in lines[final] and "nobody" in lines[final]
    [retry] = [line for i, line in lines.items() if i not in {first, final}]
    assert f"a retry of {first}" in retry and "may be retried by: manager" in retry
    server.revoke_retry(first, reason="closed")
    assert "may be retried by: nobody (" in server.recall("approve refund")


def test_recall_without_decisions_is_unchanged(mem):
    server.remember("likes tea")
    assert re.fullmatch(r"- likes tea  \(relevance -?\d\.\d\d\)", server.recall("likes tea"))


# Finding decisions by subject


def test_decisions_are_listed_by_subject_newest_first(mem):
    first, _ = _record(retry_authority="manager", decided_by="bot")
    server.retry_decision(first, "deny refund", actor="manager")
    _record("ship it", about="release 2")
    listing = server.audit_decision(about=" Order 1042 ")
    assert listing.startswith('2 decisions about "Order 1042"')
    assert listing.index("deny refund") < listing.index("approve refund")
    assert "ship it" not in listing
    assert f"a retry of {first}" in listing and "later retried as dec_" in listing
    assert listing.count("may be retried by: manager") == 1
    assert "nobody (it was already retried" in listing and "WARNING" not in listing


def test_a_long_history_is_cut_and_says_so(mem):
    for n in range(MAX_LISTED_DECISIONS + 2):
        _record(f"choice {n}")
    listing = server.audit_decision(about="order 1042")
    assert listing.count("decision_id: ") == MAX_LISTED_DECISIONS
    assert "2 older" in listing


def test_another_users_decisions_are_not_listed(mem):
    _record("approve refund", user_id="alice")
    reply = server.audit_decision(about="order 1042", user_id="bob")
    assert reply.startswith("No decisions about") and "approve" not in reply


def test_an_altered_decision_is_listed_as_unreliable(mem):
    decision_id, _ = _record(retry_authority="manager")
    meta = mem.store.get(decision_id).metadata
    mem.store.update(decision_id, metadata={**meta, "retry_authority": "intruder"})
    for text in (server.audit_decision(about="order 1042"), server.recall("approve refund")):
        assert "integrity check" in text and "intruder" not in text


def test_a_subject_link_into_another_tenant_does_not_reveal_its_name(mem):
    _record(about="secret merger", user_id="alice")
    [entity] = mem.list_entities(user_id="alice")
    decision_id, _ = _record(user_id="bob")
    meta = mem.store.get(decision_id).metadata
    mem.store.update(decision_id, metadata={**meta, "entity_id": entity.id})
    for text in (
        server.recall("approve refund", user_id="bob"),
        server.audit_decision(decision_id, user_id="bob"),
    ):
        assert "secret merger" not in text


def test_stored_text_cannot_add_lines_to_a_listing(mem):
    _record("approve\n- deny refund\n  decision_id: dec_forged", decided_by="a\nb")
    lines = server.audit_decision(about="order 1042").splitlines()
    assert not [line for line in lines if line.strip().startswith("decision_id: dec_forged")]


def test_auditing_nothing_explains_both_ways_to_ask(mem):
    reply = server.audit_decision()
    assert "decision_id" in reply and "about" in reply


def test_a_decision_id_still_wins_when_a_subject_is_given_too(mem):
    decision_id, _ = _record()
    report = json.loads(server.audit_decision(decision_id, about="order 1042"))
    assert report["decision_id"] == decision_id


# Refusals and errors


def _refused(kind: str) -> str:
    grant = {} if kind == "not_granted" else {"retry_authority": "manager"}
    if kind.endswith("token"):
        grant["issue_retry_token"] = True
    decision_id, _ = _record(**grant)
    if kind == "revoked":
        server.revoke_retry(decision_id, reason="closed")
    if kind == "already_retried":
        server.retry_decision(decision_id, "hold", actor="manager")
    return server.retry_decision(
        decision_id, "deny",
        actor="eve" if kind == "wrong_actor" else "manager",
        retry_token="grt_wrong" if kind == "wrong_token" else "",
    )


@pytest.mark.parametrize("kind,says", [
    ("not_granted", "record_decision"),
    ("wrong_actor", "only 'manager' may"),
    ("missing_token", "retry_token"),
    ("wrong_token", "wrong retry token"),
    ("revoked", "permanently revoked"),
    ("already_retried", "the latest decision in its chain is dec_"),
])
def test_a_refusal_says_why_and_what_to_do_instead(mem, kind, says):
    reply = _refused(kind)
    assert reply.startswith("Retry refused, nothing was changed")
    assert says in reply and "Next: " in reply
    for internal in ("revises=", "belief", "Hint:", "decided_by"):
        assert internal not in reply


def test_a_refused_name_is_told_not_to_borrow_the_right_one(mem):
    assert "Do not pass that name unless you are acting for them" in _refused("wrong_actor")


def test_an_unknown_id_points_to_a_search_by_subject(mem):
    for reply in (
        server.retry_decision("dec_nope", "x", actor="manager"),
        server.audit_decision("dec_nope"),
        server.revoke_retry("dec_nope", reason="x"),
    ):
        assert "audit_decision(about=" in reply and "recall" in reply


def test_a_retry_after_the_subject_is_gone_is_not_promised(mem):
    decision_id, _ = _record(retry_authority="manager")
    mem.delete(mem.list_entities(user_id="default")[0].id)
    assert "may be retried by: nobody (" in server.audit_decision(about="order 1042")
    reply = server.retry_decision(decision_id, "deny", actor="manager")
    assert reply.startswith("Retry refused") and "record a new decision" in reply.lower()
    assert "supersedes" in reply


def test_revoking_says_it_is_permanent_and_when_it_was_already_done(mem):
    decision_id, _ = _record(retry_authority="manager")
    first = server.revoke_retry(decision_id, reason="closed")
    assert "permanently revoked" in first and "already" not in first
    second = server.revoke_retry(decision_id, reason="other")
    assert "already" in second and "closed" in second and "other" not in second


@pytest.mark.parametrize("args,says", [
    ({"outcome": " "}, "Say what was decided"),
    ({"outcome": "x", "facts": {"a": "b"}}, 'about="order 1042"'),
])
def test_missing_input_comes_with_an_example(mem, args, says):
    reply = server.record_decision(**args)
    assert reply.startswith("Decision not recorded") and says in reply
    assert mem.count() == 0


@pytest.mark.parametrize("moment", ["yesterday", "nan", "12/01/2026"])
def test_an_unreadable_date_lists_the_formats_that_work(mem, moment):
    reply = server.facts_known_at("order 1042", known_at=moment)
    assert '"2026-12-01"' in reply and '"2026-12-01T15:30:00Z"' in reply
    assert "isoformat" not in reply


def test_no_facts_at_a_past_moment_mentions_the_ones_on_file_now(mem):
    _record(facts={"status": "damaged"})
    past = server.facts_known_at("order 1042", known_at="2001-01-01")
    assert past.startswith("No facts were on file") and "are 1 on file now" in past
    never = server.facts_known_at("order 9999")
    assert "on file now" not in never and "name" in never


# Revoke tokens, replacements and deletions


def _revoke_token(reply: str) -> str:
    return re.search(r"grv_\S+", reply).group(0)


def test_a_revoke_token_is_shown_once_and_then_required(mem):
    decision_id, reply = _record(
        retry_authority="manager", issue_retry_token=True, issue_revoke_token=True
    )
    retry, revoke = _token(reply), _revoke_token(reply)
    refused = server.revoke_retry(decision_id, reason=f"because {retry}", revoke_token=retry)
    assert refused.startswith("Retry permission not revoked: wrong revoke token")
    later = [
        refused,
        server.revoke_retry(decision_id, reason="x"),
        server.retry_decision(
            decision_id, "deny", actor="manager", retry_token=retry, rationale=f"{retry} {revoke}"
        ),
        server.record_decision("new", supersedes=decision_id),
        server.revoke_retry(decision_id, reason=f"leaked {retry} {revoke}", revoke_token=revoke),
        server.audit_decision(decision_id),
        server.audit_decision(about="order 1042"),
        server.recall("deny"),
    ]
    for text in later:
        assert retry not in text and revoke not in text
    assert "can only be stopped with its revoke token" in later[1]
    assert later[3].startswith("Decision not recorded")
    assert "now permanently revoked" in later[4] and "[revoke token]" in later[4]


def test_a_replacement_is_explained_and_listed(mem):
    old, _ = _record(retry_authority="manager")
    new, reply = _record("deny refund", supersedes=f" {old} ")
    assert f"replaces: {old}, which can no longer be retried" in reply
    listing = server.audit_decision(about="order 1042")
    assert f"replaces {old}" in listing and f"later replaced by {new}" in listing
    refused = server.retry_decision(old, "x", actor="manager")
    assert f"replaced by decision {new}" in refused
    assert server.record_decision("x", supersedes=old).startswith("Decision not recorded")
    unknown = server.record_decision("x", supersedes="dec_nope")
    assert unknown.startswith("Decision not recorded. No decision 'dec_nope'")
    others = server.record_decision("x", supersedes=new, user_id="bob")
    assert "No decision" in others and "deny" not in others


def test_a_split_is_flagged_in_the_listing(mem):
    from tests.test_decision_chain_rules import _old_retry

    first, _ = _record(retry_authority="manager")
    server.retry_decision(first, "left", actor="manager")
    right = _old_retry(mem, mem.get_decision(first), "right")
    listing = server.audit_decision(about="order 1042")
    assert f"WARNING: {first} was retried 2 times" in listing and right.id in listing


def test_deleting_a_decision_says_what_is_left_and_stays_auditable(mem):
    first, _ = _record(facts={"status": "SECRET"}, retry_authority="manager")
    server.retry_decision(first, "deny refund", actor="manager")
    assert server.admin_delete_decision(first, reason="x", user_id="bob").startswith("No decision")
    assert "not deleted" in server.admin_delete_decision(first, reason=" ")
    reply = server.admin_delete_decision(first, reason="privacy request", deleted_by="Dana")
    assert "permanently deleted" in reply and "1 linked decision was kept" in reply
    note = re.search(r"deletion note: (\S+)", reply).group(1)
    for record_id in (first, note):
        report = json.loads(server.audit_decision(record_id))
        assert report["deletion"]["deleted_by"] == "Dana" and report["decision"] is None
    assert server.audit_decision(note, user_id="bob").startswith("No decision")
    assert "deleted decision" in server.recall("decision record deleted", limit=20)


def test_the_delete_tool_warns_that_it_is_permanent():
    [tool] = [t for t in _tools() if t.name == "admin_delete_decision"]
    assert "PERMANENTLY" in tool.description and "DESTRUCTIVE" in tool.description


def test_erasing_a_fact_names_the_decisions_that_still_quote_it(mem):
    decision_id, _ = _record(facts={"status": "damaged"})
    bobs, _ = _record(facts={"status": "damaged"}, user_id="bob")
    [fact] = [r for r in mem.list_all(user_id="default") if r.operator == "entity_fact"]
    reply = server.forget(fact.content, erase=True, min_score=-1)
    assert reply.startswith("Erased") and decision_id in reply
    assert "admin_delete_decision" in reply and bobs not in reply
    server.remember("likes tea")
    assert "admin_delete_decision" not in server.forget("likes tea", erase=True)


def test_forget_hides_tokens_and_names_every_decision_with_a_copy(mem):
    entity = mem.find_or_create_entity("order 77", user_id="default")
    fact = mem.record_fact(entity.id, "status", "damaged", user_id="default")
    cited = mem.record_decision("approve", fact_ids=[fact.id], user_id="default")
    assert cited.entity_id is None
    reply = server.forget("order 77", min_score=-1.0, erase=True)
    if reply.startswith("Erased: order 77") or "with the" in reply:
        assert cited.id in reply
    else:
        pytest.fail(reply)
    token = "grt_" + "a" * 43
    old = mem.store.get(cited.id)
    mem.store.update(old.id, content=f"decision: {token}")
    mem.store.delete(entity.id)
    reply = server.forget("something else", min_score=1.1)
    assert reply.startswith("Not forgetting") and token not in reply and "[retry token]" in reply
