# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Secret retry tokens on decisions, through Python and MCP."""

from __future__ import annotations

import json
import re

import pytest

from genome.mcp import server
from genome.memory.decision_integrity import SIGNATURE_FIELD, snapshot_hash
from genome.memory.decisions import (
    RETRY_TOKEN_HASH_FIELD,
    DecisionIntegrityError,
    RetryAuthorityError,
)
from genome.memory.facade import Memory
from tests._decision_counts import count_without_refusals
from tests.memory._fake_embed import FakeEmbeddingProvider


def _open(path=":memory:", **kwargs) -> Memory:
    return Memory(storage=path, embedding_provider=FakeEmbeddingProvider(dim=16), **kwargs)


@pytest.fixture
def mem(monkeypatch):
    m = _open(decision_key=b"key")
    monkeypatch.setattr(server, "_mem", m)
    yield m
    m.close()


def test_the_token_is_returned_once_and_only_its_hash_is_stored(tmp_path):
    db, journal = tmp_path / "m.db", tmp_path / "m.journal"
    with _open(db, journal=journal) as m:
        decision = m.record_decision("approve", retry_authority="boss", issue_retry_token=True)
        token = decision.retry_token
        assert token and token.startswith("grt_") and len(token) > 40
        assert token not in repr(decision)
        again = m.get_decision(decision.id)
        assert again.requires_retry_token and again.retry_token is None
        assert m.store.get(decision.id).metadata[RETRY_TOKEN_HASH_FIELD] != token
        m.retry_decision(decision.id, "deny", actor="boss", retry_token=token)
    for file in tmp_path.iterdir():
        assert token.encode() not in file.read_bytes(), file.name


def test_tokens_are_unique(mem):
    tokens = {mem.record_decision("x", issue_retry_token=True).retry_token for _ in range(5)}
    assert len(tokens) == 5


@pytest.mark.parametrize("bad", [None, "", "grt_wrong", "caf\u00e9"])
def test_a_missing_or_wrong_token_is_refused_and_saves_no_decision(mem, bad):
    decision = mem.record_decision("approve", retry_authority="boss", issue_retry_token=True)
    before = count_without_refusals(mem)
    with pytest.raises(RetryAuthorityError, match="retry token"):
        mem.retry_decision(decision.id, "deny", actor="boss", retry_token=bad)
    with pytest.raises(RetryAuthorityError, match="retry token"):
        mem.record_decision("deny", revises=decision.id, decided_by="boss", retry_token=bad)
    assert not mem.may_retry_decision(decision.id, actor="boss", retry_token=bad)
    assert count_without_refusals(mem) == before


def test_the_token_does_not_replace_a_named_authority(mem):
    decision = mem.record_decision("approve", retry_authority="boss", issue_retry_token=True)
    with pytest.raises(RetryAuthorityError, match="not authorized"):
        mem.retry_decision(decision.id, "deny", actor="eve", retry_token=decision.retry_token)


def test_without_a_named_authority_the_token_is_the_grant(mem):
    decision = mem.record_decision("approve", issue_retry_token=True)
    assert mem.may_retry_decision(decision.id, actor="anyone", retry_token=decision.retry_token)
    assert not mem.may_retry_decision(decision.id, actor="anyone")


@pytest.mark.parametrize("via_revises", [False, True])
def test_a_retry_keeps_requiring_the_same_token(mem, via_revises):
    first = mem.record_decision("approve", retry_authority="boss", issue_retry_token=True)
    token = first.retry_token
    if via_revises:
        second = mem.record_decision(
            "deny", revises=first.id, decided_by="boss", retry_token=token
        )
    else:
        second = mem.retry_decision(first.id, "deny", actor="boss", retry_token=token)
    assert second.requires_retry_token and second.retry_token is None
    with pytest.raises(RetryAuthorityError):
        mem.retry_decision(second.id, "x", actor="boss")
    third = mem.retry_decision(second.id, "approve", actor="boss", retry_token=token)
    chain = mem.decision_audit(third.id)["revision_chain"]
    assert [e["retry_was_authorized"] for e in chain] == [None, True, True]


def test_one_decisions_token_does_not_open_another(mem):
    a = mem.record_decision("a", issue_retry_token=True)
    b = mem.record_decision("b", issue_retry_token=True)
    assert not mem.may_retry_decision(b.id, actor="x", retry_token=a.retry_token)


def test_token_arguments_that_make_no_sense_are_refused(mem):
    first = mem.record_decision("a", retry_authority="boss")
    with pytest.raises(ValueError, match="issue_retry_token"):
        mem.record_decision("b", retry_token="grt_mine")
    with pytest.raises(ValueError, match="revises"):
        mem.record_decision("b", revises=first.id, decided_by="boss", issue_retry_token=True)


def test_decisions_without_a_token_work_and_are_stored_as_before(mem):
    decision = mem.record_decision("approve", retry_authority="boss")
    assert RETRY_TOKEN_HASH_FIELD not in mem.store.get(decision.id).metadata
    assert (decision.requires_retry_token, decision.retry_token) == (False, None)
    with pytest.raises(RetryAuthorityError):
        mem.retry_decision(decision.id, "deny", actor="eve")
    retried = mem.retry_decision(decision.id, "deny", actor="boss")
    assert not retried.requires_retry_token
    final = mem.record_decision("approve")
    assert not mem.may_retry_decision(final.id, actor="boss", retry_token="grt_x")


@pytest.mark.parametrize("edit", ["strip", "swap"])
def test_the_signature_covers_the_token_hash(mem, edit):
    """Even when the attacker recomputes everything that needs no key."""
    decision = mem.record_decision("approve", retry_authority="boss", issue_retry_token=True)
    other = mem.record_decision("x", issue_retry_token=True)
    meta = dict(mem.store.get(decision.id).metadata)
    if edit == "strip":
        del meta[RETRY_TOKEN_HASH_FIELD]
    else:
        meta[RETRY_TOKEN_HASH_FIELD] = mem.store.get(other.id).metadata[RETRY_TOKEN_HASH_FIELD]
    signature = meta.pop(SIGNATURE_FIELD)
    del meta["snapshot_hash"]
    meta = {**meta, "snapshot_hash": snapshot_hash(meta), SIGNATURE_FIELD: signature}
    mem.store.update(decision.id, metadata=meta)
    with pytest.raises(DecisionIntegrityError):
        mem.retry_decision(decision.id, "deny", actor="boss", retry_token=other.retry_token)


def test_the_audit_never_shows_the_token_or_its_hash(mem):
    decision = mem.record_decision("approve", issue_retry_token=True)
    report = json.dumps(mem.decision_audit(decision.id))
    assert decision.retry_token not in report
    assert mem.store.get(decision.id).metadata[RETRY_TOKEN_HASH_FIELD] not in report
    assert '"requires_retry_token": true' in report


def test_list_decisions(mem):
    first = mem.record_decision("one", retry_authority="boss", user_id="u1")
    second = mem.retry_decision(first.id, "two", actor="boss")
    mem.record_decision("other tenant", user_id="u2")
    assert [(d.id, d.revises) for d in mem.list_decisions(user_id="u1")] == [
        (second.id, first.id), (first.id, None),
    ]
    assert [d.id for d in mem.list_decisions(user_id="u1", limit=1)] == [second.id]
    meta = mem.store.get(first.id).metadata
    mem.store.update(first.id, metadata={**meta, "decided_at": "junk", "outcome": 5})
    listed = {d.id: d for d in mem.list_decisions(user_id="u1")}
    assert listed[first.id].integrity == "invalid"
    assert listed[first.id].outcome == "decision: one"


def test_retries_in_one_clock_tick_are_still_listed_newest_first(mem, monkeypatch):
    monkeypatch.setattr("genome.memory.decisions.time.time", lambda: 1_800_000_000.0)
    chain = [mem.record_decision("0", retry_authority="boss").id]
    for n in range(1, 8):
        chain.append(mem.retry_decision(chain[-1], str(n), actor="boss").id)
    assert [d.id for d in mem.list_decisions()] == chain[::-1]
    assert [d.id for d in mem.list_decisions(limit=2)] == chain[:-3:-1]


# MCP


def _field(reply: str, name: str) -> str:
    match = re.search(rf"^{name}: (\S+)", reply, re.M)
    assert match, reply
    return match.group(1)


def test_mcp_issues_requires_and_never_repeats_the_token(mem):
    reply = server.record_decision(
        "approve", about="order 1", facts={"status": "damaged"},
        retry_authority="boss", issue_retry_token=True, user_id="alice",
    )
    token, decision_id = _field(reply, "retry_token"), _field(reply, "decision_id")
    before = count_without_refusals(mem)
    for bad in ("", "grt_wrong"):
        refused = server.retry_decision(
            decision_id, "deny", actor="boss", facts={"status": "used"},
            retry_token=bad, user_id="alice",
        )
        assert refused.startswith("Retry refused") and "token" in refused
    assert count_without_refusals(mem) == before
    retried = server.retry_decision(
        decision_id, "deny", actor="boss", retry_token=token, user_id="alice"
    )
    later = [
        retried,
        server.audit_decision(decision_id, user_id="alice"),
        server.recall("decision: approve", user_id="alice"),
    ]
    token_hash = mem.store.get(decision_id).metadata[RETRY_TOKEN_HASH_FIELD]
    assert "Retry of" in retried
    assert not any(token in text or token_hash in text for text in later)


def test_mcp_signs_with_the_key_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("GENOME_MCP_DB", str(tmp_path / "m.db"))
    monkeypatch.setenv("GENOME_DECISION_KEY", "s3cret")
    monkeypatch.setattr(server, "_mem", None)
    monkeypatch.setattr(
        "genome.memory.facade.EmbeddingProvider", lambda: FakeEmbeddingProvider(dim=16)
    )
    opened = server.memory()
    try:
        assert opened.record_decision("x").integrity == "signed"
    finally:
        opened.close()
