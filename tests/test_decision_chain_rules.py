# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""One retry per decision, revoke tokens, replacements, and audits of deleted decisions.

If these are wrong, one decision ends up with two contradicting answers, a stranger can
end someone else's right to retry, or a deleted decision takes its history with it.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from genome.errors import GenomeError, MemoryNotFoundError, ScopeError
from genome.memory import retry_control
from genome.memory.async_facade import AsyncMemory
from genome.memory.by_name import record_decision_about, retry_decision_with_facts
from genome.memory.decision_integrity import new_signed_record
from genome.memory.decision_tokens import redact_tokens, token_hash
from genome.memory.decisions import RetryAuthorityError
from genome.memory.facade import Memory
from tests.memory._fake_embed import FakeEmbeddingProvider


def _open(path=":memory:", **kwargs) -> Memory:
    kwargs.setdefault("decision_key", b"key")
    return Memory(storage=path, embedding_provider=FakeEmbeddingProvider(dim=16), **kwargs)


@pytest.fixture
def mem():
    m = _open()
    yield m
    m.close()


def _refused(call, *args, **kwargs) -> RetryAuthorityError:
    with pytest.raises(RetryAuthorityError) as caught:
        call(*args, **kwargs)
    return caught.value


def _reasons(mem, decision_id) -> list[str]:
    return [r["reason"] for r in mem.decision_audit(decision_id)["refused_retries"]["saved"]]


def _summary(mem, decision_id) -> str:
    return "\n".join(mem.decision_audit(decision_id)["summary"])


def _old_retry(mem, original, outcome):
    """A second retry as an earlier release stored it: random id, no uniqueness."""
    meta = {
        k: v for k, v in mem.store.get(original.id).metadata.items()
        if k not in {"signature", "snapshot_hash"}
    }
    rec = new_signed_record(
        mem, operator="decision", content=f"decision: {outcome}",
        embedding=mem.embed.encode(outcome), user_id=original.user_id,
        agent_id=original.agent_id,
        metadata={
            **meta, "outcome": outcome, "revises": original.id, "decided_by": "boss",
            "decided_at": time.time() + 1,  # after any other retry, whatever the clock's tick
        },
    )
    mem.store.add(rec)
    return mem.get_decision(rec.id)


# One retry per decision


@pytest.mark.parametrize("via_revises", [False, True])
def test_a_second_retry_is_refused_saved_and_pointed_at_the_latest(mem, via_revises):
    first = mem.record_decision("one", retry_authority="boss")
    second = mem.retry_decision(first.id, "two", actor="boss")
    third = mem.record_decision("three", revises=second.id, decided_by="boss")
    if via_revises:
        error = _refused(mem.record_decision, "x", revises=first.id, decided_by="boss")
    else:
        error = _refused(mem.retry_decision, first.id, "x", actor="boss")
    assert (error.reason, error.latest_decision_id) == ("already_retried", third.id)
    assert third.id in str(error)
    assert _reasons(mem, third.id) == ["already_retried"]
    assert len(mem.list_decisions()) == 3
    assert not mem.may_retry_decision(first.id, actor="boss")
    assert mem.may_retry_decision(third.id, actor="boss")
    assert "nobody (it was already retried" in _summary(mem, first.id)


def test_a_stranger_does_not_learn_of_the_retry(mem):
    first = mem.record_decision("one", retry_authority="boss")
    second = mem.retry_decision(first.id, "two", actor="boss")
    error = _refused(mem.retry_decision, first.id, "x", actor="eve")
    assert error.reason == "wrong_actor" and second.id not in str(error)


def test_a_deleted_retry_still_counts(mem):
    first = mem.record_decision("one", retry_authority="boss")
    second = mem.retry_decision(first.id, "two", actor="boss")
    mem.admin_delete_decision(second.id, reason="privacy")
    error = _refused(mem.retry_decision, first.id, "x", actor="boss")
    assert (error.reason, error.latest_decision_id) == ("already_retried", None)
    assert "supersedes" in error.hint
    assert mem.record_decision("new", supersedes=first.id).supersedes == first.id


def test_editing_a_retrys_link_does_not_make_room_for_another(mem):
    first = mem.record_decision("one", retry_authority="boss")
    second = mem.retry_decision(first.id, "two", actor="boss")
    meta = mem.store.get(second.id).metadata
    mem.store.update(second.id, metadata={**meta, "revises": None})
    assert _refused(mem.retry_decision, first.id, "x", actor="boss").reason == "already_retried"


@pytest.mark.parametrize("storage", ["memory", "file"])
def test_only_one_of_many_threads_gets_to_retry(tmp_path, storage):
    path = ":memory:" if storage == "memory" else tmp_path / "m.db"
    mems = [_open(path)]
    mems.append(mems[0] if storage == "memory" else _open(path))
    for _ in range(5):
        decision = mems[0].record_decision("one", retry_authority="boss")
        start, results = threading.Barrier(8), []

        def attempt(n, decision_id=decision.id, start=start, results=results):
            start.wait()
            try:
                results.append(mems[n % 2].retry_decision(decision_id, f"r{n}", actor="boss").id)
            except RetryAuthorityError as exc:
                results.append(exc)

        threads = [threading.Thread(target=attempt, args=(n,)) for n in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        [winner] = [r for r in results if isinstance(r, str)]
        refusals = [r for r in results if not isinstance(r, str)]
        assert len(refusals) == 7
        assert {(r.reason, r.latest_decision_id) for r in refusals} == {
            ("already_retried", winner)
        }
        report = mems[0].decision_audit(decision.id)
        assert len(report["revision_chain"]) == 2 and report["splits"] == []
        assert len(report["refused_retries"]["saved"]) == 7
    for m in set(mems):
        m.close()


_CHILD = """
import sys, time
from pathlib import Path
from genome.memory.facade import Memory
from genome.memory.decisions import RetryAuthorityError
from tests.memory._fake_embed import FakeEmbeddingProvider
db, decision_id, name = sys.argv[1:]
m = Memory(storage=db, embedding_provider=FakeEmbeddingProvider(dim=16), decision_key=b"key")
Path(db + name).touch()
while not Path(db + "go").exists():
    time.sleep(0.001)
try:
    print("recorded", m.retry_decision(decision_id, name, actor="boss").id)
except RetryAuthorityError as exc:
    print(exc.reason, exc.latest_decision_id)
"""


def test_only_one_of_several_processes_gets_to_retry(tmp_path):
    db, script = tmp_path / "m.db", tmp_path / "child.py"
    script.write_text(_CHILD, encoding="utf-8")
    with _open(db) as mem:
        decision = mem.record_decision("one", retry_authority="boss")
        root = Path(__file__).resolve().parents[1]
        children = [
            subprocess.Popen(
                [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(root)!r}); "
                 f"exec(open({str(script)!r}).read())", str(db), decision.id, name],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            for name in ("a", "b", "c")
        ]
        while not all((tmp_path / f"m.db{name}").exists() for name in "abc"):
            assert all(child.poll() is None for child in children), children[0].stderr
        (tmp_path / "m.dbgo").touch()
        results = [child.communicate(timeout=60)[0].split() for child in children]
        [winner] = [r[1] for r in results if r[0] == "recorded"]
        assert sorted(results) == sorted(
            [["recorded", winner], *[["already_retried", winner]] * 2]
        )
        assert [d.id for d in mem.list_decisions()] == [winner, decision.id]


def test_a_retry_that_lands_while_another_is_being_prepared_wins(mem, monkeypatch):
    decision = mem.record_decision("one", retry_authority="boss")
    encode, raced = mem.embed.encode, []

    def retry_then_encode(text):
        if not raced:
            raced.append(None)
            raced[0] = mem.retry_decision(decision.id, "faster", actor="boss").id
        return encode(text)

    monkeypatch.setattr(mem.embed, "encode", retry_then_encode)
    error = _refused(mem.retry_decision, decision.id, "slower", actor="boss")
    assert error.latest_decision_id == raced[0]
    assert _reasons(mem, decision.id) == ["already_retried"]


# Splits in older data


def test_an_existing_split_is_reported_from_every_branch(mem):
    first = mem.record_decision("one", retry_authority="boss")
    left = mem.retry_decision(first.id, "left", actor="boss")
    right = _old_retry(mem, first, "right")
    end = mem.retry_decision(right.id, "right again", actor="boss")
    for decision in (first, left, right, end):
        report = mem.decision_audit(decision.id)
        assert report["splits"] == [{"decision_id": first.id, "retries": [left.id, right.id]}]
        assert len(report["revision_chain"]) == 4
        [warning] = [s for s in report["summary"] if "separate branches" in s]
        assert warning.startswith("WARNING") and left.id in warning and right.id in warning
    assert mem.may_retry_decision(left.id, actor="boss"), "each branch can still be continued"
    error = _refused(mem.retry_decision, first.id, "x", actor="boss")
    assert error.latest_decision_id == end.id


def test_a_plain_chain_has_no_split(mem):
    first = mem.record_decision("one", retry_authority="boss")
    second = mem.retry_decision(first.id, "two", actor="boss")
    mem.retry_decision(second.id, "three", actor="boss")
    assert mem.decision_audit(first.id)["splits"] == []
    assert "WARNING" not in _summary(mem, first.id)


# Revoke tokens


def _guarded(mem, **kwargs):
    return mem.record_decision(
        "one", retry_authority="boss", issue_retry_token=True, issue_revoke_token=True, **kwargs
    )


def test_revoking_a_guarded_chain_needs_the_revoke_token(mem):
    first = _guarded(mem)
    retry, revoke = first.retry_token, first.revoke_token
    assert retry.startswith("grt_") and revoke.startswith("grv_") and first.requires_revoke_token
    second = mem.retry_decision(first.id, "two", actor="boss", retry_token=retry)
    assert second.requires_revoke_token and second.revoke_token is None
    for decision in (first, second):
        for given, reason in (
            (None, "missing_revoke_token"), ("", "missing_revoke_token"),
            (retry, "wrong_revoke_token"), (revoke + "x", "wrong_revoke_token"),
        ):
            error = _refused(
                mem.revoke_retry, decision.id, reason="x", revoked_by="boss", revoke_token=given
            )
            assert error.reason == reason
            assert retry not in str(error) and revoke not in str(error)
    assert mem.may_retry_decision(second.id, actor="boss", retry_token=retry)
    # Deleting the decision that was given the token does not drop the protection.
    mem.admin_delete_decision(first.id, reason="privacy")
    assert _refused(mem.revoke_retry, second.id, reason="x").reason == "missing_revoke_token"
    revoked = mem.revoke_retry(second.id, reason="done", revoke_token=revoke)
    assert revoked.decision_id == first.id
    assert not mem.may_retry_decision(second.id, actor="boss", retry_token=retry)
    assert _refused(mem.revoke_retry, second.id, reason="x").reason == "missing_revoke_token"


def test_the_revoke_token_does_not_allow_a_retry(mem):
    first = _guarded(mem)
    error = _refused(
        mem.retry_decision, first.id, "x", actor="boss", retry_token=first.revoke_token
    )
    assert error.reason == "wrong_token"


def test_chains_without_a_revoke_token_are_revoked_as_before(mem):
    decision = mem.record_decision("one", retry_authority="boss")
    assert not decision.requires_revoke_token
    assert "revoke_token_hash" not in mem.store.get(decision.id).metadata
    assert mem.revoke_retry(decision.id, reason="done").reason == "done"


def test_revoke_token_arguments_that_make_no_sense_are_refused(mem):
    first = mem.record_decision("one", retry_authority="boss")
    for kwargs in (
        {"revises": first.id, "decided_by": "boss", "issue_revoke_token": True},
        {"revises": first.id, "decided_by": "boss", "supersedes": first.id},
        {"revoke_token": "grv_x"},
        {"retry_authority": "grt_" + "a" * 43},
    ):
        with pytest.raises(ValueError):
            mem.record_decision("x", **kwargs)
    assert len(mem.list_decisions()) == 1


# Tokens never leave


def test_no_token_or_hash_reaches_a_file_or_a_reply(tmp_path):
    db, journal = tmp_path / "m.db", tmp_path / "m.journal"
    with _open(db, journal=journal, journal_key=b"j") as m:
        first = _guarded(m)
        tokens = (first.retry_token, first.revoke_token)
        pasted = f"use {tokens[0]} and {tokens[1]}"
        second = m.retry_decision(
            first.id, pasted, actor="boss", retry_token=tokens[0], rationale=pasted
        )
        for decision in (first, second):
            _refused(m.revoke_retry, decision.id, reason=pasted, revoke_token="grv_no")
        m.revoke_retry(first.id, reason=pasted, revoked_by=pasted, revoke_token=tokens[1])
        new = m.record_decision(
            pasted, supersedes=first.id, revoke_token=tokens[1], rationale=pasted,
            decided_by=pasted,
        )
        m.admin_delete_decision(second.id, reason=pasted, deleted_by=pasted)
        shown = [repr(first), repr(m.list_decisions())]
        shown += [json.dumps(m.decision_audit(d.id)) for d in (first, second, new)]
    hashes = [token_hash(tokens[0]), token_hash(tokens[1], "revoke_token_hash")]
    for text in shown:
        assert not any(secret in text for secret in (*tokens, *hashes))
    assert "[retry token]" in shown[-1] and "[revoke token]" in shown[-1]
    for file in tmp_path.iterdir():
        assert not any(t.encode() in file.read_bytes() for t in tokens), file.name


def test_a_token_stored_by_an_earlier_release_is_not_shown(mem):
    from genome.memory.decisions import decision_to_dict, public_content, public_metadata

    token = "grt_" + "a" * 43
    first = mem.record_decision("one", retry_authority="boss")
    old = _old_retry(mem, first, f"pay {token}")
    rec = mem.store.get(old.id)
    assert token in rec.content
    for shown in (
        mem.decision_audit(first.id), decision_to_dict(old), public_metadata(rec),
        public_content(rec),
    ):
        assert token not in json.dumps(shown)


def test_redaction_leaves_ordinary_text_alone():
    value = {"a": ["grt_short", "grt", 1, None], "b": ("x",)}
    assert redact_tokens(value) == value


# A deleted subject


@pytest.mark.parametrize("erase", [False, True])
def test_retrying_after_the_subject_was_deleted_is_a_saved_refusal(mem, erase):
    entity = mem.find_or_create_entity("order 1042")
    decision = mem.record_decision("one", entity_id=entity.id, retry_authority="boss")
    mem.delete(entity.id, erase=erase)
    assert not mem.may_retry_decision(decision.id, actor="boss")
    for call in (mem.retry_decision, lambda *a, **k: retry_decision_with_facts(mem, *a, **k)):
        error = _refused(call, decision.id, "x", actor="boss")
        assert error.reason == "subject_deleted" and "supersedes" in error.hint
    assert _reasons(mem, decision.id) == ["subject_deleted"] * 2
    assert "nobody (what it was about has been deleted)" in _summary(mem, decision.id)


def test_a_subject_deleted_while_a_retry_is_prepared_is_a_refusal_too(mem, monkeypatch):
    entity = mem.find_or_create_entity("order 1042")
    decision = mem.record_decision("one", entity_id=entity.id, retry_authority="boss")
    encode = mem.embed.encode

    def delete_then_encode(text):
        mem.delete(entity.id)
        return encode(text)

    monkeypatch.setattr(mem.embed, "encode", delete_then_encode)
    assert _refused(mem.retry_decision, decision.id, "x", actor="boss").reason == "subject_deleted"
    assert _reasons(mem, decision.id) == ["subject_deleted"]


# Replacing a decision


def test_a_replacement_ends_the_old_chain_and_both_audits_show_the_link(mem):
    first = mem.record_decision("one", retry_authority="boss")
    second = mem.retry_decision(first.id, "two", actor="boss")
    new = mem.record_decision(
        "three", supersedes=first.id, decided_by="owner", retry_authority="new boss"
    )
    later = mem.retry_decision(new.id, "four", actor="new boss")
    error = _refused(mem.retry_decision, second.id, "x", actor="boss")
    assert error.reason == "revoked" and later.id in error.hint
    for old in (first, second):
        report = mem.decision_audit(old.id)
        assert [e["decision_id"] for e in report["superseded_by"]] == [new.id]
        assert report["supersedes"] is None
        assert report["retry_revocation"]["superseded_by"] == new.id
        assert report["retry_revocation"]["revoked_by"] == "owner"
        assert f"was replaced by {new.id}: three, decided by owner" in _summary(mem, old.id)
    for current in (new, later):
        report = mem.decision_audit(current.id)
        assert report["supersedes"]["decision_id"] == first.id
        assert report["superseded_by"] == [] and report["retry_revocation"] is None
        assert f"replaces {first.id}: one" in _summary(mem, current.id)


def test_replacing_a_guarded_chain_needs_its_revoke_token(mem):
    first = _guarded(mem)
    before = mem.count()
    for given, reason in ((None, "missing_revoke_token"), ("grv_no", "wrong_revoke_token")):
        error = _refused(mem.record_decision, "new", supersedes=first.id, revoke_token=given)
        assert error.reason == reason
    assert mem.count() == before, "a refused replacement must leave nothing behind"
    held = {"actor": "boss", "retry_token": first.retry_token}
    assert mem.may_retry_decision(first.id, **held)
    new = mem.record_decision("new", supersedes=first.id, revoke_token=first.revoke_token)
    assert not new.requires_revoke_token and not mem.may_retry_decision(first.id, **held)


def test_an_already_revoked_chain_can_be_replaced_and_keeps_its_revocation(mem):
    first = mem.record_decision("one", retry_authority="boss")
    mem.revoke_retry(first.id, reason="closed", revoked_by="legal")
    new = mem.record_decision("two", supersedes=first.id)
    report = mem.decision_audit(first.id)
    assert report["retry_revocation"]["reason"] == "closed"
    assert [e["decision_id"] for e in report["superseded_by"]] == [new.id]


def test_a_chain_has_one_replacement_until_that_is_deleted(mem):
    first = mem.record_decision("one", retry_authority="boss")
    second = mem.retry_decision(first.id, "two", actor="boss")
    new = mem.record_decision("three", supersedes=first.id)
    error = _refused(mem.record_decision, "x", supersedes=second.id)
    assert (error.reason, error.latest_decision_id) == ("already_superseded", new.id)
    mem.admin_delete_decision(new.id, reason="mistake")
    newer = mem.record_decision("four", supersedes=first.id)
    entries = mem.decision_audit(first.id)["superseded_by"]
    assert {(e["decision_id"], e["status"]) for e in entries} == {
        (new.id, "deleted"), (newer.id, "recorded"),
    }


@pytest.mark.parametrize("scope", [{"user_id": "u2"}, {"user_id": "u1", "agent_id": "a2"}])
def test_another_tenant_cannot_replace_a_decision(mem, scope):
    first = mem.record_decision("one", retry_authority="boss", user_id="u1", agent_id="a1")
    before = mem.count()
    for call in (mem.record_decision, lambda *a, **k: record_decision_about(mem, *a, **k)):
        with pytest.raises(MemoryNotFoundError):
            call("x", supersedes=first.id, **scope)
    entity = mem.find_or_create_entity("thing", user_id="u2")
    with pytest.raises(ScopeError):
        mem.record_decision("x", supersedes=first.id, entity_id=entity.id)
    assert mem.count() == before + 1
    assert mem.may_retry_decision(first.id, actor="boss")
    new = mem.record_decision("x", supersedes=first.id)
    assert (new.user_id, new.agent_id) == ("u1", "a1")


def test_replacing_by_name_finds_the_subject_in_the_old_decisions_tenant(mem):
    entity = mem.find_or_create_entity("order 7", user_id="u1", agent_id="a1")
    first = mem.record_decision("one", entity_id=entity.id)
    new = record_decision_about(
        mem, "two", about="Order 7", facts={"status": "used"}, supersedes=first.id, user_id="u1"
    )
    assert new.entity_id == entity.id and new.supersedes == first.id


def test_a_replacement_that_cannot_be_saved_leaves_the_old_chain_open(mem, monkeypatch):
    first = mem.record_decision("one", retry_authority="boss")
    before = mem.count()

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("genome.memory.decisions.add_revocation", broken)
    with pytest.raises(OSError):
        mem.record_decision("two", supersedes=first.id)
    assert mem.count() == before and mem.may_retry_decision(first.id, actor="boss")


def test_only_a_decision_can_be_replaced(mem):
    with pytest.raises(GenomeError, match="not a decision"):
        mem.record_decision("x", supersedes=mem.add("a note")[0].id)


# Auditing what was deleted


def test_a_deleted_decision_is_audited_by_its_id_or_its_notes(mem):
    first = mem.record_decision("secret", retry_authority="boss", user_id="u1")
    second = mem.retry_decision(first.id, "two", actor="boss")
    _refused(mem.retry_decision, first.id, "x", actor="eve")
    mem.revoke_retry(first.id, reason="closed", revoked_by="legal")
    note = mem.admin_delete_decision(first.id, reason="privacy", deleted_by="admin")
    by_id = mem.decision_audit(first.id, user_id="u1")
    by_note = mem.decision_audit(note.id, user_id="u1")
    for report in (by_id, by_note):
        report.pop("generated_at")
    assert by_id == by_note
    assert by_id["decision_id"] == first.id and by_id["decision"] is None
    assert by_id["deletion"] == {
        "id": note.id, "decision_id": first.id, "reason": "privacy", "deleted_by": "admin",
        "deleted_at": note.deleted_at, "integrity_at_deletion": "signed",
    }
    assert by_id["integrity"]["status"] == "signed"
    assert by_id["retry_revocation"]["revoked_by"] == "legal"
    assert len(by_id["refused_retries"]["saved"]) == 1
    assert [(e["decision_id"], e["status"], e["is_subject"]) for e in by_id["revision_chain"]] == [
        (first.id, "deleted", True), (second.id, "recorded", False),
    ]
    text = "\n".join(json.loads(json.dumps(by_id))["summary"])
    assert "deleted by admin" in text and "privacy" in text and "secret" not in text
    assert f"1 linked decision remains. The newest is {second.id}" in text
    for record_id in (first.id, note.id):
        with pytest.raises(MemoryNotFoundError):
            mem.decision_audit(record_id, user_id="u2")


def test_an_altered_deletion_note_is_reported(mem):
    decision = mem.record_decision("one")
    note = mem.admin_delete_decision(decision.id, reason="privacy")
    meta = mem.store.get(note.id).metadata
    mem.store.update(note.id, metadata={**meta, "deleted_by": "someone else"})
    report = mem.decision_audit(decision.id)
    assert report["integrity"]["status"] == "invalid"
    assert report["summary"][0].startswith("WARNING")


def test_deleting_a_replacement_keeps_the_link(mem):
    first = mem.record_decision("one")
    new = mem.record_decision("two", supersedes=first.id)
    mem.admin_delete_decision(new.id, reason="privacy")
    assert mem.decision_audit(new.id)["supersedes"]["decision_id"] == first.id
    assert "which was deleted since" in _summary(mem, first.id)


def test_an_id_that_never_existed_is_still_not_found(mem):
    with pytest.raises(MemoryNotFoundError):
        mem.decision_audit("dec_hmac_nope")


def test_erasing_a_fact_leaves_the_copy_and_deleting_the_decision_removes_it(tmp_path):
    with _open(tmp_path / "m.db") as mem:
        entity = mem.find_or_create_entity("Jane")
        fact = mem.record_fact(entity.id, "diagnosis", "SECRET")
        decision = mem.record_decision("deny", entity_id=entity.id)
        mem.delete(fact.id, erase=True)
        assert mem.get_decision(decision.id).facts[0].value == "SECRET"
        mem.admin_delete_decision(decision.id, reason="privacy")
        assert not any("SECRET" in json.dumps(r.metadata) for r in mem.list_all())


# Async


@pytest.mark.parametrize("name", [
    "record_decision", "revoke_retry", "admin_delete_decision", "verify_journal",
])
def test_async_calls_take_the_same_arguments(name):
    assert inspect.signature(getattr(AsyncMemory, name)) == inspect.signature(
        getattr(Memory, name)
    )


def test_a_loop_or_junk_in_altered_links_does_not_break_the_audit(mem):
    first = mem.record_decision("one", retry_authority="boss")
    second = mem.retry_decision(first.id, "two", actor="boss")
    for link in (second.id, ["x"], 7):
        meta = {**mem.store.get(first.id).metadata, "revises": link, "supersedes": link}
        mem.store.update(first.id, metadata=meta)
        assert mem.decision_audit(second.id)["revision_chain"]
    assert retry_control.retry_blocker(mem, mem.store.get(second.id)) == "unverified"


# What to do next, once some of the decisions involved are gone


def test_a_replacement_stays_in_force_when_only_its_retry_was_deleted(mem):
    old = mem.record_decision("old")
    new = mem.record_decision("new", supersedes=old.id, retry_authority="boss")
    retry = mem.retry_decision(new.id, "newer", actor="boss")
    mem.admin_delete_decision(retry.id, reason="mistake")
    error = _refused(mem.record_decision, "x", supersedes=old.id)
    assert (error.reason, error.latest_decision_id) == ("already_superseded", new.id)
    assert mem.record_decision("x", supersedes=new.id).supersedes == new.id


def test_replacing_twice_points_at_the_replacement_of_the_replacement(mem):
    old = mem.record_decision("old", retry_authority="boss")
    mid = mem.record_decision("mid", supersedes=old.id)
    new = mem.record_decision("new", supersedes=mid.id)
    assert _refused(mem.record_decision, "x", supersedes=old.id).latest_decision_id == new.id
    mem.admin_delete_decision(mid.id, reason="mistake")
    assert _refused(mem.record_decision, "x", supersedes=old.id).latest_decision_id == new.id
    error = _refused(mem.retry_decision, old.id, "x", actor="boss")
    assert new.id in error.hint and mid.id not in error.hint
    mem.admin_delete_decision(new.id, reason="mistake")
    error = _refused(mem.retry_decision, old.id, "x", actor="boss")
    assert "supersedes" in error.hint and new.id not in error.hint


def test_the_audit_does_not_send_you_to_a_retry_when_there_is_none_left(mem):
    first = mem.record_decision("one", retry_authority="boss")
    second = mem.retry_decision(first.id, "two", actor="boss")
    third = mem.retry_decision(second.id, "three", actor="boss")
    assert "newest linked decision is the one to retry" in _summary(mem, first.id)
    mem.admin_delete_decision(third.id, reason="mistake")
    for decision in (first, second):
        summary = _summary(mem, decision.id)
        assert "is the one to retry" not in summary and "supersedes" in summary


def test_misplaced_tokens_are_refused_before_anything_is_written(mem):
    for wrong in ({"retry_authority": "grt_" + "a" * 43}, {"revoke_token": "grv_" + "a" * 43}):
        with pytest.raises(ValueError):
            record_decision_about(mem, "x", about="order 9", facts={"s": "bad"}, **wrong)
    assert mem.count() == 0
