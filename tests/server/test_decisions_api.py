# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Decisions and fact history over HTTP."""

from __future__ import annotations

import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from genome.memory.decisions import RETRY_TOKEN_HASH_FIELD  # noqa: E402
from genome.memory.facade import Memory  # noqa: E402
from genome.server import app as server_app  # noqa: E402
from tests._decision_counts import count_without_refusals  # noqa: E402
from tests.memory._fake_embed import FakeEmbeddingProvider  # noqa: E402

ALICE, BOB = {"user_id": "alice"}, {"user_id": "bob"}


@pytest.fixture
def mem():
    m = Memory(embedding_provider=FakeEmbeddingProvider(dim=16), decision_key=b"key")
    yield m
    m.close()


@pytest.fixture
def client(mem):
    return TestClient(server_app.create_app(memory=mem))


def _record(client, **kwargs) -> dict:
    body = {
        "outcome": "approve refund", "about": "order 1042", "facts": {"status": "damaged"},
        "decided_by": "bot", "retry_authority": "manager", **ALICE, **kwargs,
    }
    response = client.post("/v1/decisions", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def _retry(client, decision_id, **kwargs):
    body = {"outcome": "deny", "actor": "manager", **ALICE, **kwargs}
    return client.post(f"/v1/decisions/{decision_id}/retry", json=body)


def test_record_get_and_list(client):
    recorded = _record(client)
    assert recorded["retry_token"] is None and recorded["integrity"] == "signed"
    [fact] = recorded["facts"]
    assert (fact["fact_type"], fact["value"], fact["believed_by"]) == (
        "status", "damaged", "bot",
    )
    fetched = client.get(f"/v1/decisions/{recorded['id']}", params=ALICE).json()
    tokens = {"retry_token", "revoke_token"}
    assert fetched == {k: v for k, v in recorded.items() if k not in tokens}
    only_outcome = client.post("/v1/decisions", json={"outcome": "use Postgres", **ALICE})
    assert only_outcome.status_code == 201

    listed = client.get("/v1/decisions", params=ALICE).json()
    assert [d["outcome"] for d in listed] == ["use Postgres", "approve refund"]
    about = client.get("/v1/decisions", params={**ALICE, "about": "Order 1042"}).json()
    assert [d["id"] for d in about] == [recorded["id"]]
    assert len(client.get("/v1/decisions", params={**ALICE, "limit": 1}).json()) == 1


def test_retry_checks_authority_and_links_the_original(client, mem):
    first = _record(client)
    before = count_without_refusals(mem)
    assert _retry(client, first["id"], actor="bot", facts={"a": "b"}).status_code == 403
    assert count_without_refusals(mem) == before
    retried = _retry(client, first["id"], facts={"status": "used"}, rationale="inspected")
    assert retried.status_code == 201
    assert retried.json()["revises"] == first["id"]
    assert {f["value"] for f in retried.json()["facts"]} == {"damaged", "used"}

    audit = client.get(f"/v1/decisions/{first['id']}/audit", params=ALICE).json()
    assert [e["outcome"] for e in audit["revision_chain"]] == ["approve refund", "deny"]
    assert audit["integrity"]["status"] == "signed"


def test_retry_token_is_issued_once_required_and_never_echoed(client, mem):
    response = client.post("/v1/decisions", json={
        "outcome": "approve", "about": "job", "retry_authority": "manager",
        "issue_retry_token": True, **ALICE,
    })
    assert response.headers["cache-control"] == "no-store"
    recorded = response.json()
    token, url = recorded["retry_token"], f"/v1/decisions/{recorded['id']}"
    before = count_without_refusals(mem)
    assert _retry(client, recorded["id"]).status_code == 403
    wrong = _retry(client, recorded["id"], retry_token="grt_wrong", facts={"a": "b"})
    assert wrong.status_code == 403 and count_without_refusals(mem) == before
    retried = _retry(client, recorded["id"], retry_token=token)
    assert retried.status_code == 201
    assert _retry(client, retried.json()["id"]).status_code == 403, "protection carries over"

    token_hash = mem.store.get(recorded["id"]).metadata[RETRY_TOKEN_HASH_FIELD]
    for later in (
        retried,
        wrong,
        client.get(url, params=ALICE),
        client.get(f"{url}/audit", params=ALICE),
        client.get("/v1/decisions", params=ALICE),
        client.get(f"/v1/memories/{recorded['id']}", params=ALICE),
        client.post("/v1/search", json={"query": "decision: approve", **ALICE}),
    ):
        assert token not in later.text and token_hash not in later.text, later.url
    assert "snapshot_hash" in client.get(
        f"/v1/memories/{recorded['id']}", params=ALICE
    ).text, "the rest of the metadata is still returned"


def test_another_tenant_sees_and_changes_nothing(client, mem):
    first = _record(client)
    before = mem.count()
    url = f"/v1/decisions/{first['id']}"
    assert client.get(url, params=BOB).status_code == 404
    assert client.get(f"{url}/audit", params=BOB).status_code == 404
    assert _retry(client, first["id"], **BOB).status_code == 404
    assert client.get("/v1/decisions", params=BOB).json() == []
    assert client.get("/v1/decisions", params={**BOB, "about": "order 1042"}).json() == []
    assert client.get("/v1/facts", params={**BOB, "about": "order 1042"}).json() == []
    by_id = {**BOB, "entity_id": first["entity_id"]}
    assert client.get("/v1/facts", params=by_id).json() == []
    assert mem.count() == before


def test_agents_are_isolated_too(client):
    first = _record(client, agent_id="a1")
    other = {**ALICE, "agent_id": "a2"}
    assert client.get(f"/v1/decisions/{first['id']}", params=other).status_code == 404
    assert _retry(client, first["id"], agent_id="a2").status_code == 404
    assert _retry(client, first["id"], agent_id="a1", facts={"x": 1}).status_code == 201


def test_facts_known_at_before_and_after_a_delete(client):
    fact_id = _record(client)["facts"][0]["fact_id"]
    time.sleep(0.03)
    before = time.time()
    time.sleep(0.03)
    params = {**ALICE, "about": "order 1042"}
    assert client.delete(f"/v1/memories/{fact_id}", params=ALICE).status_code == 200
    assert client.get("/v1/facts", params=params).json() == []
    [fact] = client.get("/v1/facts", params={**params, "known_at": before}).json()
    assert (fact["fact_id"], fact["value"]) == (fact_id, "damaged")

    erase = {**ALICE, "erase": "true"}
    assert client.delete(f"/v1/memories/{fact_id}", params=ALICE).status_code == 404
    assert client.delete(
        f"/v1/memories/{fact_id}", params={**BOB, "erase": "true"}
    ).status_code == 404
    assert client.delete(f"/v1/memories/{fact_id}", params=erase).status_code == 200
    assert client.get("/v1/facts", params={**params, "known_at": before}).json() == []


def test_bad_requests_are_400_or_422_and_write_nothing(client, mem):
    for body in ({"outcome": " "}, {"outcome": "x", "facts": {"a": "b"}},
                 {"outcome": "x", "about": "y", "facts": {"a": " "}}):
        assert client.post("/v1/decisions", json={**body, **ALICE}).status_code == 400
    assert client.post("/v1/decisions", json=ALICE).status_code == 422
    assert mem.count() == 0
    first = _record(client)
    assert client.get("/v1/facts", params=ALICE).status_code == 400
    both = {**ALICE, "about": "x", "entity_id": first["entity_id"]}
    assert client.get("/v1/facts", params=both).status_code == 400
    nan = {**ALICE, "entity_id": first["entity_id"], "known_at": "nan"}
    assert client.get("/v1/facts", params=nan).status_code == 400
    assert client.get("/v1/decisions/nope", params=ALICE).status_code == 404
    note = mem.add("a note", user_id="alice")[0].id
    assert client.get(f"/v1/decisions/{note}", params=ALICE).status_code == 400


def test_an_altered_record_is_409_but_can_be_listed_and_audited(client, mem):
    first = _record(client)
    meta = mem.store.get(first["id"]).metadata
    mem.store.update(first["id"], metadata={**meta, "retry_authority": 7, "outcome": 5})
    url = f"/v1/decisions/{first['id']}"
    assert client.get(url, params=ALICE).status_code == 409
    assert _retry(client, first["id"]).status_code == 409
    [listed] = client.get("/v1/decisions", params=ALICE).json()
    assert listed["integrity"] == "invalid"
    audit = client.get(f"{url}/audit", params=ALICE)
    assert audit.json()["integrity"]["status"] == "invalid"
    assert audit.json()["summary"][0].startswith("WARNING")


ROUTES = [
    ("GET", "/v1/decisions", None),
    ("POST", "/v1/decisions", {"outcome": "x"}),
    ("GET", "/v1/decisions/d", None),
    ("GET", "/v1/decisions/d/audit", None),
    ("POST", "/v1/decisions/d/retry", {"outcome": "x", "actor": "y"}),
    ("GET", "/v1/facts?about=x", None),
]


@pytest.mark.parametrize("method,url,body", ROUTES)
def test_every_route_needs_the_api_key(mem, monkeypatch, method, url, body):
    monkeypatch.setenv("GENOME_API_KEY", "secret")
    client = TestClient(server_app.create_app(memory=mem))
    assert client.request(method, url, json=body).status_code == 401
    ok = client.request(method, url, json=body, headers={"X-API-Key": "secret"})
    assert ok.status_code in (200, 201, 404)


@pytest.mark.parametrize("method,url,body", ROUTES)
def test_every_route_needs_a_scope_when_isolation_is_enforced(mem, monkeypatch, method, url, body):
    monkeypatch.setenv("GENOME_REQUIRE_SCOPE", "1")
    client = TestClient(server_app.create_app(memory=mem))
    response = client.request(method, url, json=body)
    assert response.status_code == 400 and "GENOME_REQUIRE_SCOPE" in response.text


def test_the_server_signs_with_the_key_from_the_environment(monkeypatch):
    monkeypatch.setenv("GENOME_DECISION_KEY", "s3cret")
    monkeypatch.setattr(
        "genome.memory.facade.EmbeddingProvider", lambda: FakeEmbeddingProvider(dim=16)
    )
    with server_app._build_memory_from_env() as m:
        assert m.record_decision("x").integrity == "signed"


def test_revoking_over_http_stops_every_later_retry(client):
    first = _record(client)
    second = _retry(client, first["id"]).json()
    url = f"/v1/decisions/{second['id']}/revoke"
    body = {"reason": "case closed", "revoked_by": "legal"}
    assert client.post(url, json={**body, **BOB}).status_code == 404
    assert client.post(url, json={"revoked_by": "legal", **ALICE}).status_code == 422
    assert client.post(url, json={**body, "reason": " ", **ALICE}).status_code == 400

    revoked = client.post(url, json={**body, **ALICE})
    assert revoked.status_code == 200, revoked.text
    assert revoked.json()["decision_id"] == first["id"]
    assert (revoked.json()["reason"], revoked.json()["revoked_by"]) == ("case closed", "legal")
    again = client.post(url, json={"reason": "other", **ALICE})
    assert again.json() == revoked.json()

    for decision in (first, second):
        refused = _retry(client, decision["id"])
        assert refused.status_code == 403 and "revoked" in refused.json()["detail"]
        audit = client.get(f"/v1/decisions/{decision['id']}/audit", params=ALICE).json()
        assert audit["retry_revocation"]["reason"] == "case closed"
    assert len(audit["refused_retries"]["saved"]) == 2


def test_revoking_needs_the_api_key_and_a_scope(mem, monkeypatch):
    monkeypatch.setenv("GENOME_API_KEY", "k")
    monkeypatch.setenv("GENOME_REQUIRE_SCOPE", "1")
    guarded = TestClient(server_app.create_app(memory=mem))
    decision = mem.record_decision("x", retry_authority="boss", user_id="alice")
    url, body = f"/v1/decisions/{decision.id}/revoke", {"reason": "done"}
    assert guarded.post(url, json={**body, **ALICE}).status_code == 401
    key = {"X-API-Key": "k"}
    assert guarded.post(url, json=body, headers=key).status_code in (400, 403)
    assert mem.may_retry_decision(decision.id, actor="boss")


# Revoke tokens, replacements, deletions and the journal check


def test_revoke_token_and_supersedes(client, mem):
    first = _record(client, issue_retry_token=True, issue_revoke_token=True)
    retry, revoke = first["retry_token"], first["revoke_token"]
    assert revoke.startswith("grv_") and first["requires_revoke_token"]
    url = f"/v1/decisions/{first['id']}"
    later = [
        client.post(f"{url}/revoke", json={"reason": f"x {revoke}", **ALICE, **extra})
        for extra in ({}, {"revoke_token": retry}, {**BOB, "revoke_token": revoke})
    ]
    assert [r.status_code for r in later] == [403, 403, 404]
    body = {"outcome": "new", "supersedes": first["id"], **ALICE}
    later.append(client.post("/v1/decisions", json=body))
    assert later[-1].status_code == 403
    assert client.post(
        "/v1/decisions", json={**body, **BOB, "revoke_token": revoke}
    ).status_code == 404
    new = client.post("/v1/decisions", json={**body, "revoke_token": revoke})
    assert new.status_code == 201 and new.json()["supersedes"] == first["id"]
    assert new.json()["revoke_token"] is None
    audit = client.get(f"{url}/audit", params=ALICE)
    assert [e["decision_id"] for e in audit.json()["superseded_by"]] == [new.json()["id"]]
    refused = _retry(client, first["id"], retry_token=retry)
    assert refused.status_code == 403 and new.json()["id"] in refused.json()["detail"]
    later += [
        new, audit, refused,
        client.get(url, params=ALICE),
        client.get("/v1/decisions", params=ALICE),
        client.get(f"/v1/memories/{first['id']}", params=ALICE),
        client.post("/v1/search", json={"query": "decision", **ALICE}),
    ]
    hashed = mem.store.get(first["id"]).metadata["revoke_token_hash"]
    for response in later:
        assert not any(s in response.text for s in (retry, revoke, hashed)), response.url


def test_a_second_retry_is_refused_with_the_latest_id(client):
    first = _record(client)
    second = _retry(client, first["id"]).json()
    refused = _retry(client, first["id"], facts={"a": "b"})
    assert refused.status_code == 403 and second["id"] in refused.json()["detail"]


def test_delete_a_decision_and_audit_what_is_left(client):
    first = _record(client)
    url = f"/v1/decisions/{first['id']}"
    assert client.post(f"{url}/delete", json={**ALICE}).status_code == 422
    assert client.post(f"{url}/delete", json={"reason": " ", **ALICE}).status_code == 400
    assert client.post(f"{url}/delete", json={"reason": "x", **BOB}).status_code == 404
    note = client.post(
        f"{url}/delete", json={"reason": "privacy", "deleted_by": "admin", **ALICE}
    )
    assert note.status_code == 200 and note.json()["decision_id"] == first["id"]
    assert client.get(url, params=ALICE).status_code == 404
    for record_id in (first["id"], note.json()["id"]):
        audit = f"/v1/decisions/{record_id}/audit"
        assert client.get(audit, params=ALICE).json()["deletion"]["reason"] == "privacy"
        assert client.get(audit, params=BOB).status_code == 404


def test_the_journal_check(client, tmp_path):
    assert client.get("/v1/journal/verify").json()["status"] == "not_configured"
    with Memory(
        embedding_provider=FakeEmbeddingProvider(dim=16), journal=tmp_path / "j",
    ) as journaled:
        other = TestClient(server_app.create_app(memory=journaled))
        first = _record(other)
        assert other.get("/v1/journal/verify").json()["status"] == "verified"
        journaled.store.inner.delete(first["id"])
        check = other.get("/v1/journal/verify").json()
        assert (check["status"], check["missing"]) == ("failed", 1)


def test_the_new_routes_need_the_api_key(mem, monkeypatch):
    monkeypatch.setenv("GENOME_API_KEY", "secret")
    monkeypatch.setenv("GENOME_REQUIRE_SCOPE", "1")
    locked = TestClient(server_app.create_app(memory=mem))
    decision = mem.record_decision("one", user_id="alice")
    url = f"/v1/decisions/{decision.id}/delete"
    assert locked.get("/v1/journal/verify").status_code == 401
    assert locked.post(url, json={"reason": "x", **ALICE}).status_code == 401
    key = {"X-API-Key": "secret"}
    assert locked.post(url, json={"reason": "x"}, headers=key).status_code == 400
    assert locked.post(url, json={"reason": "x", **ALICE}, headers=key).status_code == 200


def test_a_malformed_request_does_not_get_its_tokens_back(client):
    first = _record(client, issue_retry_token=True, issue_revoke_token=True)
    retry, revoke = first["retry_token"], first["revoke_token"]
    url = f"/v1/decisions/{first['id']}"
    for path, body in (
        (f"{url}/revoke", {"revoke_token": revoke}),
        (f"{url}/retry", {"retry_token": retry}),
        ("/v1/decisions", {"supersedes": first["id"], "revoke_token": revoke}),
        (f"{url}/retry", {"outcome": "x", "actor": "m", "retry_token": [retry]}),
    ):
        reply = client.post(path, json=body)
        assert reply.status_code == 422 and reply.json()["detail"][0]["loc"]
        assert retry not in reply.text and revoke not in reply.text
