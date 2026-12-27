# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Immutable decisions, revised explanations, and retry authority."""

from __future__ import annotations

import numpy as np
import pytest

from genome.memory.belief import explain_belief
from genome.memory.decisions import (
    RetryAuthorityError,
    explain_decision,
    get_decision,
    may_retry_decision,
    record_decision,
    retry_decision,
)
from genome.memory.entities import ENTITY_OPERATOR
from genome.memory.facade import Memory
from genome.memory.schema import MemoryRecord
from tests.memory._fake_embed import FakeEmbeddingProvider


@pytest.fixture
def mem_job():
    m = Memory(storage=":memory:", embedding_provider=FakeEmbeddingProvider(dim=16))
    ent = MemoryRecord(
        content="Job",
        embedding=np.asarray(m.embed.encode("Job"), dtype=np.float32),
        user_id="u1",
        operator=ENTITY_OPERATOR,
        metadata={"entity_type": "ORG", "entity_name": "Job"},
    )
    m.store.add(ent)
    yield m, ent.id
    m.close()


def test_explain_belief_includes_believed_by(mem_job):
    m, eid = mem_job
    m.record_fact(eid, "status", "open", valid_from=100.0, believed_by="agent-a")
    m.record_fact(eid, "status", "closed", valid_from=100.0, believed_by="agent-b")
    recs = explain_belief(m, "Job", attribute="status", user_id="u1")
    held = {(r.believed_by, r.value) for r in recs}
    assert held == {("agent-a", "open"), ("agent-b", "closed")}


def test_decision_record_is_immutable_after_later_facts(mem_job):
    m, eid = mem_job
    m.record_fact(eid, "status", "open", valid_from=100.0, believed_by="agent-a")
    decision = record_decision(
        m, "approve", entity_id=eid, valid_at=150.0,
        decided_by="agent-a", retry_authority="supervisor", user_id="u1",
    )
    original_values = {(f.believed_by, f.value) for f in decision.facts}
    assert ("agent-a", "open") in original_values

    m.record_fact(eid, "status", "closed", valid_from=120.0, believed_by="agent-a")
    reloaded = get_decision(m, decision.id, user_id="u1")
    assert reloaded is not None
    assert reloaded.outcome == "approve"
    assert {(f.believed_by, f.value) for f in reloaded.facts} == original_values
    frozen = explain_decision(m, decision.id, user_id="u1")
    assert frozen.revised is False
    assert {(f.believed_by, f.value) for f in frozen.facts} == original_values


def test_revised_explanation_sees_later_facts(mem_job):
    m, eid = mem_job
    m.record_fact(eid, "status", "open", valid_from=100.0, believed_by="agent-a")
    decision = record_decision(
        m, "approve", entity_id=eid, valid_at=150.0, user_id="u1",
    )
    m.record_fact(eid, "status", "closed", valid_from=120.0, believed_by="agent-a")

    revised = explain_decision(m, decision.id, revised=True, user_id="u1")
    assert revised.revised is True
    assert revised.original_outcome == "approve"
    current_values = {f.value for f in revised.facts if f.fact_type == "status"}
    assert "closed" in current_values
    original = get_decision(m, decision.id)
    assert {f.value for f in original.facts if f.fact_type == "status"} == {"open"}


def test_retry_authority_is_independent_of_belief(mem_job):
    m, eid = mem_job
    m.record_fact(eid, "outcome", "success", valid_from=100.0, believed_by="agent-a")
    m.record_fact(eid, "outcome", "failure", valid_from=100.0, believed_by="agent-b")
    decision = record_decision(
        m, "ship", entity_id=eid, valid_at=150.0,
        decided_by="agent-a", retry_authority="supervisor", user_id="u1",
    )

    assert may_retry_decision(m, decision.id, actor="supervisor") is True
    assert may_retry_decision(m, decision.id, actor="agent-a") is False
    assert may_retry_decision(m, decision.id, actor="agent-b") is False

    with pytest.raises(RetryAuthorityError):
        retry_decision(m, decision.id, "hold", actor="agent-b")

    retried = retry_decision(m, decision.id, "hold", actor="supervisor")
    assert retried.revises == decision.id
    assert retried.outcome == "hold"
    original = get_decision(m, decision.id)
    assert original.outcome == "ship"
    # Disagreement between agents is preserved on the timeline.
    current = [f for f in m.current_facts(eid, user_id="u1") if f.fact_type == "outcome"]
    assert {(f.believed_by, f.value) for f in current} == {
        ("agent-a", "success"),
        ("agent-b", "failure"),
    }


def test_facade_decision_and_known_at_round_trip(mem_job):
    m, eid = mem_job
    m.record_fact(eid, "status", "open", valid_from=100.0)
    decision = m.record_decision("approve", entity_id=eid, valid_at=150.0, user_id="u1")
    loaded = m.get_decision(decision.id, user_id="u1")
    assert loaded.outcome == "approve"
    explained = m.explain_decision(decision.id, user_id="u1")
    assert explained.facts
