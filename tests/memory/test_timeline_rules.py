# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Timeline rules for invalidated windows, repeat invalidation, and trust.

Each bug here was present after the late-fact split fix: a late fact ran past the
end of an invalidated window, invalidate_fact could reopen or invert a window,
and a low-trust fact could sit on top of a high-trust one.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from genome.errors import GenomeError
from genome.firewall import TrustPolicy
from genome.memory.entities import ENTITY_OPERATOR
from genome.memory.facade import Memory
from genome.memory.schema import MemoryRecord
from genome.memory.temporal import FactTrustError
from tests.memory._fake_embed import FakeEmbeddingProvider


@pytest.fixture
def mem():
    m = Memory(embedding_provider=FakeEmbeddingProvider(dim=16))
    yield m
    m.close()


@pytest.fixture
def trusted():
    m = Memory(
        embedding_provider=FakeEmbeddingProvider(dim=16), trust_policy=TrustPolicy()
    )
    yield m
    m.close()


def _entity(m) -> str:
    rec = MemoryRecord(
        content="Job",
        embedding=np.asarray(m.embed.encode("Job"), dtype=np.float32),
        user_id="u",
        operator=ENTITY_OPERATOR,
        metadata={"entity_type": "ORG", "entity_name": "Job"},
    )
    m.store.add(rec)
    return rec.id


def _windows(m, eid) -> dict[str, tuple[float, float | None]]:
    return {f.value: (f.valid_from, f.valid_until) for f in m.entity_timeline(eid)}


def _history(m, fact_id):
    return [e["valid_until"] for e in m.store.get(fact_id).metadata["interval_history"]]


def test_late_fact_ends_where_the_invalidated_window_ended(mem):
    eid = _entity(mem)
    opened = mem.record_fact(eid, "status", "open", valid_from=100.0)
    mem.invalidate_fact(opened.id, at=200.0)
    mem.record_fact(eid, "status", "paused", valid_from=150.0)
    assert _windows(mem, eid) == {"open": (100.0, 150.0), "paused": (150.0, 200.0)}


def test_late_fact_keeps_invalidated_end_even_with_a_distant_successor(mem):
    eid = _entity(mem)
    opened = mem.record_fact(eid, "status", "open", valid_from=100.0)
    mem.invalidate_fact(opened.id, at=200.0)
    mem.record_fact(eid, "status", "closed", valid_from=300.0)
    mem.record_fact(eid, "status", "paused", valid_from=150.0)
    assert _windows(mem, eid)["paused"] == (150.0, 200.0)
    assert mem.facts_valid_at(eid, 250.0) == []


def test_correction_at_the_same_start_inherits_the_invalidated_end(mem):
    eid = _entity(mem)
    opened = mem.record_fact(eid, "status", "open", valid_from=100.0)
    mem.invalidate_fact(opened.id, at=200.0)
    mem.record_fact(eid, "status", "draft", valid_from=100.0)
    assert _windows(mem, eid) == {"open": (100.0, 100.0), "draft": (100.0, 200.0)}


def test_fact_after_an_invalidated_window_is_open(mem):
    eid = _entity(mem)
    opened = mem.record_fact(eid, "status", "open", valid_from=100.0)
    mem.invalidate_fact(opened.id, at=200.0)
    mem.record_fact(eid, "status", "reopened", valid_from=200.0)
    assert _windows(mem, eid) == {"open": (100.0, 200.0), "reopened": (200.0, None)}


def test_a_retired_fact_does_not_cap_an_earlier_one(mem):
    eid = _entity(mem)
    wrong = mem.record_fact(eid, "status", "wrong", valid_from=200.0)
    mem.invalidate_fact(wrong.id, at=200.0)
    mem.record_fact(eid, "status", "open", valid_from=100.0)
    assert _windows(mem, eid)["open"] == (100.0, None)


def test_invalidate_does_not_reopen_a_closed_fact(mem):
    eid = _entity(mem)
    opened = mem.record_fact(eid, "status", "open", valid_from=100.0)
    mem.record_fact(eid, "status", "closed", valid_from=200.0)
    history = _history(mem, opened.id)

    assert mem.invalidate_fact(opened.id, at=300.0).valid_until == 200.0
    assert mem.invalidate_fact(opened.id).valid_until == 200.0
    assert [f.value for f in mem.facts_valid_at(eid, 250.0)] == ["closed"]
    assert _history(mem, opened.id) == history


def test_invalidate_can_still_shorten_a_closed_fact(mem):
    eid = _entity(mem)
    opened = mem.record_fact(eid, "status", "open", valid_from=100.0)
    mem.invalidate_fact(opened.id, at=200.0)
    assert mem.invalidate_fact(opened.id, at=150.0).valid_until == 150.0
    assert _history(mem, opened.id) == [None, 200.0, 150.0]


def test_invalidate_before_the_start_is_refused_and_writes_nothing(mem):
    eid = _entity(mem)
    opened = mem.record_fact(eid, "status", "open", valid_from=100.0)
    with pytest.raises(GenomeError, match="only valid from"):
        mem.invalidate_fact(opened.id, at=50.0)
    assert _windows(mem, eid)["open"] == (100.0, None)
    assert _history(mem, opened.id) == [None]


def test_invalidating_a_future_fact_needs_an_explicit_time(mem):
    eid = _entity(mem)
    start = time.time() + 86400
    fact = mem.record_fact(eid, "status", "planned", valid_from=start)
    with pytest.raises(GenomeError):
        mem.invalidate_fact(fact.id)
    assert mem.invalidate_fact(fact.id, at=start).valid_until == start
    assert mem.facts_valid_at(eid, start) == []


@pytest.mark.parametrize("at", [float("nan"), float("inf")])
def test_invalidate_rejects_non_finite_times(mem, at):
    eid = _entity(mem)
    fact = mem.record_fact(eid, "status", "open", valid_from=100.0)
    with pytest.raises(ValueError, match="finite"):
        mem.invalidate_fact(fact.id, at=at)


def _sourced(m, eid, provenance, value, valid_from, **kwargs):
    src = m.add(f"{provenance} says {value}", user_id="u", provenance=provenance)[0]
    return m.record_fact(
        eid, "status", value, valid_from=valid_from, source_memory_id=src.id, **kwargs
    )


@pytest.mark.parametrize("start", [100.0, 150.0])
def test_low_trust_fact_inside_a_high_trust_window_is_refused(trusted, start):
    eid = _entity(trusted)
    _sourced(trusted, eid, "user", "open", 100.0)
    with pytest.raises(FactTrustError):
        _sourced(trusted, eid, "web", "hacked", start)
    assert _windows(trusted, eid) == {"open": (100.0, None)}


def test_low_trust_fact_is_capped_at_the_next_high_trust_start(trusted):
    eid = _entity(trusted)
    _sourced(trusted, eid, "user", "open", 100.0)
    _sourced(trusted, eid, "web", "rumor", 50.0)
    assert _windows(trusted, eid) == {"open": (100.0, None), "rumor": (50.0, 100.0)}


def test_low_trust_fact_after_a_high_trust_window_is_accepted(trusted):
    eid = _entity(trusted)
    fact = _sourced(trusted, eid, "user", "open", 100.0)
    trusted.invalidate_fact(fact.id, at=200.0)
    _sourced(trusted, eid, "web", "rumor", 200.0)
    assert _windows(trusted, eid) == {"open": (100.0, 200.0), "rumor": (200.0, None)}


def test_refused_fact_does_not_leave_the_fact_lock_held(trusted):
    eid = _entity(trusted)
    _sourced(trusted, eid, "user", "open", 100.0)
    with pytest.raises(FactTrustError):
        _sourced(trusted, eid, "web", "hacked", 150.0)
    assert not trusted._fact_mutation_lock.locked()


def test_high_trust_fact_still_closes_a_low_trust_one(trusted):
    eid = _entity(trusted)
    _sourced(trusted, eid, "web", "rumor", 100.0)
    _sourced(trusted, eid, "user", "open", 150.0)
    assert _windows(trusted, eid) == {"rumor": (100.0, 150.0), "open": (150.0, None)}


def test_low_trust_dissent_can_be_kept_under_its_own_believer(trusted):
    eid = _entity(trusted)
    _sourced(trusted, eid, "user", "open", 100.0)
    _sourced(trusted, eid, "web", "closed", 150.0, believed_by="scraper")
    assert {f.value for f in trusted.facts_valid_at(eid, 175.0)} == {"open", "closed"}
