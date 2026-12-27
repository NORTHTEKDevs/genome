# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Late facts, knowledge-time queries, and closed-interval splits."""

from __future__ import annotations

import time

import numpy as np
import pytest

from genome.memory.entities import ENTITY_OPERATOR
from genome.memory.facade import Memory
from genome.memory.schema import MemoryRecord
from genome.memory.temporal import (
    facts_known_at,
    facts_valid_at,
    record_fact,
)
from tests.memory._fake_embed import FakeEmbeddingProvider


@pytest.fixture
def mem():
    m = Memory(embedding_provider=FakeEmbeddingProvider(dim=16))
    yield m
    m.close()


def _entity(mem, name: str = "Job") -> MemoryRecord:
    rec = MemoryRecord(
        content=name,
        embedding=np.asarray(mem.embed.encode(name), dtype=np.float32),
        user_id="u",
        operator=ENTITY_OPERATOR,
        metadata={"entity_type": "ORG", "entity_name": name},
    )
    mem.store.add(rec)
    return rec


def _status_at(mem, entity_id: str, t: float, believer: str | None = "agent-a"):
    return [
        f.value
        for f in facts_valid_at(mem, entity_id, t)
        if f.fact_type == "status" and f.believed_by == believer
    ]


def test_late_fact_splits_closed_interval(mem):
    """A late fact inside a closed window must not leave two values valid."""
    job = _entity(mem)
    record_fact(mem, job.id, "status", "open", valid_from=100.0, believed_by="agent-a")
    record_fact(mem, job.id, "status", "closed", valid_from=200.0, believed_by="agent-a")
    record_fact(mem, job.id, "status", "paused", valid_from=150.0, believed_by="agent-a")

    assert _status_at(mem, job.id, 125.0) == ["open"]
    assert _status_at(mem, job.id, 150.0) == ["paused"]
    assert _status_at(mem, job.id, 175.0) == ["paused"]
    assert _status_at(mem, job.id, 200.0) == ["closed"]

    by_value = {f.value: f for f in mem.entity_timeline(job.id) if f.fact_type == "status"}
    assert by_value["open"].valid_until == 150.0
    assert by_value["paused"].valid_from == 150.0
    assert by_value["paused"].valid_until == 200.0
    assert by_value["closed"].valid_until is None


def test_late_fact_before_first_window_caps_at_successor(mem):
    job = _entity(mem)
    record_fact(mem, job.id, "status", "open", valid_from=100.0, believed_by="agent-a")
    record_fact(mem, job.id, "status", "closed", valid_from=200.0, believed_by="agent-a")
    record_fact(mem, job.id, "status", "draft", valid_from=50.0, believed_by="agent-a")

    assert _status_at(mem, job.id, 75.0) == ["draft"]
    assert _status_at(mem, job.id, 100.0) == ["open"]
    assert _status_at(mem, job.id, 200.0) == ["closed"]


def test_late_fact_does_not_split_another_believer(mem):
    job = _entity(mem)
    record_fact(mem, job.id, "status", "open", valid_from=100.0, believed_by="agent-a")
    record_fact(mem, job.id, "status", "closed", valid_from=200.0, believed_by="agent-a")
    record_fact(mem, job.id, "status", "paused", valid_from=150.0, believed_by="agent-b")

    assert set(_status_at(mem, job.id, 175.0, "agent-a")) == {"open"}
    assert _status_at(mem, job.id, 175.0, "agent-b") == ["paused"]
    a_open = next(
        f for f in mem.entity_timeline(job.id)
        if f.value == "open" and f.believed_by == "agent-a"
    )
    assert a_open.valid_until == 200.0


def test_facts_known_at_preserves_pre_correction_view(mem):
    job = _entity(mem)
    record_fact(mem, job.id, "status", "open", valid_from=100.0, believed_by="agent-a")
    record_fact(mem, job.id, "status", "closed", valid_from=200.0, believed_by="agent-a")
    known = time.time()
    time.sleep(0.02)
    record_fact(mem, job.id, "status", "paused", valid_from=150.0, believed_by="agent-a")

    now_view = [
        f.value for f in facts_valid_at(mem, job.id, 175.0)
        if f.fact_type == "status" and f.believed_by == "agent-a"
    ]
    then_view = [
        f.value for f in facts_known_at(
            mem, job.id, known_at=known, valid_at=175.0
        )
        if f.fact_type == "status" and f.believed_by == "agent-a"
    ]
    assert now_view == ["paused"]
    assert then_view == ["open"]


def test_facts_known_at_seq_replays_journal(tmp_path):
    path = tmp_path / "memory.journal"
    m = Memory(
        storage=":memory:",
        embedding_provider=FakeEmbeddingProvider(dim=16),
        journal=path,
    )
    try:
        job = _entity(m)
        record_fact(m, job.id, "status", "open", valid_from=100.0, believed_by="agent-a")
        record_fact(m, job.id, "status", "closed", valid_from=200.0, believed_by="agent-a")
        from genome.journal import Journal

        seq = max(int(op["seq"]) for op in Journal.read(path))
        time.sleep(0.02)
        record_fact(m, job.id, "status", "paused", valid_from=150.0, believed_by="agent-a")

        then_view = [
            f.value for f in facts_known_at(
                m, job.id, known_at_seq=seq, valid_at=175.0
            )
            if f.fact_type == "status"
        ]
        now_view = [
            f.value for f in facts_valid_at(m, job.id, 175.0)
            if f.fact_type == "status"
        ]
        assert then_view == ["open"]
        assert now_view == ["paused"]
    finally:
        m.close()


def test_legacy_fact_without_history_still_reads(mem):
    job = _entity(mem)
    rec = MemoryRecord(
        content="status: open",
        embedding=np.asarray(mem.embed.encode("status: open"), dtype=np.float32),
        user_id="u",
        operator="entity_fact",
        metadata={
            "entity_id": job.id,
            "fact_type": "status",
            "value": "open",
            "valid_from": 100.0,
            "valid_until": 200.0,
            "confidence": 1.0,
        },
    )
    mem.store.add(rec)
    timeline = mem.entity_timeline(job.id)
    assert [f.value for f in timeline] == ["open"]
    known = facts_known_at(mem, job.id, known_at=time.time(), valid_at=150.0)
    assert [f.value for f in known] == ["open"]
