# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""The explicit repair for overlapping timelines written by earlier releases."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from genome import repair as repair_cli
from genome.firewall import PROVENANCE_KEY, TrustPolicy
from genome.journal import Journal, verify_journal
from genome.memory.entities import ENTITY_OPERATOR
from genome.memory.facade import Memory
from genome.memory.schema import MemoryRecord
from tests.memory._fake_embed import FakeEmbeddingProvider

KEY = b"journal-key"


def _open(path=":memory:", **kwargs) -> Memory:
    return Memory(storage=path, embedding_provider=FakeEmbeddingProvider(dim=16), **kwargs)


@pytest.fixture
def mem():
    m = _open()
    yield m
    m.close()


def _add(m, content, *, operator=None, user_id="u", created_at=None, **metadata) -> str:
    rec = MemoryRecord(
        content=content,
        embedding=np.asarray(m.embed.encode(content), dtype=np.float32),
        user_id=user_id,
        operator=operator,
        metadata=metadata,
        created_at=created_at if created_at is not None else time.time(),
    )
    m.store.add(rec)
    return rec.id


def _entity(m, **kwargs) -> str:
    return _add(m, "Job", operator=ENTITY_OPERATOR,
                entity_type="ORG", entity_name="Job", **kwargs)


def _old_fact(m, eid, value, start, end, *, recorded, fact_type="status", **kwargs) -> str:
    """A fact shaped like release 1.3.3 wrote it: no recorded_at, no history."""
    return _add(
        m, f"{fact_type}: {value}", operator="entity_fact", created_at=recorded,
        entity_id=eid, fact_type=fact_type, value=value,
        valid_from=start, valid_until=end, confidence=1.0, **kwargs,
    )


def _late_fact_damage(m, eid, **kwargs):
    """`paused` arrived late and landed on top of the closed `open` window."""
    _old_fact(m, eid, "open", 100.0, 200.0, recorded=1.0, **kwargs)
    _old_fact(m, eid, "closed", 200.0, None, recorded=2.0, **kwargs)
    _old_fact(m, eid, "paused", 150.0, 200.0, recorded=3.0, **kwargs)


def _windows(m, eid):
    return {f.value: (f.valid_from, f.valid_until) for f in m.entity_timeline(eid)}


def test_opening_a_store_rewrites_nothing_and_dry_run_only_reports(tmp_path):
    path = tmp_path / "old.db"
    with _open(path) as m:
        eid = _entity(m)
        _late_fact_damage(m, eid)
    with _open(path) as m:
        before = _windows(m, eid)
        report = m.repair_timelines()
        assert report.dry_run is True
        assert [(c.value, c.old_valid_until, c.new_valid_until) for c in report.changes] == [
            ("open", 200.0, 150.0)
        ]
        assert _windows(m, eid) == before == {
            "open": (100.0, 200.0), "closed": (200.0, None), "paused": (150.0, 200.0)
        }


def test_repair_fixes_the_overlap_logs_it_and_is_idempotent(mem):
    eid = _entity(mem)
    _late_fact_damage(mem, eid)
    before_repair = time.time()
    time.sleep(0.03)
    report = mem.repair_timelines(dry_run=False)

    assert [f.value for f in mem.facts_valid_at(eid, 175.0)] == ["paused"]
    fact = mem.store.get(report.changes[0].fact_id)
    assert fact.metadata["repair_log"] == [{
        "repair_id": report.repair_id,
        "at": report.at,
        "old_valid_until": 200.0,
        "new_valid_until": 150.0,
        "reason": "overlapped_next_fact",
    }]
    then = mem.facts_known_at(eid, known_at=before_repair, valid_at=175.0)
    assert {f.value for f in then} == {"open", "paused"}, "history keeps the old view"
    assert mem.repair_timelines(dry_run=False).changes == ()
    json.dumps(report.to_dict())


def test_repair_leaves_a_healthy_timeline_alone(mem):
    eid = _entity(mem)
    mem.record_fact(eid, "status", "open", valid_from=100.0)
    mem.record_fact(eid, "status", "closed", valid_from=200.0)
    mem.record_fact(eid, "status", "paused", valid_from=150.0)
    assert mem.repair_timelines(dry_run=False).changes == ()


def test_repair_keeps_believers_and_entities_and_tenants_apart(mem):
    one, two = _entity(mem), _entity(mem)
    other_tenant = _entity(mem, user_id="v")
    _old_fact(mem, one, "open", 100.0, None, recorded=1.0, believed_by="a")
    _old_fact(mem, one, "closed", 150.0, None, recorded=2.0, believed_by="b")
    _old_fact(mem, one, "unknown", 160.0, None, recorded=3.0)
    _old_fact(mem, two, "closed", 150.0, None, recorded=4.0, believed_by="a")
    _late_fact_damage(mem, other_tenant, user_id="v")
    assert mem.repair_timelines(user_id="u").changes == ()
    assert [c.user_id for c in mem.repair_timelines().changes] == ["v"]


def test_same_start_keeps_the_most_recent_record(mem):
    eid = _entity(mem)
    _old_fact(mem, eid, "newer", 100.0, None, recorded=2.0)
    _old_fact(mem, eid, "older", 100.0, None, recorded=1.0)
    mem.repair_timelines(dry_run=False)
    assert _windows(mem, eid) == {"newer": (100.0, None), "older": (100.0, 100.0)}


def _tagged(m, trust: int) -> str:
    return _add(m, f"source {trust}", **{PROVENANCE_KEY: {"source": "x", "trust": trust}})


@pytest.mark.parametrize("low_start,expected", [
    (150.0, (150.0, 150.0)),   # starts inside the trusted window: retired
    (50.0, (50.0, 100.0)),     # starts before it: capped
])
def test_repair_never_changes_a_higher_trust_fact(low_start, expected):
    with _open(trust_policy=TrustPolicy()) as m:
        eid = _entity(m)
        high, low = _tagged(m, 3), _tagged(m, 0)
        # The low-trust fact is the more recent record; recency must not win.
        _old_fact(m, eid, "user", 100.0, None, recorded=1.0, source_memory_id=high)
        _old_fact(m, eid, "web", low_start, None, recorded=2.0, source_memory_id=low)
        m.repair_timelines(dry_run=False)
        assert _windows(m, eid) == {"user": (100.0, None), "web": expected}


def test_intentionally_coexisting_facts_are_skipped(mem):
    eid = _entity(mem)
    mem.record_fact(eid, "hobby", "chess", valid_from=100.0, invalidate_previous=False)
    mem.record_fact(eid, "hobby", "golf", valid_from=150.0, invalidate_previous=False)
    assert mem.repair_timelines().changes == ()


def test_fact_type_filters(mem):
    eid = _entity(mem)
    _late_fact_damage(mem, eid)
    _old_fact(mem, eid, "chess", 100.0, None, recorded=1.0, fact_type="hobby")
    _old_fact(mem, eid, "golf", 150.0, None, recorded=2.0, fact_type="hobby")
    assert {c.fact_type for c in mem.repair_timelines().changes} == {"status", "hobby"}
    excluded = mem.repair_timelines(exclude_fact_types=["hobby"])
    assert {c.fact_type for c in excluded.changes} == {"status"}
    only = mem.repair_timelines(fact_types=["hobby"])
    assert {c.fact_type for c in only.changes} == {"hobby"}


@pytest.fixture
def damaged(tmp_path):
    db, journal = tmp_path / "old.db", tmp_path / "old.journal"
    with _open(db, journal=journal, journal_key=KEY) as m:
        eid = _entity(m)
        _late_fact_damage(m, eid)
    return db, journal, eid


def test_cli_dry_run_then_apply(damaged, capsys):
    db, _, eid = damaged
    assert repair_cli.main([str(db)]) == 0
    assert "Dry run" in capsys.readouterr().out
    with _open(db) as m:
        assert _windows(m, eid)["open"] == (100.0, 200.0)

    assert repair_cli.main([str(db), "--apply", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["changes"][0]["new_valid_until"] == 150.0
    assert "no longer matches" in captured.err
    with _open(db) as m:
        assert _windows(m, eid)["open"] == (100.0, 150.0)


def test_cli_appends_to_the_journal(damaged, monkeypatch):
    db, journal, _ = damaged
    monkeypatch.setenv("JKEY", KEY.decode())
    args = [str(db), "--apply", "--journal", str(journal), "--journal-key-env", "JKEY"]
    assert repair_cli.main(args) == 0
    assert "repair_log" in Journal.read(journal)[-1]["metadata"]
    with _open(db) as m:
        assert verify_journal(journal, m, key=KEY)


def test_cli_refuses_the_wrong_journal_key(damaged):
    db, journal, eid = damaged
    with pytest.raises(SystemExit, match="refusing to append"):
        repair_cli.main([str(db), "--apply", "--journal", str(journal)])
    with _open(db) as m:
        assert _windows(m, eid)["open"] == (100.0, 200.0)


def test_cli_does_not_create_a_missing_database(tmp_path):
    missing = tmp_path / "typo.db"
    with pytest.raises(SystemExit, match="no database"):
        repair_cli.main([str(missing)])
    assert not missing.exists()
