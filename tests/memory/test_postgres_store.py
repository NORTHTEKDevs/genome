"""Postgres backend tests.

Pure-Python tests (no DB required):
- Import guards
- Vector literal formatting
- SQL construction

Integration tests (require POSTGRES_DSN env var pointing at a pg+pgvector instance):
- Full CRUD roundtrip
- Search with pgvector HNSW

If POSTGRES_DSN is not set, integration tests are skipped.
"""
import os

import numpy as np
import pytest

from genome.memory.postgres_store import PostgresMemoryStore


def test_vec_literal_format():
    vec = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    lit = PostgresMemoryStore._vec_literal(vec)
    assert lit.startswith("[")
    assert lit.endswith("]")
    # Values parseable
    parsed = [float(x) for x in lit.strip("[]").split(",")]
    np.testing.assert_allclose(parsed, [0.1, 0.2, 0.3], atol=1e-5)


def test_vec_literal_handles_large_vector():
    vec = np.random.default_rng(0).standard_normal(384).astype(np.float32)
    lit = PostgresMemoryStore._vec_literal(vec)
    parsed = [float(x) for x in lit.strip("[]").split(",")]
    assert len(parsed) == 384


def test_missing_psycopg_raises_clean_error(monkeypatch):
    """If psycopg isn't installed, instantiation should raise a clear ImportError
    pointing the user to the right install command.

    We simulate the missing import by renaming the module.
    """
    import builtins
    import sys
    real_import = builtins.__import__

    def fake_import(name, *args, **kw):
        if name == "psycopg":
            raise ImportError("No module named 'psycopg'")
        return real_import(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    # Pop any cached module
    sys.modules.pop("psycopg", None)

    with pytest.raises(ImportError) as ei:
        PostgresMemoryStore(dsn="postgresql://fake", embedding_dim=4)
    assert "psycopg" in str(ei.value)
    assert "genome[postgres]" in str(ei.value) or "pip install" in str(ei.value)


# ---------- Live integration tests (opt-in via POSTGRES_DSN) ----------

POSTGRES_DSN = os.environ.get("POSTGRES_DSN", "")


def _drop_tables(dsn: str) -> None:
    """Clean slate: drop every table so the next test can pick its own dim."""
    import psycopg
    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("DROP TABLE IF EXISTS edges CASCADE")
        cur.execute("DROP TABLE IF EXISTS memories CASCADE")
        cur.execute("DROP TABLE IF EXISTS retired_memories CASCADE")


@pytest.fixture
def clean_pg():
    """Fixture: drop tables before/after each test so tests don't cross-contaminate."""
    if POSTGRES_DSN:
        _drop_tables(POSTGRES_DSN)
    yield
    if POSTGRES_DSN:
        _drop_tables(POSTGRES_DSN)


@pytest.mark.skipif(not POSTGRES_DSN, reason="POSTGRES_DSN not set")
def test_integration_add_and_get(clean_pg):
    store = PostgresMemoryStore(dsn=POSTGRES_DSN, embedding_dim=8)
    try:
        from genome.memory.schema import MemoryRecord
        rec = MemoryRecord(
            content="hello pg",
            embedding=np.ones(8, dtype=np.float32),
            user_id="test_user",
        )
        store.add(rec)
        back = store.get(rec.id)
        assert back is not None
        assert back.content == "hello pg"
        np.testing.assert_allclose(back.embedding, rec.embedding, atol=1e-4)
        store.delete(rec.id)
    finally:
        store.close()


@pytest.mark.skipif(not POSTGRES_DSN, reason="POSTGRES_DSN not set")
def test_integration_retire_keeps_a_record_until_it_is_deleted(clean_pg):
    from genome.memory.graph import MemoryEdge
    from genome.memory.schema import MemoryRecord

    store = PostgresMemoryStore(dsn=POSTGRES_DSN, embedding_dim=4)
    try:
        kept, other = (
            MemoryRecord(
                content=text, embedding=np.ones(4, dtype=np.float32),
                user_id="u1", operator="entity_fact", metadata={"value": text},
            )
            for text in ("Oslo", "Rome")
        )
        store.add(kept)
        store.add(other)
        store.add_edge(MemoryEdge(from_id=kept.id, to_id=other.id, relation="r"))
        assert store.retire(kept.id, at=123.5)
        assert store.retire(kept.id, at=200.0) is False
        assert store.get(kept.id) is None and store.count() == 1
        assert store.edges_to(other.id) == []
        assert [r.id for r in store.search(kept.embedding)] == [other.id]
        retired = store.get_retired(kept.id)
        assert retired.metadata == {"value": "Oslo", "_removed_at": 123.5}
        assert (retired.user_id, retired.created_at) == ("u1", kept.created_at)
        assert [r.id for r in store.list_retired(user_id="u1")] == [kept.id]
        assert store.list_retired(user_id="u2") == []
        assert store.delete(kept.id) and store.get_retired(kept.id) is None
        assert store.delete(kept.id) is False
    finally:
        store.close()


@pytest.mark.skipif(not POSTGRES_DSN, reason="POSTGRES_DSN not set")
def test_integration_search_returns_nearest(clean_pg):
    store = PostgresMemoryStore(dsn=POSTGRES_DSN, embedding_dim=4)
    try:
        from genome.memory.schema import MemoryRecord
        for i, vec in enumerate([
            np.array([1, 0, 0, 0], dtype=np.float32),
            np.array([0, 1, 0, 0], dtype=np.float32),
            np.array([0, 0, 1, 0], dtype=np.float32),
        ]):
            store.add(MemoryRecord(
                content=f"v{i}",
                embedding=vec,
                user_id="search_test",
            ))
        results = store.search(
            np.array([0.99, 0.01, 0, 0], dtype=np.float32),
            user_id="search_test",
            limit=3,
        )
        assert len(results) == 3
        assert results[0].record.content == "v0"
    finally:
        store.close()


@pytest.mark.skipif(not POSTGRES_DSN, reason="POSTGRES_DSN not set")
def test_integration_dim_mismatch_raises_clear_error(clean_pg):
    """Creating a second store with a different embedding_dim must raise
    a clear error instead of silently keeping the old schema."""
    # First store: 8-dim
    s1 = PostgresMemoryStore(dsn=POSTGRES_DSN, embedding_dim=8)
    s1.close()
    # Second store with different dim on same schema -> ValueError
    with pytest.raises(ValueError) as ei:
        PostgresMemoryStore(dsn=POSTGRES_DSN, embedding_dim=4)
    assert "vector(" in str(ei.value)
    assert "embedding_dim=4" in str(ei.value)


@pytest.mark.skipif(not POSTGRES_DSN, reason="POSTGRES_DSN not set")
def test_integration_a_revocation_mid_retry_wins(clean_pg, monkeypatch):
    import threading

    from genome.memory.decisions import RetryAuthorityError
    from genome.memory.facade import Memory
    from tests.memory._fake_embed import FakeEmbeddingProvider

    def connect():
        return Memory(
            storage=PostgresMemoryStore(dsn=POSTGRES_DSN, embedding_dim=8),
            embedding_provider=FakeEmbeddingProvider(dim=8), decision_key=b"key",
        )

    with connect() as mem, connect() as other:
        decision = mem.record_decision("approve", retry_authority="boss")
        for _ in range(22):
            with pytest.raises(RetryAuthorityError):
                mem.retry_decision(decision.id, "x", actor="eve")
        encode = mem.embed.encode

        def revoke_then_encode(text):
            other.revoke_retry(decision.id, reason="now")
            return encode(text)

        with monkeypatch.context() as patched:
            patched.setattr(mem.embed, "encode", revoke_then_encode)
            with pytest.raises(RetryAuthorityError, match="revoked"):
                mem.retry_decision(decision.id, "x", actor="boss")
        assert len(mem.list_decisions()) == 1
        report = mem.decision_audit(decision.id)
        assert report["retry_revocation"]["integrity"]["status"] == "signed"
        assert len(report["refused_retries"]["saved"]) == 20
        extra = report["refused_retries"]["not_saved"]
        assert (extra["count"], extra["integrity"]["status"]) == (3, "signed")
        raced = mem.record_decision("race", retry_authority="boss", user_id="u9")
        start, results = threading.Barrier(6), []

        def attempt(who):
            start.wait()
            try:
                results.append(who.retry_decision(raced.id, "x", actor="boss").id)
            except RetryAuthorityError as exc:
                results.append((exc.reason, exc.latest_decision_id))

        threads = [threading.Thread(target=attempt, args=(m,)) for m in (mem, other) * 3]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        [winner] = [r for r in results if isinstance(r, str)]
        assert results.count(("already_retried", winner)) == 5
        new = mem.record_decision("new", supersedes=winner)
        report = other.decision_audit(raced.id)
        assert [e["decision_id"] for e in report["superseded_by"]] == [new.id]
        note = other.admin_delete_decision(raced.id, reason="privacy")
        assert mem.decision_audit(raced.id)["deletion"]["id"] == note.id
        mem.reset(user_id="u9")
        hits = mem.search("refused retry of decision", limit=50)
        assert [h.id for h in hits] == [decision.id]
        mem.reset()
        assert other.count() == 0


@pytest.mark.skipif(not POSTGRES_DSN, reason="POSTGRES_DSN not set")
def test_integration_exclusive_waits_for_the_other_connection(clean_pg):
    import threading

    first = PostgresMemoryStore(dsn=POSTGRES_DSN, embedding_dim=8)
    second = PostgresMemoryStore(dsn=POSTGRES_DSN, embedding_dim=8)
    entered = threading.Event()

    def enter():
        with second.exclusive():
            entered.set()

    try:
        waiting = threading.Thread(target=enter)
        with first.exclusive():
            waiting.start()
            assert not entered.wait(0.3)
        waiting.join(10)
        assert entered.is_set()
    finally:
        first.close()
        second.close()


@pytest.mark.skipif(not POSTGRES_DSN, reason="POSTGRES_DSN not set")
def test_integration_concurrent_claim_retry_with_keyed_journal(clean_pg, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from genome.memory.decisions import RetryAuthorityError
    from genome.memory.facade import Memory
    from tests.memory._fake_embed import FakeEmbeddingProvider

    journal = tmp_path / "pg.journal"

    def connect():
        return Memory(
            storage=PostgresMemoryStore(dsn=POSTGRES_DSN, embedding_dim=8),
            embedding_provider=FakeEmbeddingProvider(dim=8),
            journal=journal,
            journal_key=b"pg-secret",
        )

    with connect() as setup:
        decision = setup.record_decision("approve", retry_authority="boss", user_id="alice")

    def attempt(i: int) -> bool:
        with connect() as mem:
            try:
                mem.claim_retry(decision.id, f"pg-{i}", actor="boss", user_id="alice")
                return True
            except RetryAuthorityError:
                return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        wins = sum(pool.map(attempt, range(4)))
    assert wins == 1
    with connect() as verify:
        assert verify.verify_journal().status == "verified"
        retries = [d for d in verify.list_decisions(user_id="alice") if d.revises == decision.id]
        assert len(retries) == 1
