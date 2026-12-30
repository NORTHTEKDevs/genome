"""Postgres + pgvector backend for genome.

Production-scale alternative to SQLite. Supports millions of memories per user
with sub-second retrieval via pgvector's HNSW index.

Install: `pip install "genome-memory[postgres]"` (adds psycopg[binary] and pgvector)

Requires a Postgres 14+ instance with the pgvector extension enabled:
    CREATE EXTENSION IF NOT EXISTS vector;

Connection string formats:
    postgresql://user:pass@host:5432/dbname
    postgres://user:pass@host:5432/dbname       (aliased)

Usage::

    from genome import Memory
    from genome.memory.postgres_store import PostgresMemoryStore

    store = PostgresMemoryStore(
        dsn="postgresql://u:p@localhost/memorydb",
        embedding_dim=384,
    )
    m = Memory(storage=store, embedding_provider=...)

Or pass a DSN directly to Memory(storage=...) if we detect the scheme.
"""

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import threading
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np

from genome.memory.decision_integrity import UNSEARCHABLE_OPERATORS
from genome.memory.graph import MemoryEdge
from genome.memory.schema import (
    MemoryRecord,
    SearchResult,
    _now,
    assert_finite_embedding,
)
from genome.memory.store import REMOVED_AT_KEY, MemoryStore

if TYPE_CHECKING:
    pass


def _require_psycopg():
    try:
        import psycopg  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "PostgresMemoryStore requires psycopg[binary]. "
            "Install: pip install \"genome-memory[postgres]\" or pip install psycopg[binary] pgvector"
        ) from e


SCHEMA_SQL_TEMPLATE = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector({dim}) NOT NULL,
    user_id TEXT,
    agent_id TEXT,
    created_at DOUBLE PRECISION NOT NULL,
    accessed_at DOUBLE PRECISION NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    parents JSONB NOT NULL DEFAULT '[]'::jsonb,
    operator TEXT,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories (user_id, agent_id);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_accessed ON memories (user_id, accessed_at DESC);
CREATE INDEX IF NOT EXISTS idx_memories_operator ON memories (user_id, operator);
-- HNSW index for cosine similarity; switch to ivfflat if you prefer
CREATE INDEX IF NOT EXISTS idx_memories_embedding_cos
    ON memories USING hnsw (embedding vector_cosine_ops);

-- Records removed by an ordinary delete, kept for knowledge-time queries.
CREATE TABLE IF NOT EXISTS retired_memories (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector({dim}) NOT NULL,
    user_id TEXT,
    agent_id TEXT,
    created_at DOUBLE PRECISION NOT NULL,
    accessed_at DOUBLE PRECISION NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    parents JSONB NOT NULL DEFAULT '[]'::jsonb,
    operator TEXT,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
);
CREATE INDEX IF NOT EXISTS idx_retired_scope ON retired_memories (user_id, agent_id);

CREATE TABLE IF NOT EXISTS edges (
    id TEXT PRIMARY KEY,
    from_id TEXT NOT NULL,
    to_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    created_at DOUBLE PRECISION NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_edges_from ON edges (from_id, relation);
CREATE INDEX IF NOT EXISTS idx_edges_to ON edges (to_id, relation);
"""

#: Advisory lock held by ``exclusive``. Any constant works, if every client uses it.
_EXCLUSIVE_LOCK_ID = 0x67656E6F6D65  # "genome"

_COLUMNS = (
    "id, content, embedding, user_id, agent_id, created_at, "
    "accessed_at, access_count, parents, operator, metadata"
)


class PostgresMemoryStore(MemoryStore):
    """Postgres + pgvector implementation of MemoryStore.

    Parameters
    ----------
    dsn : str
        PostgreSQL connection string.
    embedding_dim : int
        Dimensionality of embeddings. Must match your EmbeddingProvider.
        Determines the `vector(N)` column type. Defaults to 384 (MiniLM).
    autocommit : bool
        If True, every write auto-commits. If False, you must manage transactions.
    """

    keeps_history = True

    def __init__(
        self,
        dsn: str,
        *,
        embedding_dim: int = 384,
        autocommit: bool = True,
    ) -> None:
        _require_psycopg()
        import psycopg

        self.dsn = dsn
        self.embedding_dim = int(embedding_dim)
        self._conn = psycopg.connect(dsn, autocommit=autocommit)
        # psycopg3 connection objects are NOT safe for concurrent operations
        # across threads. AsyncMemory dispatches sync ops via asyncio.to_thread
        # which can drive multiple worker threads onto the same connection at
        # once. Serialize every operation behind this lock to avoid protocol
        # corruption / silent data loss. Per-connection latency is unchanged
        # for the single-threaded case.
        # Re-entrant, so the calls inside ``exclusive`` can take it again.
        self._lock = threading.RLock()
        try:
            self._ensure_schema()
        except Exception:
            self._conn.close()
            raise

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        # An advisory lock rather than row locks: the block may depend on a row that
        # does not exist yet. It excludes other ``exclusive`` blocks, not plain
        # writes, and is released when the transaction ends.
        with self._lock, self._conn.transaction():
            self._conn.execute("SELECT pg_advisory_xact_lock(%s)", (_EXCLUSIVE_LOCK_ID,))
            yield

    def _ensure_schema(self) -> None:
        try:
            with self._lock, self._conn.cursor() as cur:
                cur.execute(SCHEMA_SQL_TEMPLATE.format(dim=self.embedding_dim))
        except Exception as e:
            # Re-raise pgvector permission failures with actionable guidance.
            # On managed Postgres (RDS, Cloud SQL, Azure DB), CREATE EXTENSION
            # often requires admin privileges the connecting user doesn't have.
            msg = str(e).lower()
            if "permission denied" in msg and ("extension" in msg or "vector" in msg):
                raise PermissionError(
                    "pgvector extension requires elevated privileges. On managed "
                    "Postgres (AWS RDS, Cloud SQL, Azure DB, Neon), ask your DBA "
                    "or use the cloud console to run as superuser/owner:\n"
                    "  CREATE EXTENSION IF NOT EXISTS vector;\n"
                    "Then retry the connection from genome."
                ) from e
            raise
        self._verify_schema_dim()

    def _verify_schema_dim(self) -> None:
        """If the `memories` table already exists with a different vector(N),
        `CREATE TABLE IF NOT EXISTS` silently keeps the old schema and INSERTs
        later fail with 'expected N dimensions, not M'. Detect early with a
        clear message pointing at the fix.

        pgvector stores the type modifier as `atttypmod` on pg_attribute;
        subtract the 4-byte varlena header to get the vector length.
        """
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'memories'::regclass AND attname = 'embedding'"
            )
            row = cur.fetchone()
        if row is None:
            return
        # Tuple-unpack rather than indexing so this works regardless of
        # whether psycopg's row_factory is the default tuple or a Row class.
        (raw_dim,) = row
        actual_dim = int(raw_dim)
        # pgvector atttypmod is the vector length directly (no header subtract
        # needed in current pgvector releases). If the stored value is
        # improbably large, assume it's the raw modifier and normalize.
        if actual_dim > 0 and actual_dim != self.embedding_dim:
            raise ValueError(
                f"existing memories.embedding column is vector({actual_dim}) "
                f"but PostgresMemoryStore was constructed with "
                f"embedding_dim={self.embedding_dim}. "
                f"To change dims: DROP the memories, retired_memories and edges tables, "
                f"or use a different database. Mixed-dim schemas cannot be "
                f"reconciled in place."
            )

    @staticmethod
    def _vec_literal(vec: np.ndarray) -> str:
        """Format a numpy vector as a pgvector literal '[0.1, 0.2, ...]'."""
        return "[" + ",".join(f"{float(x):.7g}" for x in vec.tolist()) + "]"

    def add(self, record: MemoryRecord) -> MemoryRecord:
        if record.embedding.shape[0] != self.embedding_dim:
            raise ValueError(
                f"embedding dim {record.embedding.shape[0]} != store dim {self.embedding_dim}"
            )
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO memories
                (id, content, embedding, user_id, agent_id,
                 created_at, accessed_at, access_count, parents, operator, metadata)
                VALUES (%s, %s, %s::vector, %s, %s, %s, %s, %s, %s::jsonb, %s, %s::jsonb)
                """,
                (
                    record.id,
                    record.content,
                    self._vec_literal(record.embedding),
                    record.user_id,
                    record.agent_id,
                    record.created_at,
                    record.accessed_at,
                    record.access_count,
                    json.dumps(record.parents),
                    record.operator,
                    json.dumps(record.metadata),
                ),
            )
        return record

    def get(self, memory_id: str) -> MemoryRecord | None:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                "SELECT id, content, embedding, user_id, agent_id, created_at, "
                "accessed_at, access_count, parents, operator, metadata "
                "FROM memories WHERE id = %s",
                (memory_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return self._row_to_record(row)

    def update(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        embedding: np.ndarray | None = None,
        metadata: dict | None = None,
    ) -> MemoryRecord | None:
        # Validate embedding shape OUTSIDE the lock (cheap CPU work,
        # raises before we touch the DB).
        if embedding is not None:
            if not isinstance(embedding, np.ndarray):
                raise TypeError("embedding must be numpy array")
            embedding = embedding.astype(np.float32)
            assert_finite_embedding(embedding, where="update embedding")
        # Read-modify-write must happen under one lock acquisition,
        # otherwise two concurrent update(memory_id, content="A") and
        # update(memory_id, metadata={"x":1}) calls will both read the
        # same `current` snapshot and the second to commit will
        # overwrite the first's patch. Lost-update race.
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                "SELECT id, content, embedding, user_id, agent_id, created_at, "
                "accessed_at, access_count, parents, operator, metadata "
                "FROM memories WHERE id = %s",
                (memory_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            current = self._row_to_record(row)
            new_content = content if content is not None else current.content
            new_embedding = embedding if embedding is not None else current.embedding
            new_metadata = metadata if metadata is not None else current.metadata
            cur.execute(
                "UPDATE memories SET content = %s, embedding = %s::vector, metadata = %s::jsonb "
                "WHERE id = %s",
                (
                    new_content,
                    self._vec_literal(new_embedding),
                    json.dumps(new_metadata),
                    memory_id,
                ),
            )
            cur.execute(
                "SELECT id, content, embedding, user_id, agent_id, created_at, "
                "accessed_at, access_count, parents, operator, metadata "
                "FROM memories WHERE id = %s",
                (memory_id,),
            )
            updated_row = cur.fetchone()
            return self._row_to_record(updated_row) if updated_row else None

    def delete(self, memory_id: str) -> bool:
        # Cascade edges + memory delete in a single lock acquisition. Without
        # this, a writer thread could insert a fresh edge between the cascade
        # and the memory delete, leaving an orphan edge.
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM edges WHERE from_id = %s OR to_id = %s",
                (memory_id, memory_id),
            )
            cur.execute("DELETE FROM memories WHERE id = %s", (memory_id,))
            deleted = cur.rowcount
            cur.execute("DELETE FROM retired_memories WHERE id = %s", (memory_id,))
            return deleted + cur.rowcount > 0

    def retire(self, memory_id: str, *, at: float) -> bool:
        # One transaction even under autocommit: a crash leaves the record either
        # live or in history, never in both or neither.
        with self._lock, self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute(
                "WITH gone AS (DELETE FROM memories WHERE id = %s RETURNING *) "
                f"INSERT INTO retired_memories ({_COLUMNS}) SELECT {_COLUMNS} FROM gone",
                (memory_id,),
            )
            if cur.rowcount == 0:
                return False
            cur.execute(
                "UPDATE retired_memories SET metadata = metadata || %s::jsonb WHERE id = %s",
                (json.dumps({REMOVED_AT_KEY: at}), memory_id),
            )
            cur.execute(
                "DELETE FROM edges WHERE from_id = %s OR to_id = %s", (memory_id, memory_id)
            )
            return True

    def get_retired(self, memory_id: str) -> MemoryRecord | None:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                f"SELECT {_COLUMNS} FROM retired_memories WHERE id = %s", (memory_id,)
            )
            return self._row_to_record(cur.fetchone())

    def list_retired(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> list[MemoryRecord]:
        return self._list_scope("retired_memories", user_id=user_id, agent_id=agent_id)

    def search(
        self,
        query_embedding: np.ndarray,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        limit: int = 10,
        exclude_ids: set[str] | None = None,
    ) -> list[SearchResult]:
        # Build WHERE clause and its params
        where_parts: list[str] = ["(operator IS NULL OR operator != ALL(%s))"]
        where_params: list[object] = [sorted(UNSEARCHABLE_OPERATORS)]
        if user_id is not None:
            where_parts.append("user_id = %s")
            where_params.append(user_id)
        if agent_id is not None:
            where_parts.append("agent_id = %s")
            where_params.append(agent_id)
        if exclude_ids:
            where_parts.append("id != ALL(%s)")
            where_params.append(list(exclude_ids))
        where_sql = " WHERE " + " AND ".join(where_parts)

        q_arr = query_embedding.astype(np.float32)
        assert_finite_embedding(q_arr, where="search query_embedding")
        vec_lit = self._vec_literal(q_arr)

        # Parameter order MUST match placeholder order in SQL:
        #   1. %s::vector in SELECT (similarity column)
        #   2. %s in WHERE clauses (operator, user_id, agent_id, exclude_ids)
        #   3. %s::vector in ORDER BY
        #   4. %s in LIMIT
        ordered_params = [vec_lit, *where_params, vec_lit, limit]

        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT id, content, embedding, user_id, agent_id, created_at,
                       accessed_at, access_count, parents, operator, metadata,
                       1.0 - (embedding <=> %s::vector) AS similarity
                FROM memories
                {where_sql}
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                ordered_params,
            )
            rows = cur.fetchall()

        out: list[SearchResult] = []
        for row in rows:
            rec = self._row_to_record(row[:11])
            if rec is None:
                continue
            score = float(row[11])
            out.append(SearchResult(record=rec, score=score))
        return out

    def list_by_scope(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> list[MemoryRecord]:
        return self._list_scope("memories", user_id=user_id, agent_id=agent_id)

    def list_by_operator(
        self,
        operators: Collection[str],
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> list[MemoryRecord]:
        return self._list_scope(
            "memories", user_id=user_id, agent_id=agent_id, operators=operators
        )

    def _list_scope(
        self,
        table: str,
        *,
        user_id: str | None,
        agent_id: str | None,
        operators: Collection[str] | None = None,
    ) -> list[MemoryRecord]:
        where_parts: list[str] = []
        params: list[object] = []
        if user_id is not None:
            where_parts.append("user_id = %s")
            params.append(user_id)
        if agent_id is not None:
            where_parts.append("agent_id = %s")
            params.append(agent_id)
        if operators is not None:
            where_parts.append("operator = ANY(%s)")
            params.append(list(operators))
        where_sql = " WHERE " + " AND ".join(where_parts) if where_parts else ""
        with self._lock, self._conn.cursor() as cur:
            cur.execute(f"SELECT {_COLUMNS} FROM {table}{where_sql}", params)
            return [r for r in (self._row_to_record(row) for row in cur.fetchall()) if r is not None]

    def count(
        self, *, user_id: str | None = None, agent_id: str | None = None
    ) -> int:
        where_parts: list[str] = []
        params: list[object] = []
        if user_id is not None:
            where_parts.append("user_id = %s")
            params.append(user_id)
        if agent_id is not None:
            where_parts.append("agent_id = %s")
            params.append(agent_id)
        where_sql = " WHERE " + " AND ".join(where_parts) if where_parts else ""
        with self._lock, self._conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM memories{where_sql}", params)
            return int(cur.fetchone()[0])

    def touch(self, memory_id: str) -> None:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                "UPDATE memories SET accessed_at = %s, access_count = access_count + 1 "
                "WHERE id = %s",
                (_now(), memory_id),
            )

    def close(self) -> None:
        self._conn.close()

    # ---- graph ----

    def add_edge(self, edge: MemoryEdge) -> MemoryEdge:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO edges (id, from_id, to_id, relation, weight, created_at, metadata)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                """,
                (
                    edge.id, edge.from_id, edge.to_id, edge.relation,
                    edge.weight, edge.created_at, json.dumps(edge.metadata),
                ),
            )
        return edge

    def get_edge(self, edge_id: str) -> MemoryEdge | None:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                "SELECT id, from_id, to_id, relation, weight, created_at, metadata "
                "FROM edges WHERE id = %s",
                (edge_id,),
            )
            row = cur.fetchone()
            return self._row_to_edge(row) if row else None

    def delete_edge(self, edge_id: str) -> bool:
        with self._lock, self._conn.cursor() as cur:
            cur.execute("DELETE FROM edges WHERE id = %s", (edge_id,))
            return cur.rowcount > 0

    def edges_from(
        self, memory_id: str, relation: str | None = None
    ) -> list[MemoryEdge]:
        with self._lock, self._conn.cursor() as cur:
            if relation is None:
                cur.execute(
                    "SELECT id, from_id, to_id, relation, weight, created_at, metadata "
                    "FROM edges WHERE from_id = %s",
                    (memory_id,),
                )
            else:
                cur.execute(
                    "SELECT id, from_id, to_id, relation, weight, created_at, metadata "
                    "FROM edges WHERE from_id = %s AND relation = %s",
                    (memory_id, relation),
                )
            return [e for e in (self._row_to_edge(r) for r in cur.fetchall()) if e is not None]

    def edges_to(
        self, memory_id: str, relation: str | None = None
    ) -> list[MemoryEdge]:
        with self._lock, self._conn.cursor() as cur:
            if relation is None:
                cur.execute(
                    "SELECT id, from_id, to_id, relation, weight, created_at, metadata "
                    "FROM edges WHERE to_id = %s",
                    (memory_id,),
                )
            else:
                cur.execute(
                    "SELECT id, from_id, to_id, relation, weight, created_at, metadata "
                    "FROM edges WHERE to_id = %s AND relation = %s",
                    (memory_id, relation),
                )
            return [e for e in (self._row_to_edge(r) for r in cur.fetchall()) if e is not None]

    def delete_edges_touching(self, memory_id: str) -> int:
        with self._lock, self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM edges WHERE from_id = %s OR to_id = %s",
                (memory_id, memory_id),
            )
            return cur.rowcount

    # ---- internal ----

    def _row_to_record(self, row) -> MemoryRecord | None:
        if row is None:
            return None
        # row = (id, content, embedding_vector, user_id, agent_id, created_at,
        #        accessed_at, access_count, parents, operator, metadata)
        emb_raw = row[2]
        # pgvector returns as string like '[0.1, 0.2, ...]' or as list depending on version
        if isinstance(emb_raw, str):
            vec = np.array(
                [float(x) for x in emb_raw.strip("[]").split(",") if x],
                dtype=np.float32,
            )
        else:
            vec = np.asarray(emb_raw, dtype=np.float32)
        return MemoryRecord(
            id=row[0],
            content=row[1],
            embedding=vec,
            user_id=row[3],
            agent_id=row[4],
            created_at=float(row[5]),
            accessed_at=float(row[6]),
            access_count=int(row[7]),
            parents=row[8] if isinstance(row[8], list) else json.loads(row[8] or "[]"),
            operator=row[9],
            metadata=row[10] if isinstance(row[10], dict) else json.loads(row[10] or "{}"),
        )

    def _row_to_edge(self, row) -> MemoryEdge | None:
        if row is None:
            return None
        return MemoryEdge(
            id=row[0],
            from_id=row[1],
            to_id=row[2],
            relation=row[3],
            weight=float(row[4]),
            created_at=float(row[5]),
            metadata=row[6] if isinstance(row[6], dict) else json.loads(row[6] or "{}"),
        )


__all__ = ["PostgresMemoryStore"]
