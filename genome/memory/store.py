"""Abstract storage interface for the genome memory layer.

Subclasses implement the physical storage (SQLite, Postgres, Qdrant, ...).
The Memory facade sits on top of this and handles embedding / extraction / synthesis.
"""

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Iterator
from contextlib import contextmanager

import numpy as np

from genome.memory.graph import MemoryEdge
from genome.memory.schema import MemoryRecord, SearchResult

#: Metadata key the store sets on a record it moves into history: when it was removed.
REMOVED_AT_KEY = "_removed_at"


class MemoryStore(ABC):
    """Abstract store for MemoryRecords.

    Scoping: most methods take optional `user_id` and `agent_id` filters. When
    omitted, the method operates across all scopes. When provided, only records
    matching that exact scope are considered.
    """

    @abstractmethod
    def add(self, record: MemoryRecord) -> MemoryRecord:
        """Persist a new record. Returns the stored record (id may be assigned)."""

    @abstractmethod
    def get(self, memory_id: str) -> MemoryRecord | None:
        """Return the record with the given id, or None."""

    @abstractmethod
    def update(self, memory_id: str, *, content: str | None = None,
               embedding: np.ndarray | None = None,
               metadata: dict | None = None) -> MemoryRecord | None:
        """Update a record in place. Any field left as None is untouched."""

    @abstractmethod
    def delete(self, memory_id: str) -> bool:
        """Delete a record for good, from history too. True if something was deleted."""

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Run the enclosed calls as one step that no other such step can interleave.

        For check-then-write sequences whose answer must still hold when the write
        lands. The bundled stores exclude other processes on the same database too,
        and undo the enclosed writes if the block raises. This default does neither:
        with a store that does not override it, only threads sharing one ``Memory``
        are kept apart. Keep the block short, and do no embedding inside it.
        """
        yield

    # ---- history of removed records ----
    #
    # Removed records live apart from the live ones, so no search, listing or count
    # can return one by forgetting to filter. A store that does not override these
    # keeps no history: retiring is then an ordinary delete.

    #: True when ``retire`` keeps the record.
    keeps_history: bool = False

    def retire(self, memory_id: str, *, at: float) -> bool:
        """Remove a live record but keep it in history, stamped with ``at``.

        Its edges are deleted, as in ``delete``. True if something was removed.
        """
        return self.delete(memory_id)

    def get_retired(self, memory_id: str) -> MemoryRecord | None:
        """Return a removed record by id, or None."""
        return None

    def list_retired(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> list[MemoryRecord]:
        """Return the removed records kept in the given scope."""
        return []

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        limit: int = 10,
        exclude_ids: set[str] | None = None,
    ) -> list[SearchResult]:
        """Cosine-similarity search within the given scope.

        `exclude_ids` lets the caller exclude specific records from results. This
        is how parent filtering is implemented -- the Memory facade passes the
        synthesized memory's parent ids here.
        """

    @abstractmethod
    def list_by_scope(
        self,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> list[MemoryRecord]:
        """Return all records in the given scope."""

    def list_by_operator(
        self,
        operators: Collection[str],
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
    ) -> list[MemoryRecord]:
        """The records in scope whose ``operator`` is one of ``operators``.

        The bundled stores filter in the database, which matters for a decision check
        in a scope with many ordinary memories. This default filters afterwards.
        """
        return [
            rec for rec in self.list_by_scope(user_id=user_id, agent_id=agent_id)
            if rec.operator in operators
        ]

    @abstractmethod
    def count(
        self, *, user_id: str | None = None, agent_id: str | None = None
    ) -> int:
        """Count records in the given scope."""

    @abstractmethod
    def touch(self, memory_id: str) -> None:
        """Mark a record as just-accessed (updates accessed_at + increments access_count)."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying resources (DB connections, files)."""

    # ---- graph relations (v0.4) ----

    @abstractmethod
    def add_edge(self, edge: MemoryEdge) -> MemoryEdge:
        """Persist a new edge between two memories."""

    @abstractmethod
    def get_edge(self, edge_id: str) -> MemoryEdge | None:
        """Fetch an edge by id."""

    @abstractmethod
    def delete_edge(self, edge_id: str) -> bool:
        """Delete an edge. Returns True if something was deleted."""

    @abstractmethod
    def edges_from(
        self, memory_id: str, relation: str | None = None
    ) -> list[MemoryEdge]:
        """Return outgoing edges from `memory_id`, optionally filtered by relation."""

    @abstractmethod
    def edges_to(
        self, memory_id: str, relation: str | None = None
    ) -> list[MemoryEdge]:
        """Return incoming edges to `memory_id`, optionally filtered by relation."""

    @abstractmethod
    def delete_edges_touching(self, memory_id: str) -> int:
        """Delete all edges where `memory_id` is either endpoint. Returns count deleted.

        Called automatically on memory delete for referential integrity.
        """
