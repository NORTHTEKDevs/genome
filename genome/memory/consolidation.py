"""Memory consolidation -- fitness-based pruning with optional synthesis.

Basic v0.3 version. The full GENOME v2 "evolution" mechanism (sleep cycles,
selection pressure, multi-generation) is out of scope here.

Fitness formula:
    fitness = log(access_count + 1) * exp(-age_days / half_life) + density_bonus

Where `density_bonus` rewards memories close to the centroid of the user's other
memories (clustered concepts survive; isolated outliers get pruned first).

When `synthesize_before_prune=True`, low-fitness memories that will be pruned
are first recombined in pairs to preserve their information in a hybrid. This
is the GENOME-specific bit -- we don't just forget, we compress forward.
"""

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from genome.memory.schema import MemoryRecord
from genome.memory.store import MemoryStore
from genome.observability import get_logger
from genome.synthesis import recombine

_log = get_logger("memory.consolidation")


@dataclass
class ConsolidationResult:
    user_id: str | None
    agent_id: str | None
    kept: int
    pruned: int
    synthesized: int  # hybrids created from low-fitness pairs before pruning
    before: int


def _fitness(
    rec: MemoryRecord,
    centroid: np.ndarray | None,
    now: float,
    half_life_days: float,
) -> float:
    age_days = max(0.0, (now - rec.created_at) / 86400.0)
    recency = math.exp(-age_days / half_life_days) if half_life_days > 0 else 1.0
    access = math.log(rec.access_count + 1)
    density = 0.0
    if centroid is not None:
        v = rec.embedding
        v_norm = np.linalg.norm(v) or 1.0
        c_norm = np.linalg.norm(centroid) or 1.0
        density = float((v @ centroid) / (v_norm * c_norm))
        density = max(0.0, density)  # clip negatives
    return access * recency + 0.1 * density


def _protected_operators() -> frozenset[str]:
    """Operator tags that mark structural records consolidation must never delete.

    Imported lazily: `agent.memory` and `memory.temporal` sit above this module in
    the import graph, and pulling them in at module scope would risk a cycle.
    """
    from genome.agent.memory import CORE_MEMORY_OPERATOR
    from genome.memory.decisions import PROTECTED_DECISION_OPERATORS
    from genome.memory.entities import ENTITY_OPERATOR
    from genome.memory.raptor import RAPTOR_OPERATOR
    from genome.memory.temporal import FACT_OPERATOR

    return frozenset(
        {ENTITY_OPERATOR, FACT_OPERATOR, RAPTOR_OPERATOR, CORE_MEMORY_OPERATOR}
    ) | PROTECTED_DECISION_OPERATORS


def score_memories(
    records: list[MemoryRecord],
    *,
    half_life_days: float = 30.0,
    now: float | None = None,
) -> list[tuple[MemoryRecord, float]]:
    """Return records paired with their fitness scores.

    Higher = more worth keeping. Synthesized memories get the same treatment as
    atomic ones (no special preservation yet).
    """
    if not records:
        return []
    now = now if now is not None else time.time()
    # Centroid for density bonus: mean of all embeddings in scope
    stacked = np.stack([r.embedding for r in records])
    centroid = stacked.mean(axis=0)
    return [(r, _fitness(r, centroid, now, half_life_days)) for r in records]


def consolidate(
    store: MemoryStore,
    *,
    user_id: str | None = None,
    agent_id: str | None = None,
    max_memories: int = 500,
    half_life_days: float = 30.0,
    synthesize_before_prune: bool = False,
    synthesis_operator: str = "frequency_crossover",
    trust_policy: Any = None,
) -> ConsolidationResult:
    """Prune episodic memories in scope down to `max_memories` by fitness.

    If `synthesize_before_prune` is True, pairs of adjacent low-fitness memories
    are recombined into hybrids before the originals are deleted. This preserves
    the information in compressed form.

    STRUCTURAL RECORDS ARE NEVER PRUNED. Entity records, temporal entity-facts,
    RAPTOR summaries, agent core-memory blocks, and decision records are
    knowledge structure, not episodic recall, and the recency/access fitness function is meaningless for
    them: an entity written once and never "accessed" scores near zero and would
    be deleted first. Before this exclusion existed, combining the temporal
    knowledge graph with consolidation silently destroyed the entity graph and
    all fact history -- no error, no warning. `max_memories` therefore bounds
    episodic memories only, which is the growth that actually needs bounding.
    """
    if max_memories < 0:
        # Without this, a negative bound silently becomes a Python negative
        # slice: max_memories=-1 keeps len-1 records and prunes exactly one,
        # the opposite of the "keep at most N" contract, with no error.
        raise ValueError(f"max_memories must be >= 0, got {max_memories}")

    all_records = store.list_by_scope(user_id=user_id, agent_id=agent_id)
    before = len(all_records)

    protected = _protected_operators()
    records = [r for r in all_records if r.operator not in protected]

    if len(records) <= max_memories:
        return ConsolidationResult(
            user_id=user_id,
            agent_id=agent_id,
            kept=before,
            pruned=0,
            synthesized=0,
            before=before,
        )

    scored = score_memories(records, half_life_days=half_life_days)
    scored.sort(key=lambda x: x[1], reverse=True)

    keepers = [r for r, _ in scored[:max_memories]]
    to_prune = [r for r, _ in scored[max_memories:]]

    synthesized_count = 0
    if synthesize_before_prune and len(to_prune) >= 2:
        # Pair up low-fitness memories and synthesize a hybrid from each pair.
        # Pairs must share a scope. An unscoped consolidate (user_id and
        # agent_id both None) lists every tenant's records, so pairing across
        # that boundary would splice two tenants' plaintext into one hybrid --
        # and writing it under the CALL's scope would additionally relocate that
        # content into the null scope. Group first, then pair within a group and
        # write the hybrid under the pair's own scope.
        by_scope: dict[tuple[str | None, str | None], list[MemoryRecord]] = {}
        for r in to_prune:
            by_scope.setdefault((r.user_id, r.agent_id), []).append(r)
        pairs: list[tuple[MemoryRecord, MemoryRecord, str | None, str | None]] = []
        for (pair_user, pair_agent), group in by_scope.items():
            for i in range(0, len(group) - 1, 2):
                pairs.append((group[i], group[i + 1], pair_user, pair_agent))

        for a, b, pair_user, pair_agent in pairs:
            try:
                hybrid_embedding = recombine(
                    [a.embedding, b.embedding], operator=synthesis_operator
                )
            except Exception as e:
                _log.warning(
                    "consolidation synthesis failed; skipping pair",
                    extra={
                        "a_id": a.id, "b_id": b.id,
                        "operator": synthesis_operator,
                        "error": repr(e),
                    },
                )
                continue
            hybrid_content = f"consolidated: {a.content[:60]} + {b.content[:60]}"
            hybrid_meta: dict[str, Any] = {"consolidation": True}
            if trust_policy is not None:
                # Consolidation must not launder quarantined content into a fresh,
                # trusted record. This path runs AUTOMATICALLY (auto_consolidate_
                # threshold), so an unguarded hybrid would silently re-admit
                # poisoned content that quarantine had already excluded. Trust of a
                # hybrid = the minimum of its parents', same rule as synthesize().
                from genome.firewall import PROVENANCE_KEY, trust_of

                worst = min(a, b, key=lambda r: trust_of(r, trust_policy))
                worst_tag = (worst.metadata or {}).get(PROVENANCE_KEY) or {}
                hybrid_meta[PROVENANCE_KEY] = {
                    "source": worst_tag.get("source", "consolidated"),
                    "trust": trust_of(worst, trust_policy),
                }
            hybrid = MemoryRecord(
                content=hybrid_content,
                embedding=hybrid_embedding,
                user_id=pair_user,
                agent_id=pair_agent,
                parents=[a.id, b.id],
                operator=synthesis_operator,
                metadata=hybrid_meta,
            )
            store.add(hybrid)
            synthesized_count += 1

    for r in to_prune:
        store.delete(r.id)

    return ConsolidationResult(
        user_id=user_id,
        agent_id=agent_id,
        kept=len(keepers),
        pruned=len(to_prune),
        synthesized=synthesized_count,
        before=before,
    )
