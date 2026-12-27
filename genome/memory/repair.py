"""Explicit repair for fact timelines saved with overlapping windows.

Releases up to 1.3.3 could leave two contradictory facts valid at once for the
same entity, fact type and believer: a late fact landing inside an already closed
window sat on top of it. ``record_fact`` no longer writes such timelines, but it
does not touch what is already stored, and opening a Memory never rewrites data.
This module fixes stored timelines when asked to, and records what it changed.

Rules, applied per (tenant, entity, fact_type, believed_by):

- Only ``valid_until`` changes, and only to an earlier time. Nothing is deleted.
- A fact ends where the next fact in its slot starts. Of several facts with the
  same start, the most recently recorded one keeps its window.
- An end is never guessed. If a late fact overlapped a window that had been
  invalidated, the overlap is removed but the late fact stays open-ended, because
  the stored data does not say which of the two was written first. Close it with
  ``invalidate_fact`` if it should have ended too.
- A higher-trust fact is never changed because of a lower-trust one. A
  lower-trust fact that starts inside a higher-trust window is retired to an
  empty window; one that starts earlier is capped.
- Facts recorded with ``invalidate_previous=False`` overlap on purpose and are
  skipped. Facts written before that was recorded cannot be told apart from
  damage, which is why the default is a dry run and why fact types can be excluded.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import math
import time
import uuid
from collections.abc import Collection
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any

from genome.memory.schema import MemoryRecord
from genome.memory.temporal import (
    COEXISTS_KEY,
    FACT_OPERATOR,
    _fact_trust,
    _interval,
    _revise_fact_until,
)

#: Metadata key holding the repairs applied to a fact, oldest first.
REPAIR_LOG_KEY = "repair_log"


@dataclass(frozen=True)
class RepairChange:
    """One fact whose window the repair shortened (or would shorten)."""

    fact_id: str
    entity_id: str
    fact_type: str
    value: str
    believed_by: str | None
    user_id: str | None
    agent_id: str | None
    valid_from: float
    old_valid_until: float | None
    new_valid_until: float
    reason: str


@dataclass(frozen=True)
class RepairReport:
    """What a repair run found and, unless ``dry_run``, changed."""

    repair_id: str
    at: float
    dry_run: bool
    facts_examined: int
    changes: tuple[RepairChange, ...]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "changes": [asdict(c) for c in self.changes]}


def _recorded_at(record: MemoryRecord) -> float:
    return float(record.metadata.get("recorded_at", record.created_at))


def _has_window(record: MemoryRecord) -> bool:
    """False for retired or inverted windows, which are valid at no time."""
    if not isinstance(record.metadata.get("valid_from"), (int, float)):
        return False
    start, end = _interval(record)
    return start < end


def _plan_slot(
    memory: Any, slot: list[MemoryRecord]
) -> list[tuple[MemoryRecord, float, str]]:
    """The (fact, new_valid_until, reason) edits that make one slot overlap-free."""
    tiers: dict[int, list[MemoryRecord]] = {}
    for fact in slot:
        trust = _fact_trust(memory, fact.metadata.get("source_memory_id"))
        tiers.setdefault(trust or 0, []).append(fact)

    edits: list[tuple[MemoryRecord, float, str]] = []
    higher: list[tuple[float, float]] = []
    for trust in sorted(tiers, reverse=True):
        tier = tiers[trust]
        newest_at_start: dict[float, MemoryRecord] = {}
        for fact in sorted(tier, key=lambda r: (_recorded_at(r), r.id)):
            newest_at_start[_interval(fact)[0]] = fact
        starts = {*newest_at_start, *(start for start, _ in higher)}

        placed: list[tuple[float, float]] = []
        for fact in tier:
            start, end = _interval(fact)
            if any(h_start <= start < h_end for h_start, h_end in higher):
                new_end, reason = start, "starts_inside_higher_trust_fact"
            elif newest_at_start[start] is not fact:
                new_end, reason = start, "replaced_by_later_record_with_same_start"
            else:
                next_start = min((s for s in starts if s > start), default=math.inf)
                new_end, reason = min(end, next_start), "overlapped_next_fact"
            if new_end < end:
                edits.append((fact, new_end, reason))
            if start < new_end:
                placed.append((start, new_end))
        higher.extend(placed)
    return edits


def repair_timelines(
    memory: Any,
    *,
    dry_run: bool = True,
    user_id: str | None = None,
    agent_id: str | None = None,
    entity_id: str | None = None,
    fact_types: Collection[str] | None = None,
    exclude_fact_types: Collection[str] = (),
) -> RepairReport:
    """Shorten overlapping same-slot facts so each slot holds one value at a time.

    With ``dry_run=True`` (the default) nothing is written; the report lists what
    would change. Review it for multi-valued attributes and pass those as
    ``exclude_fact_types`` before applying.

    Applied changes are recorded on each fact, in ``metadata["repair_log"]`` and
    in its interval history (so ``facts_known_at`` still shows the earlier view),
    and in the journal when one is configured. Trust is respected only when the
    Memory has a trust policy. The run holds this Memory's fact lock; other
    processes writing to the same store must be stopped first.
    """
    at = time.time()
    repair_id = f"repair_{uuid.uuid4().hex[:12]}"
    changes: list[RepairChange] = []
    touched_scopes: set[tuple[str | None, str | None]] = set()
    with getattr(memory, "_fact_mutation_lock", None) or nullcontext():
        slots: dict[tuple[Any, ...], list[MemoryRecord]] = {}
        examined = 0
        for rec in memory.store.list_by_scope(user_id=user_id, agent_id=agent_id):
            meta = rec.metadata
            if rec.operator != FACT_OPERATOR:
                continue
            if entity_id is not None and meta.get("entity_id") != entity_id:
                continue
            fact_type = meta.get("fact_type")
            if fact_types is not None and fact_type not in fact_types:
                continue
            if fact_type in exclude_fact_types:
                continue
            examined += 1
            if meta.get(COEXISTS_KEY) or not _has_window(rec):
                continue
            slot_key = (
                rec.user_id, rec.agent_id,
                meta.get("entity_id"), fact_type, meta.get("believed_by"),
            )
            slots.setdefault(slot_key, []).append(rec)

        for slot in slots.values():
            for fact, new_until, reason in _plan_slot(memory, slot):
                meta = fact.metadata
                old_until = meta.get("valid_until")
                changes.append(RepairChange(
                    fact_id=fact.id,
                    entity_id=meta["entity_id"],
                    fact_type=meta["fact_type"],
                    value=meta["value"],
                    believed_by=meta.get("believed_by"),
                    user_id=fact.user_id,
                    agent_id=fact.agent_id,
                    valid_from=meta["valid_from"],
                    old_valid_until=old_until,
                    new_valid_until=new_until,
                    reason=reason,
                ))
                if dry_run:
                    continue
                entry = {
                    "repair_id": repair_id,
                    "at": at,
                    "old_valid_until": old_until,
                    "new_valid_until": new_until,
                    "reason": reason,
                }
                _revise_fact_until(
                    memory, fact, new_until, at=at,
                    extra={REPAIR_LOG_KEY: [*meta.get(REPAIR_LOG_KEY, []), entry]},
                )
                touched_scopes.add((fact.user_id, fact.agent_id))
    if hasattr(memory, "_scope_epochs"):
        for scope_user, scope_agent in touched_scopes:
            memory._scope_epochs.bump(scope_user, scope_agent)
    return RepairReport(
        repair_id=repair_id,
        at=at,
        dry_run=dry_run,
        facts_examined=examined,
        changes=tuple(changes),
    )


__all__ = ["REPAIR_LOG_KEY", "RepairChange", "RepairReport", "repair_timelines"]
