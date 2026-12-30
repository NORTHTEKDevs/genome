# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Counting what a refused retry must not change."""

from __future__ import annotations

from genome.memory.decision_integrity import RETRY_REFUSAL_OPERATOR


def count_without_refusals(mem) -> int:
    """Everything stored except the notes a refused retry leaves on purpose."""
    return sum(r.operator != RETRY_REFUSAL_OPERATOR for r in mem.list_all())
