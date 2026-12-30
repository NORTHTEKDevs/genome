# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""What the MCP decision tools say: the flow, each reply, and the next step.

An agent sees nothing but this text, so every reply carries the decision_id, whether a
retry is still possible, and the call that comes next. Nothing here takes a retry token
except from the one decision object that was just issued it.
"""

import json
from dataclasses import asdict
from typing import Any

from genome.errors import GenomeError
from genome.memory.by_name import decisions_about
from genome.memory.decision_summary import (
    evidence_text,
    one_line,
    readable_time,
    subject_name,
    who_may_retry,
)
from genome.memory.decisions import DecisionRecord
from genome.memory.retry_control import RETRY_TOKEN_HASH_FIELD, retry_blocker
from genome.memory.schema import MemoryRecord

#: Decisions listed for one subject; the rest are counted.
MAX_LISTED_DECISIONS = 20

INSTRUCTIONS = """\
GENOME is long-term memory for you and the people you work with, stored on this machine.

Notes and preferences: remember(content), recall(query), forget(query).

Decisions that may need explaining later:
1. Before deciding, look for earlier ones: audit_decision(about="order 1042").
2. Save a new one: record_decision(outcome, about, facts, rationale, decided_by). Set \
retry_authority to whoever may change it later. Without one it is final.
3. Explain one: audit_decision(decision_id). Start with "summary" in the reply.
4. Change one: retry_decision(decision_id, outcome, actor). The original is kept. If it is \
refused, tell the user why. Never retry under a name you are not acting for.
5. Stop all changes: revoke_retry(decision_id, reason). This is permanent, so only do it \
when the person responsible asks.
What was known at an earlier date: facts_known_at(about, known_at).

A retry_token is shown once. Give it to the user, and never save it with remember.
Use the same user_id throughout; each user_id has its own memories and decisions."""


def review_prompt(about: str, user_id: str) -> str:
    subject, user = (json.dumps(text, ensure_ascii=False) for text in (about, user_id))
    return (
        f"Explain the decisions on record about {subject} in plain language.\n\n"
        f"1. Call audit_decision(about={subject}, user_id={user}) to list them.\n"
        "2. Call audit_decision with the decision_id of the newest one, and of any other "
        "that is needed to explain it.\n"
        "3. Say what was decided, by whom, when and why; which facts it rested on; what "
        "has changed since; and who may still change it.\n"
        "4. Point out any warning in a summary. Do not record, retry or revoke anything."
    )


def explained(error: ValueError) -> str:
    """The library's message and hint, with the hint as the next step."""
    if isinstance(error, GenomeError) and error.hint:
        return f"{error.args[0]}.\nNext: {error.hint}"
    return f"{error}."


def _call(tool: str, argument: str, value: str) -> str:
    return f"{tool}({argument}={json.dumps(value, ensure_ascii=False)})"


def saved_decision(memory: Any, decision: DecisionRecord, heading: str) -> str:
    stored = memory.store.get(decision.id)
    blocker = None if stored is None else retry_blocker(memory, stored)
    evidence = evidence_text(asdict(fact) for fact in decision.facts)
    who = who_may_retry(decision.retry_authority, decision.requires_retry_token, blocker)
    lines = [
        f"{heading}: {decision.outcome}",
        f"decision_id: {decision.id}",
        f"evidence: {evidence or 'none recorded'}",
        f"may be retried by: {who}",
    ]
    if decision.retry_token:
        lines += [
            f"retry_token: {decision.retry_token}",
            "Keep this token: it is shown only once, and every retry needs it. Give it to "
            "whoever may retry; do not save it with remember.",
        ]
    elif decision.requires_retry_token:
        lines.append("Another retry needs the same retry_token.")
    lines.append(
        f"Next: {_call('audit_decision', 'decision_id', decision.id)} explains it at any time. "
        + (
            "To change it, use retry_decision; to rule that out for good, revoke_retry."
            if blocker is None
            else "It cannot be changed; if a new choice is needed, use record_decision again."
        )
    )
    return "\n".join(lines)


def no_decision(decision_id: str, user_id: str) -> str:
    return (
        f"No decision '{decision_id}' found for user '{user_id}'.\n"
        'Next: list the decisions about something with audit_decision(about="order 1042"), '
        "or search with recall. Use the user_id it was recorded with."
    )


def recall_details(memory: Any, record: MemoryRecord) -> str:
    """What to add to a decision's line in recall."""
    blocker = retry_blocker(memory, record)
    meta = record.metadata
    details = f"decision_id {record.id}"
    if blocker != "unverified":
        if name := subject_name(memory, record):
            details += f', about "{name}"'
        if meta.get("revises"):
            details += f", a retry of {meta['revises']}"
    who = who_may_retry(
        meta.get("retry_authority"), meta.get(RETRY_TOKEN_HASH_FIELD) is not None, blocker
    )
    return f"{details}, may be retried by: {who}"


def decisions_listed(memory: Any, about: str, user_id: str) -> str:
    """Every decision about a subject, newest first, with ids and retry status."""
    decisions = decisions_about(memory, about, user_id=user_id)
    subject = one_line(about)
    if not decisions:
        return (
            f"No decisions about \"{subject}\" for user '{user_id}'.\n"
            "Next: the name must be the one it was recorded with, apart from capital "
            "letters. If it may have another name, or none, search with recall."
        )
    retried_as: dict[str, str] = {}
    for decision in decisions:
        if decision.revises:
            retried_as.setdefault(decision.revises, decision.id)
    count = len(decisions)
    lines = [
        f"{count} decision{'' if count == 1 else 's'} about \"{subject}\", newest first:"
    ]
    for decision in decisions[:MAX_LISTED_DECISIONS]:
        stored = memory.store.get(decision.id)
        if stored is None:  # erased since the list was made
            continue
        who = who_may_retry(
            decision.retry_authority, decision.requires_retry_token,
            retry_blocker(memory, stored),
        )
        by = f" by {one_line(decision.decided_by)}" if decision.decided_by else ""
        lines += [
            f"- {one_line(decision.outcome)}",
            f"  decision_id: {decision.id}",
            f"  decided{by} at {readable_time(decision.decided_at)}"
            + (f", a retry of {decision.revises}" if decision.revises else "")
            + (f", later retried as {retried_as[decision.id]}"
               if decision.id in retried_as else ""),
            f"  may be retried by: {who}",
        ]
    if count > MAX_LISTED_DECISIONS:
        lines.append(f"{count - MAX_LISTED_DECISIONS} older ones are not shown.")
    lines.append(
        f"Next: {_call('audit_decision', 'decision_id', decisions[0].id)} explains the newest."
    )
    return "\n".join(lines)
