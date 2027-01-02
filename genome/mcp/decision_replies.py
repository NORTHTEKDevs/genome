# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""What the MCP decision tools say: the flow, each reply, and the next step.

An agent sees nothing but this text, so every reply carries the decision_id, whether a
retry is still possible, and the call that comes next. Nothing here takes a token except
from the one decision object that was just issued it.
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
from genome.memory.decision_tokens import RETRY_TOKEN_HASH_FIELD, redact_tokens
from genome.memory.decisions import DECISION_OPERATOR, DecisionDeletion, DecisionRecord
from genome.memory.retry_control import retry_blocker
from genome.memory.schema import MemoryRecord

#: Decisions listed for one subject; the rest are counted.
MAX_LISTED_DECISIONS = 20

INSTRUCTIONS = """\
GENOME is long-term memory for you and the people you work with, stored on this machine.

Notes and preferences: remember(content), recall(query), forget(query).

Decisions that may need explaining later:
1. Before deciding, look for earlier ones: audit_decision(about="order 1042").
2. Save a new one: record_decision(outcome, about, facts, rationale, decided_by). Set \
retry_authority to whoever may change it later. With neither that nor issue_retry_token it \
is final.
3. Explain one: audit_decision(decision_id). Start with "summary" in the reply.
4. Change one: retry_decision(decision_id, outcome, actor). The original is kept. Each \
decision can be retried once; after that, retry the newest one. With a keyed journal, \
integrity failures block retries. Before taking an external action on a retry, call \
claim_retry(decision_id, outcome, actor) (or check_retry_execution to inspect first) and \
call validate_claim on the returned id right before acting (stop unless valid=true), and \
pass idempotency_key to prevent duplicate execution (it does not detect revocation \
between claim and execution). If refused with \
journal_integrity_failed, stop before acting and inspect with audit_decision. Never retry \
under a name you are not acting for.
5. Replace one that cannot be retried: record_decision(outcome, supersedes=its decision_id). \
This permanently ends retries of the old one.
6. Stop all changes: revoke_retry(decision_id, reason). Delete one for good: \
admin_delete_decision(decision_id, reason). Both are permanent, so only do them when the \
person responsible asks.
What was known at an earlier date: facts_known_at(about, known_at).

A retry_token or revoke_token is shown once. Give it to the user, and never save it with \
remember or put it in a reason or rationale.
Erasing a fact with forget does not remove the copies inside decisions that relied on it.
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
        "4. If one was replaced, retried or deleted, say what holds now.\n"
        "5. Point out every WARNING in a summary, such as retries that split into branches "
        "or a failed integrity or journal check. Do not record, retry, revoke or delete "
        "anything."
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
        f"{heading}: {redact_tokens(decision.outcome)}",
        f"decision_id: {decision.id}",
        f"evidence: {evidence or 'none recorded'}",
        f"may be retried by: {who}",
    ]
    if decision.supersedes:
        lines.append(
            f"replaces: {decision.supersedes}, which can no longer be retried, nor can any "
            "decision linked to it"
        )
    if decision.retry_token:
        lines += [
            f"retry_token: {decision.retry_token}",
            "Keep this token: it is shown only once, and every retry needs it. Give it to "
            "whoever may retry; do not save it with remember.",
        ]
    elif decision.requires_retry_token:
        lines.append("Another retry needs the same retry_token.")
    if decision.revoke_token:
        lines += [
            f"revoke_token: {decision.revoke_token}",
            "Keep this token too: it is shown only once, and only its holder can stop "
            "retries of this decision or replace it. It is not the retry_token.",
        ]
    elif decision.requires_revoke_token:
        lines.append("Stopping retries needs the same revoke_token as before.")
    lines.append(
        f"Next: {_call('audit_decision', 'decision_id', decision.id)} explains it at any time. "
        + (
            "To change it, use retry_decision; to rule that out for good, revoke_retry."
            if blocker is None
            else "It cannot be changed; if a new choice is needed, use record_decision "
            "with supersedes."
        )
    )
    return "\n".join(lines)


def evidence_copies(memory: Any, record: MemoryRecord, erased_facts: set[str]) -> str:
    """What to add when a fact or subject was erased but decisions still quote it.

    ``erased_facts`` are the ids of the facts that went with it.
    """
    holding = [
        rec.id for rec in memory.store.list_by_operator(
            {DECISION_OPERATOR}, user_id=record.user_id, agent_id=record.agent_id
        )
        if any(
            fact.get("fact_id") in erased_facts or rec.metadata.get("entity_id") == record.id
            for fact in rec.metadata.get("facts") or []
        )
    ]
    if not holding:
        return ""
    count = len(holding)
    return (
        f". {count} decision{' still holds its' if count == 1 else 's still hold their'} own "
        f"copy as evidence: {', '.join(holding[:MAX_LISTED_DECISIONS])}"
        f"{'' if count <= MAX_LISTED_DECISIONS else ' and more'}. If that must go too, "
        "ask the user about admin_delete_decision for each one"
    )


def deleted_decision(memory: Any, deletion: DecisionDeletion, user_id: str) -> str:
    report = memory.decision_audit(deletion.decision_id, user_id=user_id)
    linked = [
        e["decision_id"] for e in report["revision_chain"] if e["status"] == "recorded"
    ]
    return (
        f"Decision {deletion.decision_id} was permanently deleted, with its evidence: "
        f"{deletion.reason}\n"
        f"deletion note: {deletion.id}\n"
        + (
            f"{len(linked)} linked decision{' was' if len(linked) == 1 else 's were'} kept, "
            f"with their own copies of the evidence: {', '.join(linked)}\n"
            if linked else ""
        )
        + f"Next: {_call('audit_decision', 'decision_id', deletion.decision_id)} still shows "
        "who deleted it and why."
    )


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
    retried_as: dict[str, list[str]] = {}
    replaced_by: dict[str, str] = {}
    for decision in reversed(decisions):
        if decision.revises:
            retried_as.setdefault(decision.revises, []).append(decision.id)
        if decision.supersedes:
            replaced_by[decision.supersedes] = decision.id
    count = len(decisions)
    lines = [
        f"{count} decision{'' if count == 1 else 's'} about \"{subject}\", newest first:"
    ]
    lines += [
        f"WARNING: {original} was retried {len(retries)} times, so its retries are separate "
        f"branches that may contradict each other: {', '.join(retries)}."
        for original, retries in retried_as.items() if len(retries) > 1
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
            + (f", replaces {decision.supersedes}" if decision.supersedes else "")
            + (f", later retried as {' and '.join(retried_as[decision.id])}"
               if decision.id in retried_as else "")
            + (f", later replaced by {replaced_by[decision.id]}"
               if decision.id in replaced_by else ""),
            f"  may be retried by: {who}",
        ]
    if count > MAX_LISTED_DECISIONS:
        lines.append(f"{count - MAX_LISTED_DECISIONS} older ones are not shown.")
    lines.append(
        f"Next: {_call('audit_decision', 'decision_id', decisions[0].id)} explains the newest."
    )
    return "\n".join(lines)
