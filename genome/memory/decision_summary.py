"""Decisions in plain sentences, for a person or an agent rather than a program.

The MCP tools and the ``summary`` of ``decision_audit`` use the same wording, so two
places cannot disagree about who may retry a decision.

Names and other stored text are put on one line and shortened. They were written by
whoever recorded the decision, and must not be able to imitate a line of the reply
they are shown in. The names given in refused retries are not repeated at all: anyone
can cause one to be saved.

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from genome.memory.entities import ENTITY_OPERATOR

_MAX_TEXT_CHARS = 200
_MAX_FACTS_SHOWN = 10

_NOBODY = {
    "not_granted": "retry_authority was not set",
    "revoked": "permission was permanently revoked",
    "subject_deleted": "what it was about has been deleted",
    "unverified": "this decision, or one linked to it, did not pass its integrity check",
}


def one_line(text: object) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= _MAX_TEXT_CHARS else flat[:_MAX_TEXT_CHARS] + "..."


def readable_time(epoch: Any) -> str:
    """ISO 8601 in UTC, or the value itself when it is not a time that can be shown."""
    try:
        return datetime.fromtimestamp(epoch, UTC).isoformat(timespec="seconds")
    except (OverflowError, OSError, TypeError, ValueError):
        return one_line(epoch)


def subject_name(memory: Any, record: Any) -> str | None:
    """What a stored decision is about, by name, even if that was deleted since.

    None when there is no subject, its history was erased, or it is not in the
    decision's own tenant, which only an altered record can claim.
    """
    entity_id = record.metadata.get("entity_id")
    if not isinstance(entity_id, str):
        return None
    entity = memory.store.get(entity_id) or memory.store.get_retired(entity_id)
    if (
        entity is None
        or entity.operator != ENTITY_OPERATOR
        or (entity.user_id, entity.agent_id) != (record.user_id, record.agent_id)
    ):
        return None
    return one_line(entity.metadata.get("entity_name", entity.content))


def who_may_retry(
    retry_authority: str | None, requires_retry_token: bool, blocker: str | None
) -> str:
    """``blocker`` comes from ``retry_control.retry_blocker``."""
    if blocker is not None:
        return f"nobody ({_NOBODY[blocker]})"
    who = "anyone" if retry_authority is None else one_line(retry_authority)
    return f"{who}, with the retry_token" if requires_retry_token else who


def evidence_text(facts: Iterable[Mapping[str, Any]]) -> str:
    shown = [
        one_line(f"{f['fact_type']} = {f['value']}")
        + (f" (per {one_line(f['believed_by'])})" if f.get("believed_by") else "")
        for f in facts
    ]
    more = len(shown) - _MAX_FACTS_SHOWN
    return "; ".join(shown[:_MAX_FACTS_SHOWN]) + (f"; and {more} more" if more > 0 else "")


def _by(name: object) -> str:
    return f" by {one_line(name)}" if name else ""


def _passed(integrity: Mapping[str, Any]) -> bool:
    return integrity["status"] in {"signed", "digest", "unsigned"}


def _evidence_lines(report: Mapping[str, Any]) -> list[str]:
    decision, changes = report["decision"], report["changes"]
    if not decision["facts"] and decision["entity_id"] is None:
        return ["Evidence: none recorded."]
    lines = [f"Evidence: {evidence_text(decision['facts']) or 'none recorded'}."]
    found = [
        f"{label}: {evidence_text(facts)}."
        for label, facts in (
            ("learned later", changes["learned_later"]),
            ("no longer considered true then", [
                pair["at_decision"] for pair in changes["no_longer_valid"]
            ]),
            ("altered in storage", [pair["now"] for pair in changes["altered"]]),
            ("deleted since", changes["deleted"]),
        )
        if facts
    ]
    if found:
        lines.append(f"The evidence has changed since; {' '.join(found)}")
    else:
        lines.append("The evidence has not changed since.")
    if changes["ended_since"]:
        ended = evidence_text(pair["at_decision"] for pair in changes["ended_since"])
        lines.append(f"True then, but ended since: {ended}.")
    conflicts = report["agents"]["conflicts_now"]
    if conflicts:
        names = ", ".join(one_line(c["fact_type"]) for c in conflicts)
        lines.append(f"Sources now disagree about: {names}.")
    return lines


def _chain_lines(report: Mapping[str, Any]) -> list[str]:
    chain = [e for e in report["revision_chain"] if e["status"] == "recorded"]
    sound = [e for e in chain if _passed(e["integrity"])]
    altered = sum(not _passed(e["integrity"]) and not e["is_subject"] for e in chain)
    lines = []
    if altered:
        lines.append(
            f"WARNING: {altered} linked "
            f"{'decision fails its' if altered == 1 else 'decisions fail their'} "
            "integrity check; see revision_chain."
        )
    if len(sound) < 2 or not any(e["is_subject"] for e in sound):
        return lines
    # The chain is oldest first, so the later entry wins when two times are equal.
    newest = max(reversed(sound), key=lambda entry: entry["decided_at"])
    if newest["is_subject"]:
        lines.append(
            f"This is the newest of {len(sound)} linked decisions, "
            f"a retry of {newest['revises']}."
        )
    else:
        lines.append(
            f"This is not the newest of its {len(sound)} linked decisions. The newest is "
            f"{newest['decision_id']}: {one_line(newest['outcome'])}, decided"
            f"{_by(newest['decided_by'])} at {readable_time(newest['decided_at'])}."
        )
    return lines


def _retry_lines(report: Mapping[str, Any], blocker: str | None) -> list[str]:
    decision, revocation = report["decision"], report["retry_revocation"]
    lines = []
    if decision is not None:
        who = who_may_retry(
            decision["retry_authority"], decision["requires_retry_token"], blocker
        )
        lines.append(f"May be retried by: {who}.")
    if revocation is not None:
        lines.append(
            f"Retry permission was permanently revoked{_by(revocation.get('revoked_by'))} at "
            f"{readable_time(revocation.get('revoked_at'))}: "
            f"{one_line(revocation.get('reason'))}"
        )
    refused = report["refused_retries"]
    count, further = len(refused["saved"]), refused["not_saved"]
    if further is not None and isinstance(further.get("count"), int):
        count += further["count"]
    if count:
        at_least = "At least " if further is not None and further["count_is_capped"] else ""
        lines.append(
            f"{at_least}{count} {'retry was' if count == 1 else 'retries were'} refused; "
            "see refused_retries."
        )
    return lines


def summarize_audit(
    report: Mapping[str, Any], *, about: str | None, blocker: str | None
) -> list[str]:
    """The report's main points, a sentence or two per line, warnings first."""
    integrity, decision = report["integrity"], report["decision"]
    lines = []
    if not _passed(integrity):
        lines.append(
            f"WARNING: this record did not pass its integrity check ({integrity['detail']}). "
            "Do not rely on its contents, including what is repeated here."
        )
    if decision is not None:
        subject = f', about "{about}"' if about else ""
        lines.append(
            f"Decision: {one_line(decision['outcome'])}{subject}, decided"
            f"{_by(decision['decided_by'])} at {readable_time(decision['decided_at'])}."
        )
        if decision["rationale"]:
            lines.append(f"Reason given: {one_line(decision['rationale'])}")
        lines += _evidence_lines(report)
    lines += _chain_lines(report)
    lines += _retry_lines(report, blocker)
    if _passed(integrity):
        lines.append(f"Integrity: {integrity['detail']}.")
    return lines


__all__ = [
    "evidence_text",
    "one_line",
    "readable_time",
    "subject_name",
    "summarize_audit",
    "who_may_retry",
]
