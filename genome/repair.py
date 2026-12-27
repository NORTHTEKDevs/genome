# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0
"""Repair overlapping fact timelines in a SQLite store from the command line.

    genome-repair memories.db                    # dry run: print what would change
    genome-repair memories.db --apply            # write the changes
    genome-repair memories.db --exclude-fact-type hobby --apply

Also runs as ``python -m genome.repair``. Back up the file and stop anything else
writing to it before using --apply. The rules are in :mod:`genome.memory.repair`.
No embedding model is loaded: the repair never reads or writes an embedding.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


class _NoEmbedder:
    """Stands in for the embedding model, which the repair has no use for."""

    def encode(self, text: str) -> Any:
        raise RuntimeError("genome-repair does not embed text")

    encode_batch = encode


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="genome-repair",
        description="Find and fix overlapping fact windows. Dry run unless --apply.",
    )
    ap.add_argument("db", type=Path, help="path to the SQLite store")
    ap.add_argument("--apply", action="store_true", help="write the changes")
    ap.add_argument("--user-id")
    ap.add_argument("--agent-id")
    ap.add_argument("--entity-id")
    ap.add_argument(
        "--fact-type", action="append", metavar="TYPE", help="only this type; repeatable"
    )
    ap.add_argument(
        "--exclude-fact-type", action="append", default=[], metavar="TYPE",
        help="leave this multi-valued type alone; repeatable",
    )
    ap.add_argument(
        "--ignore-trust", action="store_true",
        help="treat all facts as equally trusted instead of honoring provenance tags",
    )
    ap.add_argument("--journal", type=Path, help="the store's journal, if it has one")
    ap.add_argument(
        "--journal-key-env", metavar="NAME",
        help="environment variable holding the journal key",
    )
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    return ap.parse_args(argv)


def _open_journal(path: Path, key_env: str | None) -> Any:
    from genome.journal import Journal, verify_journal_integrity

    if not path.is_file():
        raise SystemExit(f"genome-repair: no journal at {path}")
    key = None
    if key_env is not None:
        value = os.environ.get(key_env)
        if not value:
            raise SystemExit(f"genome-repair: {key_env} is not set")
        key = os.fsencode(value)
    # Appending with the wrong key would break the chain for every later reader.
    intact, reason = verify_journal_integrity(path, key=key)
    if not intact:
        raise SystemExit(f"genome-repair: refusing to append to the journal: {reason}")
    return Journal(path, key=key)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # SQLite would create a missing file and report a clean, empty store.
    if not args.db.is_file():
        raise SystemExit(f"genome-repair: no database at {args.db}")

    from genome import Memory, TrustPolicy

    journal = _open_journal(args.journal, args.journal_key_env) if args.journal else None
    with Memory(
        storage=args.db,
        embedding_provider=_NoEmbedder(),
        trust_policy=None if args.ignore_trust else TrustPolicy(),
        journal=journal,
    ) as memory:
        report = memory.repair_timelines(
            dry_run=not args.apply,
            user_id=args.user_id,
            agent_id=args.agent_id,
            entity_id=args.entity_id,
            fact_types=args.fact_type,
            exclude_fact_types=args.exclude_fact_type,
        )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        verb = "changed" if args.apply else "would change"
        for c in report.changes:
            print(
                f"{verb} {c.fact_id} {c.fact_type}={c.value!r} "
                f"(entity {c.entity_id}, believed_by {c.believed_by}): "
                f"valid_until {c.old_valid_until} -> {c.new_valid_until} [{c.reason}]"
            )
        print(f"{report.facts_examined} facts examined, {verb} {len(report.changes)}.")
        if report.changes and not args.apply:
            print("Dry run: nothing was written. Re-run with --apply to write.")
    if args.apply and report.changes and journal is None:
        print(
            "genome-repair: no --journal given. If this store is journaled, its "
            "journal no longer matches it.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
