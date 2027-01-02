"""Journal + deterministic replay: versioned memory.

Because GENOME's write path is deterministic, a memory store can do something no
LLM-ingest system can: record every mutation and later *reproduce itself*,
provably. That unlocks:

- **Reproduce**: ``replay_journal(path)`` rebuilds the store; ``verify_journal``
  proves the live store matches its own history.
- **Roll back**: ``replay_journal(path, until_seq=N)`` is the store as it was.
  Each line carries ``seq`` and, for journals written after timestamps were
  added, ``ts`` (wall-clock of the append). ``facts_known_at`` uses those to
  answer what the store showed at a recorded point, distinct from domain time.
- **Branch**: replay a prefix into a different storage target and diverge -
  memory for a what-if run that never contaminates the real store.

**Where the journal sits.** At the store boundary, AFTER extraction. If an LLM
extractor produced the facts, its nondeterminism happened before the journal line
was written - so replay is deterministic for every configuration, not just the
default zero-LLM path.

**What "reproduce" means, precisely.** Content, ids, scope, timestamps, metadata,
operators, parents, and graph edges are reproduced exactly; ``snapshot_hash``
covers those. Embeddings are re-derived from content on replay rather than
journaled (they are float arrays tied to a model version, and storing them would
bloat the journal ~10x). For atomic memories re-embedding is bitwise identical on
the same machine and device. Across devices it agrees to float error, not bitwise:
measured on all-MiniLM-L6-v2, Apple Silicon's GPU (MPS, the default there) against
its CPU differs by at most 2.2e-7, and x86_64 (under Rosetta 2) against arm64 by
1.6e-7, cosine 1.0 in both cases. ``snapshot_hash`` excludes embeddings, so a
replay on another machine still verifies. For synthesized records the replayed
embedding is the content embedding, not the original recombined vector - stated
here rather than discovered. Access statistics (accessed_at / access_count) are
read-side state, not memory state, and are excluded from the hash.
"""

# Copyright 2026 Northtek (FrostByte Digital LLC)
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import errno
import hashlib
import hmac
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

from genome.errors import ConfigError, GenomeError
from genome.memory.graph import MemoryEdge
from genome.memory.schema import MemoryRecord
from genome.memory.store import REMOVED_AT_KEY, MemoryStore
from genome.observability import get_logger

_log = get_logger("journal")

#: prev_hash of the first journal line. Fixed so the genesis link is verifiable.
GENESIS_LINE_HASH = "0" * 64


class JournalCorruptionError(ValueError):
    """A journal line could not be parsed and it was not the final line.

    Distinct from a torn tail, which :meth:`Journal.read` recovers from: this
    means an operation in the middle of the log is unreadable, so no replay can
    faithfully reproduce the store.
    """

class CheckpointError(GenomeError):
    """Raised when an external journal checkpoint cannot be published or read,
    or when a publish would regress or fork an existing checkpoint."""


@dataclass(frozen=True)
class JournalCheckpoint:
    """External trust-boundary anchor for a journal's history.

    Stores a ``(seq, line_hash)`` pair outside the store's trust boundary.
    Strict verification checks that line ``seq`` is still present in the
    verified journal with hash ``line_hash``, detecting a joint rollback of
    the database and journal tail while still allowing later appends.
    """

    seq: int
    line_hash: str


@runtime_checkable
class JournalCheckpointStore(Protocol):
    """Operator-configured external checkpoint hook.

    Implementations should store checkpoints outside the store and journal's
    trust boundary (separate host, append-only object store, KMS/transparency
    log, etc.) and reject monotonic regressions (``new.seq < existing.seq`` or
    a different ``line_hash`` at ``new.seq == existing.seq``).
    """

    def publish(self, checkpoint: JournalCheckpoint) -> None:
        """Persist ``checkpoint`` externally."""
        ...

    def load(self) -> JournalCheckpoint | None:
        """Return the latest published checkpoint, or ``None`` if none exists."""
        ...


class CallbackCheckpointStore:
    """Adapter wrapping ``publish`` and ``load`` Python callables as a checkpoint store."""

    def __init__(
        self,
        *,
        publish: Callable[[JournalCheckpoint], None],
        load: Callable[[], JournalCheckpoint | None],
    ) -> None:
        if not callable(publish) or not callable(load):
            raise TypeError("publish and load must both be callable")
        self._publish = publish
        self._load = load

    def publish(self, checkpoint: JournalCheckpoint) -> None:
        self._publish(checkpoint)

    def load(self) -> JournalCheckpoint | None:
        return self._load()


class FileCheckpointStore:
    """Simple file-backed external checkpoint store with monotonic atomic writes.

    **Trust boundary:** this file MUST live outside the database and journal's
    trust boundary (for example on a separately managed volume, remote mount,
    or append-only sink). Storing it next to the SQLite and journal files does
    not protect against an attacker who can roll back that directory. For
    production deployments, prefer an external service via
    :class:`CallbackCheckpointStore` or a custom :class:`JournalCheckpointStore`.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _read_unlocked(self) -> JournalCheckpoint | None:
        if not self.path.exists():
            return None
        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except Exception as exc:
            raise CheckpointError(
                f"external checkpoint file could not be read: {exc}",
                hint="Inspect the external checkpoint store and restore it before retrying.",
            ) from exc
        if not isinstance(data, dict):
            raise CheckpointError("external checkpoint file does not contain a JSON object")
        seq = data.get("seq")
        line_hash = data.get("line_hash")
        if (
            not isinstance(seq, int)
            or isinstance(seq, bool)
            or seq < 1
            or not isinstance(line_hash, str)
            or not line_hash
        ):
            raise CheckpointError("external checkpoint file has invalid seq or line_hash")
        return JournalCheckpoint(seq=seq, line_hash=line_hash)

    def load(self) -> JournalCheckpoint | None:
        with self._lock, _SidecarLock(self.path):
            return self._read_unlocked()

    def publish(self, checkpoint: JournalCheckpoint) -> None:
        if (
            not isinstance(checkpoint, JournalCheckpoint)
            or not isinstance(checkpoint.seq, int)
            or isinstance(checkpoint.seq, bool)
            or checkpoint.seq < 1
            or not isinstance(checkpoint.line_hash, str)
            or not checkpoint.line_hash
        ):
            raise CheckpointError("checkpoint must have a positive int seq and non-empty line_hash")
        with self._lock, _SidecarLock(self.path):
            existing = self._read_unlocked()
            if existing is not None:
                if checkpoint.seq < existing.seq:
                    raise CheckpointError(
                        f"refusing to regress external checkpoint from seq {existing.seq} "
                        f"to seq {checkpoint.seq}",
                        hint="The local journal appears rolled back relative to the external checkpoint.",
                    )
                if checkpoint.seq == existing.seq:
                    if hmac.compare_digest(checkpoint.line_hash, existing.line_hash):
                        return
                    raise CheckpointError(
                        f"refusing to overwrite external checkpoint at seq {existing.seq} "
                        "with a different line_hash",
                        hint="The local journal appears forked or rolled back at this sequence.",
                    )
            payload = _dumps({"seq": checkpoint.seq, "line_hash": checkpoint.line_hash}) + "\n"
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{self.path.name}.", suffix=".tmp", dir=str(self.path.parent)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, self.path)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise


def _coerce_checkpoint(
    checkpoint: JournalCheckpointStore | str | Path | None,
) -> JournalCheckpointStore | None:
    if checkpoint is None:
        return None
    if isinstance(checkpoint, (str, Path)):
        return FileCheckpointStore(checkpoint)
    if callable(getattr(checkpoint, "publish", None)) and callable(
        getattr(checkpoint, "load", None)
    ):
        return checkpoint
    raise TypeError(
        "journal checkpoint must be a path or implement publish(checkpoint) and load(), "
        f"got {type(checkpoint).__name__}"
    )



def _dumps(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class _SidecarLock:
    """Cross-process mutex: an OS advisory lock on a sidecar ``.lock`` file.

    Why an OS lock and not create-with-O_EXCL-and-spin: a create-based lock
    cannot tell a dead holder from a slow one, so it needs a break-in timeout,
    and any holder whose critical section outlasts that timeout has its mutex
    stolen mid-section. (On Windows the old break-in happened to fail, because
    an open file cannot be unlinked; on Linux it succeeded and two processes
    then appended concurrently.) An OS advisory lock is released by the kernel
    when the holder exits or dies, and by nothing else, so no timeout exists to
    misfire.

    Why a sidecar and not the journal itself: on Windows ``msvcrt.locking`` is a
    MANDATORY byte-range lock, so locking the data file would block the tail
    re-read done under the lock. The sidecar is created once and never unlinked:
    deleting a lock file another process may already have open reintroduces the
    two-inode race, where two holders each lock a different file of the same
    name. A zero-byte ``<journal>.lock`` beside the journal is the price.
    """

    def __init__(self, target: Path) -> None:
        self._path = target.with_name(target.name + ".lock")
        self._fd: int | None = None

    def __enter__(self) -> _SidecarLock:
        fd = os.open(str(self._path), os.O_CREAT | os.O_RDWR)
        try:
            if sys.platform == "win32":
                # Non-blocking attempts in a short sleep loop: LK_LOCK gives up
                # after ten one-second retries, and a long holder must be waited
                # on, not failed on. Locks byte 0 from the fresh fd's position 0.
                while True:
                    try:
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EDEADLK):
                            raise
                        time.sleep(0.005)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def __exit__(self, *_exc: object) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            if sys.platform == "win32":
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _last_line(path: Path) -> dict[str, Any] | None:
    """The last complete journal record, read from the file's tail.

    The read window GROWS until a parseable line is found rather than assuming a
    fixed size: metadata values are not length-bounded, so a single record can be
    far larger than any constant we might pick, and guessing wrong silently
    restarts the sequence and produces duplicate seq numbers.
    """
    if not path.is_file():
        return None
    size = path.stat().st_size
    if size == 0:
        return None
    window = 64 * 1024
    while True:
        with open(path, "rb") as handle:
            handle.seek(max(0, size - window))
            chunk = handle.read()
        # Drop a leading partial line unless we are reading from the very start.
        lines = chunk.splitlines()
        if window < size and len(lines) > 1:
            lines = lines[1:]
        for line in reversed(lines):
            if line.strip():
                try:
                    return json.loads(line)
                except ValueError:
                    continue
        if window >= size:
            return None
        window *= 4


def _last_seq_in_file(path: Path) -> int:
    record = _last_line(path)
    if not record:
        return 0
    try:
        return int(record["seq"])
    except (KeyError, TypeError, ValueError):
        return 0


def _line_hash(op: dict[str, Any], prev_hash: str, key: bytes | None = None) -> str:
    """Hash of one journal record, chained to its predecessor.

    With ``key``, this is HMAC-SHA256 instead of a bare hash. That is the difference
    between tamper-EVIDENT and tamper-PROOF against an attacker who has write access
    to the journal file: an unkeyed chain can be recomputed by anyone (SHA-256 needs
    no secret), so a determined attacker edits a line and rechains the rest. Without
    the key they cannot produce a valid chain at all.
    """
    payload = {k: v for k, v in op.items() if k != "line_hash"}
    payload["prev_hash"] = prev_hash
    encoded = _dumps(payload).encode("utf-8")
    if key is not None:
        return hmac.new(key, encoded, hashlib.sha256).hexdigest()
    return hashlib.sha256(encoded).hexdigest()


class Journal:
    """Append-only JSONL of store mutations, with a monotonic sequence.

    Concurrency: the sequence is assigned under both an in-process lock and an
    OS-level exclusive file lock, re-deriving the next value from the file's own
    tail, so two Journal objects on the same path (even in different processes)
    never assign a duplicate seq. Correctness beats throughput for an audit-style
    journal, so every append pays for the lock.

    **Tamper-evidence vs tamper-proof.** Every line commits to its predecessor, so a
    removed, edited, or reordered line is detectable. Unkeyed, that stops accidental
    and casual tampering but NOT an attacker with write access who simply recomputes
    the whole chain - SHA-256 requires no secret. Pass ``key`` (any bytes, kept
    outside the journal's own directory - an env var, a secrets manager, an HSM) to
    make the chain an HMAC, which such an attacker cannot forge::

        Memory(journal=Journal("mem.journal", key=os.environb[b"GENOME_JOURNAL_KEY"]))

    Verification must then supply the same key. A journal written with a key and
    verified without one FAILS loudly rather than silently degrading.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        key: bytes | None = None,
        checkpoint: JournalCheckpointStore | str | Path | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if key is not None and not isinstance(key, (bytes, bytearray)):
            raise TypeError(
                f"journal key must be bytes, got {type(key).__name__}. Encode a "
                "string key explicitly so the byte representation is unambiguous."
            )
        self._key = bytes(key) if key is not None else None
        self._checkpoint = _coerce_checkpoint(checkpoint)
        self._lock = threading.Lock()

    @property
    def checkpoint(self) -> JournalCheckpointStore | None:
        """The configured external checkpoint store, or None."""
        return self._checkpoint

    def publish_checkpoint(self) -> JournalCheckpoint | None:
        """Publish the current journal head to the configured external checkpoint store.

        Useful when enabling an external checkpoint on a store that already has
        journal lines. Returns ``None`` if the journal is empty.
        """
        if self._checkpoint is None:
            raise ValueError("no external checkpoint store is configured on this journal")
        with self._lock, _SidecarLock(self.path):
            last = _last_line(self.path)
            if last is None:
                return None
            line_hash = last.get("line_hash")
            if not isinstance(line_hash, str) or not line_hash:
                raise CheckpointError("cannot publish checkpoint: last journal line has no line_hash")
            cp = JournalCheckpoint(seq=int(last["seq"]), line_hash=line_hash)
            self._checkpoint.publish(cp)
            return cp

    def append(self, op: dict[str, Any]) -> None:
        with self._lock, _SidecarLock(self.path):
            previous = _last_line(self.path)
            seq = int(previous["seq"]) + 1 if previous else 1
            prev_hash = (previous or {}).get("line_hash") or GENESIS_LINE_HASH
            if self._checkpoint is not None:
                # Guard against a rolled-back or forked local journal advancing seq
                # past an existing external checkpoint and overwriting it.
                existing = self._checkpoint.load()
                if existing is None:
                    if seq > 1:
                        raise CheckpointError(
                            f"refusing to append seq {seq}: external checkpoint is missing "
                            "for a non-empty journal",
                            hint=(
                                "Inspect store integrity with verify_journal(), then call "
                                "publish_journal_checkpoint() to initialize the external checkpoint."
                            ),
                        )
                else:
                    if seq <= existing.seq:
                        raise CheckpointError(
                            f"refusing to append seq {seq} while external checkpoint is "
                            f"already at seq {existing.seq}",
                            hint="The local journal appears rolled back relative to the external checkpoint.",
                        )
                    if existing.seq == seq - 1:
                        if not hmac.compare_digest(prev_hash, existing.line_hash):
                            raise CheckpointError(
                                f"refusing to append seq {seq}: previous line hash does not "
                                f"match external checkpoint at seq {existing.seq}",
                                hint="The local journal appears forked or rewritten relative to the external checkpoint.",
                            )
                    else:
                        ok, detail = _checkpoint_in_lines(Journal.read(self.path), existing)
                        if not ok:
                            raise CheckpointError(
                                f"refusing to append seq {seq}: {detail}",
                                hint="The local journal does not contain the external checkpoint.",
                            )
            record = {"seq": seq, **op}
            # Wall-clock of the append, distinct from domain-time valid_from on
            # facts. Knowledge-time queries map an instant onto a sequence via
            # this field. Older journals without ts remain readable.
            record.setdefault("ts", time.time())
            record["line_hash"] = _line_hash(record, prev_hash, self._key)
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(_dumps(record) + "\n")
                handle.flush()
                # flush() only hands the line to the OS page cache; fsync is what
                # makes it survive a power loss. The store fsyncs on commit, and
                # a journal that can lose lines the store kept cannot claim to
                # reproduce it.
                os.fsync(handle.fileno())
            if self._checkpoint is not None:
                # Publish after local journal fsync and before the inner DB write
                # commits. A crash or outage here leaves the DB uncommitted and the
                # local journal one line ahead, so strict checks fail closed instead
                # of allowing a committed write with no external checkpoint.
                self._checkpoint.publish(
                    JournalCheckpoint(seq=seq, line_hash=record["line_hash"])
                )

    @staticmethod
    def read(path: str | Path) -> list[dict[str, Any]]:
        """Parse the journal, tolerating a torn final line.

        A malformed LAST line is dropped with a warning. That is the signature of
        a crash mid-append -- a partially flushed line -- and the prefix before it
        is intact and replayable. Propagating the decode error instead (as this
        once did) made the journal unreadable in precisely the situation it exists
        for: recovering after a crash.

        A malformed INTERIOR line raises :class:`JournalCorruptionError`. Skipping
        it would silently drop an operation from the replayed state, which is
        worse than refusing to replay at all. Dropping the tail is a documented
        blind spot of the hash chain either way (see
        :func:`verify_journal_integrity`); losing a middle line is not.
        """
        ops: list[dict[str, Any]] = []
        bad: tuple[int, str] | None = None
        with open(path, "rb") as handle:
            for lineno, raw in enumerate(handle, start=1):
                if bad is not None:
                    raise JournalCorruptionError(
                        f"journal line {bad[0]} of {path} is malformed and is NOT "
                        f"the final line ({bad[1]}); the journal is corrupted in "
                        "the middle rather than merely truncated by a crash, so "
                        "replaying it would silently omit an operation"
                    )
                if not raw.strip():
                    continue
                try:
                    ops.append(json.loads(raw.decode("utf-8")))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    bad = (lineno, str(exc))
        if bad is not None:
            _log.warning(
                "dropping torn final journal line",
                extra={"path": str(path), "line": bad[0], "error": bad[1]},
            )
        return ops


def _add_line(record: MemoryRecord) -> dict[str, Any]:
    return {
        "op": "add",
        "id": record.id,
        "content": record.content,
        "user_id": record.user_id,
        "agent_id": record.agent_id,
        "created_at": record.created_at,
        "parents": list(record.parents),
        "operator": record.operator,
        "metadata": record.metadata,
    }


def _edge_line(edge: MemoryEdge) -> dict[str, Any]:
    return {
        "op": "add_edge",
        "id": edge.id,
        "from_id": edge.from_id,
        "to_id": edge.to_id,
        "relation": edge.relation,
        "weight": edge.weight,
        "created_at": edge.created_at,
        "metadata": edge.metadata,
    }


class JournalingStore(MemoryStore):
    """Wraps any MemoryStore and journals every mutation. Reads pass through.

    Sitting at the store boundary means every higher-level operation - facts,
    entities, synthesis, conflict-resolution updates - is captured without any
    feature-specific journaling code, by construction.

    **Ordering: write-ahead.** The journal line is made durable BEFORE the inner
    store mutates, the same discipline as a database WAL. A crash between the
    two can leave the journal AHEAD of the store - replay reproduces the intent
    and ``verify_journal`` reports the gap - but never BEHIND it, which would be
    a committed mutation with no record: the one failure an audit log cannot
    have. Records carry their own ids and timestamps (see MemoryRecord), so the
    line needs nothing the store assigns.

    **A mutation that fails after its line is durable** (a dim-mismatch
    ValueError, a NaN embedding, a lost connection) is cancelled by a second
    line that reverses it - add/delete, update/update-back, add_edge/delete_edge
    - so replay still reproduces the live store and the caller still sees the
    error. Deletes cascade over edges and have no exact inverse in the journal's
    vocabulary: a delete that raises after its line leaves the journal one line
    ahead, which ``verify_journal`` reports, exactly like a crash.

    **When an ``exclusive`` block is rolled back**, lines that restore everything it
    touched are written before its lock is released.
    """

    def __init__(self, inner: MemoryStore, journal: Journal) -> None:
        self.inner = inner
        self.journal = journal
        self._block = threading.local()

    # -- mutations (journaled, write-ahead) ---------------------------------

    def add(self, record: MemoryRecord) -> MemoryRecord:
        self._remember(record.id)
        self.journal.append(_add_line(record))
        try:
            return self.inner.add(record)
        except Exception:
            # Cancel the line - unless a record with this id exists after all
            # (the add failed BECAUSE of it): deleting that one would be a
            # second bug on top of the first.
            if self.inner.get(record.id) is None:
                self.journal.append({"op": "delete", "id": record.id})
            raise

    def update(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        embedding: np.ndarray | None = None,
        metadata: dict | None = None,
    ) -> MemoryRecord | None:
        existing = self.inner.get(memory_id)
        if existing is None:
            return None
        # Record whether the caller supplied a fresh embedding. On replay we
        # must reproduce THAT choice: a content update with re_embed=False
        # (embedding is None) keeps the old embedding live, so replay must not
        # silently re-derive a different one.
        reembed = embedding is not None
        self._remember(memory_id)
        self.journal.append(
            {
                "op": "update",
                "id": memory_id,
                "content": content,
                "metadata": metadata,
                "reembed": reembed,
            }
        )
        try:
            return self.inner.update(
                memory_id, content=content, embedding=embedding, metadata=metadata
            )
        except Exception:
            self.journal.append(
                {
                    "op": "update",
                    "id": memory_id,
                    "content": existing.content,
                    "metadata": existing.metadata,
                    "reembed": reembed,
                }
            )
            raise

    def delete(self, memory_id: str) -> bool:
        if self.inner.get(memory_id) is None and self.inner.get_retired(memory_id) is None:
            return False
        self._remember(memory_id)
        self.journal.append({"op": "delete", "id": memory_id})
        return self.inner.delete(memory_id)

    @property
    def keeps_history(self) -> bool:  # type: ignore[override]
        return self.inner.keeps_history

    def retire(self, memory_id: str, *, at: float) -> bool:
        if not self.inner.keeps_history:
            return self.delete(memory_id)
        if self.inner.get(memory_id) is None:
            return False
        self._remember(memory_id)
        # A delete line with one extra field, not a new op: releases that do not
        # know the field still replay the journal, as a plain delete.
        self.journal.append({"op": "delete", "id": memory_id, "removed_at": at})
        return self.inner.retire(memory_id, at=at)

    def add_edge(self, edge: MemoryEdge) -> MemoryEdge:
        self._remember_edges(edge.id)
        self.journal.append(_edge_line(edge))
        try:
            return self.inner.add_edge(edge)
        except Exception:
            if self.inner.get_edge(edge.id) is None:
                self.journal.append({"op": "delete_edge", "id": edge.id})
            raise

    def delete_edge(self, edge_id: str) -> bool:
        if self.inner.get_edge(edge_id) is None:
            return False
        self._remember_edges(edge_id)
        self.journal.append({"op": "delete_edge", "id": edge_id})
        return self.inner.delete_edge(edge_id)

    def delete_edges_touching(self, memory_id: str) -> int:
        if not (self.inner.edges_from(memory_id) or self.inner.edges_to(memory_id)):
            return 0
        self._remember(memory_id)
        self.journal.append({"op": "delete_edges_touching", "id": memory_id})
        return self.inner.delete_edges_touching(memory_id)

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        if (
            getattr(self._block, "records", None) is not None
            # A store that does not override this keeps the writes of a failed block.
            or type(self.inner).exclusive is MemoryStore.exclusive
        ):
            with self.inner.exclusive():
                yield
            return
        self._block.records, self._block.edges = {}, {}
        try:
            with self.inner.exclusive():
                try:
                    yield
                except BaseException:
                    # Before the lock is released: another process may be waiting to
                    # write a record with the same id.
                    self._cancel_block()
                    raise
        except BaseException:
            self._cancel_block()  # does nothing unless it was the commit that failed
            raise
        finally:
            self._block.records = self._block.edges = None

    def _remember(self, memory_id: str) -> None:
        """Note a record as it was before the open ``exclusive`` block first changed it."""
        records = getattr(self._block, "records", None)
        if records is None or memory_id in records:
            return
        records[memory_id] = (self.inner.get(memory_id), self.inner.get_retired(memory_id))
        for edge in (*self.inner.edges_from(memory_id), *self.inner.edges_to(memory_id)):
            self._block.edges.setdefault(edge.id, edge)

    def _remember_edges(self, edge_id: str) -> None:
        edges = getattr(self._block, "edges", None)
        if edges is not None and edge_id not in edges:
            edges[edge_id] = self.inner.get_edge(edge_id)

    def _cancel_block(self) -> None:
        """Journal the state from before the block that is being rolled back."""
        records, edges = self._block.records, self._block.edges
        self._block.records, self._block.edges = {}, {}
        lines: list[dict[str, Any]] = []
        for memory_id, (live, retired) in records.items():
            lines.append({"op": "delete", "id": memory_id})
            if live is not None:
                lines.append(_add_line(live))
            elif retired is not None:
                metadata = dict(retired.metadata)
                at = metadata.pop(REMOVED_AT_KEY, None)
                lines.append({**_add_line(retired), "metadata": metadata})
                lines.append({"op": "delete", "id": memory_id, "removed_at": at})
        for edge_id, edge in edges.items():
            lines.append({"op": "delete_edge", "id": edge_id})
            if edge is not None:
                lines.append(_edge_line(edge))
        try:
            for line in lines:
                self.journal.append(line)
        except Exception as exc:  # must not replace the error that ended the block
            _log.warning(
                "a rolled-back change stays in the journal, so its check will fail",
                extra={"path": str(self.journal.path), "error": str(exc)},
            )

    # -- reads (pass-through) -----------------------------------------------

    def get(self, memory_id: str) -> MemoryRecord | None:
        return self.inner.get(memory_id)

    def get_retired(self, memory_id: str) -> MemoryRecord | None:
        return self.inner.get_retired(memory_id)

    def list_retired(self, **kwargs) -> list[MemoryRecord]:
        return self.inner.list_retired(**kwargs)

    def search(self, query_embedding, **kwargs):
        return self.inner.search(query_embedding, **kwargs)

    def list_by_scope(self, **kwargs):
        return self.inner.list_by_scope(**kwargs)

    def list_by_operator(self, operators, **kwargs):
        return self.inner.list_by_operator(operators, **kwargs)

    def count(self, **kwargs) -> int:
        return self.inner.count(**kwargs)

    def touch(self, memory_id: str) -> None:
        self.inner.touch(memory_id)

    def get_edge(self, edge_id: str):
        return self.inner.get_edge(edge_id)

    def edges_from(self, memory_id: str, relation: str | None = None):
        return self.inner.edges_from(memory_id, relation=relation)

    def edges_to(self, memory_id: str, relation: str | None = None):
        return self.inner.edges_to(memory_id, relation=relation)

    def close(self) -> None:
        self.inner.close()


# ---------------------------------------------------------------------------
# Snapshot, replay, verify
# ---------------------------------------------------------------------------


def snapshot_hash(memory: Any) -> str:
    """Canonical hash of the store's memory state.

    Covers content, ids, scope, timestamps, parents, operators, metadata, edges,
    and removed records kept in history. Excludes embeddings (model-version-bound floats) and access
    statistics (read-side state). Reading the store never changes its hash.
    """
    return hashlib.sha256(_dumps(_canonical_state(memory)).encode("utf-8")).hexdigest()


def _canonical_state(memory: Any) -> dict[str, Any]:
    def canonical(recs: list[MemoryRecord]) -> list[dict[str, Any]]:
        return [
            {
                "id": rec.id,
                "content": rec.content,
                "user_id": rec.user_id,
                "agent_id": rec.agent_id,
                "created_at": rec.created_at,
                "parents": list(rec.parents),
                "operator": rec.operator,
                "metadata": rec.metadata,
            }
            for rec in sorted(recs, key=lambda r: r.id)
        ]

    records = canonical(memory.store.list_by_scope())
    edges = []
    for rec in records:
        for edge in memory.store.edges_from(rec["id"]):
            edges.append(
                {
                    "id": edge.id,
                    "from_id": edge.from_id,
                    "to_id": edge.to_id,
                    "relation": edge.relation,
                    "weight": edge.weight,
                    "created_at": edge.created_at,
                    "metadata": edge.metadata,
                }
            )
    edges.sort(key=lambda e: e["id"])
    state: dict[str, Any] = {"records": records, "edges": edges}
    # Left out when empty, so hashes taken before history existed still match.
    if removed := canonical(memory.store.list_retired()):
        state["removed"] = removed
    return state


def replay_journal(
    path: str | Path,
    *,
    storage: str | Path = ":memory:",
    embedding_provider: Any = None,
    until_seq: int | None = None,
    decision_key: bytes | None = None,
) -> Any:
    """Rebuild a Memory from its journal. ``until_seq`` replays a prefix
    (rollback / branch point); pass a different ``storage`` to branch.
    ``decision_key`` is the key decision records were signed with (the journal's
    own key unless a separate one was used); the result cannot read them without."""
    from genome import Memory

    memory = Memory(
        storage=storage, embedding_provider=embedding_provider, decision_key=decision_key
    )
    for op in Journal.read(path):
        if until_seq is not None and op["seq"] > until_seq:
            break
        kind = op["op"]
        if kind == "add":
            vec = np.asarray(memory.embed.encode(op["content"]), dtype=np.float32)
            memory.store.add(
                MemoryRecord(
                    id=op["id"],
                    content=op["content"],
                    embedding=vec,
                    user_id=op["user_id"],
                    agent_id=op["agent_id"],
                    created_at=op["created_at"],
                    parents=list(op["parents"] or []),
                    operator=op["operator"],
                    metadata=op["metadata"] or {},
                )
            )
        elif kind == "update":
            content = op.get("content")
            # Re-embed only if the original update did (reembed defaults True for
            # journals written before this flag existed - their updates always
            # re-embedded, so True reproduces them).
            reembed = op.get("reembed", True)
            vec = (
                np.asarray(memory.embed.encode(content), dtype=np.float32)
                if content is not None and reembed
                else None
            )
            memory.store.update(
                op["id"], content=content, embedding=vec, metadata=op.get("metadata")
            )
        elif kind == "delete":
            if op.get("removed_at") is not None:
                memory.store.retire(op["id"], at=op["removed_at"])
            else:
                memory.store.delete(op["id"])
        elif kind == "add_edge":
            memory.store.add_edge(
                MemoryEdge(
                    id=op["id"],
                    from_id=op["from_id"],
                    to_id=op["to_id"],
                    relation=op["relation"],
                    weight=op["weight"],
                    created_at=op["created_at"],
                    metadata=op["metadata"] or {},
                )
            )
        elif kind == "delete_edge":
            memory.store.delete_edge(op["id"])
        elif kind == "delete_edges_touching":
            memory.store.delete_edges_touching(op["id"])
        elif kind is None and "line_hash" in op:
            continue  # a chain-only record with no state effect
        else:  # forward-compat: an unknown op is a hard error, not a skip
            raise ValueError(f"unknown journal op {kind!r} at seq {op['seq']}")
    return memory


_UNCHAINED = "journal predates hash chaining"


def verify_journal_integrity(
    path: str | Path,
    *,
    key: bytes | None = None,
    expect_last_hash: str | None = None,
    expect_last_seq: int | None = None,
) -> tuple[bool, str]:
    """Check the journal's own hash chain: no line EDITED, REORDERED, or removed
    from the middle.

    **What a chain cannot do alone:** it cannot detect truncation of the TAIL. Drop
    the last N lines and the surviving prefix is still perfectly self-consistent -
    there is nothing left that references what was removed. Detecting a rollback
    requires knowing where the log should end, which must come from outside the
    file: pass ``expect_last_seq``/``expect_last_hash`` from a checkpoint you store
    elsewhere (the same place you keep the HMAC key), or compare against live state
    with :func:`verify_journal`, which catches truncation because the replayed
    state no longer matches.

    This is a SEPARATE guarantee from state reproduction. Comparing replayed state
    to live state cannot detect a tampering that cancels out - deleting a record's
    add AND its later delete leaves the final state identical, so a state-only check
    reports success while two lines of the audit trail are gone. The per-line hash
    chain closes that: every line commits to its predecessor.
    """
    prev_hash = GENESIS_LINE_HASH
    expected_seq, unchained = 1, 0
    try:
        lines = Journal.read(path)
    except JournalCorruptionError as exc:
        # This function promises a verdict, not an exception: an unreadable line
        # IS a verification failure, and callers (CLI, API) must be able to
        # report it rather than crash.
        return False, str(exc)
    except OSError as exc:
        return False, f"journal could not be read: {exc}"
    for op in lines:
        if not isinstance(op, dict):
            return False, f"journal line {expected_seq} is not a journal record"
        if op.get("seq") != expected_seq:
            return False, (
                f"journal line sequence gap: expected seq {expected_seq}, found "
                f"{op.get('seq')} - a line was removed or reordered"
            )
        if "line_hash" not in op:
            # Written before chaining existed. Only the start of a file can be, and
            # never with a key: otherwise taking the hash off one line would excuse
            # every line after it from being checked.
            if key is not None or prev_hash != GENESIS_LINE_HASH:
                return False, (
                    f"journal line {expected_seq} has no hash, so it cannot be verified: "
                    "the hash was removed, or the line was written without the journal's key"
                )
            unchained = expected_seq
            expected_seq += 1
            continue
        recomputed = _line_hash(op, prev_hash, key)
        if not hmac.compare_digest(recomputed.encode(), str(op["line_hash"]).encode()):
            return False, (
                f"journal line {op['seq']} fails its hash: the line was edited, the "
                "line before it was removed, or the wrong key was supplied"
            )
        prev_hash = op["line_hash"]
        expected_seq += 1

    last_seq = expected_seq - 1
    # Tail-truncation check, only possible against an out-of-band checkpoint.
    if expect_last_seq is not None and last_seq != expect_last_seq:
        return False, (
            f"journal ends at seq {last_seq} but the checkpoint says {expect_last_seq}: "
            f"{expect_last_seq - last_seq} line(s) were truncated from the end"
        )
    if expect_last_hash is not None and not hmac.compare_digest(
        prev_hash, expect_last_hash
    ):
        return False, (
            "journal's final line hash does not match the checkpoint: the tail was "
            "truncated or rewritten"
        )
    if last_seq == 0 and expect_last_seq is None and expect_last_hash is None:
        # Zero lines and no checkpoint to compare against: a journal that was never
        # written and one truncated to nothing are the same file. Saying "intact"
        # would certify the erased case, so say what is actually true instead.
        return False, (
            "journal is empty and no checkpoint was supplied, so a journal that was "
            "never written cannot be told apart from one truncated to nothing. Pass "
            "expect_last_seq/expect_last_hash from a checkpoint stored elsewhere, or "
            "use verify_journal() to compare the replay against live state."
        )
    if unchained:
        return True, (
            f"{_UNCHAINED} (no line_hash up to seq {unchained}); "
            "integrity of line ordering cannot be proven for this file"
        )
    return True, f"journal intact: {last_seq} line(s) chained"


def verify_journal(path: str | Path, memory: Any, *, key: bytes | None = None) -> bool:
    """Prove the live store matches its own history.

    Two independent checks, both required:
      1. the journal's own hash chain is unbroken (no line removed/edited/reordered);
      2. replaying it reproduces the live store's canonical state hash.

    Supply the same ``key`` the journal was written with. Verifying a keyed journal
    without the key fails - it does not silently fall back to an unkeyed check.
    """
    intact, _reason = verify_journal_integrity(path, key=key)
    if not intact:
        return False
    return _comparable(_replayed_state(path)) == _comparable(_canonical_state(memory))


class _NoEmbeddings:
    """Stands in for a model where only state that excludes embeddings is compared."""

    dim = 1
    model_name = "none"

    def encode(self, text: str) -> np.ndarray:
        return np.ones(1, dtype=np.float32)


def _comparable(value: Any) -> str:
    """Canonical text in which numbers compare by value: Postgres returns 1e20 as an int."""
    def by_value(item: Any) -> Any:
        if isinstance(item, dict):
            return {k: by_value(v) for k, v in item.items()}
        if isinstance(item, list):
            return [by_value(v) for v in item]
        return int(item) if isinstance(item, float) and item.is_integer() else item

    return _dumps(by_value(value))


def _replayed_state(path: Path | str) -> dict[str, Any]:
    replayed = replay_journal(path, embedding_provider=_NoEmbeddings())
    try:
        return _canonical_state(replayed)
    finally:
        replayed.close()



def verify_journal_checkpoint(
    path: str | Path,
    checkpoint: JournalCheckpoint,
    *,
    key: bytes | None = None,
) -> tuple[bool, str]:
    """Verify the journal's hash chain AND that ``checkpoint`` is still in its history.

    Unlike ``verify_journal_integrity(..., expect_last_seq=..., expect_last_hash=...)``,
    this allows later lines to have been appended after ``checkpoint.seq``. It fails
    when the journal has been truncated or rolled back past ``checkpoint.seq``, or when
    line ``checkpoint.seq`` has a different ``line_hash``.
    """
    intact, detail = verify_journal_integrity(path, key=key)
    if not intact:
        return False, detail
    lines = Journal.read(path)
    return _checkpoint_in_lines(lines, checkpoint)


def _checkpoint_in_lines(
    lines: list[dict[str, Any]], checkpoint: JournalCheckpoint
) -> tuple[bool, str]:
    last_seq = int(lines[-1]["seq"]) if lines else 0
    if last_seq < checkpoint.seq:
        return False, (
            f"journal ends at seq {last_seq} but external checkpoint requires at least "
            f"seq {checkpoint.seq}: tail was truncated or rolled back"
        )
    entry = lines[checkpoint.seq - 1] if checkpoint.seq <= len(lines) else None
    if entry is None or entry.get("seq") != checkpoint.seq:
        return False, (
            f"journal does not contain seq {checkpoint.seq} required by external checkpoint"
        )
    actual_hash = entry.get("line_hash")
    if not isinstance(actual_hash, str) or not hmac.compare_digest(
        actual_hash, checkpoint.line_hash
    ):
        return False, (
            f"journal line at seq {checkpoint.seq} does not match external checkpoint hash: "
            "the journal was rolled back or rewritten"
        )
    return True, f"external checkpoint at seq {checkpoint.seq} is present in journal history"


def _check_external_checkpoint(
    journal: Journal, *, lines: list[dict[str, Any]] | None = None
) -> tuple[str, str | None]:
    """Evaluate the configured external checkpoint store against ``journal``.

    Returns ``(checkpoint_status, detail)`` where ``checkpoint_status`` is one of
    ``"not_configured"``, ``"verified"``, ``"missing"``, ``"mismatch"``, or
    ``"unreachable"``.
    """
    store = getattr(journal, "_checkpoint", None)
    if store is None:
        return "not_configured", None
    try:
        cp = store.load()
    except Exception as exc:
        return "unreachable", f"external checkpoint could not be read: {exc}"
    if cp is None:
        return (
            "missing",
            "external checkpoint is configured but no checkpoint is present",
        )
    if (
        not isinstance(cp, JournalCheckpoint)
        or not isinstance(cp.seq, int)
        or isinstance(cp.seq, bool)
        or cp.seq < 1
        or not isinstance(cp.line_hash, str)
        or not cp.line_hash
    ):
        return "unreachable", "external checkpoint returned an invalid checkpoint record"
    if lines is None:
        try:
            lines = Journal.read(journal.path)
        except Exception as exc:
            return "mismatch", f"journal could not be read for checkpoint check: {exc}"
    ok, detail = _checkpoint_in_lines(lines, cp)
    return ("verified", None) if ok else ("mismatch", detail)


@dataclass(frozen=True)
class JournalCheck:
    """The result of ``Memory.verify_journal``.

    ``status`` is one of:

    - ``verified``: the journal is unbroken and replaying it gives the stored records.
    - ``failed``: the journal was altered, or the stored records do not match it.
    - ``inconclusive``: no answer either way: the journal is still empty, its oldest
      lines were written before lines were chained, or the store was being written to
      during every attempt.
    - ``not_configured``: this ``Memory`` has no journal.

    The counts cover the whole store, every tenant included.
    """

    status: str
    detail: str
    missing: int = 0
    """Journaled records that are not in the store."""
    changed: int = 0
    """Stored records that differ from what was journaled."""
    unexpected: int = 0
    """Stored records the journal never saw."""
    checkpoint_status: str = "not_configured"
    """External checkpoint status: not_configured, verified, missing, mismatch, unreachable, or unverified."""


_CHECK_ATTEMPTS = 4
_CHECK_PAUSE_SECONDS = 0.2


def check_journal(memory: Any) -> tuple[JournalCheck, list[tuple[str, dict[str, Any]]]]:
    """Compare a store with its journal, and list the records that differ.

    Each difference is ``missing``, ``changed`` or ``unexpected``, with the record as
    journaled, or as stored when the journal has none.
    """
    journal = getattr(memory.store, "journal", None)
    if journal is None:
        return JournalCheck("not_configured", "no journal is configured"), []
    has_checkpoint = getattr(journal, "_checkpoint", None) is not None
    unverified_cp = "unverified" if has_checkpoint else "not_configured"
    if _last_line(journal.path) is None:
        if has_checkpoint:
            cp_status, cp_detail = _check_external_checkpoint(journal, lines=[])
            if cp_status in ("mismatch", "unreachable"):
                return JournalCheck("failed", cp_detail or "external checkpoint failed", checkpoint_status=cp_status), []
            if memory.store.count() == 0:
                return JournalCheck(
                    "inconclusive",
                    "the journal and the store are empty; no external checkpoint is present",
                    checkpoint_status=cp_status,
                ), []
            return JournalCheck(
                "failed",
                "the journal is empty, but the store is not",
                checkpoint_status=cp_status,
            ), []
        if memory.store.count() == 0:
            return JournalCheck("inconclusive", "the journal and the store are empty"), []
        return JournalCheck(
            "failed", "the journal is empty, but the store is not"
        ), []
    # A line is journaled just before its record is stored, so a mismatch can be a
    # write in progress. Only one that is still there once open transactions have ended,
    # and without new lines, is real.
    last_seq = None
    for attempt in range(_CHECK_ATTEMPTS):
        if attempt:
            try:
                with memory.store.exclusive():
                    pass
            except sqlite3.OperationalError:
                break  # still locked after the store's own timeout
            time.sleep(_CHECK_PAUSE_SECONDS)
        seq = _last_seq_in_file(journal.path)
        intact, detail = verify_journal_integrity(journal.path, key=journal._key)
        if not intact:
            return JournalCheck(
                "failed",
                detail.replace(str(journal.path), "file"),
                checkpoint_status=unverified_cp,
            ), []
        try:
            journaled = _replayed_state(journal.path)
        except Exception as exc:  # the file can hold anything; the answer is the same
            return JournalCheck(
                "failed",
                f"the journal could not be replayed ({type(exc).__name__})",
                checkpoint_status=unverified_cp,
            ), []
        stored = _canonical_state(memory)
        if _comparable(journaled) == _comparable(stored):
            if detail.startswith(_UNCHAINED):
                return JournalCheck(
                    "inconclusive",
                    f"{detail}; the store matches it",
                    checkpoint_status=unverified_cp,
                ), []
            if has_checkpoint:
                cp_status, cp_detail = _check_external_checkpoint(journal)
                if cp_status != "verified":
                    return JournalCheck(
                        "failed",
                        cp_detail or f"external checkpoint check failed ({cp_status})",
                        checkpoint_status=cp_status,
                    ), []
                return JournalCheck(
                    "verified",
                    f"{detail}; the store matches it; external checkpoint verified",
                    checkpoint_status="verified",
                ), []
            return JournalCheck("verified", f"{detail}; the store matches it"), []
        if seq == last_seq == _last_seq_in_file(journal.path):
            check_out, diffs = _mismatch(journaled, stored)
            if has_checkpoint:
                check_out = JournalCheck(
                    check_out.status,
                    check_out.detail,
                    missing=check_out.missing,
                    changed=check_out.changed,
                    unexpected=check_out.unexpected,
                    checkpoint_status=unverified_cp,
                )
            return check_out, diffs
        last_seq = seq
    return JournalCheck(
        "inconclusive",
        "the store was being written to while it was checked; try again",
        checkpoint_status=unverified_cp,
    ), []


def _mismatch(
    journaled: dict[str, Any], stored: dict[str, Any]
) -> tuple[JournalCheck, list[tuple[str, dict[str, Any]]]]:
    then = {rec["id"]: rec for rec in journaled["records"]}
    now = {rec["id"]: rec for rec in stored["records"]}
    differences = [
        *(("missing", rec) for rec_id, rec in then.items() if rec_id not in now),
        *(("changed", rec) for rec_id, rec in then.items()
          if rec_id in now and _comparable(now[rec_id]) != _comparable(rec)),
        *(("unexpected", rec) for rec_id, rec in now.items() if rec_id not in then),
    ]
    counts = {
        kind: sum(found == kind for found, _ in differences)
        for kind in ("missing", "changed", "unexpected")
    }
    detail = (
        "the stored records do not match the journal: they were changed outside GENOME, or "
        "a crash cut a write short"
    )
    if not differences:
        detail = "links between records, or the history of removed ones, do not match the journal"
    elif counts["unexpected"] == len(differences):
        detail = (
            "the store has records the journal never saw: it was written to without the "
            "journal, or the journal was started later"
        )
    return JournalCheck("failed", detail, **counts), differences


def journal_from_env() -> dict[str, Any]:
    """``Memory`` arguments from GENOME_JOURNAL, GENOME_JOURNAL_KEY, and GENOME_JOURNAL_CHECKPOINT."""
    path = os.environ.get("GENOME_JOURNAL")
    key = os.environ.get("GENOME_JOURNAL_KEY")
    checkpoint = os.environ.get("GENOME_JOURNAL_CHECKPOINT")
    if not path:
        if key:
            raise ConfigError(
                "GENOME_JOURNAL_KEY is set but GENOME_JOURNAL is not",
                hint="Set GENOME_JOURNAL to the journal file's path.",
            )
        if checkpoint:
            raise ConfigError(
                "GENOME_JOURNAL_CHECKPOINT is set but GENOME_JOURNAL is not",
                hint="Set GENOME_JOURNAL to the journal file's path.",
            )
        return {}
    out: dict[str, Any] = {
        "journal": str(Path(path).expanduser()),
        "journal_key": os.fsencode(key) if key else None,
    }
    if checkpoint:
        out["journal_checkpoint"] = str(Path(checkpoint).expanduser())
    return out
