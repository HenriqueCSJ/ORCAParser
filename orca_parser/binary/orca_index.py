"""Opt-in persistent summary index for completed archives. No pickle or array cache."""

from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import sqlite3
import threading
from .orca_io import stable_open, staged
from .orca_core import __version__

_APP = 0x4F524333
_SCHEMA = 1
_MAX = 32 * 1024 * 1024


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _create(path):
    try:
        with staged(path) as temp:
            with closing(sqlite3.connect(temp, timeout=15)) as db:
                db.execute(f"PRAGMA application_id={_APP}")
                db.execute(f"PRAGMA user_version={_SCHEMA}")
                db.execute(
                    "CREATE TABLE summaries (k TEXT PRIMARY KEY, stamp TEXT NOT NULL, payload TEXT NOT NULL) WITHOUT ROWID"
                )
                db.commit()
    except FileExistsError:
        # Concurrent initialisation. The winner published a complete database.
        if not path.is_file():
            raise


class SummaryIndex:
    """Share a local SQLite summary cache between threads and independent runs.

    Pass a trusted, writable .sqlite, .sqlite3 or .db path distinct from
    the data files. Unrelated databases raise ValueError. Keys combine the
    reader version, ordered absolute paths and options. Hits require all
    file identities to match. Use ``refresh=True`` to bypass existing results.

    Only JSON summaries belong here. Use a context manager to flush buffered
    updates on success and discard pending updates on failure. Automatic
    intermediate commits remain durable.
    """

    def __init__(self, path, *, refresh=False):
        self.path = Path(path).absolute()
        if not self.path.name.endswith((".sqlite", ".sqlite3", ".db")):
            raise ValueError("use a local .sqlite, .sqlite3 or .db path")
        if not os.path.lexists(self.path):
            _create(self.path)
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError("expected regular local index")
        self.refresh = refresh
        self._sql_json = True
        self.hits = self.misses = self.skipped = 0
        self.lock = threading.Lock()
        self.buffer = {}
        self.used = 0
        self.db = sqlite3.connect(
            self.path.as_uri() + "?mode=rw", uri=True, timeout=15, check_same_thread=False
        )
        try:
            self.db.execute("PRAGMA trusted_schema=OFF")
            if (
                self.db.execute("PRAGMA application_id").fetchone()[0] != _APP
                or self.db.execute("PRAGMA user_version").fetchone()[0] != _SCHEMA
            ):
                raise ValueError("unrelated or unsupported index, choose a new .sqlite file")
            self.db.execute("SELECT k,stamp,payload FROM summaries LIMIT 0")
        except BaseException:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close(commit=exc[0] is None)

    def _flush(self):
        if not self.buffer:
            return
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO summaries VALUES (?,?,?)",
                ((k, s, x) for k, (s, x) in self.buffer.items()),
            )
        self.buffer.clear()
        self.used = 0

    def close(self, commit=True):
        """Close SQLite, flushing pending rows unless ``commit=False``.

        Call after all reader threads finish. Discarding the buffer cannot
        undo rows previously committed by an automatic flush.
        """
        with self.lock:
            try:
                if commit:
                    self._flush()
            finally:
                self.buffer.clear()
                self.db.close()

    def stats(self):
        """Return hit, miss and oversized-result skip counts for this instance."""
        with self.lock:
            return dict(hits=self.hits, misses=self.misses, skipped=self.skipped)

    def file_hits(self, paths, options):
        """Return cached single-file summaries keyed by zero-based request position.

        Probe at most 64 paths per query. Only persisted summaries up to 128 KiB
        are candidates. Missing, modified or buffered entries take the normal
        reader path. File validation runs outside the SQL lock.
        """
        if self.refresh or not paths:
            return {}
        if len(paths) > 64:
            raise ValueError("maximum probe window is 64 files")
        absolute = [Path(p).absolute() for p in paths]
        keys = [_encode([__version__, [str(p)], options]) for p in absolute]
        query = (
            "SELECT k,stamp,payload FROM summaries WHERE k IN ("
            + ",".join("?" for _ in keys)
            + ") AND length(CAST(payload AS BLOB))<=131072"
        )
        with self.lock:
            rows = {k: (s, p) for k, s, p in self.db.execute(query, keys) if k not in self.buffer}
        if not rows:
            return {}
        out = {}
        for i, (key, path) in enumerate(zip(keys, absolute)):
            record = rows.get(key)
            if record is None:
                continue
            if path == self.path:
                raise ValueError("index needs distinct data sources")
            with stable_open(path) as (_, stamp, _check):
                if _encode([stamp]) == record[0]:
                    out[i] = json.loads(record[1])
        with self.lock:
            self.hits += len(out)
        return out

    def get(self, paths, options, compute, *, superset=None, select=None, jsonl=False):
        """Return a checked summary or call ``compute()`` outside the SQL lock.

        Provide every input path and JSON-compatible options that affect the
        result. The callback should return JSON-compatible data. A changed
        input during computation raises ChangedInput. Results above 32 MiB
        are returned without caching.

        A matching ``superset`` key may supply the result via ``select(value)``.
        For CLI batches, ``jsonl=True`` permits an exact persisted array hit to
        return a one-element tuple of encoded JSON Lines when SQLite supports it.
        """
        paths = [Path(p).absolute() for p in paths]
        if not paths or any(p == self.path for p in paths):
            raise ValueError("index needs distinct data sources")
        key = _encode([__version__, list(map(str, paths)), options])

        def snapshot():
            with ExitStack() as stack:
                return _encode([stack.enter_context(stable_open(p))[1] for p in paths])

        stamp = snapshot()
        with self.lock:
            if not self.refresh:
                candidates = [(key, None)]
                if superset is not None:
                    candidates.append((_encode([__version__, list(map(str, paths)), superset]), select))
                for k, select_rows in candidates:
                    cached = self.buffer.get(k)
                    if cached and cached[0] == stamp:
                        value = json.loads(cached[1])
                    else:
                        if jsonl and select_rows is None and self._sql_json:
                            # Only the exact CLI states/matrices response, previously
                            # verified by this version, is eligible for bulk replay.
                            # json_each preserves object fields and numeric tokens,
                            # including long floating-point values. Never split raw
                            # JSON on a delimiter that might appear inside a path.
                            try:
                                packet = self.db.execute(
                                    "SELECT group_concat(value,char(10)) FROM ("
                                    "SELECT value FROM json_each((SELECT payload FROM summaries "
                                    "WHERE k=? AND stamp=? AND length(payload)<=?)) ORDER BY key)",
                                    (k, stamp, _MAX),
                                ).fetchone()[0]
                            except sqlite3.OperationalError as e:
                                if "no such table: json_each" not in str(e):
                                    raise
                                self._sql_json = False
                            else:
                                if packet is not None:
                                    self.hits += 1
                                    return ((packet + "\n").encode("utf8"),)
                        row = self.db.execute(
                            "SELECT payload FROM summaries WHERE k=? AND stamp=? AND length(payload)<=?",
                            (k, stamp, _MAX),
                        ).fetchone()
                        if row is None:
                            continue
                        value = json.loads(row[0])
                    self.hits += 1
                    return value if select_rows is None else select_rows(value)
            self.misses += 1
        value = compute()
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        from .orca_io import ChangedInput

        if snapshot() != stamp:
            raise ChangedInput("source changed during summary generation")
        with self.lock:
            if len(payload.encode("utf8")) > _MAX:
                self.skipped += 1
            else:
                self.buffer[key] = (stamp, payload)
                self.used += len(payload)
                if len(self.buffer) >= 64 or self.used >= 4 * 1024 * 1024:
                    self._flush()
        return value
