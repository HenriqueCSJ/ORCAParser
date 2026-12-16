"""Share immutable calculations already owned by open Workbench results.

Completed values are weakly indexed: this cache retains no extra scientific
payload after its jobs are released. Persistence/session recovery is a separate
layer. In-flight work and derived source views have independent short locks.
"""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from pathlib import Path
import struct
import threading
from typing import Any, Callable
import weakref

from orca_parser.source_inputs import InputRecord, SourceChangedError, SourceInputs, fingerprint_file, inputs_match

CACHE_SCHEMA = "orca-workbench/parsed-calculation.v1"


class _Identity:
    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return id(self.value)

    def __eq__(self, other):
        return isinstance(other, _Identity) and self.value is other.value


def _freeze(value: Any, ancestors: set[int] | None = None):
    """Keep option types, order and IEEE values; unsupported options bypass reuse."""
    kind = type(value)
    if kind in (str, bytes, int, bool, type(None)):
        return kind, value
    if kind is float:
        return float, struct.pack("!d", value)
    if kind not in (dict, list, tuple):
        raise TypeError("This option type has no cache contract.")
    ancestors = set() if ancestors is None else ancestors
    if id(value) in ancestors:
        raise TypeError("Cyclic options have no cache contract.")
    ancestors.add(id(value))
    try:
        if kind is dict:
            return dict, tuple((_freeze(k, ancestors), _freeze(v, ancestors)) for k, v in value.items())
        return kind, tuple(_freeze(v, ancestors) for v in value)
    finally:
        ancestors.remove(id(value))


def _thaw(value):
    kind, data = value
    if kind is float:
        return struct.unpack("!d", data)[0]
    if kind is dict:
        return {_thaw(k): _thaw(v) for k, v in data}
    if kind in (list, tuple):
        return kind(_thaw(v) for v in data)
    return data


def snapshot_options(options):
    """Snapshot value-based options; preserve opaque legacy object identities."""
    values = dict(options or {})
    try:
        return _thaw(_freeze(values))
    except (TypeError, RuntimeError):
        return values


@dataclass(frozen=True)
class CacheContext:
    key: tuple
    frozen_options: tuple
    working_directory: Path

    @property
    def options(self):
        return _thaw(self.frozen_options)


def cache_context(path, parser_type, plugins, options, families=(), registry_revision=()):
    """All active plugins must explicitly declare deterministic input ownership."""
    if any(plugin.cache_version is None for plugin in (*plugins, *families)):
        return None
    try:
        frozen = _freeze(dict(options or {}))
    except (TypeError, RuntimeError):
        return None
    working_directory = Path.cwd()
    key = (CACHE_SCHEMA, str(working_directory), str(Path(path)), _Identity(parser_type),
           tuple((_Identity(plugin), plugin.cache_version) for plugin in plugins),
           tuple((_Identity(family), family.cache_version) for family in families), registry_revision, frozen)
    return CacheContext(key, frozen, working_directory)


class SharedResultViews:
    """One owner per immutable calculation; a failed view can be retried."""
    def __init__(self):
        self._lock = threading.Lock()
        self._views: dict[str, Future] = {}

    def get(self, key: str, build: Callable[[], Any]):
        with self._lock:
            pending = self._views.get(key)
            owner = pending is None
            if owner:
                pending = Future()
                self._views[key] = pending
        if not owner:
            return pending.result()
        try:
            value = build()
        except BaseException as exc:
            with self._lock:
                if self._views.get(key) is pending:
                    del self._views[key]
            pending.set_exception(exc)
            raise
        pending.set_result(value)
        return value


@dataclass(frozen=True, eq=False)
class CanonicalCalculation:
    data: dict[str, Any]
    summary: Any
    warnings: tuple[str, ...]
    provenance_text: str
    inputs: tuple[InputRecord, ...] = ()
    reusable: bool = True
    views: SharedResultViews = field(default_factory=SharedResultViews, compare=False, repr=False)


class ResultCache:
    """Deduplicate extraction without retaining another copy of open results.

    Every request hashes actual primary bytes, even when size/mtime are unchanged.
    Recorded companions are revalidated before reuse and after a shared build.
    Job/export wrappers never enter this index. Future file workers must keep
    this owner in the parent rather than creating one independent cache per job.
    """
    def __init__(self):
        self._lock = threading.RLock()
        self._ready: dict[tuple, dict[tuple[InputRecord, ...], weakref.ReferenceType[CanonicalCalculation]]] = {}
        self._pending: dict[tuple, Future] = {}
        self._locations = weakref.WeakKeyDictionary()
        self._stored = {}
        self._counts = {"builds": 0, "hits": 0, "waits": 0, "invalidations": 0, "disk_hits": 0}

    def info(self):
        with self._lock:
            return {**self._counts, "resident_calculations": sum(len(bucket) for bucket in self._ready.values()),
                    "in_flight": len(self._pending), "stored_versions": sum(len(rows) for rows in self._stored.values())}

    def remember_snapshot(self, value, archive, reference):
        """Session-only identity: reuse an evicted value after fresh input checks.

        Runtime plugin identities stay in this process. This does not implement
        portable cache keys or recovery of a session after restarting Python.
        """
        with self._lock:
            for key in self._locations.get(value, ()):
                if value.reusable:
                    self._stored.setdefault(key, {})[value.inputs] = (archive, reference)

    def _retain_weakly(self, key, value):
        cache = weakref.ref(self)

        def released(reference):
            owner = cache()
            if owner is not None:
                with owner._lock:
                    bucket = owner._ready.get(key)
                    if bucket is not None and bucket.get(value_inputs) is reference:
                        del bucket[value_inputs]
                        if not bucket:
                            del owner._ready[key]

        value_inputs = value.inputs
        self._ready.setdefault(key, {})[value_inputs] = weakref.ref(value, released)
        self._locations.setdefault(value, set()).add(key)

    def acquire(self, context: CacheContext, path, build: Callable[[SourceInputs], CanonicalCalculation], notify):
        path = Path(path)
        primary = fingerprint_file(path if path.is_absolute() else context.working_directory / path)
        key = context.key, primary
        while True:
            with self._lock:
                references = tuple(self._ready.get(key, {}).values())
                ready = [value for reference in reversed(references) if (value := reference()) is not None]
                pending = self._pending.get(key)
                stored = tuple(self._stored.get(key, {}).items())
            for candidate in ready:
                if inputs_match(candidate.inputs):
                    with self._lock:
                        self._counts["hits"] += 1
                    notify("reusing", "Using calculation data already opened")
                    return candidate
            for records, (archive, reference) in reversed(stored):
                if inputs_match(records):
                    # Disk I/O and dependency checks never hold the cache lock.
                    # Archive load deduplication retains one restored owner.
                    value = archive.get(reference)
                    if not inputs_match(value.inputs):
                        raise SourceChangedError("Output or companion files changed while restoring. Open them again when writing has finished.")
                    with self._lock:
                        self._retain_weakly(key, value)
                        self._counts["hits"] += 1
                        self._counts["disk_hits"] += 1
                    notify("reusing", "Restoring calculation data already opened")
                    return value
            if pending is None:
                with self._lock:
                    # Another opener may have published a matching version
                    # while these file checks ran. Recheck before building.
                    current = tuple(self._ready.get(key, {}).values())
                    if (self._pending.get(key) is not None or len(current) != len(references)
                            or any(a is not b for a, b in zip(current, references))):
                        continue
                    pending = Future()
                    self._pending[key] = pending
                    self._counts["builds"] += 1
                    self._counts["invalidations"] += bool(ready)
                    owner = True
            else:
                owner = False
            if not owner:
                with self._lock:
                    self._counts["waits"] += 1
                notify("sharing", "Waiting for the same calculation already being opened")
                value = pending.result()
                if not inputs_match(value.inputs):
                    raise SourceChangedError("Output or companion files changed while waiting. Open them again when writing has finished.")
                return value
            source = SourceInputs(primary, working_directory=context.working_directory)
            try:
                value = build(source)
                records = source.dependencies()
                source.release_buffers()
                if source.changed or not inputs_match(records):
                    raise SourceChangedError("Output or companion files changed while parsing. Open them again when writing has finished.")
                value = replace(value, inputs=records, reusable=source.cacheable)
                with self._lock:
                    if value.reusable:
                        existing = self._ready.get(key, {}).get(records)
                        existing = existing() if existing else None
                        if existing is not None:
                            value = existing
                        else:
                            self._retain_weakly(key, value)
                    del self._pending[key]
            except BaseException as exc:
                with self._lock:
                    if self._pending.get(key) is pending:
                        del self._pending[key]
                pending.set_exception(exc)
                raise
            finally:
                source.release_buffers()
            pending.set_result(value)
            return value
