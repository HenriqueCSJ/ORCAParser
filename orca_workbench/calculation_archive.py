"""Private lossless calculation snapshots and bounded in-memory residency.

This layer stores values, never runs parser/scientific code. Current-source
validation belongs to the live result cache; historical snapshots remain readable
when their original source changes. Only primitive graphs are written; private
reads authenticate bytes before reconstruction and reject class resolution.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import hmac
import os
from pathlib import Path
import pickle
import re
import secrets
import sqlite3
import sys
import threading
from time import time
from uuid import uuid4
import weakref

from orca_parser.source_inputs import InputRecord
from .result_cache import CanonicalCalculation

SCHEMA = "orca-workbench/calculation-snapshot.v1"
MAGIC = b"ORCAWB-SNAPSHOT\x00\x01"
HEADER_BYTES = len(MAGIC) + hashlib.sha256().digest_size
_ID = re.compile(r"^[0-9a-f]{32}$")
_ATOMS = {str, bytes, int, float, bool, type(None)}


class SnapshotError(RuntimeError):
    pass


class UnsupportedSnapshot(TypeError):
    pass


@dataclass(frozen=True)
class SnapshotRef:
    identifier: str
    blob_bytes: int
    estimated_resident_bytes: int
    created_at: float


def primitive_graph_bytes(root):
    """Conservative Python value weight without a set of every numeric cell.

    Container aliases/cycles are visited once. Atomic aliases can be overcounted;
    this is a residency weight, not RSS, allocator or whole-application memory.
    """
    seen, stack, total = set(), [root], 0
    while stack:
        value = stack.pop()
        kind = type(value)
        if kind in _ATOMS:
            total += sys.getsizeof(value)
        elif kind in (dict, list, tuple):
            if id(value) in seen:
                continue
            seen.add(id(value))
            total += sys.getsizeof(value)
            if kind is dict:
                stack.extend(value.keys())
                stack.extend(value.values())
            else:
                stack.extend(value)
        else:
            raise UnsupportedSnapshot(f"Snapshot data requires a declared codec for {kind.__module__}.{kind.__qualname__}.")
    return total


class _PrimitivePickler(pickle.Pickler):
    def reducer_override(self, value):
        # Exact primitive types use pickle's built-in paths. A concurrent
        # insertion of a custom object cannot invoke its __reduce__ hook.
        raise UnsupportedSnapshot(f"Unsupported snapshot object: {type(value).__qualname__}")


class _PrimitiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise SnapshotError("Snapshot contains an unsupported executable object.")


class _AuthenticatedStream:
    def __init__(self, stream, key):
        self.stream = stream
        self.auth = hmac.new(key, MAGIC, hashlib.sha256)
        self.count = 0

    def write(self, data):
        written = self.stream.write(data)
        if written != len(data):
            raise OSError("Incomplete snapshot write.")
        self.auth.update(data)
        self.count += written
        return written

    def read(self, size=-1):
        data = self.stream.read(size)
        self.auth.update(data)
        self.count += len(data)
        return data

    def readline(self, size=-1):
        data = self.stream.readline(size)
        self.auth.update(data)
        self.count += len(data)
        return data

    def readinto(self, buffer):
        size = self.stream.readinto(buffer)
        if size:
            self.auth.update(memoryview(buffer)[:size])
            self.count += size
        return size


class CalculationArchive:
    """Persist each canonical object once; share/deduplicate restored owners.

    Completed disk values are immutable. Unpinned strong residency is LRU-bounded
    by estimated Python value bytes. Active leases may exceed that cache budget;
    callers must hold a lease while using data detached from its canonical owner.
    No disk deletion or automatic source reprocessing occurs here.
    """
    def __init__(self, root, *, resident_budget_bytes=256 * 1024**2):
        if resident_budget_bytes < 0:
            raise ValueError("The residency budget cannot be negative.")
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.root = root.resolve()
        self.objects = self.root / "objects"
        self.objects.mkdir(exist_ok=True)
        if self.objects.resolve().parent != self.root:
            raise SnapshotError("Snapshot storage must stay inside its archive directory.")
        self.objects = self.objects.resolve()
        self.budget = resident_budget_bytes
        self._lock = threading.RLock()
        self._db_lock = threading.RLock()
        self._closed = False
        self._operations = 0
        self._db_closed = False
        self._strong = OrderedDict()
        self._weights = {}
        self._weak = {}
        self._pins = {}
        self._retired = []
        self._retiring_bytes = 0
        self._by_value = weakref.WeakKeyDictionary()
        self._saving = weakref.WeakKeyDictionary()
        self._loading = {}
        self._counts = dict(writes=0, loads=0, hits=0, waits=0, evictions=0)
        self._db = sqlite3.connect(self.root / "catalog.sqlite3", timeout=5, check_same_thread=False, isolation_level=None)
        try:
            # SQLite serializes constructors too, including creation of the key.
            self._db.execute("BEGIN IMMEDIATE")
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            application = self._db.execute("PRAGMA application_id").fetchone()[0]
            tables = self._db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
            if version == 0 and tables:
                raise SnapshotError("This directory contains an unrelated database.")
            if version not in (0, 1):
                raise SnapshotError("Unsupported calculation archive version.")
            if version == 1 and (application != 0x4F574243 or set(tables) != {("snapshots",)}):
                raise SnapshotError("This directory does not contain a calculation archive.")
            self._db.execute("CREATE TABLE IF NOT EXISTS snapshots (id TEXT PRIMARY KEY, blob_bytes INTEGER NOT NULL, resident_bytes INTEGER NOT NULL, created_at REAL NOT NULL)")
            count = self._db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
            key_path = self.root / ".snapshot-key"
            if not key_path.exists():
                if count:
                    raise SnapshotError("Archive integrity key is missing; existing snapshots were preserved.")
                descriptor = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(secrets.token_bytes(32))
                    stream.flush()
                    os.fsync(stream.fileno())
            self._key = key_path.read_bytes()
            if len(self._key) != 32:
                raise SnapshotError("Archive integrity key is incomplete; existing files were preserved.")
            self._db.execute("PRAGMA user_version=1")
            self._db.execute("PRAGMA application_id=1331118659")
            self._db.execute("COMMIT")
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._snapshot_count = count
        except BaseException:
            self._db.rollback()
            self._db.close()
            raise

    @contextmanager
    def _operation(self):
        with self._lock:
            if self._closed:
                raise SnapshotError("Calculation archive is closed.")
            self._operations += 1
        try:
            yield
        finally:
            with self._lock:
                self._operations -= 1
                close_db = self._closed and not self._operations and not self._db_closed
                if close_db:
                    self._db_closed = True
            if close_db:
                with self._db_lock:
                    self._db.close()
            self._drain_retired()

    def info(self):
        with self._lock:
            result = {**self._counts, "closed": self._closed, "operations": self._operations,
                "snapshots": self._snapshot_count, "resident_calculations": len(self._strong),
                "estimated_resident_bytes": sum(self._weights[key] for key in self._strong),
                "active_leases": sum(self._pins.values()), "pending_loads": len(self._loading),
                "pending_writes": len(self._saving), "retiring_bytes": self._retiring_bytes,
                "weak_owners": len(self._weak)}
        if not result["closed"]:
            try:
                with self._operation(), self._db_lock:
                    result["snapshots"] = self._db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
            except SnapshotError:
                pass  # A concurrent close preserves the last known counters.
        return result

    def _trim(self, target=None):
        target = (0 if self._closed else self.budget) if target is None else target
        total = sum(self._weights[key] for key in self._strong)
        for key in tuple(self._strong):
            if total <= target:
                break
            if self._pins.get(key):
                continue
            weight = self._weights[key]
            value = self._strong.pop(key)
            self._retired.append((key, weight, value))
            self._retiring_bytes += weight
            total -= weight
            self._counts["evictions"] += 1

    def clear_unpinned(self):
        with self._lock:
            self._trim(0)
        self._drain_retired()

    def _drain_retired(self):
        with self._lock:
            retired, self._retired = self._retired, []
            weight = sum(row[1] for row in retired)
        # Large value/view destruction must not hold the metadata lock.
        retired.clear()
        with self._lock:
            self._retiring_bytes -= weight

    def _retain(self, reference, value, pinned=False):
        key = reference.identifier
        previous = self._weak.get(key)
        if previous is None or previous() is not value:
            owner_ref = weakref.ref(self)
            def released(reference):
                owner = owner_ref()
                if owner is not None:
                    with owner._lock:
                        if owner._weak.get(key) is reference:
                            owner._weak.pop(key, None)
                            if key not in owner._strong:
                                owner._weights.pop(key, None)
            self._weak[key] = weakref.ref(value, released)
        self._weights[key] = reference.estimated_resident_bytes
        self._strong[key] = value
        self._strong.move_to_end(key)
        if pinned:
            self._pins[key] = self._pins.get(key, 0) + 1
        self._trim()

    def _reference(self, identifier):
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            raise SnapshotError("Invalid calculation snapshot identifier.")
        with self._db_lock:
            row = self._db.execute("SELECT id, blob_bytes, resident_bytes, created_at FROM snapshots WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise SnapshotError("Calculation snapshot is unavailable.")
        return SnapshotRef(*row)

    def _object_path(self, identifier, suffix):
        path = self.objects / (identifier + suffix)
        if path.resolve().parent != self.objects:
            raise SnapshotError("Snapshot directory changed; generated files were preserved.")
        return path

    def put(self, value):
        with self._operation():
            with self._lock:
                reference = self._by_value.get(value)
                if reference is not None:
                    self._counts["hits"] += 1
                    self._retain(reference, value)
                    return reference
                pending = self._saving.get(value)
                owner = pending is None
                if owner:
                    pending = Future()
                    self._saving[value] = pending
                else:
                    self._counts["waits"] += 1
            if not owner:
                reference = pending.result()
                with self._lock:
                    self._retain(reference, value)
                return reference
            try:
                reference = self._write(value)
                with self._lock:
                    self._by_value[value] = reference
                    self._retain(reference, value)
                    self._counts["writes"] += 1
                    self._snapshot_count += 1
                    del self._saving[value]
            except BaseException as exc:
                with self._lock:
                    self._saving.pop(value, None)
                pending.set_exception(exc)
                raise
            pending.set_result(reference)
            return reference

    def _write(self, value):
        from .service import WorkbenchSummary
        if value.summary is not None and type(value.summary) is not WorkbenchSummary:
            raise UnsupportedSnapshot("The calculation summary has no snapshot contract.")
        identifier, created = uuid4().hex, time()
        payload = dict(schema=SCHEMA, id=identifier, created_at=created, data=value.data,
            summary=asdict(value.summary) if value.summary is not None else None,
            warnings=value.warnings, provenance_text=value.provenance_text,
            inputs=tuple((row.kind, row.path, row.expected, row.pattern) for row in value.inputs),
            reusable=value.reusable)
        # Include fixed envelope/owner headroom without retaining an id for every
        # floating-point cell. Atomic aliases may make this an overestimate.
        weight = primitive_graph_bytes(payload) + 64 * 1024
        payload["estimated_resident_bytes"] = weight
        temporary = self._object_path(identifier, ".pending")
        target = self._object_path(identifier, ".snapshot")
        reserved = False
        try:
            with temporary.open("xb") as stream:
                stream.write(MAGIC + bytes(32))
                authenticated = _AuthenticatedStream(stream, self._key)
                _PrimitivePickler(authenticated, protocol=pickle.HIGHEST_PROTOCOL).dump(payload)
                size = HEADER_BYTES + authenticated.count
                stream.seek(len(MAGIC))
                stream.write(authenticated.auth.digest())
                stream.flush()
                os.fsync(stream.fileno())
            # Reserve our own final name, then replace only that exclusive slot.
            with target.open("xb"):
                reserved = True
            self._object_path(identifier, ".pending")
            self._object_path(identifier, ".snapshot")
            os.replace(temporary, target)
            with self._db_lock:
                self._db.execute("INSERT INTO snapshots VALUES (?, ?, ?, ?)", (identifier, size, weight, created))
            return SnapshotRef(identifier, size, weight, created)
        except BaseException:
            # These are this attempt's exclusive generated files, not sources.
            self._object_path(identifier, ".pending").unlink(missing_ok=True)
            if reserved:
                self._object_path(identifier, ".snapshot").unlink(missing_ok=True)
            raise

    def get(self, reference):
        return self._get(reference, pinned=False)

    def _get(self, reference, *, pinned):
        identifier = reference.identifier if isinstance(reference, SnapshotRef) else reference
        with self._operation():
            reference = self._reference(identifier)
            with self._lock:
                found = self._weak.get(identifier)
                value = found() if found else None
                if value is not None:
                    self._counts["hits"] += 1
                    self._retain(reference, value, pinned)
                    return value
                pending = self._loading.get(identifier)
                owner = pending is None
                if owner:
                    pending = Future()
                    self._loading[identifier] = pending
                else:
                    self._counts["waits"] += 1
            if not owner:
                value = pending.result()
                with self._lock:
                    self._retain(reference, value, pinned)
                return value
            try:
                value = self._read(reference)
                with self._lock:
                    self._retain(reference, value, pinned)
                    self._by_value[value] = reference
                    self._counts["loads"] += 1
                    del self._loading[identifier]
            except BaseException as exc:
                with self._lock:
                    self._loading.pop(identifier, None)
                pending.set_exception(exc)
                raise
            pending.set_result(value)
            return value

    def _read(self, reference):
        path = self._object_path(reference.identifier, ".snapshot")
        try:
            with path.open("rb") as stream:
                if stream.read(len(MAGIC)) != MAGIC:
                    raise SnapshotError("Unsupported or incomplete calculation snapshot.")
                expected = stream.read(32)
                # Authenticate before any reconstruction. Ready blobs are
                # immutable under this API; the second authenticated read also
                # checks that the bytes consumed by the decoder stay unchanged.
                verification = hmac.new(self._key, MAGIC, hashlib.sha256)
                verified_bytes = 0
                while chunk := stream.read(1024 * 1024):
                    verification.update(chunk)
                    verified_bytes += len(chunk)
                if (verified_bytes + HEADER_BYTES != reference.blob_bytes
                        or not hmac.compare_digest(expected, verification.digest())):
                    raise SnapshotError("Calculation snapshot integrity check failed.")
                stream.seek(HEADER_BYTES)
                authenticated = _AuthenticatedStream(stream, self._key)
                payload = _PrimitiveUnpickler(authenticated).load()
                if authenticated.read(1):
                    raise SnapshotError("Unexpected data after the calculation snapshot.")
                if (authenticated.count + HEADER_BYTES != reference.blob_bytes
                        or not hmac.compare_digest(expected, authenticated.auth.digest())):
                    raise SnapshotError("Calculation snapshot integrity check failed.")
        except (OSError, EOFError, pickle.UnpicklingError, ValueError) as exc:
            raise SnapshotError("Calculation snapshot is unreadable or incomplete.") from exc
        fields = {"schema", "id", "created_at", "data", "summary", "warnings", "provenance_text", "inputs", "reusable", "estimated_resident_bytes"}
        if (type(payload) is not dict or set(payload) != fields or payload["schema"] != SCHEMA
                or payload["id"] != reference.identifier or payload["created_at"] != reference.created_at
                or payload["estimated_resident_bytes"] != reference.estimated_resident_bytes
                or type(payload["data"]) is not dict or type(payload["reusable"]) is not bool
                or type(payload["warnings"]) is not tuple or any(type(row) is not str for row in payload["warnings"])
                or type(payload["provenance_text"]) is not str or type(payload["inputs"]) is not tuple):
            raise SnapshotError("Calculation snapshot schema does not match its archive record.")
        try:
            from .service import WorkbenchSummary
            summary = WorkbenchSummary(**payload["summary"]) if payload["summary"] is not None else None
            inputs = tuple(InputRecord(*row) for row in payload["inputs"])
            if any(row.kind not in {"primary", "content", "metadata", "glob"} or type(row.expected) is not tuple for row in inputs):
                raise ValueError("Invalid dependency record")
        except (TypeError, ValueError) as exc:
            raise SnapshotError("Calculation snapshot metadata is invalid.") from exc
        return CanonicalCalculation(data=payload["data"], summary=summary, warnings=payload["warnings"],
            provenance_text=payload["provenance_text"], inputs=inputs, reusable=payload["reusable"])

    @contextmanager
    def pin(self, reference):
        value = self._get(reference, pinned=True)
        identifier = reference.identifier if isinstance(reference, SnapshotRef) else reference
        try:
            yield value
        finally:
            with self._lock:
                count = self._pins[identifier] - 1
                if count:
                    self._pins[identifier] = count
                else:
                    del self._pins[identifier]
                self._trim()
            self._drain_retired()

    def close(self):
        with self._lock:
            self._closed = True
            self._trim()
            close_db = not self._operations and not self._db_closed
            if close_db:
                self._db_closed = True
        if close_db:
            with self._db_lock:
                self._db.close()
        self._drain_retired()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
