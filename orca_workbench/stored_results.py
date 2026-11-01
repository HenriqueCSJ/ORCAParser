"""Lightweight job references, with calculation leases through response encoding.

Only the archive owns idle scientific values. Jobs retain their own small result
metadata. Active HTTP/Tk/export scopes retain canonical owners until all use ends;
they may exceed the idle cache budget. Historical restoration never reparses.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
from uuid import uuid4

from .calculation_archive import CalculationArchive


_scope = ContextVar("orca_result_scope", default=None)


class _ResultScope:
    def __init__(self):
        self._lock = threading.RLock()
        self._stack = ExitStack()
        self._values = {}
        self._closed = False

    def get(self, archive, reference):
        key = archive, reference.identifier
        with self._lock:
            if self._closed:
                raise RuntimeError("The result request has finished.")
            if key not in self._values:
                self._values[key] = self._stack.enter_context(archive.pin(reference))
            return self._values[key]

    def close(self):
        with self._lock:
            self._closed = True
            stack, self._stack = self._stack, ExitStack()
            self._values.clear()
        # Canonical destruction and lease release run outside this scope lock.
        stack.close()


@contextmanager
def result_scope():
    """Nested operations share their request's leases, including sync threads."""
    if _scope.get() is not None:
        yield
        return
    scope = _ResultScope()
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)
        scope.close()


class ResultLeaseMiddleware:
    """Pure ASGI: leases survive serialization, streaming and background tasks."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        with result_scope():
            await self.app(scope, receive, send)


class ArchivedResult:
    """Stable per-job facade; reading metadata never restores scientific data."""
    def __init__(self, metadata, archive, reference):
        self.metadata = metadata
        self.archive = archive
        self.reference = reference

    def __getattr__(self, name):
        return getattr(self.metadata, name)

    def calculation(self):
        scope = _scope.get()
        return scope.get(self.archive, self.reference) if scope is not None else self.archive.get(self.reference)

    @property
    def canonical_calculation(self):
        return self.calculation()

    @property
    def data(self):
        return self.calculation().data

    @property
    def parser(self):
        # Comparison writers consume already parsed data, never parser methods.
        # Do not retain this facade on the idle job.
        return SimpleNamespace(data=self.data)


class ResultRepository:
    """Archive canonical results once; preserve unsupported results with notice."""
    def __init__(self, *, root=None, resident_budget_bytes=256 * 1024**2, enabled=True):
        if resident_budget_bytes < 0:
            raise ValueError("The result residency budget cannot be negative.")
        base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
        self.root = Path(root) if root is not None else base / "ORCAWorkbench" / "sessions" / uuid4().hex
        self.budget = resident_budget_bytes
        self.enabled = enabled
        self._lock = threading.RLock()
        self._archive = None
        self._closed = False
        self._fallbacks = 0
        self._unmanaged = 0

    def _storage(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Calculation storage is closed.")
            if self._archive is None:
                self._archive = CalculationArchive(self.root, resident_budget_bytes=self.budget)
            return self._archive

    def retain(self, result, result_cache=None):
        from .service import WorkbenchResult
        if not self.enabled or type(result) is not WorkbenchResult or result.status != "parsed":
            return result
        canonical = result.canonical_calculation
        if canonical is None or canonical.data is not result.data:
            # Legacy parser objects can have arbitrary behavior/state; do not
            # invent a serialization contract or discard their parser instance.
            with self._lock:
                self._unmanaged += 1
            return result
        try:
            archive = self._storage()
            reference = archive.put(canonical)
            if result_cache is not None:
                result_cache.remember_snapshot(canonical, archive, reference)
        except Exception as exc:
            # Disk/plugin failure must not destroy a successful calculation.
            with self._lock:
                self._fallbacks += 1
            warnings = [*result.warnings, f"Session storage unavailable; this result remains in memory: {exc}"]
            summary = replace(result.summary, warning_count=len(warnings)) if result.summary is not None else None
            return replace(result, warnings=warnings, summary=summary)
        metadata = replace(result, data={}, parser=None, canonical_calculation=None,
                           warnings=list(result.warnings), output_paths=list(result.output_paths))
        return ArchivedResult(metadata, archive, reference)

    def info(self):
        with self._lock:
            archive, closed, fallbacks, unmanaged = self._archive, self._closed, self._fallbacks, self._unmanaged
        return {"enabled": self.enabled, "closed": closed, "fallbacks": fallbacks,
                "unmanaged_results": unmanaged,
                "archive": archive.info() if archive is not None else None}

    def close(self):
        with self._lock:
            self._closed = True
            archive = self._archive
        if archive is not None:
            archive.close()
