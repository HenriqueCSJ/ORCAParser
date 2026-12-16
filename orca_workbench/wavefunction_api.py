"""Expose job-scoped binary inspection and asynchronous field generation.

Parser owns direct companion reads and saved-source normalization.
Workbench checks job revisions, manages optional external utilities and
queues explicit selections for validation and sampling by orca_fields.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
import importlib
import math
from pathlib import Path
import subprocess
import sqlite3
import threading
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StrictInt, model_validator

from orca_parser.binary import ChangedInput
from .volumes import VolumeStore


GridSize = Annotated[StrictInt, Field(ge=8, le=192)]
FieldKind = Literal["orbital", "electron-density", "spin-density"]
TERMINAL = frozenset({"complete", "failed", "cancelled"})
MAX_GENERATION_POINTS = 4_000_000


class GenerateFieldRequest(BaseModel):
    """Select one printed or saved field and its Cartesian sampling grid.

    Use grid point counts in x, y, z order and padding in angstroms.
    Orbital requests require a channel and zero-based orbital index.
    For saved records set ``source_route="saved"``, copy the discovered
    ``toolchain_id`` and pass the exact source ID as both ``native_source_id``
    and ``mo_block_id``. The HTTP default remains printed for compatibility.
    """
    result_revision: Annotated[StrictInt, Field(ge=0)] | None = None
    job_id: str = Field(min_length=1, max_length=200)
    mo_block_id: str = Field(min_length=1, max_length=200)
    kind: FieldKind
    shape: tuple[GridSize, GridSize, GridSize] = (64, 64, 64)
    padding_angstrom: float = Field(default=3.0, ge=0.1, le=20, allow_inf_nan=False)
    channel: str | None = Field(default=None, max_length=200)
    orbital_index: Annotated[StrictInt, Field(ge=0)] | None = None
    workers: Annotated[StrictInt, Field(ge=1, le=8)] = 4
    source_route: Literal["printed", "saved"] = "printed"
    native_source_id: str | None = Field(default=None, max_length=200)
    toolchain_id: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def validate_grid(self):
        """Reject conflicting source selectors, invalid orbital arguments or oversized grids."""
        if self.source_route == "saved":
            if not self.toolchain_id or self.native_source_id != self.mo_block_id:
                raise ValueError("Saved generation requires the exact discovered source and reader.")
        elif self.native_source_id or self.toolchain_id:
            raise ValueError("Native source options require the saved wavefunction route.")
        if math.prod(self.shape) > MAX_GENERATION_POINTS:
            raise ValueError(f"Generation is limited to {MAX_GENERATION_POINTS:,} grid points per request.")
        if self.kind == "orbital" and (not self.channel or self.orbital_index is None):
            raise ValueError("An orbital requires its explicit channel and zero-based ORCA orbital index.")
        if self.kind != "orbital" and (self.channel is not None or self.orbital_index is not None):
            raise ValueError("Density fields use all relevant occupied orbitals; omit channel and orbital_index.")
        return self


class NativeToolRequest(BaseModel):
    """Identify a local ORCA directory or an absolute Linux path and WSL distribution."""
    directory: str = Field(min_length=1, max_length=2000)
    distro: str | None = Field(default=None, max_length=200)


class BinaryInspection(BaseModel):
    """Select an inspection action for one parsed job and optional result revision.

    Use ``list`` to find names, then ``summary`` with one exact filename. Send
    the returned ``source_version`` for ``state`` or ``matrix``. State requests
    use source multiplicity and root labels. For indexed CAS only, override
    the active MO range using both zero-based, inclusive endpoints. Matrix
    requests require the exact record name.
    """
    action: Literal["list", "summary", "state", "matrix"]
    result_revision: Annotated[StrictInt, Field(ge=0)] | None = None
    file: str | None = None
    source_version: str | None = None
    mult: StrictInt | None = None
    root: StrictInt | None = None
    name: str | None = None
    first: StrictInt | None = None
    last: StrictInt | None = None


class NativeSourcesRequest(BaseModel):
    """Omit toolchain_id for automatic discovery, or require binary or a registered tool."""
    result_revision: Annotated[StrictInt, Field(ge=0)] | None = None
    toolchain_id: str | None = Field(default=None, max_length=200)


def _messages(items: Any) -> list[str]:
    """Flatten parser diagnostics without exposing coefficient matrices."""
    return [str(item.get("message", item)) if isinstance(item, dict) else str(item)
            for item in items or []]


def _channel_choice(channel: dict[str, Any]) -> dict[str, Any]:
    """Expose printed channel completeness without touching coefficient arrays."""
    indices = list(channel.get("mo_indices", []))
    shape = channel.get("shape")
    valid_shape = (isinstance(shape, (list, tuple)) and len(shape) == 2 and
                   all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in shape))
    choice = {
        "id": channel.get("id"), "spin": channel.get("spin"),
        "mo_indices": indices, "occupations": list(channel.get("occupations", [])),
        "status": channel.get("status", "unknown"),
        "ao_count": shape[0] if valid_shape else None,
        "orbital_count": len(indices),
        "diagnostics": _messages(channel.get("diagnostics")),
    }
    if "missing_coefficient_count" in channel:
        choice["missing_coefficient_count"] = channel["missing_coefficient_count"]
    return choice


def wavefunction_choices(data: dict[str, Any], job_id: str) -> dict[str, Any]:
    """List structurally eligible printed sources without copying coefficients.

    The field engine checks numerical eligibility during preparation.
    Use saved-source discovery for binary companions.
    """
    blocks = (data.get("molecular_orbitals") or {}).get("blocks", [])
    bindings: dict[str, list[dict[str, Any]]] = {}
    for item in (data.get("wavefunction_sources") or {}).get("sources", []):
        bindings.setdefault(item.get("mo_block_id"), []).append(item)
    sources = []
    for block in blocks:
        matches = bindings.get(block.get("id"), [])
        binding = matches[0] if len(matches) == 1 else None
        diagnostics = _messages(block.get("diagnostics"))
        if binding is None:
            diagnostics.append("Parser source association is missing or ambiguous. Reparse with molecular_orbitals and basis_definitions enabled.")
        else:
            diagnostics.extend(_messages(binding.get("diagnostics")))
        channels = [_channel_choice(item) for item in block.get("channels", [])]
        ready = (block.get("status") == "complete" and binding is not None and
                 binding.get("status") == "printed_data_consistent" and bool(channels) and
                 all(item.get("status") == "complete" for item in block.get("channels", [])))
        cas = (binding or {}).get("casscf_density") or {}
        cas_matched = block.get("resolved_reference_type") == "CASSCF" and cas.get("status") == "matched"
        if block.get("resolved_reference_type") not in {"RHF", "RKS", "UHF", "UKS", "ROHF", "ROKS", "CASSCF"}:
            ready = False
            diagnostics.append("The printed source must identify its SCF or matched CASSCF representation before internal generation.")
        if block.get("resolved_reference_type") == "CASSCF" and not cas_matched:
            ready = False
            diagnostics.append("CASSCF fields require density matrices matched to this printed CAS orbital basis and state ensemble.")
        if not ready and not diagnostics:
            diagnostics.append("The selected printed coefficient block is incomplete or ambiguous.")
        kinds = ["orbital", "electron-density"] if ready else []
        spin_reconstruction = (binding or {}).get("spin_density_reconstruction") or {}
        explicit_high_spin = spin_reconstruction.get("status") == "explicit_high_spin"
        if ready and (block.get("spin_layout") in {"restricted_closed_shell", "unrestricted"} or explicit_high_spin or (cas_matched and cas.get("spin_matrix") is not None)):
            kinds.append("spin-density")
        if block.get("spin_layout") in {"restricted_open_shell", "unknown"} and not explicit_high_spin:
            diagnostics.append("Spin density requires an explicit occupation convention for this shared spatial-orbital set.")
        if ready:
            diagnostics.append("Source records are structurally consistent; supported AO representation and numerical overlap are checked before generation.")
        relativity = (binding or {}).get("reported_relativistic_method")
        representation_note = (f"{relativity} orbital representation: relativistic property picture-change transformations are not applied."
                               if relativity not in (None, "NONE", "NONRELATIVISTIC") else None)
        density_context = None
        if cas_matched:
            states = cas.get("states", [])
            contributing = [state for state in states if isinstance(state.get("weight"), (int, float)) and state["weight"] > 0]
            scope_label = f"state average · {len(contributing)} states" if cas.get("scope") == "state_averaged" else f"root {contributing[0].get('root', '?')} · multiplicity {contributing[0].get('multiplicity', '?')}" if contributing else "state unresolved"
            active_electrons = cas.get("electron_trace")
            electron_label = f"{active_electrons:g}" if isinstance(active_electrons, (int, float)) else "?"
            density_context = {"method": "CASSCF", "scope": cas.get("scope"), "states": states,
                               "active_electrons": cas.get("electron_trace"), "active_orbitals": len(cas.get("active_mo_indices", [])),
                               "label": f"CASSCF CAS({electron_label},{len(cas.get('active_mo_indices', []))}) · {scope_label}",
                               "spin_source": "printed_active_space_density_matrix" if cas.get("spin_matrix") is not None else None}
        sources.append({
            "mo_block_id": block.get("id"),
            "reference_type": block.get("resolved_reference_type") or block.get("reference_type"),
            "source_line": (block.get("source") or {}).get("line_start"),
            "spin_layout": block.get("spin_layout", "unknown"),
            "channels": channels, "status": "ready_for_validation" if ready else "unavailable",
            "parser_status": block.get("status", "unknown"),
            "association_status": binding.get("status", "unknown") if binding else "unavailable",
            "spin_reconstruction_status": spin_reconstruction.get("status", "not_evaluated"),
            "representation_note": representation_note,
            "density_context": density_context,
            "diagnostics": list(dict.fromkeys(diagnostics)), "available_kinds": kinds,
        })
    return {"job_id": job_id, "sources": sources,
            "diagnostics": [] if sources else ["No printed molecular-orbital blocks are available. Reparse with molecular_orbitals and basis_definitions enabled; the output must contain the printed coefficients and basis."]}


@dataclass
class _Generation:
    id: str
    request: dict[str, Any]
    source: dict[str, Any]
    data: dict[str, Any] | None
    cache_key: tuple[str, str, str]
    calculation_owner: Any = None
    status: str = "queued"
    progress: float = 0.0
    message: str = "Waiting for the internal field generator."
    volume: dict[str, Any] | None = None
    error: str | None = None
    cancellation: threading.Event = field(default_factory=threading.Event)
    future: Future | None = None

    def snapshot(self) -> dict[str, Any]:
        """Return public task status and volume details without retaining input matrices."""
        return deepcopy({"id": self.id, "status": self.status, "progress": self.progress,
                         "message": self.message, "volume": self.volume, "error": self.error,
                         "source": self.source, "request": self.request})


class GenerationQueue:
    """One numerical task at a time, with bounded queue, results and preparation."""

    def __init__(self, jobs: Any, volumes: VolumeStore, *, engine: Any = None,
                 max_pending: int = 4, max_tasks: int = 32, max_prepared: int = 2,
                 prepared_bytes: int = 256 * 1024 * 1024, native: Any = None):
        if min(max_pending, max_tasks, max_prepared, prepared_bytes) < 1 or max_tasks < max_pending:
            raise ValueError("Positive generation bounds are required; task retention must cover the queue.")
        self.jobs, self.volumes, self._engine = jobs, volumes, engine
        self.max_pending, self.max_tasks = max_pending, max_tasks
        self.max_prepared, self.prepared_bytes = max_prepared, prepared_bytes
        self._tasks: OrderedDict[str, _Generation] = OrderedDict()
        self._prepared: OrderedDict[tuple[str, str, str], tuple[Any, int]] = OrderedDict()
        self._prepared_size = 0
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orca-internal-fields")
        self._closed = False
        self._native = native

    @property
    def native(self):
        """Return the shared saved-source provider, creating it on first use."""
        with self._lock:
            if self._native is None:
                from .native_wavefunctions import NativeWavefunctions
                self._native = NativeWavefunctions()
            return self._native

    def _job(self, job_id: str):
        job = self.jobs.get_job(job_id)
        if job is None:
            raise HTTPException(404, "Parsed job not found in this session.")
        if job.status in {"queued", "running"} or job.result is None:
            raise HTTPException(409, "Wait for this job to finish parsing before selecting a wavefunction.")
        if job.status == "failed" or job.result.status == "failed":
            raise HTTPException(409, "This job did not parse successfully.")
        return job

    def _result(self, job_id: str, revision: int | None):
        job = self._job(job_id)
        with getattr(job, "_lock", nullcontext()):
            if revision is not None and revision != getattr(job, "_result_revision", None):
                raise HTTPException(409, "The calculation result changed. Open its current orbital source again.")
            result = job.result
            if result is None or result.status != "parsed":
                raise HTTPException(409, "This job does not have a parsed result.")
        return job, result

    def choices(self, job_id: str, revision: int | None = None) -> dict[str, Any]:
        """Return printed field sources for a completed job at the requested revision."""
        _job, result = self._result(job_id, revision)
        return wavefunction_choices(result.data, job_id)

    def submit(self, request: GenerateFieldRequest) -> dict[str, Any]:
        # Keep this parsed snapshot even if a replacement is published while the task is queued.
        """Validate a source and enqueue generation against the selected job snapshot.

        Return the task snapshot immediately. A stale revision, invalid choice,
        full queue or shutdown raises HTTPException before a task is created.
        """
        job, result = self._result(request.job_id, request.result_revision)
        owner = getattr(result, "canonical_calculation", None)
        data = owner.data if owner is not None else result.data
        if request.source_route == "saved":
            try:
                _stage, selected = self.native.source(request.job_id, request.native_source_id, request.toolchain_id)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        else:
            choices = wavefunction_choices(data, request.job_id)
            selected = next((item for item in choices["sources"] if item["mo_block_id"] == request.mo_block_id), None)
        if selected is None:
            raise HTTPException(422, "The explicitly selected MO block does not exist in this parsed job.")
        if request.kind not in selected["available_kinds"]:
            raise HTTPException(422, "This source cannot generate the requested field. " + " ".join(selected["diagnostics"]))
        if request.kind == "orbital":
            channel = next((item for item in selected["channels"] if item["id"] == request.channel), None)
            if channel is None or request.orbital_index not in channel["mo_indices"]:
                raise HTTPException(422, "The selected channel or zero-based ORCA orbital index is not available in this source.")
        with self._lock:
            if self._closed:
                raise HTTPException(503, "The internal field generator is shutting down.")
            if sum(task.status not in TERMINAL for task in self._tasks.values()) >= self.max_pending:
                raise HTTPException(429, "The internal generation queue is full. Wait for a task or cancel one before submitting another.")
            self._trim_tasks()
            # A token on the result wrapper avoids retaining raw matrices in
            # the cache or confusing a recycled Python object id with a source.
            snapshot_id = getattr(result, "_internal_field_snapshot_id", None)
            if snapshot_id is None:
                snapshot_id = uuid4().hex
                result._internal_field_snapshot_id = snapshot_id
            task = _Generation(uuid4().hex, request.model_dump(),
                               {"job_id": request.job_id, "mo_block_id": request.mo_block_id,
                                "path": str(job.path), "source_line": selected["source_line"],
                                "result_revision": request.result_revision,
                                "reference_type": selected["reference_type"], "snapshot_id": snapshot_id,
                                "source_route": request.source_route, "orbital_file": selected.get("orbital_file"),
                                "density_name": selected.get("density_name"), "toolchain_id": request.toolchain_id}, data,
                               (request.job_id, snapshot_id, request.mo_block_id))
            # A background task outlives its HTTP request. Keep this exact
            # canonical owner until completion/cancellation, including queued work.
            task.calculation_owner = owner
            self._tasks[task.id] = task
            task.future = self._executor.submit(self._run, task)
            return task.snapshot()

    def _trim_tasks(self):
        for task_id, task in list(self._tasks.items()):
            if len(self._tasks) < self.max_tasks:
                break
            if task.status in TERMINAL:
                del self._tasks[task_id]

    def get(self, task_id: str) -> dict[str, Any]:
        """Return a retained task snapshot or raise HTTP 404 for a missing or expired task."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise HTTPException(404, "Generation task not found; finished tasks have bounded session retention.")
            return task.snapshot()

    def cancel(self, task_id: str) -> dict[str, Any]:
        """Request cancellation of queued or running work and return the current snapshot."""
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise HTTPException(404, "Generation task not found in this session.")
            if task.status not in TERMINAL:
                task.cancellation.set()
                task.message = "Cancellation requested; stopping at the next numerical batch boundary."
                if task.future is not None and task.future.cancel():
                    self._finish(task, "cancelled", "Generation cancelled before it started.")
            return task.snapshot()

    def _progress(self, task: _Generation, fraction: float, message: str, *, start: float, span: float):
        with self._lock:
            if task.status == "running" and not task.cancellation.is_set():
                if math.isfinite(fraction):
                    task.progress = max(task.progress, min(0.99, start + span * max(0.0, min(1.0, fraction))))
                task.message = str(message)[:1000]

    def _cache(self, task: _Generation, prepared: Any):
        # The engine supplies exact native-array accounting. Unknown-size
        # preparations are deliberately not cached rather than guessed small.
        size = getattr(prepared, "memory_bytes", None)
        if not isinstance(size, int) or size < 0 or size > self.prepared_bytes:
            return
        with self._lock:
            if self._closed or task.cancellation.is_set():
                return
            old = self._prepared.pop(task.cache_key, None)
            if old:
                self._prepared_size -= old[1]
            while self._prepared and (len(self._prepared) >= self.max_prepared or self._prepared_size + size > self.prepared_bytes):
                _key, (_prepared, old_size) = self._prepared.popitem(last=False)
                self._prepared_size -= old_size
            self._prepared[task.cache_key] = (prepared, size)
            self._prepared_size += size

    def _finish(self, task: _Generation, status: str, message: str, error: str | None = None):
        task.status, task.message, task.error = status, message, error
        task.data = None  # Completed records never retain parsed matrices.
        task.calculation_owner = None

    def _run(self, task: _Generation):
        engine = None
        try:
            with self._lock:
                if task.cancellation.is_set():
                    self._finish(task, "cancelled", "Generation cancelled before it started.")
                    return
                task.status, task.message = "running", "Preparing the selected wavefunction."
                cached = self._prepared.get(task.cache_key)
                if cached:
                    self._prepared.move_to_end(task.cache_key)
            engine = self._engine or importlib.import_module("orca_fields")
            if cached:
                prepared = cached[0]
            else:
                data, block_id = task.data, task.request["mo_block_id"]
                saved = task.request["source_route"] == "saved"
                if saved:
                    data = self.native.load_data(task.request["job_id"], task.request["native_source_id"],
                        task.request["toolchain_id"], cancel=task.cancellation.is_set,
                        progress=lambda fraction, message: self._progress(task, fraction, message, start=0, span=0.1))
                    # Parser binds independent NEL/Hamiltonian declarations
                    # only after atom, geometry and basis-count association.
                    from orca_parser.native_wavefunction import bind_native_output_context
                    bind_native_output_context(data, task.data)
                    block_id = "native-mo-block-1"
                prepared = engine.prepare_wavefunction(data, block_id,
                    progress=lambda fraction, message: self._progress(task, fraction, message, start=0.1 if saved else 0, span=0.1 if saved else 0.2),
                    cancel=task.cancellation.is_set)
            if task.cancellation.is_set():
                with self._lock:
                    self._finish(task, "cancelled", "Generation cancelled during wavefunction preparation.")
                return
            if not cached:
                self._cache(task, prepared)
            self._progress(task, 1, "Evaluating the field on the selected grid.", start=0, span=0.2)
            options = {key: task.request[key] for key in
                       ("shape", "padding_angstrom", "channel", "orbital_index", "workers")}
            volume = engine.generate_field(prepared, kind=task.request["kind"], **options,
                progress=lambda fraction, message: self._progress(task, fraction, message, start=0.2, span=0.79),
                cancel=task.cancellation.is_set)
            if task.request["source_route"] == "saved" and task.request["toolchain_id"] == "binary":
                self.native.source(task.request["job_id"], task.request["native_source_id"], "binary")
                self._result(task.request["job_id"], task.request["result_revision"])
            with self._lock:
                if task.cancellation.is_set():
                    self._finish(task, "cancelled", "Generation cancelled; no field was added to the viewer.")
                    return
                source_name = Path(task.source["path"]).name
                if source_name:
                    volume.label = f"{source_name} · {volume.label}"
                volume.source = {**volume.source, "workbench_source": dict(task.source)}
                task.volume = self.volumes.add(volume)
                task.progress = 1.0
                self._finish(task, "complete", "Field generated from the selected wavefunction source.")
        except Exception as exc:
            with self._lock:
                if task.cancellation.is_set() or isinstance(exc, getattr(engine, "FieldCancelled", ())):
                    self._finish(task, "cancelled", "Generation cancelled; no field was added to the viewer.")
                else:
                    error = str(exc)[:3000] or type(exc).__name__
                    if isinstance(exc, (ImportError, ModuleNotFoundError)):
                        error = "The internal field engine or its optional numerical dependencies are unavailable. " + error
                    self._finish(task, "failed", "Internal field generation failed.", error)

    def close(self):
        """Stop accepting tasks, request cancellation and release cached preparations and sources."""
        with self._lock:
            self._closed = True
            for task in self._tasks.values():
                if task.status not in TERMINAL:
                    task.cancellation.set()
                    if task.future is not None and task.future.cancel():
                        self._finish(task, "cancelled", "Generation cancelled during server shutdown.")
            self._prepared.clear()
            self._prepared_size = 0
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self._native is not None:
            self._native.close()


def install_wavefunction_routes(app: FastAPI, jobs: Any = None, volumes: VolumeStore | None = None,
                                *, queue: GenerationQueue | None = None) -> GenerationQueue:
    """Mount inspection, reader discovery and generation routes and return the queue.

    Install after the job and volume stores and before static frontend
    routes. The application registers queue cleanup on shutdown.
    """
    queue = queue or GenerationQueue(jobs or app.state.workbench_store, volumes or app.state.volumes)
    app.state.wavefunction_generations = queue
    app.router.add_event_handler("shutdown", queue.close)

    @app.get("/api/jobs/{job_id}/wavefunctions")
    def list_wavefunctions(job_id: str, revision: int | None = None):
        """List printed orbital blocks and available fields for a parsed job revision."""
        return queue.choices(job_id, revision)

    @app.post("/api/jobs/{job_id}/binary")
    def inspect_binary(job_id: str, request: BinaryInspection):
        """Inspect a companion through Parser without invoking ORCA utilities.

        Use list, summary, state or matrix. A state response can include
        occupations and active matrices. A matrix response includes full
        extrema and at most the leading 8 by 8 entries. Reload the job or
        summary after HTTP 409 for stale data. HTTP 422 indicates invalid
        selection, unsupported content or a read failure.
        """
        job, result = queue._result(job_id, request.result_revision)
        try:
            response = queue.native.reader.inspect(job.path, **request.model_dump(exclude={"result_revision"}))
        except ChangedInput as exc:
            raise HTTPException(409, str(exc)) from exc
        except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
            raise HTTPException(422, str(exc)) from exc
        if queue._result(job_id, request.result_revision)[1] is not result:
            raise HTTPException(409, "The calculation changed. Reload the source list.")
        return response

    @app.get("/api/native-tools")
    def list_native_tools(discover: bool = True):
        """List available readers. Set discover=false to skip external installation probes."""
        return queue.native.discover() if discover else queue.native.public_tools()

    @app.post("/api/native-tools")
    def register_native_tool(request: NativeToolRequest):
        """Register optional ORCA utilities for this session and return their tool ID."""
        try:
            return {"tool": queue.native.register(request.directory, request.distro)}
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/jobs/{job_id}/native-wavefunctions")
    def list_native_wavefunctions(job_id: str, request: NativeSourcesRequest):
        """Discover saved sources through the Parser binary reader first.

        Omit toolchain_id to allow fallback to external ORCA utilities.
        Use binary for direct access only, or a registered ID for a specific
        installation. Retain the returned toolchain_id and native_source_id
        for field generation. Refresh stale choices after a file change.
        """
        try:
            job, _result = queue._result(job_id, request.result_revision)
            sources = queue.native.list_sources(job, request.toolchain_id)
            if request.result_revision is not None:
                queue._result(job_id, request.result_revision)
            return sources
        except ChangedInput as exc:
            raise HTTPException(409, str(exc)) from exc
        except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/volumes/generate", status_code=202)
    def generate_volume(request: GenerateFieldRequest):
        """Queue the selected field and return its initial task snapshot with HTTP 202."""
        return queue.submit(request)

    @app.get("/api/volumes/generations/{task_id}")
    def generation_status(task_id: str):
        """Get progress, failure details or the completed volume descriptor for a task."""
        return queue.get(task_id)

    @app.delete("/api/volumes/generations/{task_id}")
    def cancel_generation(task_id: str):
        """Request cancellation. Poll the task until it reaches a terminal state."""
        return queue.cancel(task_id)

    return queue
