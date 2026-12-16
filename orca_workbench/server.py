"""FastAPI backend for ORCA Workbench.

The backend exposes the existing parser-backed service layer through a local
HTTP API for the React/Vite interface.  It keeps job state in memory for the
current session; private calculation snapshots back bounded idle result residency.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, replace
import argparse
import json
from pathlib import Path
from shutil import copytree
import subprocess
import sys
import threading
import weakref
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .geometry_renderers import geometry_renderer_status, render_geometry_publication
from .volume_api import install_volume_routes
from .wavefunction_api import install_wavefunction_routes
from .molecule_graph import resolve_molecule_graph_from_data, resolve_rdkit_molecule_graph
from .property_views import PropertyViewIndex, parsed_property_payload as _parsed_property_payload
from .result_cache import ResultCache, snapshot_options
from .batch_runner import BatchRunner
from .process_runner import ProcessLimits
from .stored_results import ArchivedResult, ResultRepository, ResultLeaseMiddleware, result_scope
from .calculation_archive import SnapshotError
from .rdkit_depiction import build_rdkit_2d_layout
from .service import (
    ExportOptions,
    WorkbenchResult,
    available_plugin_options,
    available_section_choices,
    build_provenance_text,
    batch_export_options,
    default_plugin_options,
    discover_orca_outputs,
    parse_orca_file,
    snapshot_view_objects,
    write_comparison_report,
)


class DiscoverRequest(BaseModel):
    """Request model for file discovery."""

    paths: list[str] = Field(default_factory=list)


class ExportOptionsRequest(BaseModel):
    """JSON-facing export options."""

    output_dir: str | None = None
    write_json: bool = True
    write_csv: bool = True
    write_markdown: bool = True
    write_hdf5: bool = False
    compare_markdown: bool = False
    detail_scope: str = "auto"


class ParseBatchRequest(BaseModel):
    """Request model for launching a parser batch."""

    paths: list[str] = Field(default_factory=list)
    sections: list[str] | None = None
    plugin_options: dict[str, Any] = Field(default_factory=dict)
    export_options: ExportOptionsRequest = Field(default_factory=ExportOptionsRequest)


class PropertyFieldsRequest(BaseModel):
    """Complete object members from one immutable result revision."""

    revision: int = Field(ge=0)
    property_key: str
    fields: list[str]


class GeometryRenderRequest(BaseModel):
    """Request model for optional publication geometry rendering."""

    renderer: str = "xyzrender"
    preset: str = "default"
    hydrogen_mode: str = "auto"
    bond_orders: bool = True
    interactions: bool = True
    show_indices: bool = False
    transparent: bool = True


class Rdkit2dAtomRequest(BaseModel):
    """One atom supplied to the optional RDKit 2D depiction endpoint."""

    row: int
    symbol: str


class Rdkit2dBondRequest(BaseModel):
    """One connectivity edge supplied to the optional RDKit 2D depiction endpoint."""

    from_row: int
    to_row: int
    bond_order: float | None = None


class Rdkit2dLayoutRequest(BaseModel):
    """Request model for optional RDKit 2D presentation coordinates."""

    atoms: list[Rdkit2dAtomRequest] = Field(default_factory=list)
    bonds: list[Rdkit2dBondRequest] = Field(default_factory=list)


class MoleculeGraphAtomRequest(BaseModel):
    """One atom supplied to RDKit XYZ graph resolution."""

    row: int
    symbol: str
    x: float | None = None
    y: float | None = None
    z: float | None = None


class MoleculeGraphRequest(BaseModel):
    """Request model for RDKit-backed molecule graph resolution."""

    atoms: list[MoleculeGraphAtomRequest] = Field(default_factory=list)
    bonds: list[Rdkit2dBondRequest] = Field(default_factory=list)
    charge: int | None = None
    multiplicity: int | None = None
    prefer_parser: bool = True
    include_mol_block: bool = True
    include_smiles: bool = True
    use_hueckel: bool = False
    use_vdw: bool = True
    cov_factor: float = 1.3


class JobMoleculeGraphRequest(BaseModel):
    """Request model for graph resolution from a parsed Workbench job."""

    prefer_parser: bool = True
    include_mol_block: bool = True
    include_smiles: bool = True
    use_hueckel: bool = False
    use_vdw: bool = True
    cov_factor: float = 1.3


class StoredJob:
    """One in-memory parse job."""

    def __init__(self, job_id: str, batch_id: str, path: Path):
        self._lock = threading.RLock()
        self.id = job_id
        self._view_lock = threading.Lock()
        self._views_result: WorkbenchResult | None = None
        self._views: tuple[dict[str, Any], dict[str, Any]] | None = None
        self._catalog_lock = threading.Lock()
        self._result_revision = 0
        self._property_index: PropertyViewIndex | None = None
        self._property_index_result: WorkbenchResult | None = None
        self.batch_id = batch_id
        self.path = path
        self.status = "queued"
        self.result: WorkbenchResult | None = None
        self.progress_stage = "queued"
        self.progress_message = "Waiting to open"
        self.started_at: float | None = None
        self.finished_at: float | None = None

    def start(self) -> None:
        """Start the active-processing clock without holding a parse lock."""

        with self._lock:
            self.status = "running"
            self.started_at = monotonic()
            self.progress_stage = "preparing"
            self.progress_message = "Preparing to read output"

    def report_progress(self, stage: str, message: str) -> None:
        """Record a coarse service boundary for the next lightweight poll."""

        with self._lock:
            self.progress_stage = stage
            self.progress_message = message

    def finish(self, result: WorkbenchResult) -> None:
        """Publish the result and terminal progress state together."""

        with self._lock:
            self.result = result
            self._result_revision += 1
            self._property_index = None
            self._property_index_result = None
            self._views_result = None
            self._views = None
            self.status = result.status
            self.finished_at = monotonic()
            self.progress_stage = "finished" if result.status == "parsed" else "failed"
            self.progress_message = "Ready to explore" if result.status == "parsed" else "Could not open output"

    def supporting_views(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build once per published result; never publish a stale concurrent build.

        The per-job build lock deduplicates callers. Metadata/progress stays
        available while a view is prepared, and replacing a result invalidates
        its views by object identity. Published parser results are read-only.
        """
        with self._view_lock:
            while True:
                with self._lock:
                    result = self.result
                    if result is None or result.status != "parsed":
                        return ({"text": result.error if result else "Job has not finished.", "warnings": []}, {"snapshots": {}})
                    if not isinstance(result, ArchivedResult) and self._views_result is result and self._views is not None:
                        return self._views
                text = getattr(result, "provenance_text", None)
                canonical = getattr(result, "canonical_calculation", None)
                data = canonical.data if isinstance(result, ArchivedResult) else result.data
                shared = canonical if canonical is not None and canonical.data is data else None
                snapshots = (shared.views.get("snapshots.v1", lambda: snapshot_view_objects(data))
                             if shared else snapshot_view_objects(data))
                views = (
                    {"text": text if text is not None else build_provenance_text(data), "warnings": list(result.warnings)},
                    {"snapshots": snapshots},
                )
                with self._lock:
                    if self.result is result:
                        if not isinstance(result, ArchivedResult):
                            self._views_result, self._views = result, views
                        return views

    def property_index(self) -> PropertyViewIndex:
        """Share one catalog build per result without blocking job progress.

        A replacement during preparation discards the old build. Both result
        identity and publication revision are checked, including republishing
        the same object. Only finish() publishes parser results.
        """

        with self._catalog_lock:
            while True:
                with self._lock:
                    result, revision = self.result, self._result_revision
                    cached = self._property_index
                    cached = cached() if isinstance(cached, weakref.ReferenceType) else cached
                    if (cached is not None
                            and self._property_index_result is result
                            and cached.revision == revision):
                        return cached
                    anchor = job_payload(self)
                canonical = getattr(result, "canonical_calculation", None)
                data = (canonical.data if isinstance(result, ArchivedResult) else result.data) if result is not None and result.status == "parsed" else {}
                payload = _parsed_property_payload(data)
                shared = canonical if canonical is not None and canonical.data is data else None
                layout = (shared.views.get("property-layout.v1", lambda: PropertyViewIndex(payload, 0, {}))
                          if shared else None)
                index = (PropertyViewIndex(payload, revision, anchor, shared=layout) if layout is not None
                         else PropertyViewIndex(payload, revision, anchor))
                if isinstance(result, ArchivedResult):
                    # External index users retain the owner. The idle job holds
                    # only a weak index, so catalogs cannot defeat eviction.
                    index._calculation_owner = canonical
                with self._lock:
                    if self.result is result and self._result_revision == revision:
                        # Queued/running catalogs must reflect current progress.
                        if result is not None and result.status == "parsed":
                            self._property_index_result = result
                            self._property_index = weakref.ref(index) if isinstance(result, ArchivedResult) else index
                        return index


class StoredBatch:
    """One in-memory parse batch."""

    def __init__(self, batch_id: str, jobs: list[StoredJob]):
        self._lock = threading.RLock()
        self.id = batch_id
        self.status = "queued"
        self.jobs = jobs
        self.comparison_path: str | None = None
        self.warning: str = ""


class WorkbenchClosedError(RuntimeError):
    pass


class WorkbenchStore:
    """Thread-safe in-memory state for one Workbench server session."""

    def __init__(self, *, process_limits=None, minimum_source_bytes=3 * 1024**2, temporary_root=None,
                 result_archive_root=None, result_memory_bytes=256 * 1024**2, archive_results=True):
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orca-workbench-web")
        self._result_cache = ResultCache()
        self._results = ResultRepository(root=result_archive_root, resident_budget_bytes=result_memory_bytes, enabled=archive_results)
        self._batch_runner = BatchRunner(process_limits, minimum_source_bytes=minimum_source_bytes, temporary_root=temporary_root)
        self._closed = False
        self._batches: dict[str, StoredBatch] = {}
        self._jobs: dict[str, StoredJob] = {}

    def submit_batch(
        self,
        *,
        paths: list[Path],
        sections: list[str] | None,
        plugin_options: dict[str, Any],
        export_options: ExportOptions,
    ) -> StoredBatch:
        """Register and launch a background batch parse."""

        sections = tuple(sections) if sections is not None and not isinstance(sections, str) else sections
        plugin_options = snapshot_options(plugin_options)
        export_options = replace(export_options)
        batch_id = uuid4().hex
        jobs = [
            StoredJob(job_id=uuid4().hex, batch_id=batch_id, path=path)
            for path in paths
        ]
        batch = StoredBatch(batch_id, jobs)
        with self._lock:
            if self._closed:
                raise WorkbenchClosedError("The Workbench is closing and cannot accept files.")
            self._batches[batch_id] = batch
            for job in jobs:
                self._jobs[job.id] = job
            try:
                self._executor.submit(self._run_batch, batch_id, sections, plugin_options, export_options)
            except RuntimeError as exc:
                self._batches.pop(batch_id, None)
                for job in jobs:
                    self._jobs.pop(job.id, None)
                raise WorkbenchClosedError("File processing is unavailable.") from exc
        return batch

    def get_batch(self, batch_id: str) -> StoredBatch | None:
        """Return a stored batch by id."""

        with self._lock:
            return self._batches.get(batch_id)

    def get_job(self, job_id: str) -> StoredJob | None:
        """Return a stored job by id."""

        with self._lock:
            return self._jobs.get(job_id)

    def close(self):
        """Stop new batches and shut down this store's active file processes."""
        with self._lock:
            self._closed = True
            batches = tuple(self._batches.values())
        self._batch_runner.close()
        self._executor.shutdown(wait=False, cancel_futures=True)
        for batch in batches:
            self._finish_queued_batch(batch)
        # An accepted inline parse may still be unwinding. Let its completion
        # callback close storage after all executor-owned work has finished.
        self._close_results_when_idle()

    def _close_results_when_idle(self):
        with self._lock:
            active = any(batch.status == "running" for batch in self._batches.values())
            close = self._closed and not active
        if close:
            self._results.close()

    @staticmethod
    def _finish_queued_batch(batch):
        with batch._lock:
            if batch.status != "queued":
                return
            for job in batch.jobs:
                job.finish(WorkbenchResult(path=job.path, status="failed", error="Workbench closed before opening this output."))
            batch.status = "finished"

    def _run_batch(
        self,
        batch_id: str,
        sections: list[str] | None,
        plugin_options: dict[str, Any],
        export_options: ExportOptions,
    ) -> None:
        """Worker thread body for parsing one batch."""

        batch = self.get_batch(batch_id)
        if batch is None:
            return
        with self._lock:
            closed = self._closed
        if closed:
            self._finish_queued_batch(batch)
            return
        with batch._lock:
            if batch.status != "queued":
                return
            batch.status = "running"

        batch_results: list[WorkbenchResult] = []
        try:
            planned_options = batch_export_options([job.path for job in batch.jobs], export_options)
            batch_results = self._batch_runner.run(
                [job.path for job in batch.jobs], planned_options, sections=sections, plugin_options=plugin_options,
                result_cache=self._result_cache, parse_function=parse_orca_file,
                on_start=lambda index: batch.jobs[index].start(),
                on_progress=lambda index, stage, message: batch.jobs[index].report_progress(stage, message),
                on_result=lambda index, result: batch.jobs[index].finish(result),
                prepare_result=lambda result: self._results.retain(result, self._result_cache),
            )

            if export_options.compare_markdown:
                try:
                    compare_dir = export_options.output_dir or batch.jobs[0].path.parent
                    with result_scope():
                        written = write_comparison_report(
                            batch_results,
                            compare_dir,
                            detail_scope=export_options.detail_scope,
                            goat_max_relative_energy_kcal_mol=export_options.goat_max_relative_energy_kcal_mol,
                        )
                    with batch._lock:
                        batch.comparison_path = str(written) if written else None
                except Exception as exc:  # noqa: BLE001
                    with batch._lock:
                        batch.warning = f"comparison.md export failed: {exc}"
        except Exception as exc:  # noqa: BLE001
            with batch._lock:
                batch.warning = f"Batch processing failed: {exc}"
                for job in batch.jobs:
                    if job.result is None:
                        job.finish(WorkbenchResult(path=job.path, status="failed", error=str(exc)))
        finally:
            with batch._lock:
                batch.status = "finished"
            self._close_results_when_idle()



def create_app(*, process_limits=None, minimum_source_bytes=3 * 1024**2, temporary_root=None,
               result_archive_root=None, result_memory_bytes=256 * 1024**2, archive_results=True,
               frontend_dir: Path | None = None) -> FastAPI:
    """Build the FastAPI application."""

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            try:
                app.state.wavefunction_generations.close()
            finally:
                app.state.workbench_store.close()

    app = FastAPI(title="ORCA Workbench", version=__version__, lifespan=lifespan)
    app.state.workbench_store = WorkbenchStore(process_limits=process_limits,
        minimum_source_bytes=minimum_source_bytes, temporary_root=temporary_root,
        result_archive_root=result_archive_root, result_memory_bytes=result_memory_bytes, archive_results=archive_results)
    app.add_middleware(ResultLeaseMiddleware)
    @app.exception_handler(SnapshotError)
    async def snapshot_unavailable(request, exc):
        return JSONResponse(status_code=503, content={"detail": str(exc)})
    install_volume_routes(app)
    install_wavefunction_routes(app)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8765",
            "http://127.0.0.1:8765",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def _disable_frontend_cache(request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "name": "ORCA Workbench", "version": __version__}

    @app.get("/api/sections")
    def sections() -> dict[str, Any]:
        return {"sections": [asdict(choice) for choice in available_section_choices()]}

    @app.get("/api/plugin-options")
    def plugin_options() -> dict[str, Any]:
        options = []
        defaults = default_plugin_options()
        for option in available_plugin_options():
            options.append(
                {
                    "dest": option.dest,
                    "flags": list(option.flags),
                    "help": option.help,
                    "default": defaults.get(option.dest),
                    "action": option.action,
                    "choices": list(option.choices),
                    "metavar": option.metavar,
                    "scope": option.scope,
                }
            )
        return {"options": options}

    @app.get("/api/renderers/geometry")
    def geometry_renderers() -> dict[str, Any]:
        return geometry_renderer_status()

    @app.post("/api/discover")
    def discover(request: DiscoverRequest) -> dict[str, Any]:
        paths = discover_orca_outputs(request.paths)
        return {
            "files": [
                {
                    "path": str(path),
                    "name": path.name,
                    "parent": str(path.parent),
                }
                for path in paths
            ]
        }

    @app.get("/api/sample-files")
    def sample_files(limit: int = 4) -> dict[str, Any]:
        repo_root = Path(__file__).resolve().parent.parent
        sample_root = repo_root / "sample_outs"
        if not sample_root.exists():
            return {"files": []}
        paths = _curated_sample_outputs(sample_root, limit=max(0, limit))
        return {
            "files": [
                {
                    "path": str(path),
                    "name": path.name,
                    "parent": str(path.parent),
                }
                for path in paths
            ]
        }

    @app.get("/api/dialog/open-files")
    def open_files_dialog(initial_dir: str | None = None) -> dict[str, Any]:
        paths = _run_native_dialog("files", _dialog_initial_dir(app, initial_dir))
        _remember_dialog_dir(app, paths)
        return _files_payload(discover_orca_outputs(paths))

    @app.get("/api/dialog/open-folder")
    def open_folder_dialog(initial_dir: str | None = None) -> dict[str, Any]:
        paths = _run_native_dialog("folder", _dialog_initial_dir(app, initial_dir))
        _remember_dialog_dir(app, paths)
        return _files_payload(discover_orca_outputs(paths))

    @app.post("/api/batches")
    def start_batch(request: ParseBatchRequest) -> dict[str, Any]:
        paths = discover_orca_outputs(request.paths)
        if not paths:
            raise HTTPException(status_code=400, detail="No ORCA .out/.log files found.")
        export_options = _coerce_export_options(request.export_options)
        store: WorkbenchStore = app.state.workbench_store
        try:
            batch = store.submit_batch(
                paths=paths, sections=request.sections, plugin_options=request.plugin_options,
                export_options=export_options,
            )
        except WorkbenchClosedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return batch_payload(batch)

    @app.get("/api/batches/{batch_id}")
    def get_batch(batch_id: str) -> dict[str, Any]:
        store: WorkbenchStore = app.state.workbench_store
        batch = store.get_batch(batch_id)
        if batch is None:
            raise HTTPException(status_code=404, detail="Batch not found.")
        return batch_payload(batch)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = _get_existing_job(app, job_id)
        return job_payload(job)

    @app.get("/api/jobs/{job_id}/provenance")
    def get_job_provenance(job_id: str, revision: int | None = Query(default=None, ge=0)) -> dict[str, Any]:
        job = _get_existing_job(app, job_id)
        return _supporting_views_at_revision(job, revision)[0]

    @app.get("/api/jobs/{job_id}/snapshots")
    def get_job_snapshots(job_id: str, revision: int | None = Query(default=None, ge=0)) -> dict[str, Any]:
        job = _get_existing_job(app, job_id)
        return _supporting_views_at_revision(job, revision)[1]

    @app.get("/api/jobs/{job_id}/properties")
    def get_job_properties(
        job_id: str,
        view: str | None = None,
        view_header: str | None = Header(default=None, alias="X-Workbench-View"),
        keys: list[str] | None = Query(default=None),
        table: str | None = None,
        revision: int | None = Query(default=None, ge=0),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=200, ge=1, le=10000),
        q: str = Query(default="", max_length=1000),
        sort: str | None = None,
        descending: bool = False,
    ) -> dict[str, Any]:
        job = _get_existing_job(app, job_id)
        if view is not None and view_header is not None and view != view_header:
            raise HTTPException(status_code=400, detail="Conflicting property views.")
        mode = view if view is not None else view_header
        if mode is None:
            mode = "table" if table is not None else "scope" if keys is not None else "full"
        if mode not in {"full", "catalog", "scope", "table", "table-query"}:
            raise HTTPException(status_code=400, detail="Unknown property view.")
        if ((keys is not None and mode != "scope") or (table is not None and mode not in {"table", "table-query"})
                or (mode not in {"table", "table-query"} and (offset != 0 or limit != 200))
                or (mode != "table-query" and (q or sort is not None or descending))):
            raise HTTPException(status_code=400, detail="Parameters do not match the requested property view.")
        if mode == "full":
            if revision is not None:
                raise HTTPException(status_code=400, detail="Use a scoped view to request a result revision.")
            # Capture one publication; do not build a catalog for legacy clients.
            with job._lock:
                result = job.result
            if result is None or result.status != "parsed":
                return {"properties": {}, "property_keys": []}
            return _parsed_property_payload(result.data)
        if mode != "catalog" and revision is None:
            raise HTTPException(status_code=400, detail="A result revision is required. Load the catalog first.")
        if mode in {"table", "table-query"} and table is None:
            raise HTTPException(status_code=400, detail="A table ID is required.")
        with job._lock:
            if revision is not None and revision != job._result_revision:
                raise HTTPException(status_code=409, detail="The result changed. Reload the property catalog.")
        index = job.property_index()
        if revision is not None and revision != index.revision:
            raise HTTPException(status_code=409, detail="The result changed. Reload the property catalog.")
        if mode == "catalog":
            return index.catalog
        if index.catalog["job"]["status"] != "parsed":
            raise HTTPException(status_code=409, detail="Job has no parsed result. Reload the property catalog.")
        try:
            response = (index.scope(keys) if mode == "scope" else index.query_table(table, offset, limit, q, sort, descending)
                        if mode == "table-query" else index.table(table, offset, limit))
            with job._lock:
                if revision != job._result_revision:
                    raise HTTPException(status_code=409, detail="The result changed. Reload the property catalog.")
            return response
        except KeyError as exc:
            raise HTTPException(status_code=400 if mode == "scope" else 404, detail=str(exc.args[0])) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/property-fields")
    def get_job_property_fields(job_id: str, request: PropertyFieldsRequest) -> dict[str, Any]:
        job = _get_existing_job(app, job_id)
        with job._lock:
            if request.revision != job._result_revision:
                raise HTTPException(status_code=409, detail="The result changed. Reload the property catalog.")
        index = job.property_index()
        if request.revision != index.revision or index.catalog["job"]["status"] != "parsed":
            raise HTTPException(status_code=409, detail="The result changed. Reload the property catalog.")
        try:
            response = index.fields(request.property_key, request.fields)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc.args[0])) from exc
        with job._lock:
            if request.revision != job._result_revision:
                raise HTTPException(status_code=409, detail="The result changed. Reload the property catalog.")
        return response

    @app.post("/api/jobs/{job_id}/render/geometry")
    def render_job_geometry(job_id: str, request: GeometryRenderRequest) -> dict[str, Any]:
        job = _get_existing_job(app, job_id)
        if not job.result or job.result.status != "parsed":
            raise HTTPException(status_code=400, detail="Job has not been parsed.")
        try:
            request_payload = (
                request.model_dump()
                if hasattr(request, "model_dump")
                else request.dict()
            )
            return render_geometry_publication(job.result.data, request_payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/jobs/{job_id}/molecule/graph")
    def resolve_job_molecule_graph(job_id: str, request: JobMoleculeGraphRequest) -> dict[str, Any]:
        job = _get_existing_job(app, job_id)
        if not job.result or job.result.status != "parsed":
            raise HTTPException(status_code=400, detail="Job has not been parsed.")
        request_payload = (
            request.model_dump()
            if hasattr(request, "model_dump")
            else request.dict()
        )
        return resolve_molecule_graph_from_data(job.result.data, request_payload)

    @app.get("/api/jobs/{job_id}/molecule/graph")
    def job_molecule_graph_method_hint(job_id: str) -> dict[str, Any]:
        _get_existing_job(app, job_id)
        return {
            "detail": "Molecule graph resolution requires POST with graph options.",
            "allowed_methods": ["POST"],
            "endpoint": f"/api/jobs/{job_id}/molecule/graph",
        }

    @app.post("/api/depictions/rdkit-2d")
    def rdkit_2d_layout(request: Rdkit2dLayoutRequest) -> dict[str, Any]:
        request_payload = (
            request.model_dump()
            if hasattr(request, "model_dump")
            else request.dict()
        )
        return build_rdkit_2d_layout(
            request_payload.get("atoms", []),
            request_payload.get("bonds", []),
        )

    @app.get("/api/molecules/rdkit-graph")
    def rdkit_molecule_graph_method_hint() -> dict[str, Any]:
        return {
            "detail": "RDKit molecule graph resolution requires POST with atoms, coordinates, and optional parser bonds.",
            "allowed_methods": ["POST"],
            "endpoint": "/api/molecules/rdkit-graph",
        }

    @app.post("/api/molecules/rdkit-graph")
    def rdkit_molecule_graph(request: MoleculeGraphRequest) -> dict[str, Any]:
        request_payload = (
            request.model_dump()
            if hasattr(request, "model_dump")
            else request.dict()
        )
        return resolve_rdkit_molecule_graph(
            atoms=request_payload.get("atoms", []),
            parser_bonds=request_payload.get("bonds", []),
            charge=request_payload.get("charge"),
            multiplicity=request_payload.get("multiplicity"),
            options=request_payload,
        )

    _mount_frontend(app, frontend_dir)
    return app


def _supporting_views_at_revision(job: StoredJob, revision: int | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Keep optional scoped clients' supporting data on the same publication."""

    def check() -> None:
        with job._lock:
            if revision is not None and revision != job._result_revision:
                raise HTTPException(status_code=409, detail="The result changed. Reload the property catalog.")
    check()
    views = job.supporting_views()
    check()
    return views


def _get_existing_job(app: FastAPI, job_id: str) -> StoredJob:
    """Fetch a stored job or raise a 404."""

    store: WorkbenchStore = app.state.workbench_store
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


def _files_payload(paths: list[Path]) -> dict[str, Any]:
    """Serialize discovered files for API responses."""

    return {
        "files": [
            {
                "path": str(path),
                "name": path.name,
                "parent": str(path.parent),
            }
            for path in paths
        ]
    }


def _run_native_dialog(kind: str, initial_dir: Path | None = None) -> list[str]:
    """Open a native file/folder dialog in a short-lived Python subprocess.

    Tk dialogs are intentionally isolated in a helper process because FastAPI
    route handlers run in worker threads and Tk is fussy about thread ownership.
    """

    if kind not in {"files", "folder"}:
        raise ValueError(f"Unsupported dialog kind: {kind}")
    code = _native_dialog_script(kind)
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code, str(initial_dir or "")],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Could not open native dialog: {exc}") from exc
    text = completed.stdout.strip()
    if not text:
        return []
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail="Native dialog returned invalid data.") from exc
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _dialog_initial_dir(app: FastAPI, requested: str | None) -> Path | None:
    """Return a valid starting directory for the native picker."""

    candidates = [
        requested,
        getattr(app.state, "workbench_last_dialog_dir", None),
        Path.home(),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_file():
            path = path.parent
        if path.is_dir():
            return path
    return None


def _remember_dialog_dir(app: FastAPI, paths: list[str]) -> None:
    """Keep the next native picker near the user's last selected location."""

    if not paths:
        return
    path = Path(paths[0]).expanduser()
    app.state.workbench_last_dialog_dir = path if path.is_dir() else path.parent


def _native_dialog_script(kind: str) -> str:
    """Return Python code for a native Tk file/folder chooser."""

    if kind == "files":
        return r'''
import json
import sys
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update_idletasks()
root.update()
options = {
    "title": "Open ORCA output files",
    "filetypes": (("ORCA outputs", "*.out *.log"), ("All files", "*.*")),
    "parent": root,
}
if len(sys.argv) > 1 and sys.argv[1]:
    options["initialdir"] = sys.argv[1]
paths = filedialog.askopenfilenames(**options)
root.destroy()
print(json.dumps(list(paths)))
'''
    return r'''
import json
import sys
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update_idletasks()
root.update()
options = {
    "title": "Open folder with ORCA outputs",
    "parent": root,
}
if len(sys.argv) > 1 and sys.argv[1]:
    options["initialdir"] = sys.argv[1]
path = filedialog.askdirectory(**options)
root.destroy()
print(json.dumps([path] if path else []))
'''


def _curated_sample_outputs(sample_root: Path, *, limit: int) -> list[Path]:
    """Return small, fast sample outputs for the built-in demo button."""

    preferred = [
        sample_root / "OPT" / "F3CNO.out",
        sample_root / "Diox" / "GOAT" / "RDB_vinyl_a_GOAT.out",
        sample_root / "EOM_def2TZVP" / "F3CNO.out",
        sample_root / "Freq" / "F3CNO.out",
        sample_root / "N" / "EPR" / "NC.out",
    ]
    selected: list[Path] = []
    seen: set[Path] = set()
    max_demo_bytes = 8_000_000

    for path in preferred:
        if path.exists() and path.stat().st_size <= max_demo_bytes:
            selected.append(path)
            seen.add(path.resolve())
            if len(selected) >= limit:
                return selected

    for path in discover_orca_outputs([sample_root]):
        resolved = path.resolve()
        if resolved in seen:
            continue
        try:
            if path.stat().st_size > max_demo_bytes:
                continue
        except OSError:
            continue
        selected.append(path)
        if len(selected) >= limit:
            break
    return selected


def _coerce_export_options(request: ExportOptionsRequest) -> ExportOptions:
    """Convert JSON export options into the service dataclass."""

    return ExportOptions(
        output_dir=Path(request.output_dir) if request.output_dir else None,
        write_json=request.write_json,
        write_csv=request.write_csv,
        write_markdown=request.write_markdown,
        write_hdf5=request.write_hdf5,
        compare_markdown=request.compare_markdown,
        detail_scope=request.detail_scope,
    )


def batch_payload(batch: StoredBatch) -> dict[str, Any]:
    """Serialize a batch for the API."""

    with batch._lock:
        return {
            "id": batch.id,
            "status": batch.status,
            "comparison_path": batch.comparison_path,
            "warning": batch.warning,
            "jobs": [job_payload(job) for job in batch.jobs],
        }


def job_payload(job: StoredJob) -> dict[str, Any]:
    """Serialize a job for the API without returning full parser data."""

    with job._lock:
        result = job.result
        elapsed = 0.0 if job.started_at is None else (
            (job.finished_at if job.finished_at is not None else monotonic()) - job.started_at
        )
        payload: dict[str, Any] = {
            "id": job.id,
            "batch_id": job.batch_id,
            "path": str(job.path),
            "name": job.path.name,
            "status": job.status,
            "result_revision": job._result_revision,
            "progress": {
                "stage": job.progress_stage,
                "message": job.progress_message,
                "elapsed_seconds": round(max(0.0, elapsed), 1),
            },
        }
    if result is None:
        return payload
    payload.update(
        {
            "status": result.status,
            "summary": asdict(result.summary) if result.summary else None,
            "warnings": result.warnings,
            "error": result.error,
            "output_paths": [str(path) for path in result.output_paths],
        }
    )
    return payload


def _json_preview_to_object(text: str) -> dict[str, Any]:
    """Parse the service JSON preview defensively."""

    import json

    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return {"preview": text}
    return value if isinstance(value, dict) else {"preview": value}


_DEFAULT_FRONTEND_DIR = Path(__file__).resolve().parent / "web" / "dist"


@contextmanager
def _frontend_snapshot(source: Path):
    """Keep the server's entry HTML and deferred chunks together for its lifetime."""
    index = source / "index.html"
    if not index.is_file():
        yield source
        return

    expected_entry = index.read_bytes()
    with TemporaryDirectory(prefix="orca-workbench-frontend-") as root:
        snapshot = Path(root) / "dist"
        copytree(source, snapshot)
        if (snapshot / "index.html").read_bytes() != expected_entry or index.read_bytes() != expected_entry:
            raise RuntimeError("The Workbench frontend changed during startup. Retry after the build finishes.")
        yield snapshot


def _mount_frontend(app: FastAPI, web_dist: Path | None = None) -> None:
    """Serve a Vite build from the selected directory."""

    web_dist = _DEFAULT_FRONTEND_DIR if web_dist is None else web_dist
    index = web_dist / "index.html"
    assets = web_dist / "assets"
    if not index.exists():
        return
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/")
    def frontend_index() -> FileResponse:
        return FileResponse(index)

    @app.get("/{full_path:path}")
    def frontend_fallback(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found.")
        return FileResponse(index)


def main(argv: list[str] | None = None) -> None:
    """Run the local ORCA Workbench server."""

    parser = argparse.ArgumentParser(description="Run the ORCA Workbench local web server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--parse-workers", type=int, default=2, help="Maximum independent-file workers; 1 keeps serial parsing.")
    parser.add_argument("--parse-memory-mib", type=int, default=4096, help="Active parser-worker memory allowance in MiB.")
    parser.add_argument("--parse-reserve-mib", type=int, default=1024, help="System memory headroom kept available in MiB.")
    parser.add_argument("--result-memory-mib", type=int, default=256, help="Idle calculation value allowance in MiB; active requests may exceed it.")
    parser.add_argument("--result-archive-dir", type=Path, help="Private calculation snapshot directory for this session.")
    parser.add_argument("--frontend-dir", type=Path, help="Directory containing a built Workbench frontend.")
    args = parser.parse_args(argv)
    if args.result_memory_mib < 0:
        parser.error("The result memory allowance cannot be negative.")
    if args.frontend_dir is not None and not (args.frontend_dir / "index.html").is_file():
        parser.error("The frontend directory must contain index.html.")
    try:
        limits = ProcessLimits(max_workers=args.parse_workers, memory_budget_bytes=args.parse_memory_mib * 1024**2,
                               system_reserve_bytes=args.parse_reserve_mib * 1024**2)
    except ValueError as exc:
        parser.error(str(exc))

    import uvicorn

    with _frontend_snapshot(args.frontend_dir or _DEFAULT_FRONTEND_DIR) as frontend_dir:
        uvicorn.run(
            create_app(process_limits=limits, result_memory_bytes=args.result_memory_mib * 1024**2,
                       result_archive_root=args.result_archive_dir, frontend_dir=frontend_dir),
            host=args.host,
            port=args.port,
        )


if __name__ == "__main__":
    main()
