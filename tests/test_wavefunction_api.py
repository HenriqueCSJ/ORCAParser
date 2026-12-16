"""Internal-field orchestration with a deterministic, cancellable engine stub."""

from copy import deepcopy
from pathlib import Path
import threading
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orca_parser.cube import Volume
from orca_workbench.volume_api import install_volume_routes
from orca_workbench.wavefunction_api import GenerationQueue, install_wavefunction_routes


def parsed_data(*, spin_layout="restricted_closed_shell", reference="RHF", block_id="mo-1"):
    channel = {"id": "restricted", "spin": "restricted", "status": "complete",
               "shape": [1, 2], "missing_coefficient_count": 0, "diagnostics": [],
               "mo_indices": [0, 2], "occupations": [2.0, 0.0],
               "ao_rows": [{"atom_index": 0, "symbol": "He", "label": "1s"}],
               "coefficients": [[1.0, 0.0]]}
    return {"molecular_orbitals": {"blocks": [{"id": block_id, "status": "complete",
             "resolved_reference_type": reference, "spin_layout": spin_layout,
             "source": {"line_start": 100}, "channels": [channel], "diagnostics": []}]},
            "basis_definitions": {"blocks": [{"definitions": [{"primitives": [1.0]}]}]},
            "wavefunction_sources": {"sources": [{"mo_block_id": block_id,
              "status": "printed_data_consistent", "diagnostics": []}]}}


class StubEngine:
    def __init__(self):
        self.preparations = []
        self.generations = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.fail_prepare = None
        self.fail_generate = None
        self.memory_bytes = 128
        self.active = self.peak_active = 0

    def prepare_wavefunction(self, data, mo_block_id, *, progress, cancel):
        self.preparations.append((data, mo_block_id))
        progress(0.5, "Checking overlap")
        if self.fail_prepare:
            raise ValueError(self.fail_prepare)
        return SimpleNamespace(memory_bytes=self.memory_bytes, data=data, mo_block_id=mo_block_id)

    def generate_field(self, prepared, *, kind, shape, padding_angstrom, channel,
                       orbital_index, workers, progress, cancel):
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        self.generations.append({"kind": kind, "shape": shape, "channel": channel,
                                 "orbital_index": orbital_index, "workers": workers})
        try:
            progress(0.5, "Evaluating batch")
            progress(0.1, "Monotonic progress")
            self.entered.set()
            while not self.release.wait(0.01):
                if cancel():
                    raise RuntimeError("cancelled at batch boundary")
            if self.fail_generate:
                raise ValueError(self.fail_generate)
            values = np.ones(shape, dtype=np.float32)
            values.flags.writeable = False
            return Volume(uuid4().hex, f"{prepared.mo_block_id} · Stub field", kind, "e/bohr^3", values,
                          np.zeros(3), np.eye(3), ((2, 2.0, 0.0, 0.0, 0.0),),
                          {"engine": "stub", "data_marker": prepared.data.get("marker")})
        finally:
            self.active -= 1


@pytest.fixture
def harness():
    engines, queues = [], []

    def make(*, data=None, **bounds):
        engine = StubEngine()
        engines.append(engine)
        job = SimpleNamespace(id="job-a", status="parsed", path=Path("does-not-exist.out"),
                              result=SimpleNamespace(status="parsed", data=data or parsed_data()))
        jobs = {job.id: job}
        app = FastAPI()
        volumes = install_volume_routes(app)
        queue = GenerationQueue(SimpleNamespace(get_job=jobs.get), volumes, engine=engine, **bounds)
        queues.append(queue)
        install_wavefunction_routes(app, queue=queue)
        return SimpleNamespace(client=TestClient(app), queue=queue, engine=engine,
                               jobs=jobs, job=job, volumes=volumes)

    yield make
    for engine in engines:
        engine.release.set()
    for queue in queues:
        queue.close()
        queue._executor.shutdown(wait=True)


def request(**changes):
    return {"job_id": "job-a", "mo_block_id": "mo-1", "kind": "electron-density",
            "shape": [8, 9, 10], **changes}


def start(h, **changes):
    response = h.client.post("/api/volumes/generate", json=request(**changes))
    assert response.status_code == 202, response.text
    return response.json()


def finish(h, task):
    h.queue._tasks[task["id"]].future.result(timeout=4)
    response = h.client.get(f"/api/volumes/generations/{task['id']}")
    assert response.status_code == 200
    return response.json()


class StubNative:
    def __init__(self):
        self.calls = []
        self.closed = False
        self.choice = {"mo_block_id": "saved-a", "native_source_id": "saved-a", "source_line": None,
            "reference_type": "CAS", "available_kinds": ["spin-density"], "diagnostics": [], "channels": [],
            "orbital_file": "sample.gbw", "density_name": "Tdens-CAS.mult.3.root.2.r"}

    def source(self, job_id, source_id, toolchain_id):
        if (job_id, source_id, toolchain_id) != ("job-a", "saved-a", "orca-6"):
            raise ValueError("Exact saved source is not discovered.")
        return None, self.choice

    def load_data(self, job_id, source_id, toolchain_id, *, progress, cancel):
        self.source(job_id, source_id, toolchain_id)
        self.calls.append((job_id, source_id, toolchain_id))
        progress(.5, "Extracting native parameters")
        return {"marker": "native-exact-root-2", "wavefunction_sources": {"sources": [{}]}}

    def close(self):
        self.closed = True


def test_saved_source_revision_is_checked_before_and_after_discovery(harness):
    native = StubNative()
    h = harness(native=native)
    h.job._lock = threading.RLock()
    h.job._result_revision = 1
    discovery = []

    def list_sources(job, toolchain_id):
        discovery.append(job._result_revision)
        if len(discovery) == 1:
            with job._lock:
                job._result_revision = 2
        return {"job_id": job.id, "toolchain_id": toolchain_id, "sources": [native.choice]}

    native.list_sources = list_sources
    url = "/api/jobs/job-a/native-wavefunctions"
    assert h.client.post(url, json={"result_revision": 0}).status_code == 409
    assert discovery == []
    assert h.client.post(url, json={"result_revision": 1}).status_code == 409
    options = dict(source_route="saved", mo_block_id="saved-a", native_source_id="saved-a",
                   toolchain_id="orca-6", kind="spin-density")
    assert h.client.post("/api/volumes/generate", json=request(**options, result_revision=1)).status_code == 409
    assert not native.calls
    response = h.client.post(url, json={"result_revision": 2, "toolchain_id": "orca-6"})
    assert response.status_code == 200
    assert response.json()["sources"] == [native.choice]
    assert discovery == [1, 2]
    final = finish(h, start(h, **options, result_revision=2))
    assert final["status"] == "complete"
    assert final["source"]["result_revision"] == 2


def test_native_generation_uses_exact_saved_source_and_shared_cache(harness):
    native = StubNative()
    data = parsed_data()
    data["wavefunction_sources"]["sources"][0]["reported_relativistic_method"] = "X2C"
    h = harness(data=data, native=native)
    options = dict(source_route="saved", mo_block_id="saved-a", native_source_id="saved-a",
                   toolchain_id="orca-6", kind="spin-density")
    final = finish(h, start(h, **options))
    assert final["status"] == "complete"
    assert final["source"]["density_name"] == "Tdens-CAS.mult.3.root.2.r"
    assert h.engine.preparations[0][1] == "native-mo-block-1"
    extracted = h.engine.preparations[0][0]
    assert extracted["marker"] == "native-exact-root-2"
    # An unrelated output Hamiltonian must not be copied without the Parser's
    # native geometry/basis association (this stub deliberately has none).
    assert "reported_relativistic_method" not in extracted["wavefunction_sources"]["sources"][0]
    assert "molecular_orbitals" not in extracted
    finish(h, start(h, **options))
    assert len(native.calls) == len(h.engine.preparations) == 1


@pytest.mark.parametrize("changes", [
    {"source_route": "saved"},
    {"source_route": "saved", "native_source_id": "saved-a", "toolchain_id": "orca-6"},
    {"source_route": "printed", "toolchain_id": "orca-6"},
    {"source_route": "saved", "mo_block_id": "unknown", "native_source_id": "unknown", "toolchain_id": "orca-6"},
])
def test_native_generation_rejects_ambiguous_or_undiscovered_sources(harness, changes):
    h = harness(native=StubNative())
    response = h.client.post("/api/volumes/generate", json=request(**changes))
    assert response.status_code == 422
    assert not h.engine.preparations


def test_light_choices_preserve_orca_indices_and_never_send_matrices(harness):
    h = harness()
    before = deepcopy(h.job.result.data)
    response = h.client.get("/api/jobs/job-a/wavefunctions")
    assert response.status_code == 200
    choice = response.json()["sources"][0]
    assert choice["source_line"] == 100 and choice["reference_type"] == "RHF"
    assert choice["available_kinds"] == ["orbital", "electron-density", "spin-density"]
    assert choice["channels"][0]["mo_indices"] == [0, 2]
    assert choice["channels"][0]["status"] == "complete"
    assert choice["channels"][0]["ao_count"] == 1 and choice["channels"][0]["orbital_count"] == 2
    assert choice["channels"][0]["missing_coefficient_count"] == 0
    assert choice["channels"][0]["diagnostics"] == []
    assert "coefficients" not in response.text and "ao_rows" not in response.text
    assert h.engine.preparations == []
    assert h.job.result.data == before


def test_partial_beta_channel_exposes_specific_diagnostics_without_relaxing_eligibility(harness):
    data = parsed_data(reference="UHF", spin_layout="unrestricted")
    block = data["molecular_orbitals"]["blocks"][0]
    alpha = block["channels"][0]
    alpha.update(id="alpha", spin="alpha", shape=[342, 342], mo_indices=list(range(342)))
    beta = deepcopy(alpha)
    beta.update(id="beta", spin="beta", status="partial", missing_coefficient_count=342,
                diagnostics=[{"code": "missing_coefficients", "message": "Column block at line 5594 is missing one AO row."},
                             "The final beta coefficient table is incomplete."])
    block.update(status="partial", channels=[alpha, beta])
    data["wavefunction_sources"]["sources"][0]["status"] = "incomplete_or_inconsistent"
    h = harness(data=data)
    before = deepcopy(data)
    response = h.client.get("/api/jobs/job-a/wavefunctions")
    source = response.json()["sources"][0]
    assert source["status"] == "unavailable" and source["available_kinds"] == []
    assert source["parser_status"] == "partial"
    assert source["association_status"] == "incomplete_or_inconsistent"
    assert source["channels"][0]["status"] == "complete"
    channel = source["channels"][1]
    assert channel["status"] == "partial" and channel["ao_count"] == 342
    assert channel["orbital_count"] == 342 and channel["missing_coefficient_count"] == 342
    assert channel["diagnostics"] == ["Column block at line 5594 is missing one AO row.",
                                     "The final beta coefficient table is incomplete."]
    assert all("coefficients" not in item and "ao_rows" not in item for item in source["channels"])
    assert h.client.post("/api/volumes/generate", json=request()).status_code == 422
    assert data == before and not h.engine.preparations


def test_restricted_spin_choice_requires_parser_high_spin_evidence(harness):
    data = parsed_data(reference="ROHF", spin_layout="restricted_open_shell")
    h = harness(data=data)
    before = h.client.get("/api/jobs/job-a/wavefunctions").json()["sources"][0]
    assert "spin-density" not in before["available_kinds"]
    data["wavefunction_sources"]["sources"][0]["spin_density_reconstruction"] = {
        "status": "explicit_high_spin", "convention": "alpha_minus_beta"}
    after = h.client.get("/api/jobs/job-a/wavefunctions").json()["sources"][0]
    assert "spin-density" in after["available_kinds"]
    assert after["spin_reconstruction_status"] == "explicit_high_spin"
    # Choices only advertise the Parser contract; the real engine independently
    # validates evidence, occupations and analytic overlaps before generation.
    assert not h.engine.preparations


def test_relativistic_representation_limitation_exposed_before_generation(harness):
    data = parsed_data()
    data["wavefunction_sources"]["sources"][0]["reported_relativistic_method"] = "X2C"
    h = harness(data=data)
    source = h.client.get("/api/jobs/job-a/wavefunctions").json()["sources"][0]
    assert source["representation_note"] == "X2C orbital representation: relativistic property picture-change transformations are not applied."


@pytest.mark.parametrize("shape", [None, [], [342], [-1, 342], [True, 342], [342.5, 342], "342x342"])
def test_unknown_channel_dimensions_are_not_invented(harness, shape):
    data = parsed_data()
    channel = data["molecular_orbitals"]["blocks"][0]["channels"][0]
    channel["shape"] = shape
    channel.pop("missing_coefficient_count")
    h = harness(data=data)
    choice = h.client.get("/api/jobs/job-a/wavefunctions").json()["sources"][0]["channels"][0]
    assert choice["ao_count"] is None and choice["orbital_count"] == 2
    assert "missing_coefficient_count" not in choice


@pytest.mark.parametrize("reference,layout,spin", [
    ("RHF", "restricted_closed_shell", True), ("RKS", "restricted_closed_shell", True),
    ("UHF", "unrestricted", True), ("UKS", "unrestricted", True),
    ("ROHF", "restricted_open_shell", False), ("ROKS", "restricted_open_shell", False),
    ("RHF/ROHF", "unknown", False),
])
def test_reference_choices_never_invent_open_shell_spin(harness, reference, layout, spin):
    h = harness(data=parsed_data(reference=reference, spin_layout=layout))
    choice = h.client.get("/api/jobs/job-a/wavefunctions").json()["sources"][0]
    assert ("spin-density" in choice["available_kinds"]) is spin
    if not spin:
        response = h.client.post("/api/volumes/generate", json=request(kind="spin-density"))
        assert response.status_code == 422
        assert "occupation convention" in response.text


def test_generation_publishes_volume_and_captures_source_without_opening_output(harness):
    h = harness()
    final = finish(h, start(h))
    assert final["status"] == "complete" and final["progress"] == 1
    assert final["error"] is None and final["volume"]["shape"] == [8, 9, 10]
    assert final["volume"]["source"]["workbench_source"] == final["source"]
    assert final["source"]["path"] == "does-not-exist.out"
    assert final["volume"]["label"] == "does-not-exist.out · mo-1 · Stub field"
    volume_id = final["volume"]["id"]
    assert h.client.get(f"/api/volumes/{volume_id}").status_code == 200
    assert h.client.get(f"/api/volumes/{volume_id}/cube").status_code == 200
    assert h.queue._tasks[final["id"]].data is None
    assert h.engine.generations[0]["workers"] == 4


def test_explicit_orbital_selection_uses_printed_zero_based_index(harness):
    h = harness()
    final = finish(h, start(h, kind="orbital", channel="restricted", orbital_index=0))
    assert final["status"] == "complete"
    assert h.engine.generations[0]["orbital_index"] == 0
    response = h.client.post("/api/volumes/generate", json=request(kind="orbital", channel="restricted", orbital_index=1))
    assert response.status_code == 422 and "not available" in response.text


@pytest.mark.parametrize("changes", [
    {"shape": [8, 8, 7]}, {"shape": [193, 8, 8]}, {"shape": [160, 160, 160]},
    {"shape": [8, 8, 8.5]}, {"shape": [8, 8, True]}, {"shape": [8, 8]},
    {"padding_angstrom": 0}, {"padding_angstrom": 21}, {"workers": 0}, {"workers": 9},
    {"kind": "esp"}, {"kind": "orbital"}, {"orbital_index": 0},
])
def test_request_limits_fail_before_queueing(harness, changes):
    h = harness()
    response = h.client.post("/api/volumes/generate", json=request(**changes))
    assert response.status_code == 422
    assert not h.queue._tasks and not h.engine.generations


def test_missing_block_and_partial_latest_are_not_silently_substituted(harness):
    h = harness()
    later = deepcopy(h.job.result.data["molecular_orbitals"]["blocks"][0])
    later.update(id="mo-2", status="partial")
    h.job.result.data["molecular_orbitals"]["blocks"].append(later)
    for block_id in ["mo-2", "absent"]:
        response = h.client.post("/api/volumes/generate", json=request(mo_block_id=block_id))
        assert response.status_code == 422
    assert not h.engine.preparations
    assert finish(h, start(h))["status"] == "complete"


def test_missing_association_and_incomplete_channels_disable_generation(harness):
    for mode in ("binding", "channel"):
        data = parsed_data()
        if mode == "binding":
            data.pop("wavefunction_sources")
        else:
            data["molecular_orbitals"]["blocks"][0]["channels"][0]["status"] = "partial"
        h = harness(data=data)
        choice = h.client.get("/api/jobs/job-a/wavefunctions").json()["sources"][0]
        assert not choice["available_kinds"] and choice["diagnostics"]
        assert h.client.post("/api/volumes/generate", json=request()).status_code == 422


def test_single_worker_queue_bounds_progress_and_cancellation(harness):
    h = harness(max_pending=2)
    h.engine.release.clear()
    first = start(h)
    assert h.engine.entered.wait(2)
    running = h.client.get(f"/api/volumes/generations/{first['id']}").json()
    assert running["status"] == "running" and running["progress"] == pytest.approx(0.595)
    queued = start(h)
    assert h.client.post("/api/volumes/generate", json=request()).status_code == 429
    cancelled = h.client.delete(f"/api/volumes/generations/{queued['id']}").json()
    assert cancelled["status"] == "cancelled" and cancelled["volume"] is None
    h.client.delete(f"/api/volumes/generations/{first['id']}")
    assert finish(h, first)["status"] == "cancelled"
    assert not h.volumes._volumes
    h.engine.release.set()
    assert finish(h, start(h))["status"] == "complete"
    assert h.engine.peak_active == 1


def test_queued_task_retains_captured_result_when_job_result_changes(harness):
    h = harness()
    h.engine.release.clear()
    first = start(h)
    assert h.engine.entered.wait(2)
    second_data = parsed_data()
    second_data["marker"] = "captured source"
    second_job = SimpleNamespace(id="job-b", status="parsed", path=Path("original.out"),
                                result=SimpleNamespace(status="parsed", data=second_data))
    h.jobs["job-b"] = second_job
    queued = start(h, job_id="job-b")
    replacement = parsed_data()
    replacement["marker"] = "replacement"
    second_job.result = SimpleNamespace(status="parsed", data=replacement)
    second_job.path = Path("replacement.out")
    h.engine.release.set()
    assert finish(h, first)["status"] == "complete"
    result = finish(h, queued)
    assert result["volume"]["source"]["data_marker"] == "captured source"
    assert result["source"]["path"] == "original.out"
    assert result["volume"]["label"] == "original.out · mo-1 · Stub field"


@pytest.mark.parametrize("stage", ["prepare", "generate"])
def test_engine_errors_are_visible_and_never_publish_partial_fields(harness, stage):
    h = harness()
    setattr(h.engine, f"fail_{stage}", "Printed overlap validation failed")
    result = finish(h, start(h))
    assert result["status"] == "failed" and "overlap validation" in result["error"]
    assert result["volume"] is None and not h.volumes._volumes
    assert h.queue._tasks[result["id"]].data is None


def test_prepared_cache_is_reused_bounded_and_task_retention_is_bounded(harness):
    h = harness(max_pending=1, max_tasks=2, max_prepared=1, prepared_bytes=128)
    first = finish(h, start(h))
    finish(h, start(h))
    assert len(h.engine.preparations) == 1
    new_data = deepcopy(h.job.result.data)
    h.job.result = SimpleNamespace(status="parsed", data=new_data)
    finish(h, start(h))
    assert len(h.engine.preparations) == 2
    assert len(h.queue._prepared) == 1 and h.queue._prepared_size == 128
    assert len(h.queue._tasks) == 2
    assert h.client.get(f"/api/volumes/generations/{first['id']}").status_code == 404


def test_oversized_preparations_are_not_cached(harness):
    h = harness(prepared_bytes=64)
    finish(h, start(h))
    finish(h, start(h))
    assert len(h.engine.preparations) == 2 and not h.queue._prepared


def test_cancel_during_preparation_never_enters_grid_evaluation(harness):
    h = harness()
    entered = threading.Event()

    def prepare(data, mo_block_id, *, progress, cancel):
        entered.set()
        while not cancel():
            threading.Event().wait(0.01)
        raise RuntimeError("preparation cancelled")

    h.engine.prepare_wavefunction = prepare
    task = start(h)
    assert entered.wait(2)
    h.client.delete(f"/api/volumes/generations/{task['id']}")
    assert finish(h, task)["status"] == "cancelled"
    assert not h.engine.generations and not h.queue._prepared


def test_explicit_engine_cancellation_and_missing_dependency_are_actionable(harness, monkeypatch):
    from orca_workbench import wavefunction_api

    h = harness()

    class FieldCancelled(RuntimeError):
        pass

    def cancelled(*args, **kwargs):
        raise FieldCancelled("stopped")

    h.engine.FieldCancelled = FieldCancelled
    h.engine.prepare_wavefunction = cancelled
    result = finish(h, start(h))
    assert result["status"] == "cancelled" and result["error"] is None
    h.queue._engine = None
    real_import = wavefunction_api.importlib.import_module

    def missing_engine(name, *args, **kwargs):
        if name == "orca_fields":
            raise ModuleNotFoundError("numba is not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(wavefunction_api.importlib, "import_module", missing_engine)
    assert h.client.get("/api/jobs/job-a/wavefunctions").status_code == 200
    result = finish(h, start(h))
    assert result["status"] == "failed" and "optional numerical dependencies" in result["error"]
    assert not h.volumes._volumes


def test_shutdown_cancels_inflight_generation_and_rejects_new_work(harness):
    h = harness()
    h.engine.release.clear()
    task = start(h)
    assert h.engine.entered.wait(2)
    h.queue.close()
    assert finish(h, task)["status"] == "cancelled"
    assert not h.queue._prepared and h.queue._prepared_size == 0
    assert h.client.post("/api/volumes/generate", json=request()).status_code == 503


def test_missing_running_failed_jobs_and_unknown_tasks(harness):
    h = harness()
    assert h.client.get("/api/jobs/absent/wavefunctions").status_code == 404
    for status in ("running", "queued", "failed"):
        h.job.status = status
        assert h.client.get("/api/jobs/job-a/wavefunctions").status_code == 409
        assert h.client.post("/api/volumes/generate", json=request()).status_code == 409
    assert h.client.get("/api/volumes/generations/absent").status_code == 404
    assert h.client.delete("/api/volumes/generations/absent").status_code == 404


def test_generic_properties_omit_heavy_sections_without_mutating_parser_result():
    from orca_workbench.server import StoredJob, create_app

    data = parsed_data()
    before = deepcopy(data)
    app = create_app()
    job = StoredJob("job-light", "batch", Path("does-not-exist.out"))
    job.status = "parsed"
    job.result = SimpleNamespace(status="parsed", data=data)
    app.state.workbench_store._jobs[job.id] = job
    with TestClient(app) as client:
        response = client.get(f"/api/jobs/{job.id}/properties")
        assert response.status_code == 200
        payload = response.json()
        assert "coefficients" not in response.text and "primitives" not in str(payload["properties"])
        assert "molecular_orbitals" not in payload["property_keys"]
        assert set(payload["retained_backend_sections"]) == {"molecular_orbitals", "basis_definitions"}
        assert "scientific exports" in payload["retained_backend_note"]
        assert job.result.data is data and data == before
        choices = client.get(f"/api/jobs/{job.id}/wavefunctions")
        assert choices.status_code == 200 and len(choices.json()["sources"]) == 1
    app.state.workbench_store._executor.shutdown(wait=True)
