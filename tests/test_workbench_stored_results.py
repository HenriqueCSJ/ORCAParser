"""Actual job/store/request ownership under forced eviction and source races."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
import weakref

from fastapi.testclient import TestClient
from starlette.responses import StreamingResponse
import pytest

from orca_parser import ORCAParser
from orca_workbench import server, service
from orca_workbench.result_cache import CanonicalCalculation, ResultCache
from orca_workbench.stored_results import ArchivedResult, ResultRepository, result_scope


def result(tmp_path, marker=1, data=None):
    data = data if data is not None else {"source_file": str(tmp_path / "job.out"),
        "scf": {"final_single_point_energy_Eh": -marker},
        "plugin": {"rows": [{"root": 0, "value": -0.0}, {"root": 2, "value": marker}]}}
    summary = service.build_workbench_summary(data, tmp_path / "job.out")
    owner = CanonicalCalculation(data, summary, (), "Retained provenance", reusable=False)
    return service.WorkbenchResult(tmp_path / "job.out", "parsed", summary=replace(summary),
        data=data, canonical_calculation=owner, provenance_text=owner.provenance_text,
        parser=SimpleNamespace(data=data))


def publish(app, item):
    job = server.StoredJob("job-a", "batch-a", item.path)
    store = app.state.workbench_store
    job.finish(store._results.retain(item, store._result_cache))
    store._jobs[job.id] = job
    return job


def test_metadata_poll_does_not_restore_evicted_data(tmp_path, monkeypatch):
    app = server.create_app(result_archive_root=tmp_path / "archive", result_memory_bytes=0)
    with TestClient(app) as client:
        original = result(tmp_path)
        reference = weakref.ref(original.canonical_calculation)
        job = publish(app, original)
        del original
        assert reference() is None
        archive = job.result.archive
        def forbidden(*args):
            raise AssertionError("Metadata polling restored the calculation")
        monkeypatch.setattr(archive, "get", forbidden)
        payload = client.get("/api/jobs/job-a").json()
        assert payload["status"] == "parsed" and payload["summary"]["energy_Eh"] == -1
        assert archive.info()["loads"] == 0


def test_routes_restore_full_values_and_release_catalogs_without_parsing(tmp_path, monkeypatch):
    app = server.create_app(result_archive_root=tmp_path / "archive", result_memory_bytes=0)
    def forbidden(*args, **kwargs):
        raise AssertionError("Historical views must never parse input again")
    monkeypatch.setattr(ORCAParser, "parse", forbidden)
    with TestClient(app) as client:
        job = publish(app, result(tmp_path))
        archive = job.result.archive
        for _ in range(2):
            catalog = client.get("/api/jobs/job-a/properties?view=catalog").json()
            assert catalog["revision"] == 1
            table = next(row for row in catalog["tables"] if row["propertyKey"] == "plugin")
            page = client.get("/api/jobs/job-a/properties", params={"view": "table", "table": table["id"], "revision": 1}).json()
            assert page["rows"] == [{"root": 0, "value": -0.0}, {"root": 2, "value": 1}]
            assert client.get("/api/jobs/job-a/provenance").json()["text"] == "Retained provenance"
            assert client.get("/api/jobs/job-a/snapshots").status_code == 200
            full = client.get("/api/jobs/job-a/properties").json()
            assert full["properties"]["plugin"]["rows"] == page["rows"]
            gc.collect()
            assert archive.info()["weak_owners"] == archive.info()["active_leases"] == 0
            assert job._views is None and job._property_index() is None


def test_leases_survive_stream_send_and_parallel_eviction(tmp_path):
    app = server.create_app(result_archive_root=tmp_path / "archive", result_memory_bytes=0)
    job = publish(app, result(tmp_path))
    archive = job.result.archive
    entered, release = threading.Event(), threading.Event()
    @app.get("/api/lease-test")
    def stream():
        data = job.result.data
        def chunks():
            entered.set()
            assert release.wait(10)
            yield json.dumps(data)
        return StreamingResponse(chunks(), media_type="application/json")
    app.router.routes.insert(0, app.router.routes.pop())  # Before the SPA catchall.
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(client.get, "/api/lease-test")
        try:
            assert entered.wait(5)
            archive.clear_unpinned()
            assert archive.info()["active_leases"] == 1
            assert archive.info()["resident_calculations"] == 1
        finally:
            release.set()
        assert pending.result(10).json()["plugin"]["rows"][1]["value"] == 1
        assert archive.info()["active_leases"] == archive.info()["resident_calculations"] == 0


def test_failed_response_releases_request_scope(tmp_path):
    app = server.create_app(result_archive_root=tmp_path / "archive", result_memory_bytes=0)
    job = publish(app, result(tmp_path))
    @app.get("/api/lease-error")
    def fail():
        assert job.result.data
        raise ValueError("intentional response failure")
    app.router.routes.insert(0, app.router.routes.pop())
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/api/lease-error").status_code == 500
        assert job.result.archive.info()["active_leases"] == 0


def test_concurrent_request_scopes_share_one_loaded_owner(tmp_path):
    repository = ResultRepository(root=tmp_path, resident_budget_bytes=0)
    archived = repository.retain(result(tmp_path))
    barrier = threading.Barrier(6)
    def read(_):
        with result_scope():
            owner = archived.canonical_calculation
            barrier.wait(5)
            assert archived.data is owner.data
            barrier.wait(5)
            return id(owner)
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            owners = list(pool.map(read, range(6)))
        assert len(set(owners)) == 1
        assert archived.archive.info()["loads"] == 1
        assert archived.archive.info()["active_leases"] == 0
    finally:
        repository.close()


def test_archive_failure_preserves_success_and_reports_unbounded_fallback(tmp_path, monkeypatch):
    repository = ResultRepository(root=tmp_path)
    archive = repository._storage()
    original = result(tmp_path)
    def failed(*args):
        raise OSError("disk full")
    monkeypatch.setattr(archive, "put", failed)
    try:
        kept = repository.retain(original)
        assert kept.status == "parsed" and kept.data is original.data
        assert kept.canonical_calculation is original.canonical_calculation
        assert kept.summary.warning_count == 1 and "disk full" in kept.warnings[0]
        assert not original.warnings and original.summary.warning_count == 0
        assert repository.info()["fallbacks"] == 1
    finally:
        repository.close()


def test_legacy_parser_is_preserved_and_counted(tmp_path):
    repository = ResultRepository(root=tmp_path)
    original = service.WorkbenchResult(tmp_path / "legacy.out", "parsed", data={"opaque": object()}, parser=object())
    assert repository.retain(original) is original
    assert repository.info()["unmanaged_results"] == 1 and repository.info()["archive"] is None
    repository.close()


def test_complete_comparison_matches_unarchived_export_after_eviction(tmp_path):
    one, two = result(tmp_path, 1), result(tmp_path, 2)
    two.path = tmp_path / "second.out"
    expected = service.write_comparison_report([one, two], tmp_path / "before").read_text(encoding="utf-8")
    repository = ResultRepository(root=tmp_path / "archive", resident_budget_bytes=0)
    try:
        archived = [repository.retain(one), repository.retain(two)]
        del one, two
        actual = service.write_comparison_report(archived, tmp_path / "after").read_text(encoding="utf-8")
        assert actual == expected
        assert repository.info()["archive"]["active_leases"] == 0
    finally:
        repository.close()


def test_same_session_reopen_uses_disk_and_invalidates_same_size_source_edits(tmp_path, monkeypatch):
    path = tmp_path / "job.out"
    path.write_text("Program Version 6.1.0\nFINAL SINGLE POINT ENERGY -1.125\n****ORCA TERMINATED NORMALLY****\n", encoding="utf-8")
    calls = []
    original = ORCAParser.parse
    def count(self, *args, **kwargs):
        calls.append(True)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(ORCAParser, "parse", count)
    repository, cache = ResultRepository(root=tmp_path / "archive", resident_budget_bytes=0), ResultCache()
    def open_result():
        opened = service.parse_orca_file(path, sections=["scf"], result_cache=cache)
        assert opened.status == "parsed", opened.error
        return repository.retain(opened, cache)
    try:
        one = open_result()
        assert repository.info()["archive"]["weak_owners"] == 0
        two = open_result()
        assert len(calls) == 1 and cache.info()["disk_hits"] == 1
        assert one.reference == two.reference
        before = path.stat()
        path.write_bytes(path.read_bytes().replace(b"-1.125", b"-2.250"))
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        three = open_result()
        assert len(calls) == 2 and three.summary.energy_Eh == -2.25
        assert one.summary.energy_Eh == -1.125
        # Historical display still reads the original result, not the new file.
        assert one.data["scf"]["final_single_point_energy_Eh"] == -1.125
        path.write_bytes(path.read_bytes().replace(b"-2.250", b"-1.125"))
        four = open_result()
        assert len(calls) == 2 and four.reference == one.reference
    finally:
        repository.close()


def test_background_generation_retains_exact_owner_after_http_scope_ends(tmp_path):
    from test_wavefunction_api import parsed_data, StubEngine
    from orca_workbench.wavefunction_api import GenerationQueue, GenerateFieldRequest
    from orca_workbench.volumes import VolumeStore
    repository = ResultRepository(root=tmp_path, resident_budget_bytes=0)
    archived = repository.retain(result(tmp_path, data=parsed_data()))
    job = SimpleNamespace(path=archived.path, status="parsed", result=archived)
    engine = StubEngine()
    engine.release.clear()
    queue = GenerationQueue(SimpleNamespace(get_job=lambda _: job), VolumeStore(), engine=engine)
    try:
        with result_scope():
            owner = weakref.ref(archived.canonical_calculation)
            task = queue.submit(GenerateFieldRequest(job_id="job-a", mo_block_id="mo-1", kind="orbital",
                channel="restricted", orbital_index=0, shape=(8, 8, 8)))
        assert engine.entered.wait(5)
        assert owner() is not None
        record = queue._tasks[task["id"]]
        assert record.calculation_owner is owner()
        engine.release.set()
        record.future.result(10)
        assert record.status == "complete" and record.calculation_owner is None and record.data is None
    finally:
        engine.release.set()
        queue.close()
        repository.close()


def test_companion_change_during_disk_restore_is_rejected_without_reextraction(tmp_path, monkeypatch):
    from orca_workbench.result_cache import CacheContext, _freeze
    from orca_parser.source_inputs import SourceChangedError
    source, companion = tmp_path / "job.out", tmp_path / "job.dat"
    source.write_text("retained source", encoding="utf-8")
    companion.write_text("one", encoding="utf-8")
    context = CacheContext(("probe",), _freeze({}), tmp_path)
    cache, repository = ResultCache(), ResultRepository(root=tmp_path / "archive", resident_budget_bytes=0)
    builds = []
    def build(inputs):
        builds.append(True)
        return CanonicalCalculation({"value": inputs.read_text(companion)}, None, (), "")
    try:
        original = cache.acquire(context, source, build, lambda *args: None)
        opened = service.WorkbenchResult(source, "parsed", data=original.data, canonical_calculation=original)
        archived = repository.retain(opened, cache)
        del original, opened
        entered, release = threading.Event(), threading.Event()
        read = archived.archive._read
        def delayed(reference):
            value = read(reference)
            entered.set()
            assert release.wait(10)
            return value
        monkeypatch.setattr(archived.archive, "_read", delayed)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(cache.acquire, context, source, build, lambda *args: None)
            try:
                assert entered.wait(5)
                stamp = companion.stat()
                companion.write_text("two", encoding="utf-8")
                os.utime(companion, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            finally:
                release.set()
            with pytest.raises(SourceChangedError, match="restoring"):
                pending.result(10)
        assert len(builds) == 1
        assert archived.data == {"value": "one"}  # Historical display remains exact.
        new = cache.acquire(context, source, build, lambda *args: None)
        assert len(builds) == 2 and new.data == {"value": "two"}
    finally:
        repository.close()


def test_corrupt_archive_keeps_metadata_available_and_returns_explicit_failure(tmp_path, monkeypatch):
    app = server.create_app(result_archive_root=tmp_path / "archive", result_memory_bytes=0)
    with TestClient(app) as client:
        job = publish(app, result(tmp_path))
        path = job.result.archive.objects / (job.result.reference.identifier + ".snapshot")
        path.write_bytes(b"incomplete")
        def forbidden(*args, **kwargs):
            raise AssertionError("Corruption must not silently reparse the source")
        monkeypatch.setattr(ORCAParser, "parse", forbidden)
        assert client.get("/api/jobs/job-a").json()["status"] == "parsed"
        response = client.get("/api/jobs/job-a/properties")
        assert response.status_code == 503
        assert "snapshot" in response.json()["detail"].lower()
