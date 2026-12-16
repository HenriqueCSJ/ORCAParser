"""Result-view reuse and concurrent publication never change scientific payloads."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

from fastapi.testclient import TestClient

from orca_workbench import server, service


def result(label="a"):
    return service.WorkbenchResult(path=Path(label + ".out"), status="parsed",
        data={"source_file": label, "job_snapshot": {"job_id": label}, "scf": {"energy": -1.2},
              "nbo": {"warnings": ["printed warning"]}}, warnings=["nbo.warnings: printed warning"])


def test_service_reuses_warning_collection_without_changing_export_warning_scope(monkeypatch, tmp_path):
    data = result().data
    class Parser:
        def __init__(self, *args, **kwargs): pass
        def parse(self, **kwargs): return data
        def to_json(self, *args, **kwargs): raise OSError("fixture export failure")
    monkeypatch.setattr(service, "ORCAParser", Parser)
    original = service.collect_warnings
    calls = []
    def collect(data):
        calls.append(True)
        return original(data)
    monkeypatch.setattr(service, "collect_warnings", collect)
    parsed = service.parse_orca_file(tmp_path / "fixture.out", export_options=service.ExportOptions(write_csv=False))
    assert len(calls) == 1
    assert parsed.provenance_text == service.build_provenance_text(data, warnings=original(data))
    assert "fixture export failure" in parsed.warnings[-1]
    assert "fixture export failure" not in parsed.provenance_text


def test_cached_views_equal_legacy_payloads_and_do_not_walk_again(monkeypatch):
    item = result()
    expected_text = service.build_provenance_text(item.data)
    expected_snapshots = json.loads(service.preview_json_views(item.data))
    job = server.StoredJob("a", "batch", item.path)
    job.finish(item)
    original = server.build_provenance_text
    calls = []
    start = threading.Barrier(8)
    entered, release = threading.Event(), threading.Event()
    def build(data):
        calls.append(True)
        entered.set()
        assert release.wait(5)
        return original(data)
    monkeypatch.setattr(server, "build_provenance_text", build)
    def read():
        start.wait(timeout=5)
        return job.supporting_views()
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending = [pool.submit(read) for _ in range(8)]
        assert entered.wait(5)
        assert len(calls) == 1
        release.set()
        views = [future.result(5) for future in pending]
    assert len(calls) == 1
    assert all(view is views[0] for view in views)
    assert views[0] == ({"text": expected_text, "warnings": item.warnings}, {"snapshots": expected_snapshots})


def test_replacing_result_during_preparation_discards_stale_views_without_blocking_progress(monkeypatch):
    job = server.StoredJob("a", "batch", Path("a.out"))
    a, b = result("a"), result("b")
    entered, release = threading.Event(), threading.Event()
    original = server.build_provenance_text
    def build(data):
        if data["source_file"] == "a":
            entered.set()
            assert release.wait(5)
        return original(data)
    monkeypatch.setattr(server, "build_provenance_text", build)
    job.finish(a)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(job.supporting_views)
        assert entered.wait(5)
        job.report_progress("test", "Metadata remains writable")
        job.finish(b)
        release.set()
        views = pending.result(5)
    assert views[1]["snapshots"]["job_snapshot"]["job_id"] == "b"
    assert views[0]["text"].startswith("Source file: b")
    assert job.supporting_views() is views


def test_failed_build_can_retry_and_failed_jobs_do_not_reuse_success(monkeypatch):
    job = server.StoredJob("a", "batch", Path("a.out"))
    job.finish(result())
    original = server.build_provenance_text
    def fail(data): raise ValueError("transient view failure")
    monkeypatch.setattr(server, "build_provenance_text", fail)
    import pytest
    with pytest.raises(ValueError): job.supporting_views()
    monkeypatch.setattr(server, "build_provenance_text", original)
    assert job.supporting_views()[1]["snapshots"]
    job.finish(service.WorkbenchResult(path=job.path, status="failed", error="failed revision"))
    assert job.supporting_views() == ({"text": "failed revision", "warnings": []}, {"snapshots": {}})


def test_real_routes_reuse_prepared_provenance_and_keep_properties(monkeypatch):
    item = result()
    item.provenance_text = service.build_provenance_text(item.data)
    app = server.create_app()
    job = server.StoredJob("a", "batch", item.path)
    job.finish(item)
    store = app.state.workbench_store
    store._jobs[job.id] = job
    def forbidden(data): raise AssertionError("Prepared result was recomputed")
    monkeypatch.setattr(server, "build_provenance_text", forbidden)
    try:
        with TestClient(app) as client:
            for _ in range(2):
                assert client.get("/api/jobs/a/provenance").json()["text"] == item.provenance_text
                assert client.get("/api/jobs/a/snapshots").json()["snapshots"]["job_snapshot"]["job_id"] == "a"
                assert client.get("/api/jobs/a/properties").json()["properties"]["scf"]["energy"] == -1.2
    finally:
        store._executor.shutdown(wait=True)
