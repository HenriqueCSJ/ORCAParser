"""Opening progress stays observable without changing parser results."""

import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from orca_workbench import server, service


def test_service_progress_matches_real_boundaries(monkeypatch, tmp_path):
    events = []

    class Parser:
        def __init__(self, path, **kwargs):
            assert events[-1][0] == "parsing"

        def parse(self, **kwargs):
            events.append(("parser_call", ""))
            return {"metadata": {"fixture": "retained"}}

        def to_json(self, path, **kwargs):
            assert events[-1][0] == "exporting"
            events.append(("export_call", ""))
            return path

    original_summary = service.build_workbench_summary

    def summary(*args, **kwargs):
        assert events[-1][0] == "summarizing"
        return original_summary(*args, **kwargs)

    monkeypatch.setattr(service, "ORCAParser", Parser)
    monkeypatch.setattr(service, "build_workbench_summary", summary)
    result = service.parse_orca_file(
        tmp_path / "small.out",
        export_options=service.ExportOptions(write_csv=False),
        progress_callback=lambda stage, message: events.append((stage, message)),
    )

    assert result.status == "parsed"
    assert result.data["metadata"]["fixture"] == "retained"
    assert [stage for stage, _ in events] == [
        "parsing", "parser_call", "exporting", "export_call", "summarizing",
    ]
    assert result.output_paths == [tmp_path / "small.json"]


def test_real_small_parse_progress_without_exports(tmp_path):
    source = tmp_path / "minimal.out"
    source.write_text(
        "Program Version 6.1.0\nFINAL SINGLE POINT ENERGY      -1.125\n"
        "****ORCA TERMINATED NORMALLY****\n",
        encoding="utf-8",
    )
    events = []
    result = service.parse_orca_file(
        source,
        sections=["scf"],
        export_options=service.ExportOptions(write_json=False, write_csv=False),
        progress_callback=lambda stage, message: events.append((stage, message)),
    )

    assert result.status == "parsed", result.error
    assert result.summary.energy_Eh == -1.125
    assert [stage for stage, _ in events] == ["parsing", "summarizing"]
    assert result.output_paths == []


def test_progress_observer_cannot_change_parser_result(monkeypatch, tmp_path):
    class Parser:
        def __init__(self, *args, **kwargs):
            pass

        def parse(self, **kwargs):
            return {}

    def broken_observer(stage, message):
        raise RuntimeError("UI observer failed")

    monkeypatch.setattr(service, "ORCAParser", Parser)
    result = service.parse_orca_file(tmp_path / "small.out", progress_callback=broken_observer)
    assert result.status == "parsed"


@pytest.mark.parametrize("failure", [False, True])
def test_api_progress_remains_available_during_slow_parse(monkeypatch, tmp_path, failure):
    entered = threading.Event()
    release = threading.Event()
    clock = SimpleNamespace(now=100.0)

    class SlowParser:
        def __init__(self, *args, **kwargs):
            pass

        def parse(self, **kwargs):
            entered.set()
            if not release.wait(timeout=10):
                raise TimeoutError("Test did not release parser")
            if failure:
                raise ValueError("Cannot read this output")
            return {"metadata": {"fixture": "small, delayed output"}}

    monkeypatch.setattr(service, "ORCAParser", SlowParser)
    monkeypatch.setattr(server, "monotonic", lambda: clock.now)
    sources = [tmp_path / "first.out", tmp_path / "second.out"]
    for source in sources:
        source.write_text("small delayed fixture", encoding="utf-8")
    app = server.create_app()
    store = app.state.workbench_store
    try:
        with TestClient(app) as client:
            response = client.post("/api/batches", json={
                "paths": [str(source) for source in sources],
                "export_options": {
                    "write_json": False, "write_csv": False, "write_markdown": False,
                },
            })
            assert response.status_code == 200
            batch_id = response.json()["id"]
            assert entered.wait(timeout=2)
            clock.now = 103.4

            # The parser remains blocked while independent health/status requests
            # succeed. This catches holding the state lock across the parse.
            assert client.get("/api/health").json()["ok"] is True
            polling = client.get(f"/api/batches/{batch_id}")
            assert polling.status_code == 200
            payload = polling.json()
            assert payload["status"] == "running"
            active, queued = payload["jobs"]
            assert active["status"] == "running"
            assert active["progress"] == {
                "stage": "parsing",
                "message": "Reading output and extracting calculation data",
                "elapsed_seconds": 3.4,
            }
            assert queued["status"] == "queued"
            assert queued["progress"] == {
                "stage": "queued", "message": "Waiting to open", "elapsed_seconds": 0.0,
            }
            assert "data" not in active
            assert "percentage" not in active["progress"]
            clock.now = 106.0
            single = client.get(f"/api/jobs/{active['id']}").json()
            assert single["progress"]["elapsed_seconds"] == 6.0

            release.set()
            store._executor.shutdown(wait=True)
            clock.now = 999.0
            finished = client.get(f"/api/batches/{batch_id}").json()
            assert finished["status"] == "finished"
            assert finished["jobs"][0]["progress"]["elapsed_seconds"] == 6.0
            for job in finished["jobs"]:
                assert job["status"] == ("failed" if failure else "parsed")
                assert job["progress"]["stage"] == ("failed" if failure else "finished")
                assert job["error"] == ("Cannot read this output" if failure else "")
    finally:
        release.set()
        store._executor.shutdown(wait=True)


def test_progress_becomes_failed_after_batch_planning_error(monkeypatch, tmp_path):
    def fail(*args):
        raise OSError("Cannot prepare destination")

    monkeypatch.setattr(server, "batch_export_options", fail)
    store = server.WorkbenchStore()
    try:
        batch = store.submit_batch(
            paths=[tmp_path / "small.out"], sections=None,
            plugin_options={}, export_options=service.ExportOptions(),
        )
    finally:
        store._executor.shutdown(wait=True)

    payload = server.batch_payload(batch)
    assert payload["status"] == "finished"
    job = payload["jobs"][0]
    assert job["status"] == "failed"
    assert job["progress"]["stage"] == "failed"
    assert job["progress"]["elapsed_seconds"] == 0.0
    assert "Cannot prepare destination" in job["error"]
