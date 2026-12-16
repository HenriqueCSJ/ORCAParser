"""Shared batch admission, frozen plans, stable results and shutdown ownership."""
from dataclasses import replace
from pathlib import Path
import threading
from time import sleep

from fastapi.testclient import TestClient
import pytest

from orca_parser import ORCAParser
from orca_parser import parser_section_registry as registry
from orca_parser.modules.base import BaseModule
from orca_parser.parser_section_plugin import ParserSectionPlugin
from orca_workbench import service, server
from orca_workbench.batch_runner import BatchRunner
from orca_workbench.result_cache import ResultCache


class LegacyModule(BaseModule):
    seen = []
    def parse(self, lines):
        self.seen.append(threading.get_ident())
        sleep(0.01)
        return {"value": 1}


@pytest.fixture
def sources(tmp_path):
    paths = [tmp_path / "a.out", tmp_path / "b.out", tmp_path / "c.out"]
    for path in paths:
        path.write_text("Program Version 6.1.0\nFINAL SINGLE POINT ENERGY      -1.125\n****ORCA TERMINATED NORMALLY****\n", encoding="utf-8")
    return paths


def run_batch(runner, paths, *, cache=None, **kwargs):
    options = service.ExportOptions(write_json=False, write_csv=False)
    return runner.run(paths, service.batch_export_options(paths, options), sections=kwargs.pop("sections", ["scf"]),
                      plugin_options={}, result_cache=cache or ResultCache(), **kwargs)


def test_parallel_batch_preserves_original_order_and_parent_reopen_owners(sources, tmp_path):
    runner = BatchRunner(minimum_source_bytes=0, temporary_root=tmp_path / "workers")
    cache = ResultCache()
    seen = []
    try:
        one = run_batch(runner, sources, cache=cache, on_result=lambda index, result: seen.append((index, result)))
        assert [item.path for item in one] == sources and all(item.status == "parsed" for item in one)
        assert sorted(index for index, result in seen) == [0, 1, 2]
        assert runner.info()["processes"]["started"] == 3 and runner.info()["processes"]["peak_active"] == 2
        two = run_batch(runner, sources, cache=cache)
        assert all(a.data is b.data for a, b in zip(one, two))
        assert runner.info()["processes"]["started"] == 3
    finally:
        runner.close()


@pytest.mark.parametrize("duplicate", [False, True])
def test_small_or_duplicate_workload_keeps_inline_path(sources, duplicate):
    runner = BatchRunner(minimum_source_bytes=0 if duplicate else 3 * 1024**2)
    paths = [sources[0], sources[0]] if duplicate else sources
    try:
        results = run_batch(runner, paths)
        assert all(item.status == "parsed" for item in results)
        assert runner.info()["processes"] is None
        if duplicate:
            assert results[0].data is results[1].data
    finally:
        runner.close()


def test_undeclared_plugin_remains_sequential(sources, tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_PARSER_SECTION_PLUGINS", list(registry.get_registered_parser_section_plugins()))
    monkeypatch.setattr(LegacyModule, "seen", [])
    registry.register_parser_section_plugin(ParserSectionPlugin("legacy_batch_probe", LegacyModule))
    runner = BatchRunner(minimum_source_bytes=0, temporary_root=tmp_path / "workers")
    try:
        results = run_batch(runner, sources, sections=["legacy_batch_probe"])
        assert all(item.status == "parsed" for item in results)
        assert LegacyModule.seen == [threading.get_ident()] * 3
        assert runner.info()["processes"] is None
    finally:
        runner.close()


@pytest.mark.parametrize("change", ["factory", "registry"])
def test_changed_configuration_cannot_fall_back_to_parallel_legacy_calls(sources, tmp_path, monkeypatch, change):
    calls = []
    class LocalParser(ORCAParser):
        def parse(self, **kwargs):
            calls.append(True)
            return super().parse(**kwargs)
    monkeypatch.setattr(registry, "_PARSER_SECTION_PLUGINS", list(registry.get_registered_parser_section_plugins()))
    monkeypatch.setattr(LegacyModule, "seen", [])
    runner = BatchRunner(minimum_source_bytes=0, temporary_root=tmp_path / "workers")
    changed = threading.Event()
    def started(index):
        if index == 0:
            if change == "factory":
                monkeypatch.setattr(service, "ORCAParser", LocalParser)
            else:
                registry.register_parser_section_plugin(ParserSectionPlugin("late_legacy", LegacyModule, always_include=True))
            changed.set()
        else:
            assert changed.wait(5)
    try:
        results = run_batch(runner, sources, on_start=started)
        assert all(item.status == "failed" and "configuration changed" in item.error for item in results)
        assert not calls and not LegacyModule.seen and runner.info()["processes"]["started"] == 0
    finally:
        runner.close()


def test_parser_factory_is_frozen_before_progress_observers_run(sources, monkeypatch):
    calls = []
    class LocalParser(ORCAParser):
        def parse(self, **kwargs):
            calls.append(True)
            return super().parse(**kwargs)
    def change(stage, message):
        if stage == "checking":
            monkeypatch.setattr(service, "ORCAParser", LocalParser)
    result = service.parse_orca_file(sources[0], sections=["scf"], result_cache=ResultCache(), progress_callback=change)
    assert result.status == "failed" and "plugins changed" in result.error
    assert not calls


def test_close_wins_over_late_publication_without_losing_completed_result(sources, tmp_path):
    runner = BatchRunner(minimum_source_bytes=0, temporary_root=tmp_path / "workers")
    delivered = []
    def finished(index, result):
        delivered.append(result)
        if len(delivered) == 1:
            runner.close()
    results = run_batch(runner, sources, on_result=finished)
    assert len(delivered) == len(results) == 3
    assert sum(item.status == "parsed" for item in results) == 1
    assert all(item.status == "parsed" or "cancelled" in item.error for item in results)
    assert runner.info()["processes"]["active"] == 0
    with pytest.raises(RuntimeError, match="closed"):
        run_batch(runner, sources)


def test_store_runs_shared_dispatch_and_fresh_ids_for_repeated_batches(sources, tmp_path):
    store = server.WorkbenchStore(minimum_source_bytes=0, temporary_root=tmp_path / "workers")
    options = service.ExportOptions(write_json=False, write_csv=False)
    try:
        one = store.submit_batch(paths=sources, sections=["scf"], plugin_options={}, export_options=options)
        store._executor.submit(lambda: None).result(15)
        two = store.submit_batch(paths=sources, sections=["scf"], plugin_options={}, export_options=options)
        store._executor.submit(lambda: None).result(15)
        assert one.status == two.status == "finished"
        assert all(a.id != b.id and a.result.data is b.result.data for a, b in zip(one.jobs, two.jobs))
        assert store._batch_runner.info()["processes"]["started"] == 3
        assert store._batch_runner.info()["processes"]["peak_active"] == 2
    finally:
        store.close()
        store._executor.shutdown(wait=True)


def test_app_lifespan_closes_dispatcher():
    app = server.create_app()
    with TestClient(app):
        assert not app.state.workbench_store._batch_runner.info()["closed"]
    assert app.state.workbench_store._batch_runner.info()["closed"]


def test_store_submission_snapshots_caller_options_before_queueing(sources, tmp_path, monkeypatch):
    release = threading.Event()
    def parse(path, **kwargs):
        return service.WorkbenchResult(path=path, status="parsed", data={"options": kwargs["plugin_options"],
            "sections": kwargs["sections"], "write_json": kwargs["export_options"].write_json})
    monkeypatch.setattr(server, "parse_orca_file", parse)
    store = server.WorkbenchStore()
    sections = ["scf"]
    options = {"nested": {"value": 1}}
    exports = service.ExportOptions(write_json=False, write_csv=False)
    try:
        store._executor.submit(lambda: release.wait(10))
        batch = store.submit_batch(paths=sources, sections=sections, plugin_options=options, export_options=exports)
        sections.append("tddft")
        options["nested"]["value"] = 99
        exports.write_json = True
        release.set()
        store._executor.submit(lambda: None).result(10)
        assert all(job.result.data == {"options": {"nested": {"value": 1}}, "sections": ("scf",), "write_json": False}
                   for job in batch.jobs)
    finally:
        release.set()
        store.close()
        store._executor.shutdown(wait=True)


def test_store_shutdown_finishes_queued_jobs_and_rejects_new_metadata(sources):
    release = threading.Event()
    store = server.WorkbenchStore()
    try:
        store._executor.submit(lambda: release.wait(10))
        batch = store.submit_batch(paths=sources, sections=["scf"], plugin_options={},
            export_options=service.ExportOptions(write_json=False, write_csv=False))
        store.close()
        assert batch.status == "finished" and all(job.status == "failed" for job in batch.jobs)
        original_counts = len(store._jobs), len(store._batches)
        with pytest.raises(server.WorkbenchClosedError):
            store.submit_batch(paths=sources, sections=None, plugin_options={}, export_options=service.ExportOptions())
        assert (len(store._jobs), len(store._batches)) == original_counts
    finally:
        release.set()
        store._executor.shutdown(wait=True)


def test_api_rejects_submission_after_dispatcher_shutdown(sources):
    app = server.create_app()
    with TestClient(app) as client:
        app.state.workbench_store.close()
        response = client.post("/api/batches", json={"paths": [str(path) for path in sources],
            "export_options": {"write_json": False, "write_csv": False}})
        assert response.status_code == 503
        assert not app.state.workbench_store._jobs and not app.state.workbench_store._batches


def test_submission_preserves_opaque_legacy_configuration_identity(sources, monkeypatch):
    token = object()
    def parse(path, **kwargs):
        assert kwargs["plugin_options"]["opaque"] is token
        assert kwargs["sections"] == "scf"
        return service.WorkbenchResult(path=path, status="parsed")
    monkeypatch.setattr(server, "parse_orca_file", parse)
    store = server.WorkbenchStore()
    try:
        batch = store.submit_batch(paths=sources, sections="scf", plugin_options={"opaque": token},
            export_options=service.ExportOptions(write_json=False, write_csv=False))
        store._executor.submit(lambda: None).result(5)
        assert all(job.status == "parsed" for job in batch.jobs)
    finally:
        store.close()
        store._executor.shutdown(wait=True)


def test_server_launch_exposes_serial_and_memory_settings(monkeypatch):
    import uvicorn
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    server.main(["--parse-workers", "1", "--parse-memory-mib", "512", "--port", "9999"])
    app, settings = calls[0]
    try:
        assert settings["port"] == 9999
        assert app.state.workbench_store._batch_runner.limits.max_workers == 1
        assert app.state.workbench_store._batch_runner.limits.memory_budget_bytes == 512 * 1024**2
    finally:
        app.state.workbench_store.close()
    with pytest.raises(SystemExit) as exc:
        server.main(["--parse-workers", "0"])
    assert exc.value.code == 2
