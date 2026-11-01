"""Process isolation, source fidelity, parent ownership and bounded failures."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import threading
from time import monotonic, sleep

import psutil
import pytest

from orca_parser import ORCAParser
from orca_parser import job_family_registry as families
from orca_parser import parser_section_registry as sections
from orca_parser.modules.base import BaseModule
from orca_parser.parser_section_plugin import ParserSectionPlugin
from orca_parser.source_inputs import SourceInputs, fingerprint_file
from orca_workbench import service
from orca_workbench.process_runner import ProcessLimits, ProcessRunner
from orca_workbench.result_cache import ResultCache


def _blocked_worker(payload, connection, directory):
    connection.send(("started", None))
    sleep(30)


def _crashed_worker(payload, connection, directory):
    os._exit(23)


def _claim_any(*args):
    return True


class ProcessProbe(BaseModule):
    def parse(self, lines):
        if self.context["plugin_options"].get("fail"):
            raise RuntimeError("temporary worker module failure")
        return {"kept": [1.0, -0.0]}


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "job.out"
    path.write_text("Program Version 6.1.0\nFINAL SINGLE POINT ENERGY      -1.125\n****ORCA TERMINATED NORMALLY****\n", encoding="utf-8")
    return path


def open_process(source, cache, runner, **kwargs):
    return service.parse_orca_file(source, sections=["scf"], result_cache=cache, process_runner=runner, **kwargs)


def test_process_preserves_full_data_and_reopens_one_parent_owner(source, tmp_path):
    expected = service.parse_orca_file(source, sections=["scf"])
    cache = ResultCache()
    root = tmp_path / "workers"
    with ProcessRunner(temporary_root=root) as runner:
        one, two = open_process(source, cache, runner), open_process(source, cache, runner)
        assert one.status == two.status == "parsed", (one.error, two.error)
        assert json.dumps(one.data, sort_keys=True) == json.dumps(expected.data, sort_keys=True)
        assert one.data is two.data and one.canonical_calculation is two.canonical_calculation
        assert one.parser is not two.parser and one.parser._lines == two.parser._lines == []
        assert runner.info()["started"] == runner.info()["completed"] == 1
        record = runner.history()[0]
        assert record["pid"] != os.getpid() and not psutil.pid_exists(record["pid"])
        assert record["worker_peak_rss_bytes"] > 0 and record["transfer_read_seconds"] >= 0
        assert not list(root.iterdir())


def test_independent_files_overlap_but_duplicates_start_one_process(source, tmp_path):
    other = tmp_path / "other.out"
    other.write_bytes(source.read_bytes())
    with ProcessRunner(temporary_root=tmp_path / "workers") as runner:
        cache = ResultCache()
        barrier = threading.Barrier(6)
        def run(index):
            barrier.wait(10)
            return open_process(source if index % 2 else other, cache, runner)
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(run, range(6)))
        assert all(result.status == "parsed" for result in results), [item.error for item in results]
        assert all(results[index].data is results[index % 2].data for index in range(6))
        assert runner.info()["started"] == 2 and runner.info()["peak_active"] == 2
        assert cache.info()["builds"] == 2 and cache.info()["in_flight"] == 0


def test_worker_uses_captured_family_plan_without_global_mutation(source, tmp_path, monkeypatch):
    monkeypatch.setattr(families, "_CALCULATION_FAMILY_PLUGINS", list(families.get_registered_calculation_family_plugins()))
    original = next(item for item in families.get_registered_calculation_family_plugins() if item.family == "single_point")
    sentinel = replace(original, default_calculation_label="Process family sentinel", matcher=_claim_any)
    families.register_calculation_family_plugin(sentinel, replace=True)
    expected = service.parse_orca_file(source, sections=["scf"])
    assert "Process family sentinel" in json.dumps(expected.data)
    with ProcessRunner(temporary_root=tmp_path / "workers") as runner:
        result = open_process(source, ResultCache(), runner)
    assert result.status == "parsed", result.error
    assert result.data == expected.data
    assert families.get_registered_calculation_family_plugins()[-1] is sentinel


def test_source_edit_with_restored_timestamp_cannot_cross_publication(source, tmp_path):
    cache = ResultCache()
    before = source.stat()
    def change(stage, message):
        if stage == "parsing":
            source.write_bytes(source.read_bytes().replace(b"-1.125", b"-2.250"))
            os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    with ProcessRunner(temporary_root=tmp_path / "workers") as runner:
        result = open_process(source, cache, runner, progress_callback=change)
        assert result.status == "failed" and "chang" in result.error.lower()
        assert cache.info()["in_flight"] == cache.info()["resident_calculations"] == 0
        retry = open_process(source, cache, runner)
        assert retry.status == "parsed" and retry.summary.energy_Eh == -2.25


def test_registry_aba_rejects_a_worker_result(source, tmp_path, monkeypatch):
    monkeypatch.setattr(families, "_CALCULATION_FAMILY_PLUGINS", list(families.get_registered_calculation_family_plugins()))
    original = families.get_registered_calculation_family_plugins()[0]
    def change(stage, message):
        if stage == "parsing":
            families.register_calculation_family_plugin(replace(original, cache_version="other"), replace=True)
            families.register_calculation_family_plugin(original, replace=True)
    with ProcessRunner(temporary_root=tmp_path / "workers") as runner:
        result = open_process(source, ResultCache(), runner, progress_callback=change)
    assert result.status == "failed" and "plugins changed" in result.error


def test_crashed_worker_does_not_poison_parent_cache_and_retry_is_explicit(source, tmp_path):
    cache = ResultCache()
    with ProcessRunner(temporary_root=tmp_path / "bad", _worker_target=_crashed_worker) as runner:
        failed = open_process(source, cache, runner)
        assert failed.status == "failed" and "exit code 23" in failed.error
        assert runner.info()["started"] == 1 and runner.info()["failed"] == 1
    assert cache.info()["in_flight"] == cache.info()["resident_calculations"] == 0
    with ProcessRunner(temporary_root=tmp_path / "good") as runner:
        assert open_process(source, cache, runner).status == "parsed"


@pytest.mark.parametrize("attempt", range(20))
def test_close_cancels_active_and_queued_builds_and_releases_resources(source, tmp_path, attempt):
    other = tmp_path / "other.out"
    other.write_bytes(source.read_bytes())
    runner = ProcessRunner(ProcessLimits(max_workers=1), temporary_root=tmp_path / "workers", _worker_target=_blocked_worker)
    cache = ResultCache()
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(open_process, path, cache, runner) for path in (source, other)]
        try:
            deadline = monotonic() + 10
            while runner.info()["started"] != 1 and monotonic() < deadline:
                sleep(0.01)
            assert runner.info()["started"] == 1
        finally:
            runner.close()
        results = [item.result(10) for item in pending]
    assert all(item.status == "failed" and ("cancel" in item.error or "closed" in item.error) for item in results)
    assert runner.info()["started"] == 1 and runner.info()["active"] == 0
    assert cache.info()["in_flight"] == 0 and not list((tmp_path / "workers").iterdir())
    for item in runner.history():
        if "pid" not in item:
            continue
        assert item["exitcode"] is not None
        try:
            process = psutil.Process(item["pid"])
            if item["created_at"] is not None and process.create_time() != item["created_at"]:
                continue  # The OS has already reused the exited worker's PID.
            # Windows can still list a terminated process while a kernel handle
            # exists. Waiting verifies exit; PID-list visibility is not liveness.
            process.wait(timeout=1)
        except psutil.NoSuchProcess:
            pass


def test_monitored_memory_overrun_fails_without_automatic_recalculation(source, tmp_path):
    limits = ProcessLimits(max_workers=1, memory_budget_bytes=16 * 1024**2, system_reserve_bytes=0, sample_seconds=0.005)
    cache = ResultCache()
    with ProcessRunner(limits, temporary_root=tmp_path / "workers", _worker_target=_blocked_worker) as runner:
        result = open_process(source, cache, runner)
    assert result.status == "failed" and "memory allowance" in result.error
    assert runner.info()["started"] == 1 and runner.info()["active"] == 0
    assert cache.info()["in_flight"] == cache.info()["resident_calculations"] == 0


def test_dependency_adoption_preserves_admitted_primary(source):
    owner = SourceInputs(fingerprint_file(source))
    source.write_bytes(source.read_bytes().replace(b"-1.125", b"-2.250"))
    other = SourceInputs(fingerprint_file(source))
    with pytest.raises(OSError, match="admitted source"):
        owner.adopt_dependencies(other.dependencies(), cacheable=True)
    assert owner.changed


def test_local_parser_configuration_uses_inline_path_without_spawning(source, tmp_path, monkeypatch):
    original = ORCAParser
    class LocalParser(original):
        pass
    monkeypatch.setattr(service, "ORCAParser", LocalParser)
    with ProcessRunner(temporary_root=tmp_path / "workers") as runner:
        result = open_process(source, ResultCache(), runner)
    assert result.status == "parsed" and runner.info()["started"] == 0


def test_companion_dependencies_survive_the_process_boundary(source, tmp_path):
    source.write_text("Program Version 6.1.0\nRelaxed Surface Scan\nThere is 1 parameter to be scanned.\n"
                      "****ORCA TERMINATED NORMALLY****\n", encoding="utf-8")
    companion = source.with_suffix(".relaxscanact.dat")
    companion.write_text("1.0 -1.0\n2.0 -2.0\n", encoding="utf-8")
    expected = service.parse_orca_file(source, sections=["scan"])
    cache = ResultCache()
    with ProcessRunner(temporary_root=tmp_path / "workers") as runner:
        def open_scan():
            return service.parse_orca_file(source, sections=["scan"], result_cache=cache, process_runner=runner)
        one, repeat = open_scan(), open_scan()
        assert one.status == repeat.status == "parsed" and one.data == expected.data
        assert repeat.data is one.data
        before = companion.stat()
        companion.write_text("1.0 -3.0\n2.0 -4.0\n", encoding="utf-8")
        os.utime(companion, ns=(before.st_atime_ns, before.st_mtime_ns))
        two = open_scan()
        assert two.status == "parsed" and two.data is not one.data
        assert two.data["surface_scan"]["surface_actual_energy"][0]["energy_Eh"] == -3.0
        assert runner.info()["started"] == 2


def test_versioned_extension_runs_in_worker_and_partial_failures_retry(source, tmp_path, monkeypatch):
    monkeypatch.setattr(sections, "_PARSER_SECTION_PLUGINS", list(sections.get_registered_parser_section_plugins()))
    sections.register_parser_section_plugin(ParserSectionPlugin("process_probe", ProcessProbe, cache_version="1"))
    cache = ResultCache()
    with ProcessRunner(temporary_root=tmp_path / "workers") as runner:
        def open_probe(fail):
            return service.parse_orca_file(source, sections=["process_probe"], plugin_options={"fail": fail},
                                           result_cache=cache, process_runner=runner)
        one, two = open_probe(True), open_probe(True)
        assert one.status == two.status == "parsed" and "process_probe_parse_error" in one.data
        assert one.data is not two.data and cache.info()["resident_calculations"] == 0
        three, four = open_probe(False), open_probe(False)
        assert three.status == four.status == "parsed" and three.data is four.data
        assert four.data["process_probe"] == {"kept": [1.0, -0.0]}
        assert runner.info()["started"] == 3


def test_concurrent_job_exports_are_independent_of_one_shared_process(source, tmp_path):
    outdir = tmp_path / "exports"
    outdir.mkdir()
    original = outdir / "job.json"
    original.write_text("preserve", encoding="utf-8")
    cache = ResultCache()
    options = service.ExportOptions(output_dir=outdir, write_json=True, write_csv=False)
    with ProcessRunner(temporary_root=tmp_path / "workers") as runner:
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _: open_process(source, cache, runner, export_options=options), range(6)))
        assert all(item.status == "parsed" for item in results), [item.error for item in results]
        assert len({item.output_paths[0] for item in results}) == 6
        assert all(item.data is results[0].data for item in results)
        assert all(json.loads(item.output_paths[0].read_text(encoding="utf-8")) == item.data for item in results)
        assert original.read_text(encoding="utf-8") == "preserve" and runner.info()["started"] == 1


def test_setup_failure_releases_admission_and_temporary_directory(source, tmp_path, monkeypatch):
    from orca_workbench import process_runner
    runner = ProcessRunner(temporary_root=tmp_path / "workers")
    monkeypatch.setattr(process_runner.tempfile, "mkdtemp", lambda **kwargs: (_ for _ in ()).throw(OSError("temporary setup failed")))
    result = open_process(source, ResultCache(), runner)
    runner.close()
    assert result.status == "failed" and "temporary setup failed" in result.error
    assert runner.info()["active"] == runner.info()["reserved_bytes"] == runner.info()["started"] == 0


def test_frozen_family_plan_is_scoped_to_its_extraction_context():
    original = families.get_registered_calculation_family_plugins()
    with families.calculation_family_plan(original[:1]):
        assert families.get_registered_calculation_family_plugins() == original[:1]
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(families.get_registered_calculation_family_plugins).result(5) == original
    assert families.get_registered_calculation_family_plugins() == original


def test_failed_process_cleanup_closes_admission_and_reports_the_failure(source, tmp_path, monkeypatch):
    started = threading.Event()
    class FailedStop:
        pid = 999999999
        exitcode = None
        def start(self):
            started.set()
        def is_alive(self):
            return True
        def terminate(self):
            raise OSError("fixture termination denied")
    runner = ProcessRunner(temporary_root=tmp_path / "workers")
    monkeypatch.setattr(runner._context, "Process", lambda **kwargs: FailedStop())
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(open_process, source, ResultCache(), runner)
        assert started.wait(5)
        runner.close()
        result = pending.result(5)
    assert result.status == "failed" and "fixture termination denied" in result.error
    assert runner.info()["closed"] and runner.info()["failed"] == 1 and runner.info()["active"] == 0
    assert runner.history()[0]["status"] == "failed" and list((tmp_path / "workers").iterdir())
