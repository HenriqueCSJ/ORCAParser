"""Canonical ownership, content/dependency validation and forced request races."""
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import threading
import weakref

from fastapi.testclient import TestClient
import pytest

from orca_parser import ORCAParser
from orca_parser.modules.base import BaseModule
from orca_parser.parser_section_plugin import ParserSectionAlias, ParserSectionPlugin
from orca_parser import parser_section_registry as registry
from orca_parser.source_inputs import SourceInputs, fingerprint_file, inputs_match
from orca_workbench import server, service
from orca_workbench.result_cache import ResultCache


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "job.out"
    path.write_text("Program Version 6.1.0\nFINAL SINGLE POINT ENERGY      -1.125\n****ORCA TERMINATED NORMALLY****\n", encoding="utf-8")
    return path


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.setattr(registry, "_PARSER_SECTION_PLUGINS", list(registry.get_registered_parser_section_plugins()))
    monkeypatch.setattr(registry, "_PARSER_SECTION_ALIASES", list(registry.get_registered_parser_section_aliases()))
    state = {"calls": 0, "run": lambda module, lines: {"rows": [{"root": 0, "value": -0.0}, {"root": 2, "value": 1e-310}]}}

    class Probe(BaseModule):
        def parse(self, lines):
            state["calls"] += 1
            return state["run"](self, lines)

    plugin = ParserSectionPlugin("cache_probe", Probe, cache_version="1")
    registry.register_parser_section_plugin(plugin)
    state.update(plugin=plugin, module=Probe)
    return state


def open_cached(source, cache, **kwargs):
    return service.parse_orca_file(source, sections=["cache_probe"], result_cache=cache, **kwargs)


def test_duplicate_opens_share_extraction_and_data_but_own_job_wrappers(source, probe):
    cache = ResultCache()
    one = open_cached(source, cache, plugin_options={"nested": {"enabled": True}})
    assert one.status == "parsed", one.error
    before = json.dumps(one.data)
    two = open_cached(source, cache, plugin_options={"nested": {"enabled": True}})
    assert two.status == "parsed", two.error
    assert probe["calls"] == 1
    assert two.canonical_calculation is one.canonical_calculation
    assert two.data is one.data and one.parser is not two.parser
    assert one.parser._lines == two.parser._lines == []
    assert one.summary is not two.summary
    one.summary.method = "local job edit"
    assert two.summary.method != "local job edit"
    one.parser.plugin_options["nested"]["enabled"] = False
    assert two.parser.plugin_options["nested"]["enabled"] is True
    assert json.dumps(two.data) == before
    assert math.copysign(1, two.data["cache_probe"]["rows"][0]["value"]) == -1
    assert cache.info()["hits"] == 1


def test_primary_content_changes_with_restored_size_and_mtime_invalidate(source, probe):
    cache = ResultCache()
    one = open_cached(source, cache)
    original = source.stat()
    source.write_bytes(source.read_bytes().replace(b"-1.125", b"-2.250"))
    os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
    two = open_cached(source, cache)
    assert two.status == "parsed", two.error
    assert probe["calls"] == 2 and two.data is not one.data
    assert two.summary.energy_Eh == -2.25 and one.summary.energy_Eh == -1.125
    # Restoring earlier bytes can reuse the still-owned earlier calculation.
    source.write_bytes(source.read_bytes().replace(b"-2.250", b"-1.125"))
    three = open_cached(source, cache)
    assert three.data is one.data and probe["calls"] == 2


def test_companion_contents_missing_files_and_new_glob_matches_are_dependencies(source, probe):
    cache = ResultCache()
    sidecar = source.with_suffix(".dat")

    def read(module, lines):
        owner = module.source_inputs
        return {"value": owner.read_text(sidecar) if owner.exists(sidecar) else None,
                "inventory": [path.name for path in owner.glob(source.parent, "job*.cube")]}

    probe["run"] = read
    one = open_cached(source, cache)
    assert one.data["cache_probe"]["value"] is None
    sidecar.write_text("A1", encoding="utf-8")
    two = open_cached(source, cache)
    assert two.data["cache_probe"]["value"] == "A1" and probe["calls"] == 2
    stamp = sidecar.stat()
    sidecar.write_text("B2", encoding="utf-8")
    os.utime(sidecar, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    three = open_cached(source, cache)
    assert three.data["cache_probe"]["value"] == "B2" and probe["calls"] == 3
    (source.parent / "job-electron.cube").write_text("metadata", encoding="utf-8")
    four = open_cached(source, cache)
    assert four.data["cache_probe"]["inventory"] == ["job-electron.cube"]
    assert probe["calls"] == 4
    assert one.data["cache_probe"]["value"] is None and two.data["cache_probe"]["value"] == "A1"


def test_density_inventory_never_hashes_cube_contents_but_tracks_sizes_and_new_names(source, monkeypatch):
    cube = source.with_name("job.eldens.cube")
    cube.write_text("abcd", encoding="utf-8")
    original = Path.open

    def guarded(path, *args, **kwargs):
        if path.suffix == ".cube":
            raise AssertionError("A metadata-only companion must not be opened")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    cache = ResultCache()
    one = service.parse_orca_file(source, sections=["density_analysis"], result_cache=cache)
    two = service.parse_orca_file(source, sections=["density_analysis"], result_cache=cache)
    assert one.status == two.status == "parsed", (one.error, two.error)
    assert one.data is two.data and one.data["density_analysis"]["sidecar_files"][0]["size_bytes"] == 4
    with original(cube, "w", encoding="utf-8") as handle:
        handle.write("abcdefgh")
    three = service.parse_orca_file(source, sections=["density_analysis"], result_cache=cache)
    assert three.data is not one.data
    assert three.data["density_analysis"]["sidecar_files"][0]["size_bytes"] == 8


def test_forced_overlap_builds_once_and_metadata_locks_stay_available(source, probe):
    cache = ResultCache()
    entered, release, joined = threading.Event(), threading.Event(), threading.Event()
    barrier = threading.Barrier(8)

    def read(module, lines):
        entered.set()
        assert release.wait(10)
        return {"rows": [{"root": 0, "energy_eV": 1.0}]}

    probe["run"] = read
    def run():
        barrier.wait(10)
        return open_cached(source, cache, progress_callback=lambda stage, message: joined.set() if stage == "sharing" else None)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(run) for _ in range(8)]
        try:
            assert entered.wait(10) and joined.wait(10)
            assert cache.info()["in_flight"] == 1
        finally:
            release.set()
        results = [future.result(10) for future in futures]
    assert all(result.status == "parsed" for result in results), [result.error for result in results]
    assert probe["calls"] == 1 and all(result.data is results[0].data for result in results)
    assert cache.info()["builds"] == 1 and cache.info()["in_flight"] == 0


@pytest.mark.parametrize("companion", [False, True])
def test_changes_during_parse_never_publish_a_stale_artifact_and_can_retry(source, probe, companion):
    cache = ResultCache()
    sidecar = source.with_suffix(".dat")
    sidecar.write_text("A1", encoding="utf-8")

    def changing(module, lines):
        value = module.source_inputs.read_text(sidecar)
        target = sidecar if companion else source
        raw = target.read_bytes()
        target.write_bytes(raw.replace(b"A1", b"B2") if companion else raw.replace(b"-1.125", b"-2.250"))
        return {"value": value}

    probe["run"] = changing
    failed = open_cached(source, cache)
    assert failed.status == "failed" and "changed" in failed.error
    assert not failed.data and cache.info()["resident_calculations"] == 0
    probe["run"] = lambda module, lines: {"value": module.source_inputs.read_text(sidecar)}
    retry = open_cached(source, cache)
    assert retry.status == "parsed", retry.error
    assert probe["calls"] == 2


def test_typed_options_sections_versions_and_undeclared_plugins_never_collide(source, probe):
    cache = ResultCache()
    values = [1, True, "1", [1], (1,), -0.0, 0.0]
    results = [open_cached(source, cache, plugin_options={"test": value}) for value in values]
    assert all(result.status == "parsed" for result in results)
    assert probe["calls"] == len(values)
    repeated = open_cached(source, cache, plugin_options={"test": [1]})
    assert repeated.data is results[3].data
    registry.register_parser_section_plugin(ParserSectionPlugin("cache_probe", probe["module"], cache_version="2"), replace=True)
    versioned = open_cached(source, cache, plugin_options={"test": [1]})
    assert versioned.data is not repeated.data
    registry.register_parser_section_plugin(ParserSectionPlugin("cache_probe", probe["module"]), replace=True)
    before = probe["calls"]
    one, two = open_cached(source, cache), open_cached(source, cache)
    assert one.status == two.status == "parsed" and one.data is not two.data
    assert probe["calls"] == before + 2 and one.canonical_calculation is None


def test_registry_aba_reconfiguration_is_detected(source, probe):
    cache = ResultCache()
    before = registry.get_parser_registry_revision()

    def update(module, lines):
        alias = ParserSectionAlias("cache_alias", ("cache_probe",))
        registry.register_parser_section_alias(alias)
        registry.register_parser_section_alias(alias, replace=True)
        return {"reported": True}

    probe["run"] = update
    result = open_cached(source, cache)
    assert result.status == "failed" and "plugins changed" in result.error
    assert registry.get_parser_registry_revision() > before


def test_cache_does_not_retain_released_jobs_or_clear_source_data_aliases(source, probe):
    cache = ResultCache()
    probe["run"] = lambda module, lines: {"all_source_lines": lines}
    result = open_cached(source, cache)
    assert result.status == "parsed", result.error
    assert result.parser._lines == []
    assert "Program Version" in result.data["cache_probe"]["all_source_lines"][0]
    owner = weakref.ref(result.canonical_calculation)
    assert cache.info()["resident_calculations"] == 1
    del result
    gc.collect()
    assert owner() is None and cache.info()["resident_calculations"] == 0


def test_exports_own_warnings_and_collision_safe_paths_without_reextracting(source, probe, tmp_path):
    cache = ResultCache()
    blocked = tmp_path / "blocked"
    blocked.write_text("preserve", encoding="utf-8")
    one = open_cached(source, cache, export_options=service.ExportOptions(output_dir=blocked))
    two = open_cached(source, cache, export_options=service.ExportOptions(output_dir=tmp_path / "exports", write_csv=False))
    three = open_cached(source, cache, export_options=service.ExportOptions(output_dir=tmp_path / "exports", write_csv=False))
    assert one.status == two.status == three.status == "parsed"
    assert probe["calls"] == 1 and one.data is two.data is three.data
    assert one.warnings and not two.warnings and not three.warnings
    assert one.summary.warning_count == 1 and two.summary.warning_count == 0
    assert one.provenance_text == two.provenance_text and "Output directory" not in one.provenance_text
    assert two.output_paths[0] != three.output_paths[0]
    assert json.loads(two.output_paths[0].read_text(encoding="utf-8")) == two.data
    assert blocked.read_text(encoding="utf-8") == "preserve"


def test_canonical_views_share_work_without_sharing_job_revision_or_errors(source, probe, monkeypatch):
    cache = ResultCache()
    one, two = open_cached(source, cache), open_cached(source, cache)
    app = server.create_app()
    store = app.state.workbench_store
    a, b = server.StoredJob("a", "one", source), server.StoredJob("b", "two", source)
    a.finish(one); b.finish(two); b.finish(two)
    store._jobs.update(a=a, b=b)
    calls = []
    original = server.PropertyViewIndex._walk
    def walk(self, *args):
        calls.append(True)
        return original(self, *args)
    monkeypatch.setattr(server.PropertyViewIndex, "_walk", walk)
    try:
        with TestClient(app) as client:
            ca = client.get("/api/jobs/a/properties", params={"view": "catalog"}).json()
            built = len(calls)
            cb = client.get("/api/jobs/b/properties", params={"view": "catalog"}).json()
            assert built and len(calls) == built
            assert (ca["job"]["id"], ca["revision"], cb["job"]["id"], cb["revision"]) == ("a", 1, "b", 2)
            ia, ib = a.property_index(), b.property_index()
            assert ia._tables is ib._tables and ia._queries is ib._queries
            assert a.supporting_views()[1]["snapshots"] is b.supporting_views()[1]["snapshots"]
            table = next(item for item in ca["tables"] if item["propertyKey"] == "cache_probe")
            for job, revision in [("a", 1), ("b", 2)]:
                payload = client.get(f"/api/jobs/{job}/properties", params={"view": "table-query", "revision": revision, "table": table["id"]}).json()
                assert payload["revision"] == revision and payload["rows"] == one.data["cache_probe"]["rows"]
            assert client.get("/api/jobs/b/properties", params={"keys": "cache_probe", "revision": 1}).status_code == 409
    finally:
        store._executor.shutdown(wait=True)


def test_snapshot_reads_are_coherent_reused_and_release_their_buffers(source, tmp_path):
    companion = tmp_path / "sample.dat"
    companion.write_bytes(b"a\r\nb\rc\n")
    reader = SourceInputs(fingerprint_file(source))
    first = reader.read_text(companion)
    lines = reader.read_lines(companion)
    assert first == "a\nb\nc\n"
    companion.write_bytes(b"changed")
    assert reader.read_text(companion) is first
    assert reader.read_lines(companion) is lines
    assert lines == ["a", "b", "c"]
    assert not inputs_match(reader.dependencies())
    reader.release_buffers()
    assert not reader._bytes and not reader._text and not reader._lines and not reader._info


def test_surface_sidecar_reads_share_bytes_and_content_edits_invalidate(source, monkeypatch):
    source.write_text("Program Version 6.1.0\nRelaxed Surface Scan\nThere is 1 parameter to be scanned.\n"
                      "****ORCA TERMINATED NORMALLY****\n", encoding="utf-8")
    table = source.with_suffix(".relaxscanact.dat")
    table.write_text("1.0 -1.0\n2.0 -2.0\n", encoding="utf-8")
    trajectory = source.with_suffix(".allxyz")
    trajectory.write_text("1\nstep 1\nH 0 0 0\n1\nstep 2\nH 1 0 0\n", encoding="utf-8")
    expected = service.parse_orca_file(source, sections=["scan"])
    calls = []
    original = Path.read_bytes
    def read(path):
        calls.append(path)
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", read)
    cache = ResultCache()
    one = service.parse_orca_file(source, sections=["scan"], result_cache=cache)
    assert one.status == "parsed" and one.data == expected.data, one.error
    assert one.data["surface_scan"]["structure_frame_count"] == 2
    assert calls.count(trajectory.absolute()) == 1, "Frame count and geometry extraction must share the same snapshot"
    two = service.parse_orca_file(source, sections=["surface_scan"], result_cache=cache)
    assert one.data is two.data, "Equivalent resolved aliases must reuse their owner"
    stamp = table.stat()
    table.write_text("1.0 -3.0\n2.0 -4.0\n", encoding="utf-8")
    os.utime(table, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    three = service.parse_orca_file(source, sections=["scan"], result_cache=cache)
    assert three.status == "parsed", three.error
    assert three.data is not one.data
    assert three.data["surface_scan"]["surface_actual_energy"][0]["energy_Eh"] == -3


def test_swallowed_companion_change_still_fails_whole_publication(source, probe, monkeypatch):
    sidecar = source.with_suffix(".dat")
    sidecar.write_text("first", encoding="utf-8")
    original = Path.read_bytes
    def changing(path):
        data = original(path)
        if path == sidecar.absolute():
            path.write_bytes(data + b"-changed")
        return data
    monkeypatch.setattr(Path, "read_bytes", changing)
    def read(module, lines):
        try:
            return {"value": module.source_inputs.read_text(sidecar)}
        except OSError:
            return {"value": None}
    probe["run"] = read
    cache = ResultCache()
    result = open_cached(source, cache)
    assert result.status == "failed" and "changed" in result.error
    assert not result.data and cache.info()["resident_calculations"] == 0


def test_pending_open_uses_captured_options_and_not_later_caller_edits(source, probe):
    cache = ResultCache()
    entered, release = threading.Event(), threading.Event()
    options = {"nested": {"thresholds": [1]}}
    def read(module, lines):
        entered.set()
        assert release.wait(10)
        return {"value": module.context["plugin_options"]["nested"]["thresholds"]}
    probe["run"] = read
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(open_cached, source, cache, plugin_options=options)
        try:
            assert entered.wait(10)
            options["nested"]["thresholds"].append(2)
        finally:
            release.set()
        one = future.result(10)
    two = open_cached(source, cache, plugin_options={"nested": {"thresholds": [1]}})
    three = open_cached(source, cache, plugin_options=options)
    assert one.data is two.data and probe["calls"] == 2
    assert one.data["cache_probe"]["value"] == [1]
    assert three.data["cache_probe"]["value"] == [1, 2]


def test_failed_shared_build_is_not_cached_and_every_waiter_can_retry(source, monkeypatch):
    cache = ResultCache()
    entered, release, all_joined = threading.Event(), threading.Event(), threading.Event()
    lock, barrier = threading.Lock(), threading.Barrier(6)
    state = {"calls": 0, "joined": 0, "fail": True}
    class Parser:
        def __init__(self, *args, **kwargs):
            self._lines = []
        def parse(self, **kwargs):
            with lock:
                state["calls"] += 1
            entered.set()
            assert release.wait(10)
            if state["fail"]:
                raise OSError("temporary read failure")
            return {"metadata": {"retained": True}}
    monkeypatch.setattr(service, "ORCAParser", Parser)
    def progress(stage, message):
        if stage == "sharing":
            with lock:
                state["joined"] += 1
                if state["joined"] == 5:
                    all_joined.set()
    def run():
        barrier.wait(10)
        # Other integration suites deliberately install unversioned drop-in
        # plugins. Exercise a declared cacheable plan rather than implicitly
        # selecting those unrelated extensions with sections=None.
        return service.parse_orca_file(source, sections=["scf"], result_cache=cache, progress_callback=progress)
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = [pool.submit(run) for _ in range(6)]
        try:
            assert entered.wait(10) and all_joined.wait(10)
        finally:
            release.set()
        failed = [future.result(10) for future in pending]
    assert state["calls"] == 1 and all(item.status == "failed" for item in failed)
    assert all("temporary read failure" in item.error for item in failed)
    assert cache.info()["resident_calculations"] == cache.info()["in_flight"] == 0
    state["fail"] = False
    retry = service.parse_orca_file(source, sections=["scf"], result_cache=cache)
    assert retry.status == "parsed" and state["calls"] == 2


def test_web_batches_reuse_same_result_owner_and_preserve_job_anchors(source):
    store = server.WorkbenchStore()
    try:
        batches = []
        for _ in range(3):
            batch = store.submit_batch(paths=[source], sections=["scf"], plugin_options={},
                export_options=service.ExportOptions(write_json=False, write_csv=False))
            store._executor.submit(lambda: None).result(10)
            batches.append(batch)
        jobs = [batch.jobs[0] for batch in batches]
        assert all(batch.status == "finished" for batch in batches)
        assert len({job.id for job in jobs}) == 3 and all(job._result_revision == 1 for job in jobs)
        assert all(job.result.data is jobs[0].result.data for job in jobs)
        assert store._result_cache.info()["builds"] == 1 and store._result_cache.info()["hits"] == 2
    finally:
        store._executor.shutdown(wait=True)


def test_relative_reader_paths_are_pinned_to_the_opening_folder(source, tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    (a / "job.out").write_bytes(source.read_bytes())
    (a / "value.dat").write_text("A", encoding="utf-8")
    (b / "value.dat").write_text("BBBB", encoding="utf-8")
    monkeypatch.chdir(a)
    reader = SourceInputs(fingerprint_file("job.out"))
    monkeypatch.chdir(b)
    assert reader.read_text("value.dat") == "A"
    assert reader.info("value.dat").size_bytes == 1
    assert reader.read_lines("job.out")[0] == "Program Version 6.1.0"
    assert inputs_match(reader.dependencies())


def test_working_folder_is_part_of_context_identity(source, probe, tmp_path, monkeypatch):
    cache = ResultCache()
    monkeypatch.chdir(source.parent)
    one = open_cached(source, cache)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    two = open_cached(source, cache)
    assert one.status == two.status == "parsed"
    assert one.data["context"]["job_id"] == "job.out"
    assert two.data["context"]["job_id"] == source.resolve().as_posix()
    assert one.data is not two.data and probe["calls"] == 2


def test_same_bytes_with_new_timestamp_can_reuse_owned_calculation(source, probe):
    cache = ResultCache()
    one = open_cached(source, cache)
    stamp = source.stat()
    os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1_000_000_000))
    two = open_cached(source, cache)
    assert one.data is two.data and probe["calls"] == 1


def test_symbolic_link_retargeting_changes_job_identity_even_with_equal_bytes(source, probe, tmp_path):
    link, other = tmp_path / "alias.out", tmp_path / "same-data.out"
    other.write_bytes(source.read_bytes())
    try:
        link.symlink_to(source)
    except OSError as exc:
        pytest.skip(f"Creating a symbolic link is unavailable: {exc}")
    cache = ResultCache()
    one = open_cached(link, cache)
    assert link.is_symlink()
    link.unlink()
    link.symlink_to(other)
    two = open_cached(link, cache)
    assert one.status == two.status == "parsed"
    assert one.data is not two.data and probe["calls"] == 2
    assert one.data["context"]["job_id"] != two.data["context"]["job_id"]


def test_every_existing_exporter_leaves_the_owned_data_unchanged(source, probe, tmp_path):
    pytest.importorskip("h5py")
    cache = ResultCache()
    first = open_cached(source, cache)
    before = json.dumps(first.data, sort_keys=True)
    exported = open_cached(source, cache, export_options=service.ExportOptions(output_dir=tmp_path / "all",
        write_json=True, write_csv=True, write_markdown=True, write_hdf5=True))
    assert exported.status == "parsed" and not exported.warnings, exported.warnings
    assert {".json", ".csv", ".md", ".h5"}.issubset({path.suffix for path in exported.output_paths})
    assert exported.data is first.data and probe["calls"] == 1
    assert json.dumps(exported.data, sort_keys=True) == before
    assert all(path.is_file() for path in exported.output_paths)


def test_concurrent_exports_share_extraction_but_reserve_distinct_outputs(source, probe, tmp_path):
    cache = ResultCache()
    first = open_cached(source, cache)
    options = service.ExportOptions(output_dir=tmp_path / "concurrent", write_csv=False)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: open_cached(source, cache, export_options=options), range(4)))
    assert all(result.status == "parsed" and not result.warnings for result in results)
    assert all(result.data is first.data for result in results) and probe["calls"] == 1
    paths = [result.output_paths[0] for result in results]
    assert len(set(paths)) == 4 and all(path.is_file() for path in paths)


def test_failed_shared_view_retries_without_reextracting_science(source, probe, monkeypatch):
    cache = ResultCache()
    result = open_cached(source, cache)
    job = server.StoredJob("view-retry", "batch", source)
    job.finish(result)
    original = server.PropertyViewIndex._walk
    state = {"fail": True}
    def walk(self, *args):
        if state["fail"]:
            state["fail"] = False
            raise RuntimeError("temporary layout failure")
        return original(self, *args)
    monkeypatch.setattr(server.PropertyViewIndex, "_walk", walk)
    with pytest.raises(RuntimeError, match="temporary layout"):
        job.property_index()
    index = job.property_index()
    assert index.catalog["job"]["id"] == "view-retry"
    assert probe["calls"] == 1 and result.data is job.result.data


def test_resolved_identity_is_a_cache_input_without_requiring_link_privileges(source, probe, monkeypatch, tmp_path):
    other = tmp_path / "equal-bytes.out"
    other.write_bytes(source.read_bytes())
    original = Path.resolve
    target = {"path": source}
    def resolve(path, *args, **kwargs):
        if path.absolute() == source.absolute():
            return target["path"]
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", resolve)
    cache = ResultCache()
    one = open_cached(source, cache)
    target["path"] = other
    two = open_cached(source, cache)
    assert one.status == two.status == "parsed"
    assert one.data is not two.data and probe["calls"] == 2
    assert one.data["context"]["job_id"] != two.data["context"]["job_id"]


def test_working_folder_change_during_open_cannot_redirect_exports(source, probe, monkeypatch, tmp_path):
    monkeypatch.chdir(source.parent)
    destination = tmp_path / "another-folder"
    destination.mkdir()
    entered, release = threading.Event(), threading.Event()
    def read(module, lines):
        entered.set()
        assert release.wait(10)
        return {"retained": True}
    probe["run"] = read
    cache = ResultCache()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(open_cached, source, cache,
            export_options=service.ExportOptions(output_dir=Path("exports"), write_csv=False))
        try:
            assert entered.wait(10)
            monkeypatch.chdir(destination)
        finally:
            release.set()
        result = future.result(10)
    assert result.status == "failed" and "working folder changed" in result.error
    assert not (destination / "exports").exists() and not (source.parent / "exports").exists()


def test_glob_snapshot_preserves_the_owners_native_iteration_order(source, monkeypatch):
    monkeypatch.setattr(Path, "glob", lambda directory, pattern: iter([directory / "b.cube", directory / "a.cube"]))
    reader = SourceInputs(fingerprint_file(source))
    assert [path.name for path in reader.glob(source.parent, "*.cube")] == ["b.cube", "a.cube"]
    assert inputs_match(reader.dependencies())


def test_companion_aba_reuses_the_exact_retained_version_without_reextracting(source, probe):
    companion = source.with_suffix(".dat")
    companion.write_text("A1", encoding="utf-8")
    probe["run"] = lambda module, lines: {"value": module.source_inputs.read_text(companion)}
    cache = ResultCache()
    one = open_cached(source, cache)
    companion.write_text("B2", encoding="utf-8")
    two = open_cached(source, cache)
    companion.write_text("A1", encoding="utf-8")
    three = open_cached(source, cache)
    assert one.status == two.status == three.status == "parsed"
    assert three.canonical_calculation is one.canonical_calculation
    assert three.data is one.data and two.data is not one.data
    assert probe["calls"] == 2 and cache.info()["resident_calculations"] == 2
    # Releasing one version must not evict the other version's weak entry.
    del two
    gc.collect()
    assert cache.info()["resident_calculations"] == 1


def test_late_equal_snapshot_publication_keeps_one_canonical_owner(source, probe, monkeypatch):
    from orca_workbench import result_cache
    cache = ResultCache()
    one = open_cached(source, cache)
    original = result_cache.inputs_match
    state = {"transient_mismatch": True}
    def check(records):
        if state["transient_mismatch"]:
            state["transient_mismatch"] = False
            return False
        return original(records)
    monkeypatch.setattr(result_cache, "inputs_match", check)
    two = open_cached(source, cache)
    assert probe["calls"] == 2
    assert two.status == "parsed" and two.data is one.data
    assert cache.info()["resident_calculations"] == 1


def test_undeclared_family_disables_reuse_and_versioned_family_opts_in(source, probe, monkeypatch):
    from dataclasses import replace
    from orca_parser import job_family_registry as families
    monkeypatch.setattr(families, "_CALCULATION_FAMILY_PLUGINS", list(families.get_registered_calculation_family_plugins()))
    plugin = families.CalculationFamilyPlugin("cache-family-probe", "Probe", lambda *args: False)
    families.register_calculation_family_plugin(plugin)
    cache = ResultCache()
    one, two = open_cached(source, cache), open_cached(source, cache)
    assert one.status == two.status == "parsed" and one.data is not two.data
    assert one.canonical_calculation is two.canonical_calculation is None and probe["calls"] == 2
    plugin = replace(plugin, cache_version="1")
    families.register_calculation_family_plugin(plugin, replace=True)
    three, four = open_cached(source, cache), open_cached(source, cache)
    assert three.data is four.data and probe["calls"] == 3
    families.register_calculation_family_plugin(replace(plugin, cache_version="2"), replace=True)
    five = open_cached(source, cache)
    assert five.data is not four.data and probe["calls"] == 4


def test_family_aba_during_extraction_rejects_publication(source, probe, monkeypatch):
    from dataclasses import replace
    from orca_parser import job_family_registry as families
    monkeypatch.setattr(families, "_CALCULATION_FAMILY_PLUGINS", list(families.get_registered_calculation_family_plugins()))
    original = families.get_registered_calculation_family_plugins()[0]
    def read(module, lines):
        families.register_calculation_family_plugin(replace(original, cache_version="other"), replace=True)
        families.register_calculation_family_plugin(original, replace=True)
        return {"value": True}
    probe["run"] = read
    result = open_cached(source, ResultCache())
    assert result.status == "failed" and "plugins changed" in result.error


def test_partial_module_failure_is_reported_but_never_reused(source, probe):
    def fail(module, lines):
        raise RuntimeError("temporary module failure")
    probe["run"] = fail
    cache = ResultCache()
    partial = open_cached(source, cache)
    assert partial.status == "parsed" and "cache_probe_parse_error" in partial.data
    assert any("temporary module failure" in warning for warning in partial.warnings)
    assert not partial.canonical_calculation.reusable
    assert cache.info()["resident_calculations"] == 0
    probe["run"] = lambda module, lines: {"value": "recovered"}
    retry, repeat = open_cached(source, cache), open_cached(source, cache)
    assert retry.status == repeat.status == "parsed" and retry.data is repeat.data
    assert "cache_probe_parse_error" not in retry.data and probe["calls"] == 2
