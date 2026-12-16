import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

import orca_workbench.native_wavefunctions as bridge
from orca_workbench.native_wavefunctions import NativeStage, NativeTool, NativeWavefunctions


TABLE = """Number of available orbitals : 2
Number of operators : 1
List of density names
Index: Name of Density
----------------------
0: BiC.scfp
1: BiC.scfr
2: Tdens-CAS.mult.4.root.0.p
3: Tdens-CAS.mult.4.root.0.r
4: Tdens-CAS-DPDICPT2MO.mult.4.iroot.0.p
Current-settings:
"""


def installation(tmp_path, version="611"):
    directory = tmp_path / ("orca" + version)
    directory.mkdir(exist_ok=True)
    for name in ("orca_plot", "orca_2json"):
        (directory / (name + (".exe" if os.name == "nt" else ""))).write_bytes(b"mock executable")
    return directory


def job(tmp_path):
    path = tmp_path / "BiC.out"
    path.write_text("Program Version 6.1.1\n")
    path.with_suffix(".gbw").write_bytes(b"original gbw")
    path.with_suffix(".densities").write_bytes(b"original densities")
    return SimpleNamespace(id="test-job", path=path, result=SimpleNamespace(data={"metadata": {"orca_version": "6.1.1"}}))


@pytest.fixture
def provider(tmp_path, monkeypatch):
    provider = NativeWavefunctions()
    provider.register(str(installation(tmp_path)))
    monkeypatch.setattr(provider, "discover", provider.public_tools)
    calls = []
    def utility(stage, name, args, **kwargs):
        calls.append((stage.generation, name, args))
        if name == "orca_plot":
            return TABLE
        stem = Path(args[0]).with_suffix("")
        config = json.loads((Path(stage.path) / (str(stem) + ".json.conf")).read_text())
        (Path(stage.path) / (str(stem) + ".msgpack")).write_text(json.dumps({"names": config.get("Densities", []), "file": args[0]}))
        return "done"
    monkeypatch.setattr(provider, "_utility", utility)
    def read(path, *, source_name, density_names):
        payload = json.loads(path.read_text())
        names = [name for name in payload["names"] if density_names is None or name in density_names]
        return {"wavefunction_sources": {"sources": [{"native_wavefunction": {
            "source_name": source_name, "densities": {name: {"name": name} for name in names}, "density_diagnostics": []}}]}}
    monkeypatch.setattr(bridge, "read_native_wavefunction", read)
    yield provider, calls
    provider.close()


def choice(listing, name):
    return next(row for row in listing["sources"] if row.get("density_name") == name)


def load(provider, listing, name):
    selected = choice(listing, name)
    return provider.load_data(listing["job_id"], selected["native_source_id"], listing["toolchain_id"])


@pytest.mark.parametrize("spin,electron", [("scfr", "scfp"), ("BiC.scfr", "BiC.scfp"),
    ("Tdens-CAS.mult.4.root.0.r", "Tdens-CAS.mult.4.root.0.p"),
    ("Tdens-CAS-DPDICPT2.mult.4.iroot.2.r", "Tdens-CAS-DPDICPT2.mult.4.iroot.2.p"),
    ("Tdens-CAS-DPDICPT2.mult.4.root.2.r", "Tdens-CAS-DPDICPT2.mult.4.root.2.p")])
def test_companion_mapping_preserves_exact_prefix_method_and_root_namespace(spin, electron):
    assert bridge._density_companion(spin) == electron
    assert bridge._density_companion(electron) is None


def test_density_list_compatibility_and_unspecified_method_is_saved(tmp_path, provider):
    p, _ = provider
    listing = p.list_sources(job(tmp_path))
    assert len(listing["sources"]) == 5  # four scalar matrices plus saved GBW; MO intermediate omitted.
    assert choice(listing, "BiC.scfp")["reference_type"] == "SAVED"
    assert choice(listing, "Tdens-CAS.mult.4.root.0.p")["density_context"]["multiplicity"] == 4
    assert choice(listing, "Tdens-CAS.mult.4.root.0.p")["density_context"]["root"] == 0


def test_real_storage_companion_is_extracted_and_reused_for_electron_selection(tmp_path, provider):
    p, calls = provider
    listing = p.list_sources(job(tmp_path))
    data = load(p, listing, "BiC.scfr")
    native = data["wavefunction_sources"]["sources"][0]["native_wavefunction"]
    assert set(native["densities"]) == {"BiC.scfr", "BiC.scfp"}
    assert native["selected_density_name"] == "BiC.scfr"
    data = load(p, listing, "BiC.scfp")
    native = data["wavefunction_sources"]["sources"][0]["native_wavefunction"]
    assert list(native["densities"]) == ["BiC.scfp"] and native["selected_density_name"] == "BiC.scfp"
    assert len([call for call in calls if call[1] == "orca_2json"]) == 1
    load(p, listing, "Tdens-CAS.mult.4.root.0.p")
    assert len([call for call in calls if call[1] == "orca_2json"]) == 2


def test_superset_cache_does_not_cross_saved_orbital_files(tmp_path, provider):
    p, calls = provider
    j = job(tmp_path)
    (tmp_path / "BiC.mult.4.iroot.0.QD-NEVPT2.natorbs").write_bytes(b"natural orbitals")
    listing = p.list_sources(j)
    load(p, listing, "BiC.scfr")
    natural = next(row for row in listing["sources"] if row["orbital_file"].endswith(".natorbs"))
    p.load_data(j.id, natural["native_source_id"], listing["toolchain_id"])
    assert len([call for call in calls if call[1] == "orca_2json"]) == 2


@pytest.mark.parametrize("change", ["modify", "remove", "add"])
def test_cached_source_and_prepared_cache_gate_detect_membership_or_content_changes(tmp_path, provider, change):
    p, calls = provider
    j = job(tmp_path)
    original = p.list_sources(j)
    load(p, original, "BiC.scfr")
    old_exports = list(p._exports.values())
    old_stage = p.stages[(j.id, original["toolchain_id"])]
    if change == "modify": j.path.with_suffix(".gbw").write_bytes(b"changed original gbw")
    elif change == "remove": j.path.with_suffix(".densities").unlink()
    else: j.path.with_suffix(".densitiesinfo").write_bytes(b"new companion")
    old_choice = choice(original, "BiC.scfr")
    with pytest.raises(ValueError, match="changed"):
        p.source(j.id, old_choice["native_source_id"], original["toolchain_id"])
    refreshed = p.list_sources(j)
    assert not Path(old_stage.path).exists()
    assert all(not path.exists() for path in old_exports)
    assert choice(refreshed, "BiC.scfr")["native_source_id"] != old_choice["native_source_id"]
    load(p, refreshed, "BiC.scfr")
    assert len([call for call in calls if call[1] == "orca_2json"]) == 2


def test_matching_version_uses_parser_metadata_and_not_registration_order(tmp_path, provider):
    p, _ = provider
    matching_id = next(iter(p.tools))
    later = p.register(str(installation(tmp_path, "610")))
    j = job(tmp_path)
    assert p.list_sources(j)["toolchain_id"] == matching_id
    assert p.list_sources(j, later["id"])["toolchain_id"] == later["id"]  # Explicit user selection remains explicit.
    j.result.data = {}
    assert bridge._job_version(j) == "6.1.1"  # Fallback uses Parser's metadata section.


def test_ambiguous_unknown_version_requires_selection_instead_of_guessing(tmp_path, provider):
    p, _ = provider
    p.register(str(installation(tmp_path, "610")))
    j = job(tmp_path)
    j.result.data = {}
    j.path.write_text("No version available")
    with pytest.raises(ValueError, match="Select the ORCA installation"):
        p.list_sources(j)


def test_cleanup_refuses_paths_outside_owned_stage(tmp_path, provider):
    p, _ = provider
    tool = next(iter(p.tools.values()))
    bad = NativeStage(tool, str(tmp_path), tmp_path / "source.out")
    with pytest.raises(ValueError, match="outside"):
        p._remove_stage(bad)
    assert tmp_path.exists()


def test_failed_native_parse_does_not_poison_export_cache(tmp_path, provider, monkeypatch):
    p, calls = provider
    listing = p.list_sources(job(tmp_path))
    good_reader = bridge.read_native_wavefunction
    def fail(*args, **kwargs):
        raise ValueError("incomplete native export")
    monkeypatch.setattr(bridge, "read_native_wavefunction", fail)
    with pytest.raises(ValueError, match="incomplete native export"):
        load(p, listing, "BiC.scfr")
    assert not p._exports
    assert list(Path(p._temporary.name).glob("*.msgpack")) == []
    monkeypatch.setattr(bridge, "read_native_wavefunction", good_reader)
    load(p, listing, "BiC.scfr")
    assert len([call for call in calls if call[1] == "orca_2json"]) == 2


def test_cancel_stops_local_utility_and_child_process_tree(tmp_path, monkeypatch):
    psutil = pytest.importorskip("psutil")
    p = NativeWavefunctions()
    tool = NativeTool("local", str(tmp_path))
    monkeypatch.setattr(tool, "executable", lambda name: sys.executable)
    stage = p._new_stage(tmp_path / "fake.out", tool)
    child_file = Path(stage.path) / "child.pid"
    code = ("import subprocess,sys,pathlib,time,os; "
            "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],creationflags=0x08000000 if os.name=='nt' else 0); "
            "pathlib.Path('child.pid').write_text(str(child.pid)); time.sleep(60)")
    try:
        with pytest.raises(ValueError, match="cancelled"):
            p._utility(stage, "orca_plot", ["-c", code], cancel=child_file.exists)
        child_pid = int(child_file.read_text())
        deadline = time.monotonic() + 3
        while psutil.pid_exists(child_pid) and time.monotonic() < deadline:
            try:
                if psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE: break
            except psutil.NoSuchProcess: break
            time.sleep(.05)
        assert not psutil.pid_exists(child_pid) or psutil.Process(child_pid).status() == psutil.STATUS_ZOMBIE
        assert list(Path(p._temporary.name).glob("*.log")) == []
    finally:
        if child_file.exists():
            try: psutil.Process(int(child_file.read_text())).kill()
            except psutil.NoSuchProcess: pass
        p._remove_stage(stage)
        p.close()


def test_wsl_stop_validates_pid_birth_and_stage_before_killing_owned_group(tmp_path, monkeypatch):
    p = NativeWavefunctions()
    tool = NativeTool("wsl", "/opt/orca611", "Ubuntu-test")
    stage = NativeStage(tool, "/tmp/orca-workbench-owned123", tmp_path / "x.out")
    commands = []
    monkeypatch.setattr(p, "_quick", lambda command, **kwargs: commands.append(command))
    class Process:
        stopped = False
        def poll(self): return 0 if self.stopped else None
        def kill(self): self.stopped = True
        def wait(self, timeout): return 0
    p._stop_utility(stage, Process(), ".workbench-pid-owned")
    script = commands[0][commands[0].index("-c") + 1]
    assert "/proc/$pid/stat" in script and '"$current" = "$birth"' in script
    assert "/proc/$pid/cwd" in script and '/bin/kill -KILL -- "-$pid"' in script
    assert commands[0][-2:] == [".workbench-pid-owned", stage.path]
    p.close()
