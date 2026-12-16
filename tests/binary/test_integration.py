"""Regression checks for the public plugin and the Workbench's binary-first route."""

from concurrent.futures import ThreadPoolExecutor
import struct
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from orca_parser import open_reader
from orca_parser.binary import ChangedInput, open_states, state_map
from orca_parser.native_wavefunction import read_native_wavefunction
from orca_parser.plugin_discovery import get_registered_plugin_source
from orca_workbench.native_wavefunctions import NativeWavefunctions
from orca_workbench.volume_api import install_volume_routes
from orca_workbench.wavefunction_api import install_wavefunction_routes

from .test_cis import sample
from .test_gbw import mock


@pytest.fixture
def source(tmp_path):
    return indexed_source(tmp_path / "one.run.out")


def indexed_source(path):
    """Create a matched one-orbital calculation for API and manual examples."""
    path.write_text("Active 0 - 0 ( 1 orbital)\n", encoding="ascii")
    path.with_suffix(".gbw").write_bytes(mock())
    names = [
        f"{path.stem}.scfp",
        f"{path.stem}.scfr",
        "Tdens-CAS.mult.2.root.0.p",
        "Tdens-CAS.mult.2.root.0.r",
    ]
    header = struct.pack("<I512s", len(names), path.stem.encode("ascii"))
    for i, name in enumerate(names):
        fields = (2, 0, 0, -1, -1, 2, 0) if i >= 2 else (4, -1, -1, -1, -1, -1, -1)
        header += struct.pack(
            "<512sqqiiiB12i72x",
            name.encode(),
            i * 8,
            -1,
            1,
            1,
            8,
            0,
            fields[0],
            1 + i % 2,
            1,
            2,
            1,
            1,
            *fields[1:],
        )
    path.with_suffix(".densitiesinfo").write_bytes(header)
    path.with_suffix(".densities").write_bytes(struct.pack("<4d", *[1.0] * 4))
    return path


def test_plugin_discovery_persistent_and_live_reads(source, monkeypatch):
    from orca_parser.binary import reader

    assert get_registered_plugin_source("binary") == "orca_parser.modules.binary"
    index = source.parent / "cache.sqlite"
    file = source.with_suffix(".densities")
    with open_reader("binary", index_path=index) as first:
        menu = first.summary(file)
    assert menu["active"] == [0, 0]
    assert menu["states"] == [{"mult": 2, "root": 0}]
    monkeypatch.setattr(reader, "_density_menu", lambda *_: pytest.fail("unexpected SQLite miss"))
    with open_reader("binary", index_path=index, capacity=1) as live:
        assert live.summary(file) == menu

        def load(_):
            return live.state(file, 2, 0, active=(0, 0), version=menu["source_version"])

        with ThreadPoolExecutor(4) as pool:
            states = list(pool.map(load, range(8)))
        states[0]["B"][0][0] = 99
        assert load(None)["B"] == [[1.0]]
        assert live.matrix(file, "one.run.scfp")[0, 0] == 1.0
        source.write_text("changed")
        with pytest.raises(ChangedInput):
            load(None)
    with pytest.raises(RuntimeError):
        live.matrix(file, "one.run.scfp")


def make_unindexed(source):
    """Switch a synthetic indexed fixture to the matching unindexed profile."""
    path = source.with_suffix(".densities")
    info = source.with_suffix(".densitiesinfo")
    info.unlink()
    # One active orbital, one basis function, one root. Use the same profile
    # offsets as a real unindexed file, independent of molecule dimensions.
    raw = np.zeros((4 + 6) + 1 + 162, dtype="<f8")
    raw[4] = raw[9] = 1.0
    path.write_bytes(raw.tobytes())
    source.write_text(f"""Active 0 - 0 ( 1 orbital)
BLOCK 0 (Multiplicity 2)
Root 0: N(occ) = 1.00000
---> stored as {source.stem}.mult.2.iroot.0.QD-NEVPT2.natorbs
State-specific QD-NEVPT2 population analysis
BLOCK 0 (Multiplicity 2)
Root 0:
MULLIKEN ATOMIC CHARGES AND SPIN DENSITIES
----
0 H : 0.000000 1.000000
Sum of atomic charges : 0.0
""")


def test_recovery_uses_printed_window_and_validates_membership(source):
    make_unindexed(source)
    path = source.with_suffix(".densities")
    info = source.with_suffix(".densitiesinfo")
    with open_reader("binary") as reader:
        assert reader.state(path, 2, 0)["occ"] == [1.0]
        assert reader.summary(path)["qd"]
    with pytest.raises(ChangedInput):
        with open_states(path, qd=True) as session:
            info.write_bytes(b"appeared")
            session.state(2, 0)


def test_exact_density_and_parallel_projection(source):
    rows = list(
        state_map(
            source,
            lambda record, data: (record["nocc"], data["rotation"].tolist()),
            active=(0, 0),
            rotations=True,
            workers=2,
        )
    )
    assert rows == [([1.0], [[1.0]])]
    data = read_native_wavefunction(source.with_suffix(".gbw"), density_names=["one.run.scfr"])
    native = data["wavefunction_sources"]["sources"][0]["native_wavefunction"]
    assert native["selected_density_name"] == "one.run.scfr"
    assert native["densities"]["one.run.scfr"]["matrix"].tolist() == [[1.0]]
    assert native["native_precision"]["source"] == "orca_binary"


def test_job_scope_and_default_field_generation(source, monkeypatch):
    from orca_workbench import native_wavefunctions

    source.with_suffix(".cis").write_bytes(sample())
    provider = NativeWavefunctions(index_path=source.parent / "cache.sqlite")
    monkeypatch.setattr(provider, "discover", lambda: pytest.fail("unnecessary external tool search"))
    monkeypatch.setattr(provider, "_utility", lambda *a, **k: pytest.fail("external utility invoked"))
    monkeypatch.setattr(native_wavefunctions, "NativeWavefunctions", lambda: provider)
    job = SimpleNamespace(
        id="one",
        path=source,
        status="parsed",
        _result_revision=3,
        result=SimpleNamespace(status="parsed", data={}),
    )
    app = FastAPI()
    volumes = install_volume_routes(app)
    queue = install_wavefunction_routes(app, SimpleNamespace(get_job=lambda _: job), volumes)
    with TestClient(app) as client:

        def inspect(action, **params):
            return client.post("/api/jobs/one/binary", json={"action": action, **params})

        assert inspect("list", result_revision=1).status_code == 409
        assert inspect("summary", file="../other.gbw").status_code == 422
        assert inspect("summary", file="one.run.cis").json()["nstates"] == 2
        file = "one.run.densities"
        version = inspect("summary", file=file).json()["source_version"]
        params = {"file": file, "source_version": version}
        assert inspect("state", mult=2, root=0, **params).json()["U"] == [[1.0]]
        assert inspect("matrix", name="one.run.scfp", **params).json()["preview"] == [[1.0]]
        route = "/api/jobs/one/native-wavefunctions"
        listing = client.post(route, json={"result_revision": 3}).json()
        assert listing["toolchain_id"] == "binary"
        row = next(item for item in listing["sources"] if item["density_name"] == "one.run.scfp")
        request = dict(
            job_id="one",
            result_revision=3,
            kind="electron-density",
            source_route="saved",
            toolchain_id="binary",
            mo_block_id=row["mo_block_id"],
            native_source_id=row["native_source_id"],
            shape=[8, 8, 8],
        )
        task = client.post("/api/volumes/generate", json=request).json()
        queue._tasks[task["id"]].future.result(timeout=60)
        status = queue.get(task["id"])
        assert status["status"] == "complete", status
        assert status["volume"]["source"]["native_export"]["utility"] == "orca_parser.binary"
        source.write_text("new generation")
        assert inspect("state", mult=2, root=0, **params).status_code == 409
        assert client.post("/api/volumes/generate", json=request).status_code == 422


def test_binary_orbital_sources_and_replacement(source, monkeypatch):
    provider = NativeWavefunctions(index_path=source.parent / "cache.sqlite")
    monkeypatch.setattr(provider, "discover", lambda: pytest.fail("unexpected external lookup"))
    job = SimpleNamespace(id="one", path=source)
    for ext in (".uno", ".loc.gbw", ".qro"):
        source.with_suffix(ext).write_bytes(mock())
    source.with_suffix(".natorbs").write_bytes(b"incomplete")
    try:
        listing = provider.list_sources(job)
        assert listing["toolchain_id"] == "binary"
        assert "one.run.natorbs" in listing["diagnostics"][0]
        rows = {r["orbital_file"]: r for r in listing["sources"] if r["density_name"] is None}
        assert set(rows) == {"one.run.gbw", "one.run.loc.gbw", "one.run.qro", "one.run.uno"}
        for name, row in rows.items():
            assert row["available_kinds"] == ["orbital"]
            data = provider.load_data("one", row["native_source_id"], "binary")
            assert data["wavefunction_sources"]["sources"][0]["native_export"]["orbital_file"].endswith(
                name
            )
            del data  # Release the caller-owned matrix mapping before rewriting on Windows.
        source.with_suffix(".uno").write_bytes(mock(sets=2))
        with pytest.raises(ValueError, match="changed after discovery"):
            provider.source("one", rows["one.run.uno"]["native_source_id"], "binary")
    finally:
        provider.close()
