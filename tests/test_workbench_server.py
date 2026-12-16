from fastapi.testclient import TestClient
from types import SimpleNamespace

import pytest

from orca_workbench.server import StoredJob, _parsed_property_payload, create_app


def test_frontend_snapshot_keeps_deferred_assets_across_source_rebuild(tmp_path):
    from orca_workbench.server import _frontend_snapshot

    source = tmp_path / "dist"
    assets = source / "assets"
    assets.mkdir(parents=True)
    index = source / "index.html"
    index.write_text("first release", encoding="utf-8")
    previous_chunk = assets / "SpectraWorkspace-first.js"
    previous_chunk.write_text("first deferred module", encoding="utf-8")

    with _frontend_snapshot(source) as first:
        with TestClient(create_app(frontend_dir=first)) as original:
            assert original.get("/").text == "first release"
            previous_chunk.unlink()
            index.write_text("second release", encoding="utf-8")
            (assets / "SpectraWorkspace-second.js").write_text("second deferred module", encoding="utf-8")

            assert original.get("/").text == "first release"
            assert original.get("/assets/SpectraWorkspace-first.js").text == "first deferred module"
            with _frontend_snapshot(source) as second:
                with TestClient(create_app(frontend_dir=second)) as next_server:
                    assert next_server.get("/").text == "second release"
                    assert next_server.get("/assets/SpectraWorkspace-second.js").text == "second deferred module"
    assert not first.exists() and not second.exists()


def test_frontend_snapshot_rejects_entry_change_during_copy(monkeypatch, tmp_path):
    from orca_workbench import server

    index = tmp_path / "index.html"
    index.write_text("first release", encoding="utf-8")
    copy = server.copytree

    def replace_after_copy(source, target):
        copy(source, target)
        index.write_text("second release", encoding="utf-8")

    monkeypatch.setattr(server, "copytree", replace_after_copy)
    with pytest.raises(RuntimeError, match="frontend changed during startup"), server._frontend_snapshot(tmp_path):
        pytest.fail("A mixed frontend release was accepted")


def test_batch_records_unexpected_job_failure_and_continues(monkeypatch, tmp_path):
    from orca_workbench import server
    from orca_workbench.service import ExportOptions, WorkbenchResult

    paths = [tmp_path / "a" / "job.out", tmp_path / "b" / "job.out"]
    seen = []

    def parse(path, **kwargs):
        seen.append((path, kwargs["export_options"].output_stem))
        if path == paths[0]:
            raise RuntimeError("unexpected fixture failure")
        return WorkbenchResult(path=path, status="parsed")

    monkeypatch.setattr(server, "parse_orca_file", parse)
    store = server.WorkbenchStore()
    try:
        batch = store.submit_batch(paths=paths, sections=None, plugin_options={}, export_options=ExportOptions(output_dir=tmp_path / "exports"))
    finally:
        store._executor.shutdown(wait=True)
    assert batch.status == "finished"
    assert [job.status for job in batch.jobs] == ["failed", "parsed"]
    assert batch.jobs[0].result.error == "unexpected fixture failure"
    assert [path for path, _stem in seen] == paths
    assert len({stem for _path, stem in seen}) == 2


def test_batch_finishes_after_destination_creation_failure(monkeypatch, tmp_path):
    from orca_workbench import server, service

    class Parser:
        def __init__(self, *args, **kwargs):
            pass

        def parse(self, **kwargs):
            return {}

    destination = tmp_path / "existing-file"
    destination.write_text("keep", encoding="utf-8")
    for name in ("a.out", "b.out"):
        (tmp_path / name).write_text("fixture output for the injected parser", encoding="utf-8")
    monkeypatch.setattr(service, "ORCAParser", Parser)
    store = server.WorkbenchStore()
    try:
        batch = store.submit_batch(paths=[tmp_path / "a.out", tmp_path / "b.out"], sections=None, plugin_options={}, export_options=service.ExportOptions(output_dir=destination))
    finally:
        store._executor.shutdown(wait=True)
    assert batch.status == "finished"
    assert all(job.status == "parsed" for job in batch.jobs)
    assert all(job.result.warnings for job in batch.jobs)


def test_batch_planning_failure_marks_remaining_jobs_terminal(monkeypatch, tmp_path):
    from orca_workbench import server
    from orca_workbench.service import ExportOptions

    def fail(*args):
        raise OSError("destination resolution failed")

    monkeypatch.setattr(server, "batch_export_options", fail)
    store = server.WorkbenchStore()
    try:
        batch = store.submit_batch(paths=[tmp_path / "fixture.out"], sections=None, plugin_options={}, export_options=ExportOptions())
    finally:
        store._executor.shutdown(wait=True)
    assert batch.status == "finished"
    assert batch.jobs[0].status == "failed"
    assert "destination resolution failed" in batch.warning


def test_workbench_server_health_and_registries():
    client = TestClient(create_app())

    health = client.get("/api/health")
    sections = client.get("/api/sections")
    options = client.get("/api/plugin-options")
    renderers = client.get("/api/renderers/geometry")

    assert health.status_code == 200
    assert health.json()["ok"] is True
    assert sections.status_code == 200
    assert any(choice["key"] == "casscf" for choice in sections.json()["sections"])
    assert options.status_code == 200
    assert any(option["dest"] == "casscf_orbital_window" for option in options.json()["options"])
    assert renderers.status_code == 200
    assert renderers.json()["renderers"][0]["id"] == "xyzrender"


def test_workbench_server_discover_skips_auxiliary_files(tmp_path):
    client = TestClient(create_app())
    keep = tmp_path / "calc.out"
    keep.write_text("placeholder", encoding="utf-8")
    helper = tmp_path / "calc_atom44.out"
    helper.write_text("placeholder", encoding="utf-8")

    response = client.post("/api/discover", json={"paths": [str(tmp_path)]})

    assert response.status_code == 200
    files = response.json()["files"]
    assert [file["name"] for file in files] == ["calc.out"]


def test_workbench_server_sample_files_endpoint():
    client = TestClient(create_app())

    response = client.get("/api/sample-files?limit=3")

    assert response.status_code == 200
    assert "files" in response.json()
    assert len(response.json()["files"]) <= 3
    assert all(file["name"].endswith((".out", ".log")) for file in response.json()["files"])
    assert all("_diag." not in file["name"].lower() for file in response.json()["files"])


def test_workbench_server_native_open_files_endpoint(monkeypatch, tmp_path):
    keep = tmp_path / "selected.out"
    keep.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(
        "orca_workbench.server._run_native_dialog",
        lambda kind, initial_dir=None: [str(keep)] if kind == "files" else [],
    )
    client = TestClient(create_app())

    response = client.get(f"/api/dialog/open-files?initial_dir={tmp_path}")

    assert response.status_code == 200
    assert response.json()["files"][0]["name"] == "selected.out"
    assert client.app.state.workbench_last_dialog_dir == tmp_path


def test_workbench_server_native_open_folder_endpoint(monkeypatch, tmp_path):
    keep = tmp_path / "selected.log"
    keep.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(
        "orca_workbench.server._run_native_dialog",
        lambda kind, initial_dir=None: [str(tmp_path)] if kind == "folder" else [],
    )
    client = TestClient(create_app())

    response = client.get("/api/dialog/open-folder")

    assert response.status_code == 200
    assert response.json()["files"][0]["name"] == "selected.log"


def test_workbench_server_empty_batch_rejects_cleanly(tmp_path):
    client = TestClient(create_app())

    response = client.post("/api/batches", json={"paths": [str(tmp_path)]})

    assert response.status_code == 400
    assert "No ORCA" in response.text


def test_parsed_property_payload_exposes_real_blocks_only():
    payload = _parsed_property_payload(
        {
            "source_file": "x.out",
            "context": {"ignored": True},
            "metadata": {"method": "DFT"},
            "scf": {"energy": -1},
            "empty": {},
            "nbo_parse_error": "bad",
            "final_snapshot": {"selection": "single_reported_state"},
        }
    )

    assert payload["property_keys"] == ["final_snapshot", "metadata", "scf"]
    assert "context" not in payload["properties"]
    assert "nbo_parse_error" not in payload["properties"]


def test_workbench_geometry_render_endpoint_uses_parsed_geometry(tmp_path):
    app = create_app()
    client = TestClient(app)
    path = tmp_path / "rendered.out"
    path.write_text("placeholder", encoding="utf-8")
    job = StoredJob("job-geometry", "batch-geometry", path)
    job.status = "parsed"
    job.result = SimpleNamespace(
        status="parsed",
        data={
            "final_snapshot": {
                "geometry": {
                    "cartesian_angstrom": [
                        {"symbol": "O", "x_ang": 0.0, "y_ang": 0.0, "z_ang": 0.0},
                        {"symbol": "H", "x_ang": 0.0, "y_ang": 0.0, "z_ang": 0.96},
                        {"symbol": "H", "x_ang": 0.0, "y_ang": 0.75, "z_ang": -0.24},
                    ]
                }
            }
        },
    )
    app.state.workbench_store._jobs[job.id] = job

    response = client.post(
        f"/api/jobs/{job.id}/render/geometry",
        json={
            "renderer": "xyzrender",
            "preset": "pmol",
            "hydrogen_mode": "all",
            "bond_orders": True,
            "interactions": False,
            "show_indices": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["renderer"] == "xyzrender"
    if payload["available"]:
        assert payload["atom_count"] == 3
        assert "<svg" in payload["svg"]
        assert payload["bond_orders"] is True
        assert payload["interactions"] is False
    else:
        assert "xyzrender" in payload["error"]


def test_workbench_job_molecule_graph_endpoint_uses_parsed_geometry(tmp_path):
    app = create_app()
    client = TestClient(app)
    path = tmp_path / "graph.out"
    path.write_text("placeholder", encoding="utf-8")
    job = StoredJob("job-graph", "batch-graph", path)
    job.status = "parsed"
    job.result = SimpleNamespace(
        status="parsed",
        data={
            "job_snapshot": {"charge": 0, "multiplicity": 1},
            "final_snapshot": {
                "geometry": {
                    "cartesian_angstrom": [
                        {"symbol": "O", "x_ang": 0.0, "y_ang": 0.0, "z_ang": 0.0},
                        {"symbol": "H", "x_ang": 0.0, "y_ang": 0.0, "z_ang": 0.96},
                        {"symbol": "H", "x_ang": 0.0, "y_ang": 0.75, "z_ang": -0.24},
                    ]
                },
                "mayer": {
                    "bond_orders": [
                        {"atom_i": 0, "atom_j": 1, "bond_order": 0.92},
                        {"atom_i": 0, "atom_j": 2, "bond_order": 0.91},
                    ]
                },
            },
        },
    )
    app.state.workbench_store._jobs[job.id] = job

    response = client.post(f"/api/jobs/{job.id}/molecule/graph", json={})

    assert response.status_code == 200
    payload = response.json()
    if payload["rdkit_available"]:
        assert payload["selected_source"] == "parser+rdkit_agree"
        assert payload["parser_bond_count"] == 2
        assert payload["rdkit_bond_count"] == 2
        assert payload["export_ready"] is True
        assert len(payload["coordinates"]) == 3
    else:
        assert "RDKit" in payload["error"]


def test_workbench_generic_rdkit_graph_endpoint_accepts_xyz_payload():
    client = TestClient(create_app())

    response = client.post(
        "/api/molecules/rdkit-graph",
        json={
            "atoms": [
                {"row": 1, "symbol": "O", "x": 0.0, "y": 0.0, "z": 0.0},
                {"row": 2, "symbol": "H", "x": 0.0, "y": 0.0, "z": 0.96},
                {"row": 3, "symbol": "H", "x": 0.0, "y": 0.75, "z": -0.24},
            ],
            "charge": 0,
            "multiplicity": 1,
            "include_mol_block": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    if payload["rdkit_available"]:
        assert payload["selected_source"] == "rdkit_xyz"
        assert payload["bond_count"] == 2
        assert payload["mol_block"] is None
        assert {coord["atom_row"] for coord in payload["coordinates"]} == {1, 2, 3}
    else:
        assert "RDKit" in payload["error"]


def test_rdkit_graph_get_endpoint_explains_post_requirement():
    client = TestClient(create_app())

    response = client.get("/api/molecules/rdkit-graph")

    assert response.status_code == 200
    payload = response.json()
    assert payload["allowed_methods"] == ["POST"]
    assert "requires POST" in payload["detail"]


def test_job_molecule_graph_get_endpoint_explains_post_requirement(tmp_path):
    app = create_app()
    client = TestClient(app)
    path = tmp_path / "graph.out"
    path.write_text("placeholder", encoding="utf-8")
    job = StoredJob("job-graph-hint", "batch-graph", path)
    job.status = "parsed"
    job.result = SimpleNamespace(status="parsed", data={})
    app.state.workbench_store._jobs[job.id] = job

    response = client.get(f"/api/jobs/{job.id}/molecule/graph")

    assert response.status_code == 200
    payload = response.json()
    assert payload["allowed_methods"] == ["POST"]
    assert payload["endpoint"].endswith(f"/api/jobs/{job.id}/molecule/graph")
