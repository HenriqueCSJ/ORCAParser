from collections.abc import Mapping
from pathlib import Path

import pytest

from orca_workbench.molecule_graph import resolve_molecule_graph_from_data, resolve_rdkit_molecule_graph
from orca_workbench.rdkit_depiction import build_rdkit_2d_layout
from orca_workbench.service import (
    available_section_choices,
    build_provenance_text,
    build_workbench_summary,
    collect_warnings,
    discover_orca_outputs,
)


def test_discover_orca_outputs_skips_auxiliary_and_cache_dirs(tmp_path):
    keep = tmp_path / "calc.out"
    keep.write_text("not parsed in this test", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    keep_log = nested / "other.log"
    keep_log.write_text("not parsed in this test", encoding="utf-8")
    auxiliary = nested / "calc_atom83.out"
    auxiliary.write_text("helper", encoding="utf-8")
    diagnostic = nested / "calc_diag.log"
    diagnostic.write_text("helper", encoding="utf-8")
    cache = tmp_path / ".pytest_tmp"
    cache.mkdir()
    cached = cache / "stale.out"
    cached.write_text("cache", encoding="utf-8")

    discovered = discover_orca_outputs([tmp_path])

    assert {path.name for path in discovered} == {"calc.out", "other.log"}
    assert all(path != auxiliary for path in discovered)
    assert all(path != diagnostic for path in discovered)
    assert all(path != cached for path in discovered)


def test_available_section_choices_include_dynamic_aliases():
    choices = available_section_choices()
    keys = {(choice.kind, choice.key) for choice in choices}

    assert ("alias", "all") in keys
    assert ("alias", "casscf") in keys
    assert ("section", "tddft") in keys
    assert ("alias", "freq") in keys
    assert ("section", "vibrations") in keys


def test_workbench_summary_prefers_normalized_views(tmp_path):
    source = tmp_path / "sample.out"
    data = {
        "source_file": str(source),
        "context": {"reference_type": "RKS"},
        "metadata": {},
        "job_snapshot": {
            "job_name": "sample",
            "calculation_type": "Excited-State Geometry Optimization",
            "basis_set": "def2-SVP",
            "method_header_label": "wB97X-D4/def2-SVP",
            "charge": 0,
            "multiplicity": 1,
            "reference_type": "RKS",
        },
        "final_snapshot": {
            "selection": "last_reported_optimization_step",
            "orbital_energies": {"HOMO_LUMO_gap_eV": 4.2},
            "dipole": {"magnitude_Debye": 7.5},
            "charges": {"mulliken": {"atoms": []}},
        },
        "scf": {"final_single_point_energy_Eh": -123.456789},
        "geom_opt": {"n_cycles": 5, "converged": True},
    }

    summary = build_workbench_summary(data, source, warning_count=2)
    text = summary.as_text()
    provenance = build_provenance_text(data)

    assert summary.job_name == "sample"
    assert summary.homo_lumo_gap_eV == 4.2
    assert summary.dipole_D == 7.5
    assert "Optimization cycles: 5" in text
    assert "selection: last_reported_optimization_step" in provenance
    assert "charge schemes: mulliken" in provenance


def test_collect_warnings_finds_parse_errors_and_nested_warnings():
    data = {
        "nbo_parse_error": "bad NBO block",
        "tddft": {
            "trajectory": {
                "warnings": ["root following ambiguity"],
            }
        },
    }

    warnings = collect_warnings(data)

    assert "nbo_parse_error: bad NBO block" in warnings
    assert "tddft.trajectory.warnings: root following ambiguity" in warnings


def test_collect_warnings_preserves_indices_payloads_and_limits_in_numeric_rows():
    class WarningFloat(float, Mapping):
        def __iter__(self):
            return iter(("warning",))

        def __len__(self):
            return 1

        def __getitem__(self, key):
            if key == "warning":
                return "nested plugin warning"
            raise KeyError(key)

    data = {
        "first_parse_error": None,
        "matrix": [[-0.0, None, False, 7, (123.0, WarningFloat(1.0))]],
        "threshold_warning": 0,
        "warnings": ["same", "same", {"warning": "nested"}],
        "parse_warnings": False,
    }
    expected = [
        "first_parse_error: None",
        "matrix.0.4.1.warning: nested plugin warning",
        "threshold_warning: 0",
        "warnings: same",
        "warnings: same",
        "warnings: {'warning': 'nested'}",
        "warnings.2.warning: nested",
    ]
    assert collect_warnings(data) == expected
    for limit in range(-1, len(expected) + 2):
        assert collect_warnings(data, limit=limit) == expected[:max(0, limit)]


def test_workbench_exports_share_collision_safe_names_across_all_formats(tmp_path):
    from orca_workbench.service import ExportOptions, _write_outputs, batch_export_options

    calls = []

    class Writer:
        def to_json(self, path, **kwargs):
            calls.append(("json", path))
            return path

        def to_csv(self, path):
            calls.append(("csv", path))
            return [path / "fixture.csv"]

        def to_markdown(self, path, **kwargs):
            calls.append(("markdown", path))
            return path

        def to_hdf5(self, path, **kwargs):
            calls.append(("hdf5", path))
            return path

    paths = [tmp_path / "a" / "job.out", tmp_path / "b" / "job.out", tmp_path / "c" / "a__job.out"]
    options = ExportOptions(output_dir=tmp_path / "exports", write_markdown=True, write_hdf5=True)
    for path, planned in zip(paths, batch_export_options(paths, options)):
        assert len(_write_outputs(Writer(), path, planned, [])) == 4
    assert len({str(path).casefold() for _kind, path in calls}) == 12
    assert all(path.parent == options.output_dir for _kind, path in calls)
    assert options.output_stem is None


def test_parse_preserves_data_and_warns_when_output_directory_is_a_file(monkeypatch, tmp_path):
    from orca_workbench import service

    class Parser:
        def __init__(self, *args, **kwargs):
            pass

        def parse(self, **kwargs):
            return {"metadata": {"fixture": "retained"}}

    destination = tmp_path / "existing-file"
    destination.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(service, "ORCAParser", Parser)
    result = service.parse_orca_file(tmp_path / "fixture.out", export_options=service.ExportOptions(output_dir=destination))
    assert result.status == "parsed"
    assert result.data["metadata"]["fixture"] == "retained"
    assert result.output_paths == []
    assert result.summary.warning_count == 1
    assert "Output directory preparation failed" in result.warnings[0]
    assert destination.read_text(encoding="utf-8") == "keep"


def test_no_export_does_not_prepare_any_output_directory(monkeypatch, tmp_path):
    from orca_workbench.service import ExportOptions, _write_outputs

    def unexpected_mkdir(*args, **kwargs):
        raise AssertionError("No filesystem output was requested")

    monkeypatch.setattr(Path, "mkdir", unexpected_mkdir)
    options = ExportOptions(output_dir=tmp_path / "unused", write_json=False, write_csv=False)
    assert _write_outputs(object(), tmp_path / "fixture.out", options, []) == []


def test_export_preserves_existing_native_sidecar_and_uses_one_new_stem(tmp_path):
    from orca_parser import ORCAParser
    from orca_workbench.service import ExportOptions, _write_outputs

    original = tmp_path / "fixture.json"
    original.write_text("original native data", encoding="utf-8")
    parser = ORCAParser(tmp_path / "fixture.out")
    parser.data = {"source_file": "fixture.out", "scf": {"final_single_point_energy_Eh": -1}}
    warnings = []
    paths = _write_outputs(parser, parser.filepath,
                           ExportOptions(write_csv=False, write_markdown=True), warnings)
    assert original.read_text(encoding="utf-8") == "original native data"
    assert {path.name for path in paths} == {"fixture__2.json", "fixture__2.md"}
    assert warnings == []


def test_rdkit_2d_layout_preserves_atom_rows_when_available():
    result = build_rdkit_2d_layout(
        atoms=[
            {"row": 1, "symbol": "O"},
            {"row": 2, "symbol": "H"},
            {"row": 3, "symbol": "H"},
        ],
        bonds=[
            {"from_row": 1, "to_row": 2},
            {"from_row": 1, "to_row": 3},
        ],
    )
    if not result["available"]:
        pytest.skip(result.get("error", "RDKit is not available."))

    assert result["engine"] == "rdkit"
    assert result["atom_count"] == 3
    assert result["bond_count"] == 2
    assert {coord["atom_row"] for coord in result["coordinates"]} == {1, 2, 3}
    assert all(isinstance(coord["x"], float) and isinstance(coord["y"], float) for coord in result["coordinates"])


def test_rdkit_graph_resolver_infers_water_connectivity_when_available():
    result = resolve_rdkit_molecule_graph(
        atoms=[
            {"row": 1, "symbol": "O", "x": 0.0, "y": 0.0, "z": 0.0},
            {"row": 2, "symbol": "H", "x": 0.0, "y": 0.0, "z": 0.96},
            {"row": 3, "symbol": "H", "x": 0.0, "y": 0.75, "z": -0.24},
        ],
        charge=0,
        multiplicity=1,
    )
    if not result["rdkit_available"]:
        pytest.skip(result.get("error", "RDKit is not available."))

    assert result["selected_source"] == "rdkit_xyz"
    assert result["bond_order_mode"] == "bond_order"
    assert result["bond_count"] == 2
    assert {(bond["from_row"], bond["to_row"]) for bond in result["bonds"]} == {(1, 2), (1, 3)}
    assert result["export_ready"] is True
    assert result["mol_block"]
    assert result["smiles"]
    assert {coord["atom_row"] for coord in result["coordinates"]} == {1, 2, 3}


def test_rdkit_graph_resolver_scores_parser_agreement_when_available():
    result = resolve_rdkit_molecule_graph(
        atoms=[
            {"row": 1, "symbol": "O", "x": 0.0, "y": 0.0, "z": 0.0},
            {"row": 2, "symbol": "H", "x": 0.0, "y": 0.0, "z": 0.96},
            {"row": 3, "symbol": "H", "x": 0.0, "y": 0.75, "z": -0.24},
        ],
        parser_bonds=[
            {"atom_i": 0, "atom_j": 1, "bond_order": 0.92},
            {"atom_i": 0, "atom_j": 2, "bond_order": 0.91},
        ],
        charge=0,
        multiplicity=1,
    )
    if not result["rdkit_available"]:
        pytest.skip(result.get("error", "RDKit is not available."))

    assert result["selected_source"] == "parser+rdkit_agree"
    assert result["agreement"]["shared"] == 2
    assert result["agreement"]["jaccard"] == pytest.approx(1.0)
    assert all(bond["agreement"] == "shared" for bond in result["bonds"])
    assert all(bond["confidence"] == pytest.approx(0.95) for bond in result["bonds"])


def test_rdkit_graph_resolver_keeps_parser_boundary_on_conflict_when_available():
    result = resolve_rdkit_molecule_graph(
        atoms=[
            {"row": 1, "symbol": "O", "x": 0.0, "y": 0.0, "z": 0.0},
            {"row": 2, "symbol": "H", "x": 0.0, "y": 0.0, "z": 0.96},
            {"row": 3, "symbol": "H", "x": 0.0, "y": 0.75, "z": -0.24},
        ],
        parser_bonds=[
            {"from_row": 2, "to_row": 3, "bond_order": 0.1},
        ],
        charge=0,
        multiplicity=1,
    )
    if not result["rdkit_available"]:
        pytest.skip(result.get("error", "RDKit is not available."))

    assert result["selected_source"] == "parser_rdkit_conflict"
    assert result["agreement"]["shared"] == 0
    assert result["agreement"]["parser_only"] == 1
    assert result["agreement"]["rdkit_only"] == 2
    assert {(bond["from_row"], bond["to_row"]) for bond in result["bonds"]} == {(2, 3)}
    assert result["export_ready"] is False


def test_job_graph_resolver_uses_final_snapshot_geometry_and_mayer_rows():
    data = {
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
    }

    result = resolve_molecule_graph_from_data(data)
    if not result["rdkit_available"]:
        pytest.skip(result.get("error", "RDKit is not available."))

    assert result["atom_count"] == 3
    assert result["selected_source"] == "parser+rdkit_agree"
    assert result["parser_bond_count"] == 2
    assert result["rdkit_bond_count"] == 2
    assert len(result["coordinates"]) == 3
