"""Regression cases for scientific state identity and explicit convergence evidence."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from orca_parser.modules.casscf import CASSCFModule


def _parse(lines: list[str]) -> dict:
    parsed = CASSCFModule({"reference_type": "CASSCF"}).parse(lines)
    assert parsed is not None
    return parsed


def test_casscf_roots_and_transition_rows_share_reported_method_occurrence() -> None:
    parsed = _parse([
        "ORCA-CASSCF",
        "CAS-SCF STATES FOR BLOCK 0 MULT= 1 NROOTS= 2",
        "ROOT 0: E= -100.000000 Eh",
        "ROOT 1: E= -99.000000 Eh",
        "SA-CASSCF TRANSITION ENERGIES",
        "STATE ROOT MULT  DE/a.u.  DE/eV  DE/cm**-1",
        "1: 1 1 1.000000 27.211386 219474.63",
    ])
    root = parsed["state_blocks"][0]["roots"][1]
    transition = parsed["transition_energies"]["states"][0]
    assert root["method_stage"] == transition["method_stage"] == "casscf"
    assert root["method_occurrence"] == transition["method_occurrence"] == 0


def test_reordered_nevpt2_tables_join_root_labels_instead_of_state_ordinals() -> None:
    data = _parse([
        "ORCA-CASSCF",
        "CAS-SCF STATES FOR BLOCK 0 MULT= 2 NROOTS=2",
        "ROOT 0: E= -100.000000 Eh",
        "  0.90 [0]: 210",
        "ROOT 1: E= -99.000000 Eh",
        "  0.80 [1]: 120",
        "NEVPT2 Results",
        "MULT 2, ROOT 1",
        "Total Energy Correction : dE = -0.3",
        "Reference Energy : E0 = -99.0",
        "Total Energy (E0+dE) : E = -99.3",
        "NEVPT2 TOTAL ENERGIES",
        "  0: 1 2 -99.3 EDIAG[0] -99.3",
        "  1: 0 2 -100.2 EDIAG[1] -100.2",
        "",
        "NEVPT2 TRANSITION ENERGIES",
        "LOWEST ROOT (ROOT 0, MULT 2) = -100.2 Eh -2726.581 eV",
        "  1: 1 2 0.9 24.49 197527.17",
        "",
        "NEVPT2 CORRECTION TO THE TRANSITION ENERGY",
        "  0: 1 2 -0.1 -2.72 -21947.46",
        "  1: 0 2 0.0 0.0 0.0",
    ])
    ground, excited = data["nevpt2"]["state_assignments"]
    assert ground["root"] == 0
    assert ground["pt2_total_energy_Eh"] == -100.2
    assert ground["transition_correction_Eh"] == 0.0
    assert excited["root"] == 1
    assert excited["pt2_total_energy_Eh"] == -99.3
    assert excited["transition_correction_Eh"] == -0.1
    assert excited["casscf_root_energy_Eh"] == -99.0
    assert excited["root_total_energy_correction_Eh"] == -0.3
    assert excited["dominant_configuration"]["occupation_string"] == "120"
    assert excited["correspondence"]["pt2_total"]["identity"]["state"] == 0


@pytest.mark.parametrize("second_block", [0, 1])
def test_repeated_root_labels_retain_blocks_and_leave_assignment_ambiguous(second_block: int) -> None:
    data = _parse([
        "ORCA-CASSCF",
        "CAS-SCF STATES FOR BLOCK 0 MULT= 2 NROOTS=1",
        "ROOT 0: E= -100.0 Eh",
        "  0.9 [0]: 210",
        f"CAS-SCF STATES FOR BLOCK {second_block} MULT= 2 NROOTS=1",
        "ROOT 0: E= -99.0 Eh",
        "  0.8 [1]: 120",
        "SA-CASSCF TRANSITION ENERGIES",
        "LOWEST ROOT (ROOT 0, MULT 2) = -100.0 Eh -2721.139 eV",
    ])
    assert len(data["states"]) == 2
    assert [state["block_occurrence"] for state in data["states"]] == [0, 1]
    assignment = data["state_assignments"][0]
    match = assignment["correspondence"]["casscf_root"]
    assert match["status"] == "ambiguous"
    assert match["candidate_count"] == 2
    assert [candidate["block_occurrence"] for candidate in match["candidates"]] == [0, 1]
    assert "casscf_root_energy_Eh" not in assignment
    assert "configurations" not in assignment
    assert "block_index" not in assignment


def test_explicit_block_identity_resolves_only_its_own_root() -> None:
    module = CASSCFModule({})
    lookup = module._root_lookup([
        {"block_index": 0, "block_occurrence": 0, "multiplicity": 2, "roots": [{"root": 0, "energy_Eh": -100.0}]},
        {"block_index": 1, "block_occurrence": 1, "multiplicity": 2, "roots": [{"root": 0, "energy_Eh": -99.0}]},
    ])
    assignments = module._build_assignments(
        {"states": [{"state": 0, "root": 0, "multiplicity": 2, "block_index": 1}]},
        root_lookup=lookup,
    )
    assert assignments[0]["casscf_root_energy_Eh"] == -99.0
    assert assignments[0]["block_occurrence"] == 1
    assert assignments[0]["correspondence"]["casscf_root"]["status"] == "matched"


def test_separate_calculation_occurrences_do_not_share_root_character() -> None:
    data = _parse([
        "ORCA-CASSCF",
        "CAS-SCF STATES FOR BLOCK 0 MULT= 2 NROOTS=1",
        "ROOT 0: E= -100.0 Eh",
        "  0.9 [0]: 210",
        "SA-CASSCF TRANSITION ENERGIES",
        "LOWEST ROOT (ROOT 0, MULT 2) = -100.0 Eh -2721.139 eV",
        "ORCA-CASSCF",
        "CAS-SCF STATES FOR BLOCK 0 MULT= 2 NROOTS=1",
        "ROOT 0: E= -99.0 Eh",
        "  0.8 [1]: 120",
    ])
    assert [block["calculation_occurrence"] for block in data["state_blocks"]] == [0, 1]
    assignment = data["state_assignments"][0]
    assert assignment["casscf_root_energy_Eh"] == -100.0
    assert assignment["dominant_configuration"]["occupation_string"] == "210"


@pytest.mark.parametrize("source", ["total_energies", "state_results", "transition_corrections"])
def test_duplicate_pt2_records_are_not_silently_overwritten(source: str) -> None:
    module = CASSCFModule({})
    records = [
        {"state": 0, "root": 0, "multiplicity": 2, "energy_Eh": -100.0, "total_energy_correction_Eh": -0.1, "delta_energy_Eh": -0.1},
        {"state": 1, "root": 0, "multiplicity": 2, "energy_Eh": -99.0, "total_energy_correction_Eh": -0.2, "delta_energy_Eh": -0.2},
    ]
    assignments = module._build_assignments(
        {"states": [{"state": 0, "root": 0, "multiplicity": 2}]},
        root_lookup={},
        **{source: records},
    )
    correspondence_key = {"total_energies": "pt2_total", "state_results": "pt2_result", "transition_corrections": "transition_correction"}[source]
    assignment = assignments[0]
    assert assignment["correspondence"][correspondence_key]["status"] == "ambiguous"
    assert assignment["correspondence"][correspondence_key]["candidate_count"] == 2
    assert "pt2_total_energy_Eh" not in assignment
    assert "root_total_energy_correction_Eh" not in assignment
    assert "transition_correction_Eh" not in assignment


def test_uncomputed_root_does_not_inherit_correction_from_equal_ordinal() -> None:
    module = CASSCFModule({})
    assignment = module._build_assignments(
        {"states": [{"state": 1, "root": 1, "multiplicity": 2}]},
        root_lookup={},
        total_energies=[{"state": 1, "root": 0, "multiplicity": 2, "energy_Eh": -100.0}],
        transition_corrections=[{"state": 1, "root": 0, "multiplicity": 2, "delta_energy_Eh": -0.1}],
    )[0]
    assert assignment["correspondence"]["pt2_total"]["status"] == "unmatched"
    assert assignment["correspondence"]["transition_correction"]["status"] == "unmatched"
    assert "pt2_total_energy_Eh" not in assignment
    assert "transition_correction_Eh" not in assignment


def test_qd_mixing_does_not_reuse_casscf_character_without_correspondence() -> None:
    data = _parse([
        "ORCA-CASSCF",
        "CAS-SCF STATES FOR BLOCK 0 MULT= 2 NROOTS=1",
        "ROOT 0: E= -100.0 Eh",
        "  0.9 [0]: 210",
        "QD-NEVPT2 Results",
        "MULT 2",
        "ROOT = 0",
        "Total Energy (E0+dE) : E = -100.2",
        "QD-NEVPT2 TOTAL ENERGIES",
        "  0: 0 2 -100.2 EDIAG[0] -100.2",
        "",
        "QD-NEVPT2 TRANSITION ENERGIES",
        "LOWEST ROOT (ROOT 0, MULT 2) = -100.2 Eh -2726.58 eV",
    ])
    assignment = data["nevpt2"]["qd_nevpt2"]["state_assignments"][0]
    assert assignment["pt2_total_energy_Eh"] == -100.2
    assert "configurations" not in assignment
    assert "casscf_root_energy_Eh" not in assignment
    assert assignment["correspondence"]["casscf_root"]["status"] == "unresolved"


@pytest.mark.parametrize(
    ("ending", "expected_status", "expected_converged"),
    [
        ([], "incomplete_output", False),
        (["CASSCF RESULTS"], "not_confirmed", False),
        (["ORCA TERMINATED NORMALLY"], "not_confirmed", False),
        (["THE CAS-SCF GRADIENT HAS CONVERGED", "CASSCF RESULTS"], "converged", True),
        (["The CAS-SCF has NOT converged!"], "not_converged", False),
        (["CAS-SCF DID NOT CONVERGE"], "not_converged", False),
        (["CASSCF FAILED TO CONVERGE"], "not_converged", False),
    ],
)
def test_convergence_status_uses_reported_evidence(ending: list[str], expected_status: str, expected_converged: bool) -> None:
    data = _parse([
        "ORCA-CASSCF",
        "CAS-SCF ITERATIONS",
        "MACRO-ITERATION 1:",
        "E(CAS)= -100.0 Eh DE= -0.1",
        *ending,
    ])
    convergence = data["convergence"]
    assert convergence["status"] == expected_status
    assert convergence["converged"] is expected_converged
    assert convergence["n_macro_iterations"] == 1
    assert convergence["macro_iterations"][0]["phase"] == "optimization"
    assert data["summary"]["convergence_status"] == expected_status
    assert bool(convergence["status_evidence"]) is (expected_status in {"converged", "not_converged"})


def test_no_convergence_history_is_unconfirmed_not_explicit_failure() -> None:
    data = _parse(["ORCA-CASSCF", "CASSCF RESULTS", "Final CASSCF energy : -100.0 Eh -2721.139 eV"])
    assert data["convergence"]["status"] == "not_confirmed"
    assert data["convergence"]["converged"] is False
    assert data["convergence"]["macro_iterations"] == []


def test_explicit_convergence_failure_is_retained_without_iteration_history() -> None:
    data = _parse(["ORCA-CASSCF", "CASSCF DID NOT CONVERGE"])
    assert data["convergence"]["status"] == "not_converged"
    assert data["convergence"]["status_evidence"][0]["source_line"] == 2


def test_later_calculation_does_not_confirm_an_incomplete_iteration_history() -> None:
    data = _parse([
        "ORCA-CASSCF",
        "CAS-SCF ITERATIONS",
        "MACRO-ITERATION 1:",
        "E(CAS)= -100.0 Eh DE= -0.1",
        "ORCA-CASSCF",
        "CAS-SCF ITERATIONS",
        "MACRO-ITERATION 1:",
        "THE CAS-SCF GRADIENT HAS CONVERGED",
        "CASSCF RESULTS",
        "ORCA TERMINATED NORMALLY",
    ])
    assert data["convergence"]["status"] == "incomplete_output"
    assert data["convergence"]["n_macro_iterations"] == 1


def test_empty_transition_table_does_not_consume_next_method_table() -> None:
    data = _parse([
        "ORCA-CASSCF",
        "SA-CASSCF TRANSITION ENERGIES",
        "LOWEST ROOT (ROOT 0, MULT 2) = -100.0 Eh -2721.139 eV",
        "STATE ROOT MULT DE/a.u. DE/eV DE/cm**-1",
        "",
        "NEVPT2 TOTAL ENERGIES",
        "  0: 0 2 -100.2 EDIAG[0] -100.2",
        "",
        "NEVPT2 TRANSITION ENERGIES",
        "  1: 1 2 0.9 24.49 197527.17",
    ])
    assert data["transition_energies"]["states"] == []
    assert len(data["state_assignments"]) == 1


def test_later_method_transition_table_does_not_join_an_earlier_pt2_pass() -> None:
    data = _parse([
        "ORCA-CASSCF",
        "NEVPT2 Results",
        "MULT 2, ROOT 0",
        "Total Energy Correction : dE = -0.1",
        "Total Energy (E0+dE) : E = -100.1",
        "NEVPT2 TOTAL ENERGIES",
        "  0: 0 2 -100.1 EDIAG[0] -100.1",
        "",
        "NEVPT2 Results",
        "MULT 2, ROOT 0",
        "Total Energy Correction : dE = -0.4",
        "Total Energy (E0+dE) : E = -100.4",
        "NEVPT2 TRANSITION ENERGIES",
        "LOWEST ROOT (ROOT 0, MULT 2) = -100.4 Eh -2732.02 eV",
    ])
    nevpt2 = data["nevpt2"]
    assert nevpt2["state_results"][0]["method_occurrence"] == 0
    assert nevpt2["total_energies"][0]["method_occurrence"] == 0
    assignment = nevpt2["state_assignments"][0]
    assert assignment["method_occurrence"] == 1
    assert assignment["correspondence"]["pt2_result"]["status"] == "unmatched"
    assert assignment["correspondence"]["pt2_total"]["status"] == "unmatched"
    assert "pt2_total_energy_Eh" not in assignment
    assert "root_total_energy_correction_Eh" not in assignment


def test_empty_total_table_does_not_consume_later_method_totals() -> None:
    data = _parse([
        "ORCA-CASSCF",
        "NEVPT2 Results",
        "NEVPT2 TOTAL ENERGIES",
        "STATE ROOT MULT Energy/a.u.",
        "NEVPT2 Results",
        "NEVPT2 TOTAL ENERGIES",
        "  0: 0 2 -100.4 EDIAG[0] -100.4",
        "",
        "NEVPT2 TRANSITION ENERGIES",
        "LOWEST ROOT (ROOT 0, MULT 2) = -100.4 Eh -2732.02 eV",
    ])
    assert "total_energies" not in data["nevpt2"]
    assert "pt2_total_energy_Eh" not in data["nevpt2"]["state_assignments"][0]


def test_transition_corrections_do_not_consume_a_later_transition_table() -> None:
    data = _parse([
        "ORCA-CASSCF",
        "NEVPT2 Results",
        "NEVPT2 CORRECTION TO THE TRANSITION ENERGY",
        "  1: 1 2 -0.1 -2.72 -21947.46",
        "NEVPT2 Results",
        "NEVPT2 TRANSITION ENERGIES",
        "  2: 2 2 0.9 24.49 197527.17",
    ])
    corrections = data["nevpt2"]["transition_energy_corrections"]
    assert len(corrections) == 1
    assert corrections[0]["root"] == 1
    assert "transition_correction_Eh" not in data["nevpt2"]["state_assignments"][0]


@pytest.mark.parametrize("scope_key", ["calculation_occurrence", "method_occurrence", "method_stage"])
def test_missing_occurrence_scope_stays_ambiguous(scope_key: str) -> None:
    module = CASSCFModule({})
    row = {"state": 1, "root": 0, "multiplicity": 2, scope_key: "nevpt2" if scope_key == "method_stage" else 0}
    assignment = module._build_assignments(
        {"states": [row]},
        root_lookup={},
        total_energies=[{"state": 1, "root": 0, "multiplicity": 2, "energy_Eh": -100.1}],
    )[0]
    correspondence = assignment["correspondence"]["pt2_total"]
    assert correspondence["status"] == "ambiguous"
    assert correspondence["missing_scope"] == [scope_key]
    assert "pt2_total_energy_Eh" not in assignment


def test_partial_block_candidate_is_not_discarded_in_favor_of_an_exact_candidate() -> None:
    module = CASSCFModule({})
    assignment = module._build_assignments(
        {"states": [{"root": 0, "multiplicity": 2, "block_index": 1}]},
        root_lookup={},
        total_energies=[
            {"root": 0, "multiplicity": 2, "block_index": 1, "energy_Eh": -100.1},
            {"root": 0, "multiplicity": 2, "energy_Eh": -100.2},
        ],
    )[0]
    assert assignment["correspondence"]["pt2_total"]["status"] == "ambiguous"
    assert assignment["correspondence"]["pt2_total"]["candidate_count"] == 2
    assert "pt2_total_energy_Eh" not in assignment


@pytest.mark.parametrize(
    ("status", "legacy_boolean", "markdown_label", "csv_boolean"),
    [
        ("converged", True, "yes", "True"),
        ("not_converged", False, "no", "False"),
        ("not_confirmed", False, "not confirmed", ""),
        ("incomplete_output", False, "incomplete output", ""),
        (None, False, "not confirmed", ""),
        (None, True, "yes", "True"),
    ],
)
def test_report_exports_keep_unknown_convergence_distinct_from_failure(
    tmp_path: Path, status: str | None, legacy_boolean: bool, markdown_label: str, csv_boolean: str,
) -> None:
    from orca_parser.output.csv_writer import write_csvs
    from orca_parser.output.markdown_writer import write_comparison, write_markdown

    casscf = {"summary": {"method_label": "CASSCF", "converged": legacy_boolean}}
    if status is not None:
        casscf["summary"]["convergence_status"] = status
    data = {"source_file": "synthetic.out", "casscf": casscf}
    report_path = write_markdown(data, tmp_path / "report.md")
    comparison_path = write_comparison([data], tmp_path / "comparison.md")
    summary_path = next(path for path in write_csvs(data, tmp_path) if path.name.endswith("casscf_summary.csv"))
    with summary_path.open(encoding="utf-8", newline="") as handle:
        summary = next(csv.DictReader(handle))

    report_rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in report_path.read_text(encoding="utf-8").splitlines() if line.startswith("|")
    ]
    assert ["converged", markdown_label] in report_rows
    casscf_comparison = comparison_path.read_text(encoding="utf-8").split("## CASSCF\n", 1)[1]
    comparison_rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in casscf_comparison.splitlines() if line.startswith("|")
    ]
    assert comparison_rows[2][3] == markdown_label
    assert summary["converged"] == csv_boolean
    assert summary["convergence_status"] == (status or ("converged" if legacy_boolean else "not_confirmed"))
    assert casscf["summary"]["converged"] is legacy_boolean
