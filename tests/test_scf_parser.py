from __future__ import annotations

from pathlib import Path

import pytest

from orca_parser import ORCAParser


REPO_ROOT = Path(__file__).resolve().parents[1]
TDDFT_SAMPLE = REPO_ROOT / "sample_outs" / "Diox" / "TDDFT" / "RDB_vinyl_a_TDDFT_Diox.out"
OPT_SAMPLE = REPO_ROOT / "sample_outs" / "OPT" / "F3CNO.out"
CCSDT_SAMPLE = REPO_ROOT / "sample_outs" / "CCSDT" / "F3CNO.out"


def _require_sample(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"sample output not available: {path}")
    return path


def test_scf_parser_preserves_final_diis_soscf_trace_and_convergence_metrics() -> None:
    data = ORCAParser(_require_sample(TDDFT_SAMPLE)).parse(sections=["scf"])
    scf = data["scf"]

    assert scf["scf_cycles"] == 11
    assert len(scf["scf_iteration_blocks"]) == 1
    assert len(scf["scf_iterations"]) == 11
    assert scf["scf_algorithm_summary"]["algorithms"] == ["DIIS", "SOSCF"]
    assert scf["scf_algorithm_summary"]["convergence_signal"] == "Energy Check signals convergence"

    first = scf["scf_iterations"][0]
    final = scf["scf_iterations"][-1]
    assert first["algorithm"] == "DIIS"
    assert first["diis_error"] == pytest.approx(0.181)
    assert first["damping"] == pytest.approx(0.7)
    assert final["algorithm"] == "SOSCF"
    assert final["max_orbital_gradient"] == pytest.approx(3.10e-05)
    assert final["delta_Eh"] == pytest.approx(-5.67e-07)

    convergence = scf["scf_convergence"]
    assert convergence["last_energy_change"] == pytest.approx(5.6708e-07)
    assert convergence["last_max_density_change"] == pytest.approx(2.3197e-04)
    assert convergence["last_rms_density_change"] == pytest.approx(1.3243e-05)
    assert convergence["last_diis_error"] == pytest.approx(2.4456e-03)
    assert convergence["last_orbital_rotation"] == pytest.approx(1.3072e-04)
    assert scf["scf_tolerances"]["energy_change_Eh"] == pytest.approx(1e-6)


def test_scf_parser_keeps_multiple_optimization_blocks_but_selects_final_trace() -> None:
    data = ORCAParser(_require_sample(OPT_SAMPLE)).parse(sections=["scf"])
    scf = data["scf"]

    assert len(scf["scf_iteration_blocks"]) == 6
    assert scf["scf_algorithm_summary"]["final_block_index"] == 6
    assert scf["scf_algorithm_summary"]["final_iteration"] == 8
    assert scf["scf_algorithm_summary"]["convergence_signal"] == "Gradient check signals convergence"
    assert len(scf["scf_iterations"]) == 8
    assert scf["scf_cycles"] == 8
    assert scf["scf_iterations"][-1]["energy_Eh"] == pytest.approx(-467.6413895102972)
    assert scf["scf_convergence"]["orbital_gradient_tolerance"] == pytest.approx(1e-5)


def test_scf_parser_does_not_capture_unrelated_numeric_rows_before_cc_scf_table() -> None:
    data = ORCAParser(_require_sample(CCSDT_SAMPLE)).parse(sections=["scf"])
    scf = data["scf"]

    assert len(scf["scf_iteration_blocks"]) == 1
    assert len(scf["scf_iterations"]) == 3
    assert [row["iteration"] for row in scf["scf_iterations"]] == [1, 2, 3]
    assert scf["scf_iterations"][0]["energy_Eh"] == pytest.approx(-465.61671355031433)
