import pytest

from orca_parser.modules.geom_opt import GeomOptModule, _kabsch_rmsd


@pytest.mark.parametrize("weights", [[1, 1, 1, 1], [12, 1, 16, 14]])
def test_rmsd_is_invariant_under_rigid_rotation_and_translation(weights):
    reference = [[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]]
    mobile = [[5 - y, 7 + x, 2 + z] for x, y, z in reference]
    assert _kabsch_rmsd(mobile, reference, weights) == pytest.approx(0, abs=1e-12)


def test_alignment_does_not_remove_a_real_deformation():
    reference = [[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]]
    mobile = [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 3]]
    assert _kabsch_rmsd(mobile, reference, [1] * 4) > 0.1


def test_optimization_with_a_long_setup_is_detected():
    lines = ["setup"] * 5001 + [
        "GEOMETRY OPTIMIZATION CYCLE 1",
        "FINAL SINGLE POINT ENERGY -10.0",
    ]
    result = GeomOptModule({}).parse(lines)
    assert result["n_cycles"] == 1
    assert result["final_energy_Eh"] == -10.0
