"""Independent full-quadratic CAS checks on analytical orthonormal orbitals."""
import numpy as np
import pytest

from orca_fields import FieldError, generate_field, prepare_wavefunction
from orca_workbench.wavefunction_api import wavefunction_choices
from test_internal_fields import wavefunction


def cas_wavefunction():
    data = wavefunction(momenta=(0, 1))
    mo = data["molecular_orbitals"]["blocks"][0]
    mo.update(resolved_reference_type="CASSCF", spin_layout="multiconfigurational")
    mo["channels"][0]["occupations"] = [2., 1.2, .8, 0.]
    source = data["wavefunction_sources"]["sources"][0]
    source["reported_electrons"] = 4
    source["casscf_density"] = {
        "status": "matched", "method": "CASSCF", "scope": "state_averaged",
        "orbital_basis": "printed_casscf_mos", "channel_id": "restricted",
        "inactive_mo_indices": [0], "active_mo_indices": [1, 2],
        "electron_matrix": [[1.2, .15], [.15, .8]], "electron_trace": 2,
        "spin_matrix": [[.6, .12], [.12, .4]], "spin_trace": 1,
        "convention": "alpha_minus_beta", "spin_projection": "maximum_ms_ensemble",
        "states": [{"block": 0, "root": 0, "multiplicity": 3, "weight": .5},
                   {"block": 1, "root": 0, "multiplicity": 1, "weight": .5}],
        "source_lines": {"electron_matrix": 20, "spin_matrix": 25, "mo_block": 30},
        "printed_precision": {k: {"decimal_places": [6], "exponent_range": [0, 0]}
                              for k in ("electron_matrix", "spin_matrix")},
    }
    return data


def test_cas_full_matrices_equal_direct_quadratic_and_original_orbitals_survive():
    prepared = prepare_wavefunction(cas_wavefunction(), "mo-1")
    points = np.array([[.2, .3, .4], [-.7, .2, .4], [.1, -.3, -.5]])
    # Independent normalized s, pz, px orbitals; does not use factorized MOs.
    s = (2 / np.pi) ** .75 * np.exp(-np.sum(points**2, axis=1))
    pz, px = 2 * points[:, 2] * s, 2 * points[:, 0] * s
    expected_electron = 2*s*s + 1.2*pz*pz + .8*px*px + .3*pz*px
    expected_spin = .6*pz*pz + .4*px*px + .24*pz*px
    np.testing.assert_allclose(prepared.evaluate_points(points, "electron-density"), expected_electron, atol=2e-15)
    np.testing.assert_allclose(prepared.evaluate_points(points, "spin-density"), expected_spin, atol=2e-15)
    np.testing.assert_allclose(prepared.evaluate_points(points, "orbital", orbital_index=1), pz, atol=2e-15)
    assert prepared.field_validation("electron-density")["analytic_integral"] == pytest.approx(4)
    assert prepared.field_validation("spin-density")["analytic_integral"] == pytest.approx(1)
    assert prepared.source["density_context"]["scope"] == "state_averaged"
    assert "2 states" in prepared.summary()["density_scope"]


def test_cas_spin_signed_eigenvalues_preserved_and_parallel_reproducible():
    data = cas_wavefunction()
    record = data["wavefunction_sources"]["sources"][0]["casscf_density"]
    record.update(electron_matrix=[[1., 0.], [0., 1.]], spin_matrix=[[.7, .1], [.1, -.2]], spin_trace=.5)
    record["states"][0]["weight"], record["states"][1]["weight"] = .25, .75
    data["molecular_orbitals"]["blocks"][0]["channels"][0]["occupations"] = [2., 1., 1., 0.]
    prepared = prepare_wavefunction(data, "mo-1")
    assert prepared.density_components["spin-density"][0][1].min() < 0
    one = generate_field(prepared, kind="spin-density", shape=(12, 13, 14), workers=1, batch_points=37)
    four = generate_field(prepared, kind="spin-density", shape=(12, 13, 14), workers=4, batch_points=61)
    np.testing.assert_allclose(one.values, four.values, atol=1e-16)
    assert one.values.min() < 0
    assert "CASSCF CAS(2,2)" in one.label
    assert one.source["density_context"]["scope"] == "state_averaged"
    assert any("not an individual CAS root" in item for item in one.warnings)


@pytest.mark.parametrize("key,value,match", [
    ("status", "ambiguous", "matched"), ("channel_id", "wrong", "exact printed"),
    ("electron_matrix", [[1.2, .1], [.2, .8]], "asymmetric"),
    ("electron_matrix", [[2.2, 0], [0, -.2]], "zero and two"),
    ("electron_trace", 3, "trace"), ("spin_trace", 2, "spin trace"),
    ("spin_matrix", [[2, .1], [.1, -1]], "physical"),
    ("spin_matrix", [[.5, 0], [0, .4]], "spin trace"),
    ("spin_matrix", [[.6, .1]], "complete"),
    ("spin_projection", None, "convention"), ("convention", "beta_minus_alpha", "convention"),
    ("active_mo_indices", [1, 1], "unique"), ("inactive_mo_indices", [1], "overlap"),
    ("scope", "state_specific", "ensemble"), ("orbital_basis", "unknown", "matched"),
    ("states", [], "identity"), ("printed_precision", {}, "precision"),
])
def test_inconsistent_cas_records_rejected_without_repair(key, value, match):
    data = cas_wavefunction()
    data["wavefunction_sources"]["sources"][0]["casscf_density"][key] = value
    with pytest.raises(FieldError, match=match):
        prepare_wavefunction(data, "mo-1")


def test_cas_missing_spin_matrix_does_not_infer_spin_from_natural_occupations():
    data = cas_wavefunction()
    data["wavefunction_sources"]["sources"][0]["casscf_density"]["spin_matrix"] = None
    prepared = prepare_wavefunction(data, "mo-1")
    assert "spin-density" not in prepared.summary()["supported_kinds"]
    assert "electron-density" in prepared.summary()["supported_kinds"]
    with pytest.raises(FieldError):
        prepared.evaluate_points([[0, 0, 0]], "spin-density")


def test_zero_weight_roots_do_not_change_state_specific_identity():
    data = cas_wavefunction()
    record = data["wavefunction_sources"]["sources"][0]["casscf_density"]
    record.update(scope="state_specific", spin_projection="maximum_ms", spin_matrix=None)
    record["states"][0]["weight"], record["states"][1]["weight"] = 0., 1.
    prepared = prepare_wavefunction(data, "mo-1")
    assert prepared.source["density_context"]["label"].endswith("root 0 · multiplicity 1")
    assert wavefunction_choices(data, "job-cas")["sources"][0]["density_context"]["label"].endswith("root 0 · multiplicity 1")


def test_cas_analytic_trace_contracts_offdiagonal_overlap():
    from orca_fields.casscf import casscf_components
    data = cas_wavefunction()
    prepared = prepare_wavefunction(data, "mo-1")
    gram = np.eye(4)
    gram[1, 2] = gram[2, 1] = .0001
    record = data["wavefunction_sources"]["sources"][0]["casscf_density"]
    _, validation, _ = casscf_components(record, prepared.channels[0], gram, 4)
    assert validation["integrated_electrons_analytic"] == pytest.approx(4 + 2*.15*.0001, abs=1e-14)
    assert validation["integrated_spin_electrons_analytic"] == pytest.approx(1 + 2*.12*.0001, abs=1e-14)


def test_cas_api_identifies_ensemble_without_serializing_matrix_arrays():
    data = cas_wavefunction()
    result = wavefunction_choices(data, "job-cas")["sources"][0]
    assert set(result["available_kinds"]) == {"orbital", "electron-density", "spin-density"}
    assert result["density_context"]["label"] == "CASSCF CAS(2,2) · state average · 2 states"
    assert "electron_matrix" not in repr(result)
    assert "spin_matrix" not in repr(result)
    data["wavefunction_sources"]["sources"][0]["casscf_density"]["spin_matrix"] = None
    assert "spin-density" not in wavefunction_choices(data, "job-cas")["sources"][0]["available_kinds"]
    data["wavefunction_sources"]["sources"][0]["casscf_density"]["status"] = "ambiguous"
    assert wavefunction_choices(data, "job-cas")["sources"][0]["status"] == "unavailable"
