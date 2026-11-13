"""Physical regression tests for native AO matrices and saved orbital sources.

The small official-export-shaped fixtures contain one normalized s and one p
shell. Their independent closed-form AO values avoid testing the evaluator
against another invocation of its own Gaussian kernels.
"""
import math

import numpy as np
import pytest

from orca_fields import FieldError, generate_field, prepare_wavefunction
from orca_fields.native import native_components
from orca_parser.cube import BOHR_ANGSTROM
from orca_parser.native_wavefunction import parse_native_wavefunction


TOTAL = "Tdens-CAS.mult.2.root.0.p"
SPIN = "Tdens-CAS.mult.2.root.0.r"


def fixture():
    angle = .37
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s, 0., 0.], [s, c, 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])
    total = (rotation * [1.5, .8, .5, .2]) @ rotation.T
    spin = (rotation * [.45, .35, .3, -.1]) @ rotation.T
    raw = {"ORCA Header": {"Version": "6.1.1"}, "Molecule": {
        "BaseName": "native-fixture", "CoordinateUnits": "Bohr", "Origin": [0., 0., 0.],
        "Charge": -1, "Multiplicity": 2, "HFTyp": "CASSCF", "PointGroup": "C1",
        "Atoms": [{"Idx": 0, "ElementLabel": "He", "ElementNumber": 2, "NuclearCharge": 2.,
                   "Coords": [0., 0., 0.], "Basis": [
                       {"Shell": "s", "Exponents": [1.], "Coefficients": [1.]},
                       {"Shell": "p", "Exponents": [1.], "Coefficients": [1.]},
                   ]}],
        "MolecularOrbitals": {"EnergyUnit": "Eh", "OrbitalLabels": ["0He 1s", "0He 1pz", "0He 1px", "0He 1py"],
                              "MOs": [{"MOCoefficients": np.eye(4)[:, i].tolist(), "Occupancy": [2., 1., 0., 0.][i],
                                       "OrbitalEnergy": -.8 + .2 * i} for i in range(4)]},
        "Densities": {TOTAL: total.tolist(), SPIN: spin.tolist()},
    }}
    return raw, total, spin


def parsed(raw=None, *, selected=None, filename="fixture.gbw"):
    data = parse_native_wavefunction(raw or fixture()[0], source_name=filename)
    # Independently specified three-electron physical fixture, as supplied by
    # a matched ORCA output context. Native occupancies are not their own check.
    data["wavefunction_sources"]["sources"][0]["reported_electrons"] = 3
    data["wavefunction_sources"]["sources"][0]["native_wavefunction"]["selected_density_name"] = selected
    return data


def prepare(raw=None, *, selected=None, filename="fixture.gbw"):
    data = parsed(raw, selected=selected, filename=filename)
    return prepare_wavefunction(data, "native-mo-block-1")


def analytic_aos(points):
    points = np.asarray(points)
    radial = (2 / math.pi) ** .75 * np.exp(-np.sum(points * points, axis=1))
    return radial[:, None] * np.column_stack((np.ones(len(points)), 2 * points[:, 2], 2 * points[:, 0], 2 * points[:, 1]))


def test_selected_electron_matrix_retains_off_diagonals_and_is_not_replaced_by_orbital_occupancies():
    raw, total, _ = fixture()
    prepared = prepare(raw, selected=TOTAL)
    points = np.array([[0., 0., 0.], [.2, -.4, .7], [-.5, .1, -.3]])
    ao = analytic_aos(points)
    expected = np.einsum("pi,ij,pj->p", ao, total, ao)
    values = prepared.evaluate_points(points, "electron-density", workers=1)
    np.testing.assert_allclose(values, expected, rtol=3e-14, atol=1e-15)
    occupation_only = np.sum(ao * ao * [2., 1., 0., 0.], axis=1)
    assert not np.allclose(values, occupation_only)
    assert prepared.validation["integrated_electrons_analytic"] == pytest.approx(3., abs=2e-14)
    assert prepared.source["density_context"]["density_name"] == TOTAL
    assert prepared.source["density_context"]["root"] == 0
    assert prepared.validation["density_matrix_validation"]["matrices_rescaled_or_clipped"] is False
    assert "spin-density" not in prepared.summary()["supported_kinds"]


def test_selected_spin_matrix_preserves_negative_local_values_and_exact_state_trace():
    raw, _, spin = fixture()
    prepared = prepare(raw, selected=SPIN)
    points = np.array([[0., 0., 0.], [.2, -.4, .7], [0., 2., 0.]])
    ao = analytic_aos(points)
    values = prepared.evaluate_points(points, "spin-density", workers=2)
    np.testing.assert_allclose(values, np.einsum("pi,ij,pj->p", ao, spin, ao), rtol=4e-14, atol=1e-15)
    assert values[0] > 0 and values[-1] < 0
    check = prepared.validation["density_matrix_validation"]
    assert check["analytic_trace"] == pytest.approx(1., abs=2e-14)
    assert check["expected_trace"] == 1
    for spin_name in ["alpha", "beta"]:
        low, high = check[f"{spin_name}_occupation_range"]
        assert 0 <= low <= high <= 1
    assert "electron-density" not in prepared.summary()["supported_kinds"]


def test_nonorthogonal_ao_matrix_preserves_the_original_quadratic_form_and_trace():
    overlap = np.array([[1., .37], [.37, 1.]])
    # S^(-1/2) comes from its independent spectral definition, avoiding the
    # implementation's Cholesky construction when making the test matrix.
    eigenvalues, eigenvectors = np.linalg.eigh(overlap)
    inverse_root = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
    orthogonal_density = np.array([[1.4, .2], [.2, .6]])
    ao_density = inverse_root @ orthogonal_density @ inverse_root
    record = {"status": "native_data_consistent", "selected_density_name": "scfp", "densities": {
        "scfp": {"status": "available", "basis": "ao", "kind": "electron-density", "matrix": ao_density}
    }}
    components, validation, _ = native_components(record, [], overlap, 2.)
    coefficients, weights = components["electron-density"][0]
    np.testing.assert_allclose((coefficients * weights) @ coefficients.T, ao_density, rtol=2e-14, atol=2e-14)
    np.testing.assert_allclose(coefficients.T @ overlap @ coefficients, np.eye(2), rtol=2e-14, atol=2e-14)
    ao_at_points = np.array([[.4, -.2], [1.1, .8], [-.7, .3]])
    np.testing.assert_allclose(np.sum((ao_at_points @ coefficients) ** 2 * weights, axis=1),
                               np.einsum("pi,ij,pj->p", ao_at_points, ao_density, ao_at_points), rtol=2e-14)
    assert validation["density_matrix_validation"]["analytic_trace"] == pytest.approx(2., abs=2e-14)


def test_saved_natural_occupations_produce_total_density_without_inferred_spin():
    raw, _, _ = fixture()
    occupations = np.array([1.4, .8, .6, .2])
    for item, occupation in zip(raw["Molecule"]["MolecularOrbitals"]["MOs"], occupations):
        item["Occupancy"] = float(occupation)
    prepared = prepare(raw, filename="fixture.mult.2.iroot.3.QD-NEVPT2.natorbs")
    points = np.array([[.1, .3, -.5], [.3, .7, .2]])
    np.testing.assert_allclose(prepared.evaluate_points(points, "electron-density"), np.sum(analytic_aos(points) ** 2 * occupations, axis=1), rtol=3e-14)
    assert set(prepared.summary()["supported_kinds"]) == {"orbital", "electron-density"}
    with pytest.raises(FieldError): prepared.evaluate_points(points, "spin-density")
    assert prepared.field_validation("electron-density")["expected_integral"] == 3.
    context = prepared.source["density_context"]
    assert context["method"] == "QD-NEVPT2", "the saved natural-orbital method must not be relabelled as the GBW header's CASSCF reference"
    assert context["scope"] == "state_specific"
    assert context["root"] == 3 and context["multiplicity"] == 2 and context["root_token"] == "iroot"


def test_generic_saved_casscf_orbitals_do_not_identify_a_correlated_density():
    prepared = prepare()
    assert prepared.summary()["supported_kinds"] == ["orbital"]
    for kind in ["electron-density", "spin-density"]:
        with pytest.raises(FieldError): prepared.evaluate_points([[0., 0., 0.]], kind)
    assert prepared.evaluate_points([[0., 0., 0.]], "orbital", orbital_index=0)[0] == pytest.approx((2 / math.pi) ** .75)


@pytest.mark.parametrize("kind,name", [("electron-density", TOTAL), ("spin-density", SPIN)])
def test_selected_matrix_trace_must_match_its_own_electron_or_state_population(kind, name):
    raw, _, _ = fixture()
    raw["Molecule"]["Densities"][name][0][0] += .05
    with pytest.raises(FieldError, match="trace.*disagrees"):
        prepare(raw, selected=name)


@pytest.mark.parametrize("values", [[2.1, .6, .2, .1], [1.6, 1.3, .2, -.1]])
def test_total_density_with_correct_trace_but_unphysical_natural_occupations_is_rejected(values):
    raw, _, _ = fixture()
    raw["Molecule"]["Densities"][TOTAL] = np.diag(values).tolist()
    with pytest.raises(FieldError, match="occupation bounds"):
        prepare(raw, selected=TOTAL)


@pytest.mark.parametrize("prefix", ["", "fixture."])
def test_generic_spin_uses_the_matching_total_density_for_pauli_bounds(prefix):
    raw, _, _ = fixture()
    total_name, spin_name = prefix + "scfp", prefix + "scfr"
    # Tr(S)=1 is plausible, and every spin eigenvalue is in [-1,1], but
    # (P+S)/2 has a 1.1 occupation. Only the matched total reveals the violation.
    raw["Molecule"]["Densities"] = {
        total_name: np.diag([2., 1., 0., 0.]).tolist(),
        spin_name: np.diag([.2, .8, 0., 0.]).tolist(),
    }
    with pytest.raises(FieldError, match="alpha/beta.*occupation bounds"):
        prepare(raw, selected=spin_name)


def test_spin_without_total_companion_still_has_its_own_spectral_bound():
    raw, _, _ = fixture()
    raw["Molecule"]["Densities"] = {SPIN: np.diag([1.2, -.2, 0., 0.]).tolist()}
    with pytest.raises(FieldError, match="occupation bounds|spin.*bounds"):
        prepare(raw, selected=SPIN)


def test_generic_spin_without_independent_state_identity_does_not_invent_an_expected_trace():
    raw, _, spin = fixture()
    raw["Molecule"]["Densities"] = {"fixture.scfr": spin.tolist()}
    prepared = prepare(raw, selected="fixture.scfr")
    field = generate_field(prepared, kind="spin-density", shape=(4, 4, 4), workers=1)
    check = field.source["field_validation"]
    assert check["analytic_integral"] == pytest.approx(1.)
    assert check["expected_integral"] is None and check["absolute_error"] is None
    assert field.source["density_context"]["scope"] == "saved_default"
    assert field.source["density_context"]["method"] is None


def test_small_signed_eigenvalues_are_retained_without_clipping_or_renormalization():
    raw, _, _ = fixture()
    original = np.diag([1., 1e-12, -1e-12, 0.])
    raw["Molecule"]["Densities"] = {SPIN: original.tolist()}
    prepared = prepare(raw, selected=SPIN)
    coefficients, weights = prepared.density_components["spin-density"][0]
    assert len(weights) == 4
    assert np.any(weights < 0) and np.any((weights > 0) & (weights < 1e-11))
    np.testing.assert_allclose((coefficients * weights) @ coefficients.T, original, rtol=1e-14, atol=1e-26)
    assert prepared.validation["density_matrix_validation"]["matrices_rescaled_or_clipped"] is False


@pytest.mark.parametrize("damage", ["asymmetric", "incomplete", "complex", "nonfinite", "wrong_basis", "unavailable"])
def test_invalid_selected_native_density_cannot_fall_back_to_saved_orbital_occupations(damage):
    data = parsed(selected=TOTAL)
    density = data["wavefunction_sources"]["sources"][0]["native_wavefunction"]["densities"][TOTAL]
    if damage == "asymmetric": density["matrix"][0][1] += 1e-3
    elif damage == "incomplete": density["matrix"] = [[3.]]
    elif damage == "complex": density["matrix"] = np.asarray(density["matrix"], dtype=complex)
    elif damage == "nonfinite": density["matrix"][0][0] = float("nan")
    elif damage == "wrong_basis": density["basis"] = "mo"
    else: density["status"] = "unsupported"
    with pytest.raises(FieldError): prepare_wavefunction(data, "native-mo-block-1")


def test_missing_exact_density_does_not_substitute_another_root():
    data = parsed(selected="Tdens-CAS.mult.2.root.99.p")
    with pytest.raises(FieldError, match="exact selected"):
        prepare_wavefunction(data, "native-mo-block-1")


def test_inconsistent_saved_natural_occupations_preserve_orbitals_but_block_density():
    data = parsed(filename="sample.mult.2.iroot.0.QD-NEVPT2.natorbs")
    data["molecular_orbitals"]["blocks"][0]["channels"][0]["occupations"][-1] = .2
    data["wavefunction_sources"]["sources"][0]["reported_electrons"] = 3
    prepared = prepare_wavefunction(data, "native-mo-block-1")
    assert prepared.summary()["supported_kinds"] == ["orbital"]
    orbital = generate_field(prepared, kind="orbital", channel="native-mo-block-1-channel-1", orbital_index=0, shape=(4,4,4))
    assert np.isfinite(orbital.values).all()
    with pytest.raises(FieldError, match="Saved orbital occupations sum to 3.2"):
        generate_field(prepared, kind="electron-density", shape=(4,4,4))


def test_saved_occupation_density_requires_an_independent_electron_count():
    data = parsed(filename="fixture.natorbs")
    data["wavefunction_sources"]["sources"][0]["reported_electrons"] = None
    prepared = prepare_wavefunction(data, "native-mo-block-1")
    assert prepared.summary()["supported_kinds"] == ["orbital"]
    with pytest.raises(FieldError, match="independent electron count is unknown"):
        generate_field(prepared, kind="electron-density", shape=(4,4,4))


def test_exact_saved_matrix_does_not_inherit_inconsistent_natural_occupations():
    data = parsed(selected=TOTAL)
    data["molecular_orbitals"]["blocks"][0]["channels"][0]["occupations"][-1] = .2
    data["wavefunction_sources"]["sources"][0]["reported_electrons"] = 3
    prepared = prepare_wavefunction(data, "native-mo-block-1")
    assert prepared.field_validation("electron-density")["analytic_integral"] == pytest.approx(3)


@pytest.mark.parametrize(("units", "coordinate_scale"), [("Bohrs", 1.), ("Angstroms", BOHR_ANGSTROM)])
def test_saved_volume_exports_native_source_and_complete_selected_matrix_validation(units, coordinate_scale):
    msgpack = pytest.importorskip("msgpack")
    raw, density, _ = fixture()
    center = np.array([1., -2., .5])
    raw["Molecule"]["CoordinateUnits"] = units
    raw["Molecule"]["Atoms"][0]["Coords"] = (center * coordinate_scale).tolist()
    prepared = prepare(msgpack.packb(raw), selected=TOTAL)
    field = generate_field(prepared, kind="electron-density", shape=(6, 5, 4), workers=2)
    indices = np.indices(field.values.shape).reshape(3, -1).T
    points = (field.origin + indices @ field.axes) / BOHR_ANGSTROM
    ao = analytic_aos(points - center)
    expected = np.einsum("pi,ij,pj->p", ao, density, ao).reshape(field.values.shape)
    np.testing.assert_allclose(field.values, expected, rtol=3e-14, atol=1e-15)
    assert field.atoms[0][2:] == pytest.approx(center * BOHR_ANGSTROM)
    assert field.source["route"] == "internal-saved-wavefunction"
    assert field.source["density_context"]["density_name"] == TOTAL
    assert field.source["field_validation"]["expected_integral"] == 3
    assert field.source["storage_precision"] == "float64"
    assert field.source["validation"]["density_matrix_validation"]["matrices_rescaled_or_clipped"] is False
    assert all("rounded printed" not in warning for warning in field.warnings)
