"""Analytical, convention, failure, and bounded-execution tests of internal fields."""
from copy import deepcopy
import math

import numpy as np
import pytest

from orca_fields import FieldCancelled, FieldError, generate_field, prepare_wavefunction
from orca_parser.cube import BOHR_ANGSTROM


def wavefunction(reference="RHF", momenta=(0,), *, centers=((0., 0., 0.),), alpha=1.0):
    """Structured Parser data; these tests do not implement a second text parser."""
    layout = "unrestricted" if reference in {"UHF", "UKS"} else "restricted_open_shell" if reference in {"ROHF", "ROKS"} else "restricted_closed_shell"
    atoms = [{"index": i, "element": "He", "atomic_number": 2, "nuclear_charge": 2., "x": xyz[0], "y": xyz[1], "z": xyz[2]} for i, xyz in enumerate(centers)]
    shells = [{"status": "complete", "angular_momenta": [l], "primitive_count_expected": 1,
               "primitives": [{"exponent": alpha, "coefficients": [1.0]}]} for l in momenta]
    rows = []
    for atom in atoms:
        counts = {}
        for l in momenta:
            counts[l] = counts.get(l, 0) + 1
            labels = [""] if l == 0 else ["z", "x", "y"] if l == 1 else ["z2", "xz", "yz", "x2y2", "xy"] if l == 2 else ["0"] + [f"{sign}{m}" for m in range(1, l + 1) for sign in ("+", "-")]
            rows.extend({"atom_index": atom["index"], "symbol": "He", "label": f"{counts[l]}{'spdfgh'[l]}{part}"} for part in labels)
    n = len(rows)
    spins = ["alpha", "beta"] if layout == "unrestricted" else ["restricted"]
    channels = [{"id": spin, "spin": spin, "status": "complete", "ao_rows": deepcopy(rows),
                 "mo_indices": list(range(n)), "coefficients": np.eye(n).tolist(),
                 "occupations": [1. if layout != "restricted_closed_shell" else 2.] + [0.] * (n - 1),
                 "printed_precision": {"coefficients": {"decimal_places": [9], "exponent_range": [0, 0]}}} for spin in spins]
    electrons = sum(sum(c["occupations"]) for c in channels)
    return {"molecular_orbitals": {"blocks": [{"id": "mo-1", "status": "complete", "resolved_reference_type": reference,
              "spin_layout": layout, "channels": channels}]},
            "basis_definitions": {"blocks": [{"block_index": 0, "status": "complete",
              "definitions": [{"definition_index": 0, "status": "complete", "shells": shells}],
              "atom_definitions": [{"atom_index": a["index"], "element": "He", "status": "resolved", "definition_index": 0} for a in atoms]}]},
            "wavefunction_sources": {"sources": [{"mo_block_id": "mo-1", "status": "printed_data_consistent",
              "basis_block_index": 0, "expected_ao_count": n, "reported_electrons": electrons,
              "geometry": {"status": "available", "units": "bohr", "atoms": atoms}}]}}


@pytest.mark.parametrize("reference", ["RHF", "RKS", "UHF", "UKS", "ROHF", "ROKS"])
def test_all_reference_types_preserved_and_total_uses_actual_occupations(reference):
    prepared = prepare_wavefunction(wavefunction(reference), "mo-1")
    assert prepared.summary()["reference_type"] == reference
    expected_electrons = 1 if reference in {"ROHF", "ROKS"} else 2
    values = prepared.evaluate_points([[0., 0., 0.], [0., 0., 1.]], "electron-density")
    assert values == pytest.approx(expected_electrons * (2 / math.pi) ** 1.5 * np.exp(-2 * np.array([0., 1.])))
    assert prepared.validation["integrated_electrons_analytic"] == pytest.approx(expected_electrons)


def test_all_spherical_shells_orthonormal_on_same_center():
    prepared = prepare_wavefunction(wavefunction(momenta=(0, 1, 2, 3, 4)), "mo-1")
    assert prepared.n_ao == 25
    np.testing.assert_allclose(prepared.overlap, np.eye(25), atol=2e-15)
    assert prepared.memory_bytes > prepared.overlap.nbytes


def test_relativistic_orbitals_never_claim_property_picture_change():
    data = wavefunction("UHF")
    data["wavefunction_sources"]["sources"][0]["reported_relativistic_method"] = "X2C"
    prepared = prepare_wavefunction(data, "mo-1")
    field = generate_field(prepared, kind="spin-density", shape=(8, 8, 8))
    assert "X2C orbital representation" in field.label
    assert field.source["relativistic_property_picture_change"] == "not_applied"
    assert any("not a validated fully transformed" in warning for warning in field.warnings)


def test_all_angular_polynomials_by_independent_gauss_hermite_quadrature():
    from orca_fields.kernels import evaluate_aos, overlap_shell_rows
    prepared = prepare_wavefunction(wavefunction(momenta=(0, 1, 2, 3, 4)), "mo-1")
    nodes, weights = np.polynomial.hermite.hermgauss(7)
    indices = np.array(np.meshgrid(nodes, nodes, nodes, indexing="ij")).reshape(3, -1).T
    quadrature_weights = np.einsum("i,j,k->ijk", weights, weights, weights).ravel() / 2**1.5
    points = indices / math.sqrt(2)
    values = evaluate_aos(points, prepared.centers, prepared.primitive_starts, prepared.exponents,
                          prepared.radial, prepared.ao_starts, prepared.term_counts, prepared.powers, prepared.factors)
    weighted = quadrature_weights * np.exp(2*np.sum(points**2, axis=1))
    np.testing.assert_allclose(values.T @ (weighted[:,None]*values), np.eye(25), atol=3e-14)
    # Separate s/d/g and p/f centers. For every shell pair the product theorem
    # gives the Gaussian quadrature center; no overlap recurrence is reused.
    prepared.centers[1] = [.3, -.4, .2]
    prepared.centers[3] = [.3, -.4, .2]
    prepared.overlap.fill(0)
    overlap_shell_rows(0,5,prepared.centers,prepared.angular,prepared.primitive_starts,prepared.exponents,
                       prepared.radial,prepared.ao_starts,prepared.term_counts,prepared.powers,prepared.factors,prepared.overlap)
    for a in range(5):
        for b in range(a+1):
            center = (prepared.centers[a]+prepared.centers[b])/2
            pts = points + center
            ao = evaluate_aos(pts,prepared.centers,prepared.primitive_starts,prepared.exponents,
                             prepared.radial,prepared.ao_starts,prepared.term_counts,prepared.powers,prepared.factors)
            sa = slice(prepared.ao_starts[a],prepared.ao_starts[a+1])
            sb = slice(prepared.ao_starts[b],prepared.ao_starts[b+1])
            numerical = ao[:,sa].T @ (weighted[:,None]*ao[:,sb])
            np.testing.assert_allclose(numerical,prepared.overlap[sa,sb],atol=5e-14)


def test_primitive_and_contraction_normalization_independent():
    data = wavefunction()
    shell = data["basis_definitions"]["blocks"][0]["definitions"][0]["shells"][0]
    shell.update(primitive_count_expected=2, primitives=[{"exponent": 2., "coefficients": [.3]}, {"exponent": .5, "coefficients": [.7]}])
    prepared = prepare_wavefunction(data, "mo-1")
    norm = math.sqrt(.3**2 + .7**2 + 2*.3*.7*(2*math.sqrt(2*.5)/(2+.5))**1.5)
    expected = (.3*(4/math.pi)**.75 + .7*(1/math.pi)**.75)/norm
    assert prepared.evaluate_points([[0, 0, 0]], "orbital", orbital_index=0)[0] == pytest.approx(expected)


def test_displaced_gaussian_overlap_and_symmetric_molecular_orbitals():
    data = wavefunction(centers=((-.4, .3, .1), (.8, -.2, .7)))
    distance2 = 1.2**2 + .5**2 + .6**2
    overlap = math.exp(-distance2 / 2)
    ca = 1/math.sqrt(2*(1+overlap))
    cb = 1/math.sqrt(2*(1-overlap))
    data["molecular_orbitals"]["blocks"][0]["channels"][0]["coefficients"] = [[ca, cb], [ca, -cb]]
    prepared = prepare_wavefunction(data, "mo-1")
    assert prepared.overlap[0, 1] == pytest.approx(overlap)
    points = np.array([[.1, -.3, .9], [.7, .4, -.2]])
    atomic = (2/math.pi)**.75*np.exp(-np.sum((points[:,None,:]-np.array([[-.4,.3,.1],[.8,-.2,.7]]))**2, axis=2))
    expected = ca * atomic.sum(axis=1)
    assert prepared.evaluate_points(points, "orbital", orbital_index=0) == pytest.approx(expected)


def test_orca_p_order_and_negative_f_g_component_phases():
    prepared = prepare_wavefunction(wavefunction(momenta=(1, 3, 4)), "mo-1")
    # Positive x axis: pz=0, px>0, py=0; f+3 and g+4 are negative.
    point = [[1., 0., 0.]]
    values = [prepared.evaluate_points(point, "orbital", orbital_index=i)[0] for i in range(19)]
    assert values[0] == 0 and values[1] > 0 and values[2] == 0
    assert values[3+5] < 0 and values[3+7+7] < 0
    # Off-axis g+3 follows ORCA's negative x(x²−3y²)z convention.
    assert prepared.evaluate_points([[1., .1, .2]], "orbital", orbital_index=3+7+5)[0] < 0


def test_fractional_occupations_and_explicit_unrestricted_spin_difference():
    data = wavefunction("UKS", momenta=(0, 1))
    channels = data["molecular_orbitals"]["blocks"][0]["channels"]
    channels[0]["occupations"] = [.75, .25, 0., 0.]
    channels[1]["occupations"] = [.25, .75, 0., 0.]
    prepared = prepare_wavefunction(data, "mo-1")
    point = [[.2, -.3, .5]]
    s = prepared.evaluate_points(point, "orbital", "alpha", 0)[0]
    pz = prepared.evaluate_points(point, "orbital", "alpha", 1)[0]
    assert prepared.evaluate_points(point, "electron-density")[0] == pytest.approx(s*s+pz*pz)
    assert prepared.evaluate_points(point, "spin-density")[0] == pytest.approx(.5*s*s-.5*pz*pz)
    with pytest.raises(FieldError, match="explicit alpha or beta"):
        prepared.evaluate_points(point, "orbital", orbital_index=0)


def test_open_shell_spin_not_guessed_and_closed_shell_zero():
    open_shell = prepare_wavefunction(wavefunction("ROHF"), "mo-1")
    with pytest.raises(FieldError, match="spin-occupation"):
        generate_field(open_shell, kind="spin-density", shape=(8,8,8))
    closed_shell = prepare_wavefunction(wavefunction("RKS"), "mo-1")
    field = generate_field(closed_shell, kind="spin-density", shape=(8,8,8))
    assert np.count_nonzero(field.values) == 0


def test_exact_skew_left_handed_grid_and_bohr_units():
    prepared = prepare_wavefunction(wavefunction(), "mo-1")
    origin = np.array([-.2, .1, .3])
    axes = np.array([[.1, .02, 0], [.0, -.1, .03], [.02, 0, .1]])
    field = generate_field(prepared, kind="electron-density", shape=(3,4,5), origin_angstrom=origin, axes_angstrom=axes)
    points = np.array([origin + i*axes[0] + j*axes[1] + k*axes[2] for i in range(3) for j in range(4) for k in range(5)]) / BOHR_ANGSTROM
    expected = 2*(2/math.pi)**1.5*np.exp(-2*np.sum(points**2, axis=1))
    assert field.values.ravel() == pytest.approx(expected, rel=1e-6)
    assert field.units == "e/bohr^3"
    assert field.source["gpu_generation"] is False


def test_parallel_batches_match_serial_and_report_progress():
    prepared = prepare_wavefunction(wavefunction(momenta=(0, 1, 2)), "mo-1")
    progress = []
    one = generate_field(prepared, kind="electron-density", shape=(12,13,14), workers=1, batch_points=73)
    four = generate_field(prepared, kind="electron-density", shape=(12,13,14), workers=4, batch_points=61,
                          progress=lambda fraction,message:progress.append(fraction))
    np.testing.assert_array_equal(one.values, four.values)
    assert progress[-1] == 1 and progress == sorted(progress)


def test_actual_cancellation_between_batches_returns_no_partial_field():
    prepared = prepare_wavefunction(wavefunction(), "mo-1")
    state = {"stop":False}
    def progress(fraction, message):
        state["stop"] = True
    with pytest.raises(FieldCancelled):
        generate_field(prepared, kind="electron-density", shape=(32,32,32), batch_points=32,
                       progress=progress, cancel=lambda:state["stop"])
    with pytest.raises(FieldCancelled):
        prepare_wavefunction(wavefunction(), "mo-1", cancel=lambda:True)


@pytest.mark.parametrize("damage,match", [
    ("partial", "complete"), ("coefficients", "normalization"), ("missing", "nonfinite"),
    ("order", "AO order"), ("precision", "four printed"), ("occupation", "occupations"),
    ("reference", "resolve"), ("source", "unambiguous"), ("higher", "higher or unsupported"),
])
def test_invalid_or_unsupported_data_is_never_repaired(damage, match):
    data = wavefunction()
    mo = data["molecular_orbitals"]["blocks"][0]
    ch = mo["channels"][0]
    if damage == "partial": mo["status"] = "partial"
    if damage == "coefficients": ch["coefficients"] = [[1.1]]
    if damage == "missing": ch["coefficients"] = [[None]]
    if damage == "order": ch["ao_rows"][0]["label"] = "2s"
    if damage == "precision": ch["printed_precision"]["coefficients"]["decimal_places"] = [3]
    if damage == "occupation": ch["occupations"] = [3.]
    if damage == "reference": mo["resolved_reference_type"] = "unknown"
    if damage == "source": data["wavefunction_sources"]["sources"][0]["status"] = "incomplete_or_inconsistent"
    if damage == "higher": data["basis_definitions"]["blocks"][0]["definitions"][0]["shells"][0]["angular_momenta"] = [5]
    with pytest.raises(FieldError, match=match):
        prepare_wavefunction(data, "mo-1")


@pytest.mark.parametrize("options", [
    {"shape":(2,2,False)}, {"shape":(256,256,256)}, {"workers":0}, {"workers":17},
    {"shape":(64,64,64), "max_working_bytes":1024*1024},
    {"origin_angstrom":[0,0,0]}, {"padding_angstrom":float("nan")},
    {"origin_angstrom":[0,0,0],"axes_angstrom":[[0,0,0]]*3},
])
def test_limits_and_grid_validation_before_large_allocation(options):
    prepared = prepare_wavefunction(wavefunction(), "mo-1")
    with pytest.raises(FieldError):
        generate_field(prepared, kind="electron-density", **options)


def test_orbital_ids_are_orca_numbers_not_positions():
    data = wavefunction()
    data["molecular_orbitals"]["blocks"][0]["channels"][0]["mo_indices"] = [8]
    prepared = prepare_wavefunction(data, "mo-1")
    with pytest.raises(FieldError, match="zero-based ORCA"):
        generate_field(prepared, kind="orbital", orbital_index=0, shape=(3,3,3))
    field = generate_field(prepared, kind="orbital", orbital_index=8, shape=(3,3,3))
    assert field.source["orbital_index"] == 8


@pytest.mark.parametrize("target", ["coefficients", "occupations", "points", "basis", "coordinates"])
def test_complex_values_are_rejected_without_discarding_imaginary_parts(target):
    data = wavefunction()
    channel = data["molecular_orbitals"]["blocks"][0]["channels"][0]
    if target == "coefficients": channel["coefficients"] = np.array([[1.0 + 1.e-8j]])
    if target == "occupations": channel["occupations"] = np.array([2.0 + 0.j])
    if target == "basis": data["basis_definitions"]["blocks"][0]["definitions"][0]["shells"][0]["primitives"][0]["exponent"] = 1. + 0.j
    if target == "coordinates": data["wavefunction_sources"]["sources"][0]["geometry"]["atoms"][0]["x"] = 0. + 1.j
    with pytest.raises(FieldError, match="real numerical"):
        prepared = prepare_wavefunction(data, "mo-1")
        if target == "points": prepared.evaluate_points(np.array([[0., 0., 1.j]]), "electron-density")


@pytest.mark.parametrize("reported", [float("nan"), float("inf"), -1., True, "2"])
def test_reported_electron_count_must_be_physical_and_finite(reported):
    data = wavefunction()
    data["wavefunction_sources"]["sources"][0]["reported_electrons"] = reported
    with pytest.raises(FieldError, match="finite nonnegative"):
        prepare_wavefunction(data, "mo-1")


def test_per_spin_occupations_cannot_hide_behind_correct_total_electron_count():
    data = wavefunction("UHF", momenta=(0, 1))
    source = data["wavefunction_sources"]["sources"][0]
    source.update(reported_alpha_electrons=2., reported_beta_electrons=0.)
    with pytest.raises(FieldError, match="alpha occupations"):
        prepare_wavefunction(data, "mo-1")
    data["molecular_orbitals"]["blocks"][0]["channels"][0]["occupations"][0] = 1. + 1.e-9
    with pytest.raises(FieldError, match="occupations exceed"):
        prepare_wavefunction(data, "mo-1")


def test_closed_shell_cannot_ignore_reported_spin_polarization():
    data = wavefunction("RHF")
    data["wavefunction_sources"]["sources"][0].update(reported_alpha_electrons=2., reported_beta_electrons=0.)
    with pytest.raises(FieldError, match="equal alpha and beta"):
        prepare_wavefunction(data, "mo-1")


def test_independent_quadrature_conserves_electron_and_spin_populations():
    data = wavefunction("UKS", momenta=(0, 1, 2, 3, 4))
    channels = data["molecular_orbitals"]["blocks"][0]["channels"]
    rng = np.random.default_rng(90341)
    for spin, channel in enumerate(channels):
        channel["coefficients"] = np.linalg.qr(rng.normal(size=(25, 25)))[0].tolist()
        channel["occupations"] = ([1.] * (5 - spin) + [.3, .2] + [0.] * (18 + spin))
    source = data["wavefunction_sources"]["sources"][0]
    source.update(reported_electrons=10., reported_alpha_electrons=5.5, reported_beta_electrons=4.5)
    prepared = prepare_wavefunction(data, "mo-1")
    # Degree-eight polynomials times exp(-2 r²) are exactly integrated by this
    # Gaussian rule. It does not use the engine's analytical overlap recurrence.
    nodes, weights = np.polynomial.hermite.hermgauss(7)
    points = np.array(np.meshgrid(nodes, nodes, nodes, indexing="ij")).reshape(3, -1).T / math.sqrt(2)
    quadrature = np.einsum("i,j,k->ijk", weights, weights, weights).ravel() / 2**1.5
    quadrature *= np.exp(2 * np.sum(points**2, axis=1))
    total = prepared.evaluate_points(points, "electron-density", batch_points=41)
    spin = prepared.evaluate_points(points, "spin-density", batch_points=53)
    assert np.min(total) >= 0.
    assert np.max(np.abs(spin) - total) < 2.e-15
    assert np.dot(quadrature, total) == pytest.approx(10., abs=2.e-13)
    assert np.dot(quadrature, spin) == pytest.approx(1., abs=2.e-13)
    assert prepared.validation["integrated_spin_electrons_analytic"] == pytest.approx(1., abs=2.e-14)
    assert prepared.validation["spin_occupation_difference"] == 1.


def test_density_summation_preserves_small_signed_contributions_across_channels():
    from orca_fields.kernels import accumulate_density
    values, correction = np.zeros(2), np.zeros(2)
    # Subtracting separately accumulated channels loses the unit population in
    # the first point. The independent correctly-rounded sum retains it.
    alpha = np.array([[1.e8, 1.], [3., 1.e-9]])
    beta = np.array([[1.e8], [3.]])
    accumulate_density(alpha, np.ones(2), values, correction)
    accumulate_density(beta, -np.ones(1), values, correction)
    expected = [math.fsum([row[0]**2, row[1]**2, -b[0]**2]) for row, b in zip(alpha, beta)]
    np.testing.assert_array_equal(values + correction, expected)


def test_generated_samples_preserve_float64_and_report_quantity_specific_integrals():
    prepared = prepare_wavefunction(wavefunction("UHF", momenta=(0, 1)), "mo-1")
    origin = np.array([.123456789, -.2, .3])
    axes = np.eye(3) * .17
    options = dict(shape=(3, 4, 5), origin_angstrom=origin, axes_angstrom=axes)
    total = generate_field(prepared, kind="electron-density", **options)
    spin = generate_field(prepared, kind="spin-density", **options)
    orbital = generate_field(prepared, kind="orbital", channel="alpha", orbital_index=1, **options)
    for field in (total, spin, orbital):
        assert field.values.dtype == np.float64
        assert not field.values.flags.writeable
        assert not field.origin.flags.writeable and not field.axes.flags.writeable
        assert field.source["storage_precision"] == "float64"
    assert origin.flags.writeable and axes.flags.writeable
    total_check, spin_check, orbital_check = [f.source["field_validation"] for f in (total, spin, orbital)]
    assert total_check["expected_integral"] == 2.
    assert spin_check["expected_integral"] == 0.
    assert orbital_check["expected_integral"] == 1.
    assert orbital_check["integrated_quantity"] == "squared_orbital_amplitude"
    points = np.array([origin + i*axes[0] + j*axes[1] + k*axes[2] for i in range(3) for j in range(4) for k in range(5)]) / BOHR_ANGSTROM
    expected = 2 * (2/math.pi)**1.5 * np.exp(-2*np.sum(points**2, axis=1))
    np.testing.assert_allclose(total.values.ravel(), expected, rtol=2.e-15)
    assert np.any(total.values.astype(np.float32).astype(np.float64) != total.values)


@pytest.mark.parametrize("axes", [np.diag([1.e-11, 1., 1.]), np.diag([1.e200] * 3)])
def test_generated_grid_rejects_ill_conditioned_or_overflowing_axes(axes):
    prepared = prepare_wavefunction(wavefunction(), "mo-1")
    with np.errstate(over="ignore"):
        with pytest.raises(FieldError, match="well-conditioned"):
            generate_field(prepared, kind="electron-density", shape=(2, 2, 2), origin_angstrom=[0, 0, 0], axes_angstrom=axes)


def explicit_high_spin_wavefunction(reference="ROHF"):
    data = wavefunction(reference, momenta=(0, 1))
    channel = data["molecular_orbitals"]["blocks"][0]["channels"][0]
    channel["occupations"] = [2., 1., 1., 0.]
    source = data["wavefunction_sources"]["sources"][0]
    source.update(reported_electrons=4., reported_alpha_electrons=3., reported_beta_electrons=1., reported_multiplicity=3,
                  spin_density_reconstruction={"status": "explicit_high_spin", "convention": "alpha_minus_beta",
                    "spin_projection": "maximum_ms", "channel_id": channel["id"], "mo_indices": list(range(4)),
                    "alpha_occupations": [1., 1., 1., 0.], "beta_occupations": [1., 0., 0., 0.],
                    "evidence": {"rohf_case": "HIGHSPIN", "source_line": 12}})
    return data


@pytest.mark.parametrize("reference", ["ROHF", "ROKS"])
def test_explicit_high_spin_contract_uses_only_documented_spin_occupations(reference):
    prepared = prepare_wavefunction(explicit_high_spin_wavefunction(reference), "mo-1")
    points = [[.2, .4, -.3], [.1, -.5, .7]]
    orbital_z = prepared.evaluate_points(points, "orbital", orbital_index=1)
    orbital_x = prepared.evaluate_points(points, "orbital", orbital_index=2)
    np.testing.assert_allclose(prepared.evaluate_points(points, "spin-density"), orbital_z**2 + orbital_x**2, rtol=2.e-15)
    assert prepared.validation["integrated_spin_electrons_analytic"] == pytest.approx(2.)
    assert generate_field(prepared, kind="spin-density", shape=(2, 2, 2)).source["field_validation"]["expected_integral"] == 2.


@pytest.mark.parametrize("damage", ["orientation", "multiplicity", "population", "identity", "evidence", "missing_count"])
def test_inconsistent_high_spin_contract_is_rejected(damage):
    data = explicit_high_spin_wavefunction()
    source = data["wavefunction_sources"]["sources"][0]
    record = source["spin_density_reconstruction"]
    if damage == "orientation": record["spin_projection"] = "unknown"
    if damage == "multiplicity": source["reported_multiplicity"] = 1
    if damage == "population": record["beta_occupations"] = [1., 1., 0., 0.]
    if damage == "identity": record["mo_indices"] = [0, 1, 3, 2]
    if damage == "evidence": record["evidence"] = {}
    if damage == "missing_count": source["reported_beta_electrons"] = None
    with pytest.raises(FieldError, match="high-spin"):
        prepare_wavefunction(data, "mo-1")


@pytest.mark.parametrize("coefficient", ["1.000000", "1.000000D+00", "-1.000000E+00"])
def test_printed_mo_numeric_rows_feed_the_shared_field_engine(coefficient):
    from orca_parser.modules.molecular_orbitals import MolecularOrbitalsModule

    data = wavefunction()
    parsed = MolecularOrbitalsModule({}).parse([
        "MOLECULAR ORBITALS (RHF)", "0", "-0.500000", "2.000000",
        "--------", "0He 1s " + coefficient, "", "MULLIKEN POPULATION ANALYSIS"])
    assert parsed is not None
    data["molecular_orbitals"] = parsed
    assert parsed["blocks"][0]["status"] == "complete"
    block_id = parsed["blocks"][0]["id"]
    data["wavefunction_sources"]["sources"][0]["mo_block_id"] = block_id
    prepared = prepare_wavefunction(data, block_id)
    points = [[0., 0., 0.], [0., 0., 1.]]
    phase = -1 if coefficient.startswith("-") else 1
    amplitude = phase * (2 / math.pi) ** .75 * np.exp(-np.array([0., 1.]))
    np.testing.assert_allclose(prepared.evaluate_points(points, "orbital", channel="restricted", orbital_index=0), amplitude)
    np.testing.assert_allclose(prepared.evaluate_points(points, "electron-density"), 2 * amplitude**2)
    assert prepared.validation["integrated_electrons_analytic"] == pytest.approx(2.)
