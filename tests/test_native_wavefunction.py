from copy import deepcopy
import json

import pytest

from orca_parser.cube import BOHR_ANGSTROM
from orca_parser.native_wavefunction import (
    NativeWavefunctionError, classify_density_name, parse_density_list,
    parse_native_wavefunction, read_native_wavefunction, bind_native_output_context,
)


def fixture(hf_type="CASSCF"):
    mos = [{"MOCoefficients": [1., 0.], "Occupancy": 1.2, "OrbitalEnergy": -.8, "OrbitalSymLabel": "A"},
           {"MOCoefficients": [0., -1.], "Occupancy": .8, "OrbitalEnergy": -.3, "OrbitalSymLabel": "A"}]
    labels = ["0He 1s", "0He 2s"]
    if hf_type == "UHF":
        mos[0]["Occupancy"], mos[1]["Occupancy"] = 1., 0.
        mos = mos + deepcopy(mos)
        labels *= 2
    return {"ORCA Header": {"Version": "6.1.1"}, "Molecule": {
        "BaseName": "test", "CoordinateUnits": "Angs", "Origin": [0., 0., 0.],
        "Charge": 0, "Multiplicity": 1, "HFTyp": hf_type, "PointGroup": "C1",
        "Atoms": [{"Idx": 0, "ElementLabel": "He", "ElementNumber": 2, "NuclearCharge": 2.,
                   "Coords": [1., 2., 3.], "Basis": [
                       {"Shell": "s", "Exponents": [2., .5], "Coefficients": [.2, .8]},
                       {"Shell": "s", "Exponents": [.1], "Coefficients": [-1.]},
                   ]}],
        "MolecularOrbitals": {"EnergyUnit": "Eh", "MOs": mos, "OrbitalLabels": labels},
        "Densities": {"Tdens-CAS.mult.1.root.0.p": [[.9, -.1], [-.1, .8]],
                      "Tdens-CAS.mult.1.root.0.r": [[.1, .2], [.2, -.1]]},
    }}


def source(data):
    return data["wavefunction_sources"]["sources"][0]


def test_native_basis_orbitals_and_geometry_are_one_saved_source_without_scf_relabel():
    raw = fixture()
    parsed = parse_native_wavefunction(raw, source_name="test.gbw")
    s = source(parsed)
    mo = parsed["molecular_orbitals"]["blocks"][0]
    assert s["status"] == "native_data_consistent" and s["expected_ao_count"] == 2
    assert s["occupation_sum"] == 2.0 and s["reported_electrons"] is None
    assert s["electron_count_matches"] is None
    assert s["native_wavefunction"]["electron_count_evidence"]["nuclear_charge_minus_molecular_charge"] == 2.0
    assert mo["resolved_reference_type"] == "SAVED" and mo["spin_layout"] == "saved_orbitals"
    channel = mo["channels"][0]
    assert channel["id"] == "native-mo-block-1-channel-1"
    assert channel["coefficients"] == [[1., 0.], [0., -1.]]
    assert channel["occupations"] == [1.2, .8]
    assert "printed_precision" not in channel
    assert channel["native_precision"]["printed_rounding"] is False
    assert s["geometry"]["units"] == "bohr"
    assert s["geometry"]["atoms"][0]["x"] == 1 / BOHR_ANGSTROM
    assert s["geometry"]["atoms"][0]["native_coordinates"] == [1., 2., 3.]
    shells = parsed["basis_definitions"]["blocks"][0]["definitions"][0]["shells"]
    assert shells[1]["primitives"][0]["coefficients"] == [-1.]
    native = s["native_wavefunction"]
    assert native["native_hf_type"] == "CASSCF" and native["selected_density_name"] is None
    density = native["densities"]["Tdens-CAS.mult.1.root.0.p"]
    assert density["basis"] == "ao" and density["matrix"] == raw["Molecule"]["Densities"][density["name"]]
    assert density["root"] == 0 and density["multiplicity"] == 1
    assert density["matrix"] != [[1.2, 0.], [0., .8]]  # No replacement by saved-orbital occupations.
    assert s["spin_density_reconstruction"]["status"] == "not_inferred"
    assert s["numerical_field_validation"] == "not_performed"


@pytest.mark.parametrize(("units", "coordinate_scale"), [
    ("Bohr", 1.), ("Bohrs", 1.), ("bohr", 1.), ("a.u.", 1.), ("AU", 1.),
    ("Angs", BOHR_ANGSTROM), ("Angstrom", BOHR_ANGSTROM), ("Angstroms", BOHR_ANGSTROM),
])
def test_explicit_coordinate_unit_aliases_preserve_the_same_bohr_geometry(units, coordinate_scale):
    raw = fixture()
    molecule = raw["Molecule"]
    coords = [value * coordinate_scale for value in [1., -2., .5]]
    molecule["CoordinateUnits"] = units
    molecule["Atoms"][0]["Coords"] = coords
    record = source(parse_native_wavefunction(json.dumps(raw), source_name="fixture.gbw"))
    assert record["native_wavefunction"]["coordinate_units"] == units
    assert record["geometry"]["native_coordinate_units"] == units
    assert record["geometry"]["units"] == "bohr"
    atom = record["geometry"]["atoms"][0]
    assert atom["native_coordinates"] == coords
    assert [atom[axis] for axis in "xyz"] == pytest.approx([1., -2., .5])


@pytest.mark.parametrize("units", [None, "", "nanometers", "Bohr/Å", 1, ["Bohrs"], {"unit": "Bohrs"}])
def test_unrecognized_coordinate_units_remain_unsupported(units):
    raw = fixture()
    raw["Molecule"]["CoordinateUnits"] = units
    with pytest.raises(NativeWavefunctionError, match="Unsupported native coordinate units"):
        parse_native_wavefunction(raw, source_name="fixture.gbw")


def test_native_uhf_operator_order_and_ao_repeated_labels_are_retained():
    parsed = parse_native_wavefunction(fixture("UHF"), source_name="unrestricted.gbw")
    channels = parsed["molecular_orbitals"]["blocks"][0]["channels"]
    assert [c["spin"] for c in channels] == ["alpha", "beta"]
    assert [c["native_operator"] for c in channels] == [0, 1]
    assert channels[1]["id"] == "native-mo-block-1-channel-2"
    assert source(parsed)["spin_layout"] == "saved_orbitals"


def test_density_absence_keeps_orbital_data_without_inventing_correlated_spin():
    raw = fixture()
    del raw["Molecule"]["Densities"]
    del raw["Molecule"]["Origin"]
    native = source(parse_native_wavefunction(raw, source_name="test.gbw"))["native_wavefunction"]
    assert native["densities"] == {} and native["natural_orbital_source"] is None
    assert native["origin"] is None and native["origin_explicit"] is False


def test_natural_orbital_filename_retains_exact_method_mult_and_iroot():
    s = source(parse_native_wavefunction(fixture(), source_name=r"D:\work\BiC.mult.4.iroot.3.QD-NEVPT2.natorbs"))
    n = s["native_wavefunction"]["natural_orbital_source"]
    assert n["method_token"] == "QD-NEVPT2" and n["multiplicity"] == 4 and n["root"] == 3 and n["root_token"] == "iroot"
    assert n["density_from_occupations"] is False and n["density_from_occupations_candidate"] is True
    assert n["spin_density_from_occupations"] is False
    assert s["reported_multiplicity"] == 1  # Saved file metadata is separately retained.


@pytest.mark.parametrize("kind", ["coords", "mo", "occupation", "exponent", "contraction"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), complex(1, .2), True, "0.1", [1., .2]])
def test_nonfinite_complex_and_coerced_native_numbers_fail_closed(kind, bad):
    raw = fixture()
    m = raw["Molecule"]
    if kind == "coords": m["Atoms"][0]["Coords"][0] = bad
    elif kind == "mo": m["MolecularOrbitals"]["MOs"][0]["MOCoefficients"][0] = bad
    elif kind == "occupation": m["MolecularOrbitals"]["MOs"][0]["Occupancy"] = bad
    elif kind == "exponent": m["Atoms"][0]["Basis"][0]["Exponents"][0] = bad
    else: m["Atoms"][0]["Basis"][0]["Coefficients"][0] = bad
    with pytest.raises(NativeWavefunctionError): parse_native_wavefunction(raw, source_name="bad.gbw")


@pytest.mark.parametrize("change", ["labels", "operator", "energyunits", "coordsunits", "shell", "atomicnumber", "atomindex", "complexflag", "imaginarycomponent"])
def test_native_order_dimensions_units_and_complex_representation_are_strict(change):
    raw = fixture()
    m = raw["Molecule"]
    if change == "labels": m["MolecularOrbitals"]["OrbitalLabels"].reverse()
    elif change == "operator": m["HFTyp"] = "UHF"
    elif change == "energyunits": m["MolecularOrbitals"]["EnergyUnit"] = "eV"
    elif change == "coordsunits": m["CoordinateUnits"] = "unknown"
    elif change == "shell": m["Atoms"][0]["Basis"][0]["Shell"] = "cartesian-d"
    elif change == "atomicnumber": m["Atoms"][0]["ElementNumber"] = 6
    elif change == "atomindex": m["Atoms"][0]["Idx"] = 1
    elif change == "complexflag": m["ComplexOrbitals"] = True
    else: m["MolecularOrbitals"]["MOs"][0]["MOCoefficientsImaginary"] = [0., .1]
    with pytest.raises(NativeWavefunctionError): parse_native_wavefunction(raw, source_name="bad.gbw")


def test_invalid_or_intermediate_density_is_explicitly_diagnosed_not_recast_or_padded():
    raw = fixture()
    raw["Molecule"]["Densities"] = {
        "Tdens-CAS.mult.1.root.0.p": [[1.]],
        "Tdens-CAS.mult.1.root.0.r": [[0., float("nan")], [0., 0.]],
        "Tdens-CAS-DPDICPT2MO.mult.1.iroot.0.p": [[1., 0.], [0., 1.]],
        "scfp": [[1., .2], [.20000000000001, .9]],
    }
    native = source(parse_native_wavefunction(raw, source_name="test.gbw"))["native_wavefunction"]
    assert list(native["densities"]) == ["scfp"]
    assert len(native["density_diagnostics"]) == 3
    assert native["densities"]["scfp"]["matrix"][1][0] == .20000000000001  # Engine decides tolerance; parser does not symmetrize.
    assert native["densities"]["scfp"]["method_token"] is None


def test_requested_names_match_exactly_and_missing_names_remain_diagnostics():
    native = source(parse_native_wavefunction(fixture(), source_name="test.gbw", density_names=["Tdens-CAS.mult.1.root.0.p", "test.scfp"]))["native_wavefunction"]
    assert list(native["densities"]) == ["Tdens-CAS.mult.1.root.0.p"]
    assert native["density_diagnostics"][0]["name"] == "test.scfp"
    with pytest.raises(NativeWavefunctionError): parse_native_wavefunction(fixture(), source_name="test.gbw", density_names="scfp")


def test_json_and_messagepack_roundtrip_and_explicit_natorbs_source(tmp_path):
    raw = fixture()
    path = tmp_path / "export.json"
    path.write_text(json.dumps(raw))
    direct = parse_native_wavefunction(raw, source_name="file.natorbs")
    assert read_native_wavefunction(path, source_name="file.natorbs") == direct
    assert parse_native_wavefunction(json.dumps(raw), source_name="file.natorbs") == direct
    msgpack = pytest.importorskip("msgpack")
    path = tmp_path / "export.msgpack"
    path.write_bytes(msgpack.packb(raw))
    assert read_native_wavefunction(path, source_name="file.natorbs") == direct


def test_duplicate_json_keys_nonfinite_json_and_unrelated_formats_are_rejected(tmp_path):
    with pytest.raises(NativeWavefunctionError): parse_native_wavefunction('{"Molecule":{},"Molecule":{}}', source_name="x")
    with pytest.raises(NativeWavefunctionError): parse_native_wavefunction('{"x":NaN}', source_name="x")
    with pytest.raises(NativeWavefunctionError): read_native_wavefunction(tmp_path / "not-a-pickle.pkl")


def density_table(rows):
    return "List of density names\nIndex:          Name of Density\n------------------\n" + "\n".join(f" {index}: {name}" for index, name in rows)


def test_density_list_keeps_exact_state_names_and_excludes_mo_intermediates():
    rows = [(0, "BiC.scfp"), (1, "BiC.scfr"), (2, "Tdens-CAS.mult.4.root.0.p"),
            (3, "Tdens-CAS-DPDICPT2.mult.4.root.0.r"), (4, "Tdens-CAS-DPDICPT2.mult.4.iroot.0.r"),
            (5, "Tdens-CAS-DPDICPT2MO.mult.4.iroot.0.p"), (6, "Tdens-CASQDSOCMO.root.0.p"),
            (7, "Tdens-CASQDSOC.root.0.p"), (8, "Tdens-CASPTQDSOC.root.0.p"), (9, "Tdens-CAS-DPDICPT2QDSOC.root.0.p")]
    transcript = " 20: fabricated.outside.table\n" + density_table(rows) + "\nCurrent-settings:\n 99: fabricated"
    records = parse_density_list(transcript)
    assert [record["index"] for record in records] == [0, 1, 2, 3, 4, 7, 8, 9]
    assert records[2]["multiplicity"] == 4 and records[2]["root"] == 0
    assert records[3]["root_token"] == "root" and records[4]["root_token"] == "iroot"
    assert records[-1]["state_kind"] == "spin_orbit" and records[-1]["multiplicity"] is None
    assert records[0]["method_token"] is None
    assert all(record["availability"] == "listed_not_extracted" for record in records)
    assert parse_density_list(transcript + "\n" + transcript) == records


@pytest.mark.parametrize("rows", [[(0, "scfp"), (0, "scfr")], [(0, "scfp"), (1, "scfp")]])
def test_conflicting_density_indices_or_names_are_rejected(rows):
    with pytest.raises(NativeWavefunctionError): parse_density_list(density_table(rows))


@pytest.mark.parametrize("name", ["Tdens-CAS-DPDICPT2MO.mult.4.iroot.0.p", "Tdens-CAS.mult.0.root.0.p", "mystery", "scfp "])
def test_unknown_or_mo_density_names_do_not_gain_ao_semantics(name):
    assert classify_density_name(name) is None


def printed_context(native_data, electrons=2.):
    native = source(native_data)
    return {"basis_definitions": {"blocks": [{"block_index": 7, "status": "complete", "counts": {"spherical_ao_count": 2}}]},
            "wavefunction_sources": {"sources": [{"mo_block_id": "printed-mo-1", "basis_block_index": 7,
                "geometry": deepcopy(native["geometry"]), "expected_ao_count": 2, "reported_electrons": electrons,
                "reported_electrons_source_line": 25, "reported_relativistic_method": "X2C",
                "reported_relativistic_method_source_line": 27}]}}


def test_occupation_sum_never_self_confirms_electron_count_and_nuclear_charge_is_unverified():
    raw = fixture()
    raw["Molecule"]["MolecularOrbitals"]["MOs"][1]["Occupancy"] = .9
    raw["Molecule"]["Atoms"][0]["NuclearCharge"] = 1.
    s = source(parse_native_wavefunction(raw, source_name="a.natorbs"))
    assert s["occupation_sum"] == pytest.approx(2.1)
    assert s["reported_electrons"] is None and s["electron_count_matches"] is None
    evidence = s["native_wavefunction"]["electron_count_evidence"]
    assert evidence["expected_electrons"] is None and evidence["nuclear_charge_minus_molecular_charge"] == 1.
    assert evidence["nuclear_charge_convention"] == "not_established_for_ecp_or_ghost_atoms"
    assert s["occupation_density_validation"]["status"] == "independent_electron_count_required"


def test_bound_count_is_independent_and_occupation_mismatch_retains_native_orbitals():
    raw = fixture()
    raw["Molecule"]["MolecularOrbitals"]["MOs"][1]["Occupancy"] = 1.0044292479763
    data = parse_native_wavefunction(raw, source_name="x.mult.4.iroot.0.QD-NEVPT2.natorbs")
    coefficients = data["molecular_orbitals"]["blocks"][0]["channels"][0]["coefficients"]
    assert bind_native_output_context(data, printed_context(data)) is data
    s = source(data)
    assert s["reported_electrons"] == 2. and s["electron_count_matches"] is False
    assert s["status"] == "native_data_consistent"
    assert s["reported_relativistic_method"] == "X2C"
    assert s["expected_count_source"]["source_lines"] == [25]
    assert s["occupation_density_validation"]["status"] == "electron_count_mismatch"
    assert s["occupation_density_validation"]["difference_from_expected_electrons"] == pytest.approx(.2044292479763)
    assert s["native_wavefunction"]["natural_orbital_source"]["density_from_occupations"] is False
    assert data["molecular_orbitals"]["blocks"][0]["channels"][0]["coefficients"] is coefficients


def test_finite_out_of_range_occupations_do_not_reject_orbital_amplitudes():
    raw = fixture()
    raw["Molecule"]["MolecularOrbitals"]["MOs"][0]["Occupancy"] = 2.1
    raw["Molecule"]["MolecularOrbitals"]["MOs"][1]["Occupancy"] = -.1
    data = parse_native_wavefunction(raw, source_name="x.natorbs")
    bind_native_output_context(data, printed_context(data))
    s = source(data)
    assert s["electron_count_matches"] is True
    assert s["occupation_density_validation"]["status"] == "invalid_occupations"
    assert len(s["occupation_density_validation"]["range_diagnostics"][0]["invalid_occupations"]) == 2
    assert s["native_wavefunction"]["natural_orbital_source"]["density_from_occupations"] is False
    assert data["molecular_orbitals"]["blocks"][0]["status"] == "complete"


@pytest.mark.parametrize("defect", ["coordinates", "element", "index", "units", "partial_geometry", "ao_count", "partial_basis", "basis_ao_count", "missing_basis", "missing_electron_line", "fractional_count", "boolean_count", "ambiguous_count"])
def test_native_context_binding_rejects_mismatched_or_ambiguous_independent_evidence(defect):
    data = parse_native_wavefunction(fixture(), source_name="x.natorbs")
    context = printed_context(data)
    printed = context["wavefunction_sources"]["sources"][0]
    basis = context["basis_definitions"]["blocks"][0]
    if defect == "coordinates": printed["geometry"]["atoms"][0]["x"] += 6e-6
    elif defect == "element": printed["geometry"]["atoms"][0]["element"] = "H"
    elif defect == "index": printed["geometry"]["atoms"][0]["index"] = 1
    elif defect == "units": printed["geometry"]["units"] = "angstrom"
    elif defect == "partial_geometry": printed["geometry"]["status"] = "partial"
    elif defect == "ao_count": printed["expected_ao_count"] = 3
    elif defect == "partial_basis": basis["status"] = "partial"
    elif defect == "basis_ao_count": basis["counts"]["spherical_ao_count"] = 3
    elif defect == "missing_basis": printed["basis_block_index"] = 8
    elif defect == "missing_electron_line": printed["reported_electrons_source_line"] = None
    elif defect == "fractional_count": printed["reported_electrons"] = 2.5
    elif defect == "boolean_count": printed["reported_electrons"] = True
    else:
        second = deepcopy(printed)
        second["reported_electrons"] = 3
        context["wavefunction_sources"]["sources"].append(second)
    bind_native_output_context(data, context)
    s = source(data)
    assert s["reported_electrons"] is None and s["reported_relativistic_method"] is None
    assert s["native_wavefunction"]["natural_orbital_source"]["density_from_occupations"] is False


def test_native_context_binding_deduplicates_agreeing_evidence_and_clears_old_binding():
    data = parse_native_wavefunction(fixture(), source_name="x.natorbs")
    context = printed_context(data)
    second = deepcopy(context["wavefunction_sources"]["sources"][0])
    second["mo_block_id"] = "printed-mo-2"
    second["geometry"]["atoms"][0]["x"] += 4e-6
    second["reported_relativistic_method"] = "ZORA"
    context["wavefunction_sources"]["sources"].append(second)
    bind_native_output_context(data, context)
    s = source(data)
    assert s["reported_electrons"] == 2. and s["reported_relativistic_method"] is None
    assert s["occupation_density_validation"]["status"] == "count_consistent_pending_orbital_validation"
    assert s["native_wavefunction"]["natural_orbital_source"]["density_from_occupations"] is True
    assert s["expected_count_source"]["maximum_coordinate_difference_bohr"] == pytest.approx(4e-6)
    bind_native_output_context(data, {})
    assert s["reported_electrons"] is None and s["expected_count_source"] is None
    assert s["native_wavefunction"]["natural_orbital_source"]["density_from_occupations"] is False
    assert s["occupation_density_validation"]["status"] == "independent_electron_count_required"


def test_metadata_header_count_and_unscoped_final_geometry_are_not_associated():
    data = parse_native_wavefunction(fixture(), source_name="x.natorbs")
    bind_native_output_context(data, {"metadata": {"n_electrons": 2, "n_basis_functions": 2},
                                      "geometry": deepcopy(source(data)["geometry"])})
    assert source(data)["reported_electrons"] is None
