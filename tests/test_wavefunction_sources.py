from copy import deepcopy

import pytest

from orca_parser.wavefunction_sources import build_wavefunction_sources


def fixture():
    lines = ["Program Version 6.1.0", "CARTESIAN COORDINATES (A.U.)", "NO LB ZA FRAG MASS X Y Z",
             "0 He 2.0000 0 4.0026 0.0 0.0 0.0", "", "BASIS SET IN INPUT FORMAT",
             "Number of Electrons NEL .... 2", "MOLECULAR ORBITALS (RHF, ROHF)"]
    channel = {"id": "restricted", "spin": "restricted", "status": "complete", "shape": [1, 1],
               "ao_rows": [{"atom_index": 0, "symbol": "He", "label": "1s"}],
               "mo_indices": [0], "occupations": [2.0], "coefficients": [[1.0]]}
    data = {"basis_definitions": {"blocks": [{"block_index": 0, "source_start_line": 6, "status": "complete",
              "counts": {"spherical_ao_count": 1}, "geometry": {"atoms": [{"index": 0, "element": "He"}]},
              "definitions": [{"definition_index": 0, "shells": [{"angular_momenta": [0]}]}],
              "atom_definitions": [{"atom_index": 0, "element": "He", "definition_index": 0, "status": "resolved"}]}]},
            "molecular_orbitals": {"blocks": [{"id": "mo-8", "source": {"line_start": 8, "line_end": 8},
                                                  "status": "complete", "channels": [channel]}]}}
    return lines, data


def test_scoped_links_do_not_claim_field_validation():
    lines, data = fixture()
    result = build_wavefunction_sources(data, lines)
    source = result["sources"][0]
    assert source["status"] == "printed_data_consistent"
    assert source["geometry"]["atoms"][0]["index"] == 0
    assert source["occupation_sum"] == 2 and source["electron_count_matches"] is True
    assert source["numerical_field_validation"] == "not_performed"
    assert result["selected_source"] is None


def test_current_geometry_replaces_basis_frame_without_changing_basis():
    lines, data = fixture()
    lines[7:7] = ["CARTESIAN COORDINATES (A.U.)", "NO LB ZA FRAG MASS X Y Z", "0 He 2 0 4.0026 1 2 3", ""]
    data["molecular_orbitals"]["blocks"][0]["source"]["line_start"] = 12
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["status"] == "printed_data_consistent"
    assert source["basis_source_start_line"] == 6
    assert source["geometry"]["atoms"][0]["x"] == 1


def test_no_basis_or_geometry_leak_across_concatenated_jobs():
    lines, data = fixture()
    lines[7:7] = ["* O R C A *", "Program Version 6.1.0"]
    data["molecular_orbitals"]["blocks"][0]["source"]["line_start"] = 10
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["basis_block_index"] is None
    assert source["geometry"]["status"] == "unknown"
    assert source["reported_electrons"] is None
    assert source["status"] == "incomplete_or_inconsistent"


def test_partial_latest_basis_is_not_replaced_by_complete_older_basis():
    lines, data = fixture()
    later = deepcopy(data["basis_definitions"]["blocks"][0])
    later.update(block_index=1, source_start_line=7, status="partial")
    data["basis_definitions"]["blocks"].append(later)
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["basis_block_index"] == 1
    assert source["status"] == "incomplete_or_inconsistent"


def test_mismatched_ao_identity_count_and_electrons_remain_diagnostics():
    lines, data = fixture()
    channel = data["molecular_orbitals"]["blocks"][0]["channels"][0]
    channel["ao_rows"][0]["atom_index"] = 1
    channel["occupations"] = [1.0]
    data["basis_definitions"]["blocks"][0]["counts"]["spherical_ao_count"] = 2
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["status"] == "incomplete_or_inconsistent"
    assert source["occupation_sum"] == 1
    assert source["electron_count_matches"] is False
    assert len(source["diagnostics"]) == 4


def test_shell_identity_and_missing_occupations_cannot_pass_matching_dimensions():
    lines, data = fixture()
    channel = data["molecular_orbitals"]["blocks"][0]["channels"][0]
    channel["ao_rows"][0]["label"] = "2s"
    channel["occupations"] = [None]
    channel["status"] = "partial"
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["status"] == "incomplete_or_inconsistent"
    assert source["occupation_sum"] is None
    assert len(source["diagnostics"]) == 3


def high_spin_fixture(reference="ROHF", case="HIGHSPIN"):
    lines, data = fixture()
    mo = data["molecular_orbitals"]["blocks"][0]
    mo.update(resolved_reference_type=reference, spin_layout="restricted_open_shell")
    channel = mo["channels"][0]
    channel["occupations"] = [1.0]
    lines[6] = "Number of Electrons NEL .... 1"
    additions = ["Multiplicity Mult .... 2", "Number of Alpha Electrons .... 1", "Number of Beta Electrons .... 0"]
    if case:
        additions.append(f"ROHF case .... {case}")
    lines[7:7] = additions
    mo["source"]["line_start"] += len(additions)
    return lines, data


@pytest.mark.parametrize("reference,case", [("ROHF", "HIGHSPIN"), ("ROKS", None)])
def test_high_spin_requires_affirmative_reference_and_exact_spin_populations(reference, case):
    lines, data = high_spin_fixture(reference, case)
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["status"] == "printed_data_consistent"
    resolved = source["spin_density_reconstruction"]
    assert resolved["status"] == "explicit_high_spin"
    assert resolved["convention"] == "alpha_minus_beta" and resolved["spin_projection"] == "maximum_ms"
    assert resolved["alpha_occupations"] == [1.0] and resolved["beta_occupations"] == [0.0]
    assert resolved["channel_id"] == "restricted" and resolved["mo_indices"] == [0]


@pytest.mark.parametrize("case", [None, "CAHF", "SAHF", "USER_CSF", "AF_CSF", "USER"])
def test_general_rohf_is_not_promoted_from_integer_occupations_and_multiplicity(case):
    lines, data = high_spin_fixture(case=case)
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["spin_density_reconstruction"]["status"] == "requires_explicit_occupation_convention"


@pytest.mark.parametrize("replacement", ["N(Alpha) : 1.000000001 electrons", "| 5> Number of Alpha Electrons .... 1", "Number of Alpha Electrons .... 2"])
def test_quadrature_input_or_inconsistent_spin_counts_cannot_enable_high_spin(replacement):
    lines, data = high_spin_fixture()
    lines[8] = replacement
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["spin_density_reconstruction"]["status"] == "requires_explicit_occupation_convention"
    if not replacement.endswith("2"):
        assert source["reported_alpha_electrons"] is None


def test_fractional_spatial_occupations_do_not_get_integer_high_spin_weights():
    lines, data = high_spin_fixture()
    data["molecular_orbitals"]["blocks"][0]["channels"][0]["occupations"] = [0.99999]
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["spin_density_reconstruction"]["status"] == "requires_explicit_occupation_convention"


def test_missing_electron_count_is_not_a_consistent_density_source():
    lines, data = fixture()
    lines[6] = "N(Total) : 2.000000000001 electrons"
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["status"] == "incomplete_or_inconsistent" and source["reported_electrons"] is None


def test_unrestricted_duplicate_spin_channels_do_not_pass_total_electron_count():
    lines, data = fixture()
    mo = data["molecular_orbitals"]["blocks"][0]
    mo["spin_layout"] = "unrestricted"
    mo["channels"][0].update(spin="alpha", occupations=[1.0])
    mo["channels"].append(deepcopy(mo["channels"][0]))
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["electron_count_matches"] is True
    assert source["status"] == "incomplete_or_inconsistent"


def test_multiconfigurational_context_cannot_borrow_scf_density_identity():
    lines, data = fixture()
    lines.insert(7, "ORCA-CASSCF")
    data["molecular_orbitals"]["blocks"][0]["source"]["line_start"] += 1
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["status"] == "incomplete_or_inconsistent"
    assert any("multiconfigurational" in message for message in source["diagnostics"])


def test_source_exposes_effective_relativistic_method_with_its_line():
    lines, data = fixture()
    lines.insert(7, "Relativistic Method            ... X2C")
    data["molecular_orbitals"]["blocks"][0]["source"]["line_start"] += 1
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["reported_relativistic_method"] == "X2C"
    assert source["reported_relativistic_method_source_line"] == 8
    assert source["status"] == "printed_data_consistent"
    lines[7] = "Basis set ... x2c-TZVPall"
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["reported_relativistic_method"] is None
    assert source["reported_relativistic_method_source_line"] is None
