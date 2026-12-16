from copy import deepcopy

import pytest

from orca_parser.casscf_density import bind_casscf_density
from orca_parser.modules.molecular_orbitals import MolecularOrbitalsModule
from orca_parser.wavefunction_sources import build_wavefunction_sources


def fixture():
    # Small parser fixture with an explicit singlet/triplet ensemble. Matrix
    # numbers exercise orbital association and are not calculation results.
    lines = """Program Version 6.1.0
CARTESIAN COORDINATES (A.U.)
NO LB ZA FRAG MASS X Y Z
0 Be 4.0 0 9.0 0.0 0.0 0.0

BASIS SET IN INPUT FORMAT
Number of Electrons NEL .... 4
Multiplicity Mult .... 1
Hartree-Fock type HFTyp .... RHF
ORCA-CASSCF
SYSTEM-SPECIFIC SETTINGS:
Number of active electrons ... 2
Number of active orbitals ... 2
Total number of electrons ... 4
Total number of orbitals ... 4
Internal 0 - 0 (1 orbitals)
Active 1 - 2 (2 orbitals)
External 3 - 3 (1 orbitals)
CI-STEP:
BLOCK 0 WEIGHT= 0.5000
Multiplicity ... 1
#(Roots) ... 1
ROOT=0 WEIGHT= 0.500000
BLOCK 1 WEIGHT= 0.5000
Multiplicity ... 3
#(Roots) ... 1
ROOT=0 WEIGHT= 0.500000
INTEGRAL-TRANSFORMATION-STEP:
FINAL ORBITALS:
Active Orbitals ... natural
Internal Orbitals ... canonical
External Orbitals ... canonical
CAS-SCF ITERATIONS
MACRO-ITERATION 1:
---- THE CAS-SCF GRADIENT HAS CONVERGED ----
--- FINALIZING ORBITALS ---
---- DOING ONE FINAL ITERATION FOR PRINTING ----
MACRO-ITERATION 2:
--- All densities will be recomputed
CI-ITERATION 0:
CI-PROBLEM SOLVED
DENSITIES MADE
CI-ITERATION 0:
CI-PROBLEM SOLVED
DENSITIES MADE
N(occ)= 1.20000 0.80000
CASSCF RESULTS
DENSITY MATRIX
--------------
                  0          1
      0       1.200000   0.000000
      1       0.000000   0.800000
Trace of the electron density: 2.000000
SPIN-DENSITY MATRIX
-------------------
                  0          1
      0       0.600000   0.100000
      1       0.100000   0.400000
Trace of the spin density: 1.000000
MOLECULAR ORBITALS
------------------
                     0         1         2         3
                  -2.0      -1.0      -0.5       0.2
                   2.00000   1.20000   0.80000   0.00000
                  --------  --------  --------  --------
  0Be 1s          1.000000  0.000000  0.000000  0.000000
  0Be 2s          0.000000  1.000000  0.000000  0.000000
  0Be 3s          0.000000  0.000000  1.000000  0.000000
  0Be 4s          0.000000  0.000000  0.000000  1.000000
END OF CASSCF
""".splitlines()
    return lines


def bind(lines):
    mo = MolecularOrbitalsModule({}).parse(lines)["blocks"][0]
    return bind_casscf_density(lines, mo, mo["state_context"], mo["source"]["job_start_line"] - 1), mo


def test_original_casscf_ensemble_keeps_full_spin_rdm_and_actual_orbital_identity():
    result, mo = bind(fixture())
    assert mo["resolved_reference_type"] == "CASSCF"
    assert mo["reported_reference_type"] == "CASSCF"
    assert mo["spin_layout"] == "multiconfigurational"
    assert mo["channels"][0]["spin"] == "restricted"
    assert result["status"] == "matched", result
    assert result["scope"] == "state_averaged"
    assert result["active_mo_indices"] == [1, 2] and result["inactive_mo_indices"] == [0]
    assert result["electron_matrix"] == [[1.2, 0], [0, .8]]
    assert result["spin_matrix"] == [[.6, .1], [.1, .4]]
    assert result["electron_trace"] == 2 and result["spin_trace"] == 1
    assert result["expected_spin_trace"] == 1
    assert result["spin_projection"] == "maximum_ms_ensemble"
    assert result["states"] == [{"block": 0, "multiplicity": 1, "root": 0, "weight": .5},
                                {"block": 1, "multiplicity": 3, "root": 0, "weight": .5}]
    assert result["printed_precision"]["electron_matrix"]["decimal_places"] == [6]
    for key, heading in (("electron_matrix", "DENSITY MATRIX"), ("spin_matrix", "SPIN-DENSITY MATRIX"), ("mo_block", "MOLECULAR ORBITALS")):
        assert fixture()[result["source_lines"][key] - 1] == heading


@pytest.mark.parametrize("old,new", [
    ("Active Orbitals ... natural", "Active Orbitals ... canonical"),
    ("Active 1 - 2 (2 orbitals)", "Active 2 - 3 (2 orbitals)"),
    ("      0       1.200000   0.000000", "      0       1.100000   0.000000"),
    ("      0       1.200000   0.000000", "      0       1.200000"),
    ("Trace of the electron density: 2.000000", "Trace of the electron density: 3.000000"),
    ("ROOT=0 WEIGHT= 0.500000", "ROOT=0 WEIGHT= 0.400000"),
    ("CASSCF RESULTS", "CASSCF RESULTS\nCASSCF RESULTS"),
    ("---- THE CAS-SCF GRADIENT HAS CONVERGED ----", ""),
    ("---- THE CAS-SCF GRADIENT HAS CONVERGED ----", "THE CAS-SCF GRADIENT HAS NOT CONVERGED"),
    ("--- FINALIZING ORBITALS ---", ""),
    ("---- DOING ONE FINAL ITERATION FOR PRINTING ----", ""),
    ("--- All densities will be recomputed", ""),
    ("CI-PROBLEM SOLVED", ""),
    ("DENSITIES MADE", ""),
    ("N(occ)= 1.20000 0.80000", "N(occ)= 1.10000 0.90000"),
    ("N(occ)= 1.20000 0.80000", "N(occ)= 1.20000 0.80000\nMACRO-ITERATION 3:"),
    ("MOLECULAR ORBITALS", "NEVPT2 Results\nMOLECULAR ORBITALS"),
    ("MOLECULAR ORBITALS", "QD-NEVPT2 Results\nMOLECULAR ORBITALS"),
    ("MOLECULAR ORBITALS", "ORCA-CASSCF\nMOLECULAR ORBITALS"),
    ("MOLECULAR ORBITALS", "Program Version 6.1.0\nMOLECULAR ORBITALS"),
])
def test_unproven_original_matrix_association_fails_closed(old, new):
    lines = "\n".join(fixture()).replace(old, new).splitlines()
    result, _ = bind(lines)
    assert result["status"] == "unmatched"
    assert result["diagnostics"]


def test_duplicate_matrix_cells_are_not_silently_overwritten():
    lines = fixture()
    i = lines.index("      0       1.200000   0.000000")
    lines.insert(i, lines[i])
    result, _ = bind(lines)
    assert result["status"] == "unmatched"


@pytest.mark.parametrize("old,new", [
    ("SPIN-DENSITY MATRIX", "SPIN-DENSITY MATRIX (QD-NEVPT2 CORRECTED)"),
    ("      1       0.100000   0.400000", "      1       0.200000   0.400000"),
    ("      1       0.100000   0.400000", "      1       0.100001   0.400000"),
    ("Trace of the spin density: 1.000000", "Trace of the spin density: 2.000000"),
])
def test_unusable_spin_matrix_does_not_invalidate_matched_electron_density(old, new):
    result, _ = bind("\n".join(fixture()).replace(old, new).splitlines())
    assert result["status"] == "matched"
    assert result["spin_matrix"] is None and result["spin_diagnostics"]


def test_zero_weight_roots_do_not_make_one_populated_state_an_ensemble():
    lines = fixture()
    lines[lines.index("BLOCK 0 WEIGHT= 0.5000")] = "BLOCK 0 WEIGHT= 0.0000"
    lines[lines.index("ROOT=0 WEIGHT= 0.500000")] = "ROOT=0 WEIGHT= 0.000000"
    lines[lines.index("BLOCK 1 WEIGHT= 0.5000")] = "BLOCK 1 WEIGHT= 1.0000"
    lines[lines.index("ROOT=0 WEIGHT= 0.500000")] = "ROOT=0 WEIGHT= 1.000000"
    result, _ = bind(lines)
    assert result["status"] == "matched" and result["scope"] == "state_specific"
    assert result["spin_projection"] == "maximum_ms"
    assert result["spin_matrix"] is None  # Printed spin trace still belongs to old ensemble.


def test_source_consistency_includes_matched_casscf_without_relabeling_scf():
    lines = fixture()
    _, mo = bind(lines)
    basis = {"block_index": 0, "source_start_line": 6, "status": "complete",
             "counts": {"spherical_ao_count": 4}, "geometry": {"atoms": [{"index": 0, "element": "Be"}]},
             "definitions": [{"definition_index": 0, "shells": [{"angular_momenta": [0]}] * 4}],
             "atom_definitions": [{"atom_index": 0, "element": "Be", "definition_index": 0, "status": "resolved"}]}
    data = {"molecular_orbitals": {"blocks": [mo]}, "basis_definitions": {"blocks": [basis]}}
    source = build_wavefunction_sources(data, lines)["sources"][0]
    assert source["status"] == "printed_data_consistent", source["diagnostics"]
    assert source["casscf_density"]["status"] == "matched"
    assert source["resolved_reference_type"] == "CASSCF"
    assert source["numerical_field_validation"] == "not_performed"
    broken = deepcopy(data)
    broken["molecular_orbitals"]["blocks"][0]["channels"][0]["occupations"][1] = 1.1
    source = build_wavefunction_sources(broken, lines)["sources"][0]
    assert source["status"] == "incomplete_or_inconsistent"
    assert source["casscf_density"]["status"] == "unmatched"


def test_echoed_setup_or_old_scf_spins_cannot_supply_casscf_evidence():
    lines = fixture()
    lines[lines.index("SYSTEM-SPECIFIC SETTINGS:")] = "| 1> SYSTEM-SPECIFIC SETTINGS:"
    result, _ = bind(lines)
    assert result["status"] == "unmatched"
    lines = fixture()
    lines[9:9] = ["Number of Alpha Electrons .... 3", "Number of Beta Electrons .... 1"]
    _, mo = bind(lines)
    assert "reported_alpha_electrons" not in mo["state_context"]
    assert "reported_beta_electrons" not in mo["state_context"]
