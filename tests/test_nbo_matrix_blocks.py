from pathlib import Path

import pytest

from orca_parser.modules.nbo import (
    NBOModule,
    _parse_atom_matrix_blocks,
    _parse_nlmo_bond_orders,
    _parse_wiberg,
)


def _matrix() -> list[str]:
    return [
        "",
        "     Atom    1       2",
        "     ---- ------  ------",
        "   1.  C  0.0000  1.2500",
        "   2.  N  1.2500  0.0000",
        "   3.  O -0.0200  0.0800",
        "   4.  H  0.0000  0.7500",
        "",
        "     Atom    3       4",
        "     ---- ------  ------",
        "   1.  C -0.0200  0.0000",
        "   2.  N  0.0800  0.7500",
        "   3.  O  0.0000  0.5000",
        "   4.  H  0.5000  0.0000",
        "",
        "",
    ]


def _totals() -> list[str]:
    return [
        "",
        "     Atom    1",
        "     ---- ------",
        "   1.  C  1.2300",
        "   2.  N  2.0800",
        "   3.  O  0.5600",
        "   4.  H  1.2500",
        "",
    ]


def test_column_blocks_merge_and_totals_do_not_become_matrix_values() -> None:
    lines = [*_matrix(), " Wiberg bond index, Totals by atom:", *_totals(), " NBI: Natural Binding Index", *_matrix()]
    result = _parse_wiberg(lines, 0)
    matrix = result["matrix"]
    assert len(matrix) == 4
    assert [row["values"] for row in matrix] == [
        [0.0, 1.25, -0.02, 0.0],
        [1.25, 0.0, 0.08, 0.75],
        [-0.02, 0.08, 0.0, 0.5],
        [0.0, 0.75, 0.5, 0.0],
    ]
    assert matrix[0]["atom"] == matrix[0]["atom_nbo_index"] == 1
    assert matrix[0]["atom_orca_index"] == 0
    assert matrix[-1]["atom_orca_index"] == 3
    assert [row["total"] for row in result["totals_by_atom"]] == [1.23, 2.08, 0.56, 1.25]


def test_reported_column_ids_missing_cells_and_signed_exponents_are_preserved() -> None:
    lines = [
        " Atom 3 5",
        " 2. N -2.000D-02 *****",
        " 4. Br 0.0000 +8.0e-02",
        "",
        " Atom 1 2",
        " 2. N 1.2500 0.0000",
        "",
        " Another analysis:",
        " Atom 4",
        " 2. N 99.0000",
    ]
    matrix, end = _parse_atom_matrix_blocks(lines, 0)
    assert [row["atom"] for row in matrix] == [2, 4]
    assert matrix[0]["values"] == [1.25, 0.0, -0.02, None, None]
    assert matrix[1]["values"] == [None, None, 0.0, None, 0.08]
    assert lines[end] == " Another analysis:"


def test_conflicting_printed_cells_and_asymmetric_values_are_not_overwritten() -> None:
    matrix, _ = _parse_atom_matrix_blocks([
        " Atom 1 2",
        " 1. C 0.0 1.0",
        " 2. N 1.1 0.0",
        "",
        " Atom 2",
        " 1. C 1.2",
    ], 0)
    assert matrix[0]["values"] == [0.0, 1.0]
    assert matrix[1]["values"] == [1.1, 0.0]
    assert matrix[0]["value_conflicts"] == [{
        "column_nbo_index": 2, "column_orca_index": 1, "values": [1.0, 1.2],
    }]


def test_nlmo_matrix_follows_individual_lmo_table_and_retains_negative_values() -> None:
    lines = [
        " Hybridization/Polarization Analysis of NLMOs in NAO Basis:",
        " Individual LMO bond orders greater than 0.002 in magnitude,",
        "  1  2  3  0.1250  0.2250",
        "",
        " Atom-Atom Net Linear NLMO/NPA Bond Orders:",
        *_matrix(),
        " Linear NLMO/NPA Bond Orders, Totals by Atom:",
        *_totals(),
        " NBO/NLMO STERIC ANALYSIS:",
    ]
    result = _parse_nlmo_bond_orders(lines, 0)
    assert len(result["nlmo_bond_order_matrix"]) == 4
    assert result["nlmo_bond_order_matrix"][0]["values"] == [0.0, 1.25, -0.02, 0.0]
    assert result["nlmo_bond_order_totals"][-1]["total_bond_order"] == 1.25


@pytest.mark.parametrize("boundary", [
    " NBO/NLMO STERIC ANALYSIS:",
    " NATURAL BOND ORBITAL ANALYSIS, beta spin orbitals:",
    " ******** NBO 7.0 ********",
    " Hybridization/Polarization Analysis of NLMOs in NAO Basis, Beta Spin:",
])
def test_nlmo_lookup_does_not_borrow_from_next_block_or_spin(boundary: str) -> None:
    lines = [" Hybridization/Polarization Analysis of NLMOs in NAO Basis:", boundary, " Atom-Atom Net Linear NLMO/NPA Bond Orders:", *_matrix()]
    assert _parse_nlmo_bond_orders(lines, 0) == {}


def test_nbo_module_uses_all_column_blocks_for_every_bond_matrix() -> None:
    lines = [
        " ******** NBO 7.0 ********",
        " Mayer-Mulliken bond order matrix:", *_matrix(),
        " Mayer-Mulliken atomic valencies:", *_totals(),
        " Wiberg bond index matrix in the NAO basis:", *_matrix(),
        " Wiberg bond index, Totals by atom:", *_totals(),
        " NBI: Natural Binding Index (NCU strength parameters)", *_matrix(),
        " NATURAL LOCALIZED MOLECULAR ORBITAL (NLMO) ANALYSIS:",
        " Hybridization/Polarization Analysis of NLMOs in NAO Basis:",
        " Individual LMO bond orders greater than 0.002 in magnitude,",
        " Atom-Atom Net Linear NLMO/NPA Bond Orders:", *_matrix(),
        " Linear NLMO/NPA Bond Orders, Totals by Atom:", *_totals(),
        " NBO/NLMO STERIC ANALYSIS:",
    ]
    data = NBOModule({}).parse(lines)
    matrices = [
        data["nbo_mayer_mulliken_bond_orders"],
        data["wiberg_bond_indices"]["matrix"],
        data["natural_binding_index"],
        data["nlmo_bond_orders"]["nlmo_bond_order_matrix"],
    ]
    for matrix in matrices:
        assert len(matrix) == 4
        assert [len(row["values"]) for row in matrix] == [4, 4, 4, 4]
        assert matrix[1]["values"][3] == 0.75


def test_retained_44_atom_output_has_all_five_column_blocks() -> None:
    sample = Path(__file__).resolve().parents[1] / "sample_outs/Diox/TDDFT/RDB_vinyl_a_TDDFT_Diox.out"
    if not sample.is_file():
        pytest.skip("Retained RDB vinyl output is unavailable")
    lines = sample.read_text(encoding="utf-8", errors="replace").splitlines()
    data = NBOModule({}).parse(lines)
    matrices = [
        data["nbo_mayer_mulliken_bond_orders"],
        data["wiberg_bond_indices"]["matrix"],
        data["natural_binding_index"],
        data["nlmo_bond_orders"]["nlmo_bond_order_matrix"],
    ]
    for matrix in matrices:
        assert len(matrix) == 44
        assert {len(row["values"]) for row in matrix} == {44}
        assert all(value is not None for row in matrix for value in row["values"])
        assert matrix[-1]["atom_orca_index"] == 43
    assert matrices[1][9]["values"][10] == 1.3865
    assert matrices[1][42]["values"][43] == 0.0006
    assert matrices[3][0]["values"][3] == -0.0387
    assert len(data["wiberg_bond_indices"]["totals_by_atom"]) == 44
    assert len(data["nlmo_bond_orders"]["nlmo_bond_order_totals"]) == 44
