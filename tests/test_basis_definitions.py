"""Printed-basis identity and completeness tests; no field evaluation."""

from __future__ import annotations

import json

import pytest

from orca_parser.modules.basis_definitions import (
    BasisDefinitionsModule,
    PLUGIN_BUNDLE,
    find_geometry_before,
)


def _frame(element="C", atomic_number=6, x="0.000000"):
    return [
        "CARTESIAN COORDINATES (A.U.)", "----------------------------",
        "  NO LB      ZA    FRAG     MASS         X           Y           Z",
        f"   0 {element}  {atomic_number}.0000    0    12.011   {x}    0.000000   0.000000",
        "", "BASIS SET INFORMATION", "---------------------",
        "There are 1 groups of distinct atoms", "",
        f" Group 1 Type {element} : test basis",
        f"Atom 0{element} basis set group => 1", "",
    ]


def _basis(selector="C", shells=None, context=None, terminator="end;"):
    return ["BASIS SET IN INPUT FORMAT", "-------------------------", "",
            *(context or []), f"NewGTO {selector}",
            *(shells if shells is not None else ["S 1", "1 2.5000000000 1.0000000000"]),
            *([terminator] if terminator else []), ""]


def _parse(lines):
    result = BasisDefinitionsModule({}).parse(lines)
    assert result is not None
    return result


def _codes(block):
    return {d["code"] for d in block["diagnostics"]}


def test_complete_definition_retains_raw_precision_and_geometry():
    lines = ["Program Version 6.1.0", *_frame(), *_basis(shells=[
        "S 2", "1 2.5000000000 -0.1234567890", "2 1.2D-02 1.0000000000",
        "P 1", "1 1.0000000000 1.0000000000",
        "D 1", "1 1.0000000000 1.0000000000",
        "F 1", "1 1.0000000000 1.0000000000",
        "G 1", "1 1.0000000000 1.0000000000",
    ])]
    result = _parse(lines)
    block = result["blocks"][0]
    assert block["status"] == "complete"
    assert block["counts"]["spherical_ao_count"] == 25
    assert block["geometry"]["atoms"][0]["ZA"] == 6
    assert block["geometry"]["atoms"][0]["printed_coordinate_precision"][0]["decimal_places"] == 6
    definition = block["definitions"][0]
    assert definition["coefficient_convention"] == "unmodified ORCA input coefficients"
    primitive = definition["shells"][0]["primitives"][0]
    assert primitive["coefficients"] == [-0.1234567890]
    assert primitive["printed_tokens"]["coefficients"] == ["-0.1234567890"]
    assert lines[primitive["source_line"] - 1] == primitive["raw_line"]
    exponent = definition["shells"][0]["primitives"][1]
    assert exponent["exponent"] == 0.012
    assert exponent["printed_precision"]["exponent"]["decimal_resolution_power"] == -3
    json.dumps(result, allow_nan=False)


def test_auxiliary_headers_never_become_orbital_definitions():
    aux = _basis("C", ["S 1", "1 999.0 1.0"])
    aux[0] = "AUXILIARY/J BASIS SET IN INPUT FORMAT"
    result = _parse([*_frame(), *_basis(), *aux])
    assert len(result["blocks"]) == 1
    assert len(result["blocks"][0]["definitions"]) == 1
    assert BasisDefinitionsModule({}).parse(aux) is None


def test_preserves_repeated_basis_frames_without_borrowing_later_coordinates():
    lines = [*_frame(x="1.000000"), *_basis(), *_frame(x="2.000000"), *_basis()]
    blocks = _parse(lines)["blocks"]
    assert len(blocks) == 2
    assert [b["geometry"]["atoms"][0]["x"] for b in blocks] == [1.0, 2.0]
    assert blocks[0]["source_end_line"] < blocks[1]["source_start_line"]


def test_new_job_without_geometry_does_not_borrow_previous_job():
    lines = [*_frame(), *_basis(), "Program Version 6.1.0", *_basis()]
    block = _parse(lines)["blocks"][1]
    assert block["geometry"]["status"] == "unknown"
    assert block["status"] == "partial"
    assert block["counts"]["spherical_ao_count"] is None


def test_helper_uses_nearest_frame_and_explicit_job_boundary():
    lines = [*_frame(x="1.000000"), "MOLECULAR ORBITALS", *_frame(x="2.000000")]
    boundary = lines.index("MOLECULAR ORBITALS")
    assert find_geometry_before(lines, boundary)["atoms"][0]["x"] == 1.0
    assert find_geometry_before(lines, boundary, boundary)["status"] == "unknown"
    assert find_geometry_before(lines, len(lines))["atoms"][0]["x"] == 2.0


def test_numeric_newgto_is_atomic_number_not_atom_index():
    block = _parse([*_frame(), *_basis("6", context=["# Basis set for element : C"])])["blocks"][0]
    selector = block["definitions"][0]["selector"]
    assert selector["kind"] == "atomic_number"
    assert selector["atomic_number"] == 6
    assert "atom_index" not in selector
    assert block["atom_definitions"][0]["atom_index"] == 0
    assert block["status"] == "complete"


def test_atom_specific_selector_requires_explicit_printed_context():
    block = _parse([*_frame(), *_basis("0", context=["# Basis set for atom : 0"])])["blocks"][0]
    assert block["definitions"][0]["selector"]["kind"] == "atom"
    assert block["definitions"][0]["selector"]["atom_index"] == 0
    assert block["status"] == "complete"


def test_members_definition_maps_explicit_atoms():
    lines = [*_frame(), "BASIS SET IN INPUT FORMAT", "# Members: C 0", "S 1", "1 1.0 1.0", "end;"]
    block = _parse(lines)["blocks"][0]
    assert block["definitions"][0]["selector"]["atom_indices"] == [0]
    assert block["status"] == "complete"


@pytest.mark.parametrize("label", ["SP", "L"])
def test_combined_sp_and_numeric_high_angular_momentum(label):
    block = _parse([*_frame(), *_basis(shells=[
        f"{label} 1", "1 1.0 0.5 0.7", "H 1", "1 1.0 1.0", "8 1", "1 1.0 1.0",
    ])])["blocks"][0]
    assert block["status"] == "complete"
    assert block["counts"]["spherical_ao_count"] == 4 + 11 + 17
    assert block["definitions"][0]["shells"][0]["angular_momenta"] == [0, 1]
    assert block["definitions"][0]["shells"][-1]["angular_momenta"] == [8]


def test_unknown_shell_and_extra_columns_are_preserved_as_partial():
    block = _parse([*_frame(), *_basis(shells=["UNKNOWN 1", "1 1.0 0.1 0.2 0.3"])])["blocks"][0]
    shell = block["definitions"][0]["shells"][0]
    assert shell["primitives"][0]["coefficients"] == [0.1, 0.2, 0.3]
    assert shell["coefficient_columns"] == 3
    assert shell["status"] == "partial"
    assert block["counts"]["spherical_ao_count"] is None


def test_truncated_shell_and_missing_end_are_partial():
    block = _parse([*_frame(), *_basis(shells=["S 2", "1 1.0 1.0"], terminator=None)])["blocks"][0]
    definition = block["definitions"][0]
    assert definition["status"] == "partial"
    assert "unterminated_definition" in {x["code"] for x in definition["diagnostics"]}
    assert "truncated_primitive_rows" in {x["code"] for x in definition["shells"][0]["diagnostics"]}


@pytest.mark.parametrize("line", ["1 -1.0 0.5", "1 NaN 1.0", "1 1.0 Inf", "1 1.0"])
def test_invalid_primitive_preserved_without_nonfinite_json(line):
    block = _parse([*_frame(), *_basis(shells=["S 1", line])])["blocks"][0]
    assert block["status"] == "partial"
    assert block["definitions"][0]["shells"][0]["primitives"][0]["raw_line"] == line
    json.dumps(block, allow_nan=False)


def test_duplicate_definitions_and_group_mapping_are_ambiguous():
    lines = [*_frame(), *_basis(), *_basis()[3:]]
    block = _parse(lines)["blocks"][0]
    assert "ambiguous_atom_definition" in _codes(block)
    assert block["counts"]["spherical_ao_count"] is None
    prefix = _frame()
    prefix.insert(-1, "Atom 0C basis set group => 1")
    assert "duplicate_atom_group_mapping" in _codes(_parse([*prefix, *_basis()])["blocks"][0])


def test_element_mismatch_does_not_bind_definition():
    prefix = [x.replace("Atom 0C", "Atom 0N") for x in _frame()]
    block = _parse([*prefix, *_basis()])["blocks"][0]
    assert "atom_group_element_mismatch" in _codes(block)
    assert block["status"] == "partial"


def test_plugin_self_registration_contract():
    assert PLUGIN_BUNDLE.parser_sections[0].key == "basis_definitions"
    assert PLUGIN_BUNDLE.parser_sections[0].module_class is BasisDefinitionsModule


def test_conflicting_selector_comment_remains_ambiguous():
    block = _parse([*_frame(), *_basis("6", context=["# Basis set for element : N"])])["blocks"][0]
    assert "selector_context_element_mismatch" in _codes(block)
    assert block["status"] == "partial"


def test_members_cannot_silently_reference_absent_atoms():
    lines = [*_frame(), "BASIS SET IN INPUT FORMAT", "# Members: C 0 C 4", "S 1", "1 1.0 1.0", "end;"]
    block = _parse(lines)["blocks"][0]
    assert "invalid_member_atom_indices" in _codes(block)
    assert block["status"] == "partial"


def test_orca_job_banner_blocks_geometry_inheritance():
    lines = [*_frame(), *_basis(), "* O R C A *", *_basis()]
    block = _parse(lines)["blocks"][1]
    assert block["geometry"]["status"] == "unknown"
    assert block["status"] == "partial"
