import math

import pytest

from orca_parser.modules.molecular_orbitals import MolecularOrbitalsModule, PLUGIN_BUNDLE


def page(indices, rows, energies=None, occupations=None):
    energies = energies or [-1 / (index + 1) for index in indices]
    occupations = occupations or [2 if index == 0 else 0 for index in indices]
    return ["                  " + "".join(f"{index:10d}" for index in indices),
            "                " + "".join(f"{value:10.5f}" for value in energies),
            "                " + "".join(f"{value:10.5f}" for value in occupations),
            "                " + "  --------" * len(indices),
            *[f"  {atom}{symbol:<3} {label:<9}" + "".join(f"{value:10.6f}" for value in values) for atom, symbol, label, values in rows]]


def parse(body, header="MOLECULAR ORBITALS (RHF)", tail=True):
    lines = ["unrelated previous content", header, "------------------", *body]
    if tail:
        lines += ["", "************************", "MULLIKEN POPULATION ANALYSIS", "12 99 8", "irrelevant trailing text"]
    return MolecularOrbitalsModule({}).parse(lines)


def test_self_registering_section_and_absence():
    assert PLUGIN_BUNDLE.parser_sections[0].key == "molecular_orbitals"
    assert PLUGIN_BUNDLE.parser_sections[0].module_class is MolecularOrbitalsModule
    assert MolecularOrbitalsModule({}).parse(["ORBITAL ENERGIES", "0 2 -1 -27"]) is None


def test_rhf_pages_keep_zero_based_indices_ao_order_zero_values_and_precision():
    first = page([0, 1], [(0, "O", "1s", [1, 0]), (0, "O", "1pz", [0, -0.0]), (1, "H", "1s", [.123456, -.234567])])
    second = page([2], [(0, "O", "1s", [.3]), (0, "O", "1pz", [.4]), (1, "H", "1s", [.5])])
    result = parse(first + second)
    block, = result["blocks"]
    channel, = block["channels"]
    assert result["index_base"] == 0 and block["status"] == "complete"
    assert block["source"]["line_start"] == 2
    assert block["source"]["line_end"] < len(first + second) + 5
    assert channel["spin"] == "restricted" and channel["shape"] == [3, 3]
    assert channel["mo_indices"] == [0, 1, 2]
    assert channel["coefficients"] == [[1, 0, .3], [0, -0.0, .4], [.123456, -.234567, .5]]
    assert math.copysign(1, channel["coefficients"][1][1]) == -1
    assert [row["atom_index"] for row in channel["ao_rows"]] == [0, 0, 1]
    assert [row["label"] for row in channel["ao_rows"]] == ["1s", "1pz", "1s"]
    assert channel["printed_precision"]["coefficients"]["decimal_places"] == [6]
    assert channel["printed_precision"]["energies_Eh"]["decimal_places"] == [5]
    assert len(channel["column_blocks"]) == 2


def test_unlabelled_uhf_restart_is_the_only_implicit_alpha_beta_pair():
    alpha = page([0, 1], [(0, "N", "1s", [.6, .2]), (0, "N", "1px", [.4, -.3])], occupations=[1, 0])
    beta = page([0, 1], [(0, "N", "1s", [.7, .1]), (0, "N", "1px", [.3, -.2])], occupations=[1, 0])
    block = parse(alpha + [""] + beta, "MOLECULAR ORBITALS (UHF)")["blocks"][0]
    assert block["status"] == "complete"
    assert [channel["spin"] for channel in block["channels"]] == ["alpha", "beta"]
    assert block["channels"][0]["coefficients"][0] == [.6, .2]
    assert block["channels"][1]["coefficients"][0] == [.7, .1]
    assert block["channels"][1]["source"]["line_start"] > block["channels"][0]["source"]["line_end"]
    unknown = parse(alpha + beta, "MOLECULAR ORBITALS")["blocks"][0]
    assert unknown["status"] == "ambiguous"
    assert all(channel["spin"] == "unassigned" for channel in unknown["channels"])


def test_ao_occurrences_reappear_after_missing_pages_and_late_rows_are_padded():
    first = page([0, 1], [(0, "O", "1s", [.1, -0.0]), (0, "O", "1s", [.2, .3]), (1, "H", "1s", [.4, .5])])
    second = page([3, 4], [(1, "H", "1s", [.6, .7]), (0, "O", "1s", [.8, .9]), (2, "C", "2s", [.5, .6])])
    second[-1] = "2C 2s ******** 0.600000"
    third = page([5, 6], [(0, "O", "1s", [.15, .16]), (0, "O", "1s", [.17, .18])])
    channel, = parse(first + second + third)["blocks"][0]["channels"]

    assert channel["mo_indices"] == [0, 1, 3, 4, 5, 6]
    assert channel["shape"] == [4, 6]
    assert channel["status"] == "partial"
    assert channel["coefficients"] == [
        [.1, -0.0, .8, .9, .15, .16],
        [.2, .3, None, None, .17, .18],
        [.4, .5, .6, .7, None, None],
        [None, None, None, .6, None, None],
    ]
    assert math.copysign(1, channel["coefficients"][0][1]) == -1
    assert channel["missing_coefficient_count"] == 9
    assert [(row["atom_index"], row["label"], row["occurrence"]) for row in channel["ao_rows"]] == [
        (0, "1s", 0), (0, "1s", 1), (1, "1s", 0), (2, "2s", 0),
    ]
    assert channel["ao_rows"][-1]["source_line"] == 3 + len(first) + len(second)
    assert [column["ao_row_count"] for column in channel["column_blocks"]] == [3, 3, 2]
    assert [diagnostic["code"] for diagnostic in channel["diagnostics"]] == [
        "repeated_ao_identity", "printed_overflow", "repeated_ao_identity",
        "inconsistent_ao_rows", "inconsistent_ao_rows", "noncontiguous_mo_indices",
    ]


def test_rohf_shared_spatial_set_does_not_require_double_occupations():
    block = parse(page([0, 1], [(0, "N", "1s", [.5, .5]), (0, "N", "1pz", [-.5, .5])], occupations=[1, 0]),
                  "MOLECULAR ORBITALS (RHF, ROHF)")["blocks"][0]
    assert block["status"] == "complete" and block["reference_type"] == "RHF/ROHF"
    assert block["channels"][0]["occupations"] == [1, 0]
    assert block["channels"][0]["spin"] == "restricted"


def test_explicit_spin_labels_and_scientific_fortran_precision():
    data = page([0], [(0, "C", "1g+4", [.012345])], occupations=[1])
    data[-1] = "0C 1g+4 1.2345D-02"
    block = parse(["SPIN UP ORBITALS", *data, "SPIN DOWN ORBITALS", *data], "MOLECULAR ORBITALS (UHF)")["blocks"][0]
    assert block["status"] == "complete"
    assert [channel["spin"] for channel in block["channels"]] == ["alpha", "beta"]
    precision = block["channels"][0]["printed_precision"]["coefficients"]
    assert precision["notation"] == ["scientific"] and precision["decimal_places"] == [4]
    assert precision["exponent_range"] == [-2, -2]


def test_ao_rows_with_absent_or_empty_values_leave_index_and_spin_boundaries():
    first = page([0], [(0, "C", "1s", [.2])], occupations=[1])
    second = page([1], [(0, "C", "1s", [.4])], occupations=[0])
    beta_page = page([0], [(0, "C", "1s", [.5]), (0, "C", "1pz", [.6])], occupations=[1])
    absent = "  0C 1pz"
    empty = "  0C 1pz \u2003"
    body = ["SPIN UP ORBITALS", *first, "\u2003\t", absent, *second, empty, "SPIN DOWN ORBITALS", *beta_page]
    block, = parse(body, "MOLECULAR ORBITALS (UHF)")["blocks"]
    alpha, beta = block["channels"]

    assert [alpha["spin"], beta["spin"]] == ["alpha", "beta"]
    assert alpha["mo_indices"] == [0, 1]
    assert alpha["coefficients"] == [[.2, .4], [None, None]]
    assert alpha["ao_rows"][1]["printed_label"] == "0C 1pz"
    first_missing_line = body.index(absent) + 4
    second_missing_line = body.index(empty) + 4
    assert alpha["ao_rows"][1]["source_line"] == first_missing_line
    assert [(row["code"], row["source_line"], row["raw_line"]) for row in alpha["diagnostics"]] == [
        ("numeric_column_count", first_missing_line, ""),
        ("numeric_column_count", second_missing_line, ""),
    ]
    assert beta["mo_indices"] == [0]
    assert beta["coefficients"] == [[.5], [.6]]


def test_missing_ao_row_on_later_page_is_null_never_zero_or_dropped():
    block = parse(page([0], [(0, "C", "1s", [.6]), (0, "C", "1pz", [0])]) + page([1], [(0, "C", "1s", [.4])]))["blocks"][0]
    channel = block["channels"][0]
    assert block["status"] == "partial" and channel["shape"] == [2, 2]
    assert channel["coefficients"] == [[.6, .4], [0, None]]
    assert channel["missing_coefficient_count"] == 1
    assert any(item["code"] == "inconsistent_ao_rows" for item in channel["diagnostics"])


def test_reordered_and_later_extra_ao_rows_are_retained_with_diagnostics():
    block = parse(page([0], [(0, "O", "1s", [.1]), (0, "O", "1px", [.2])]) +
                  page([1], [(0, "O", "1px", [.3]), (0, "O", "1s", [.4]), (0, "O", "1py", [.5])]))["blocks"][0]
    channel = block["channels"][0]
    assert block["status"] == "partial"
    assert channel["coefficients"] == [[.1, .4], [.2, .3], [None, .5]]


@pytest.mark.parametrize("text,code", [("******** 0.500000", "printed_overflow"), ("NaN 0.500000", "malformed_numeric_row"),
                                      ("1e999 0.500000", "nonfinite_value"), ("0.1+0.2i 0.5", "unsupported_complex_coefficients"),
                                      ("(0.1,0.2) 0.5", "unsupported_complex_coefficients"), ("0.100000", "numeric_column_count")])
def test_malformed_or_unsupported_coefficients_never_produce_unflagged_matrix(text, code):
    data = page([0, 1], [(0, "C", "1s", [.1, .5])])
    data[-1] = "0C 1s " + text
    block = parse(data)["blocks"][0]
    channel = block["channels"][0]
    assert block["status"] in {"partial", "unsupported"}
    assert any(item["code"] == code for item in channel["diagnostics"])
    assert any(value is None for value in channel["coefficients"][0])
    assert all(value is None or math.isfinite(value) for value in channel["coefficients"][0])


def test_unknown_complex_header_and_ao_label_have_explicit_diagnostics():
    block = parse(page([0], [(0, "C", "spinor:j=1/2", [.5])]), "MOLECULAR ORBITALS (COMPLEX SPINOR)")["blocks"][0]
    assert block["status"] == "unsupported"
    assert any(item["code"] == "unsupported_complex_header" for item in block["diagnostics"])
    assert any(item["code"] == "unsupported_ao_label" for item in block["channels"][0]["diagnostics"])


def test_independent_print_blocks_never_replace_truncated_later_block():
    complete = ["MOLECULAR ORBITALS (RHF)", *page([0], [(0, "H", "1s", [1])]), "FINAL SINGLE POINT ENERGY -1"]
    partial = ["MOLECULAR ORBITALS (UHF)", *page([0], [(0, "H", "1s", [.9])], occupations=[1])]
    blocks = MolecularOrbitalsModule({}).parse(complete + partial)["blocks"]
    assert len(blocks) == 2 and blocks[0]["status"] == "complete"
    assert blocks[1]["status"] != "complete"
    assert blocks[0]["id"] != blocks[1]["id"]
    assert blocks[1]["channels"][0]["coefficients"] == [[.9]]
    assert any(item["code"] == "unterminated_mo_block" for item in blocks[1]["diagnostics"])
    assert any(item["code"] == "incomplete_uhf_pair" for item in blocks[1]["diagnostics"])


def test_rhf_restart_and_third_uhf_table_remain_separate_and_ambiguous():
    data = page([0], [(0, "C", "1s", [.5])])
    for header, count in [("MOLECULAR ORBITALS (RHF)", 2), ("MOLECULAR ORBITALS (UHF)", 3)]:
        block = parse(data * count, header)["blocks"][0]
        assert block["status"] == "ambiguous"
        assert len(block["channels"]) == count


def test_eliminated_linear_dependencies_do_not_require_square_printed_matrix():
    block = parse(page([0, 1], [(0, "C", "1s", [.5, .1]), (0, "C", "2s", [.2, .3]), (0, "C", "3s", [.4, .6])]))["blocks"][0]
    assert block["status"] == "complete" and block["channels"][0]["shape"] == [3, 2]
    assert "wavefunction completeness" in block["completeness_scope"]


def test_unlabelled_single_occupancy_does_not_invent_spin_from_global_context():
    data = ["MOLECULAR ORBITALS", *page([0], [(0, "H", "1s", [1])], occupations=[1]), "MULLIKEN ANALYSIS"]
    block = MolecularOrbitalsModule({"is_uhf": True}).parse(data)["blocks"][0]
    assert block["status"] == "ambiguous" and block["channels"][0]["spin"] == "unassigned"


@pytest.mark.parametrize("reference,layout", [("RHF", "restricted_closed_shell"), ("RKS", "restricted_closed_shell"),
                                             ("ROHF", "restricted_open_shell"), ("ROKS", "restricted_open_shell"),
                                             ("UHF", "unrestricted"), ("UKS", "unrestricted")])
def test_all_six_reference_headers_preserve_hf_vs_ks_and_spin_layout(reference, layout):
    data = page([0, 1], [(0, "C", "1s", [.1, .2]), (0, "C", "1pz", [.2, .1])], occupations=[1, .25])
    body = data + data if reference in {"UHF", "UKS"} else data
    block = parse(body, f"MOLECULAR ORBITALS ({reference})")["blocks"][0]
    assert block["status"] == "complete" and block["reference_type"] == reference
    assert block["resolved_reference_type"] == reference and block["spin_layout"] == layout
    assert block["channels"][0]["occupations"] == [1, .25]
    assert len(block["channels"]) == (2 if layout == "unrestricted" else 1)
    if layout == "restricted_open_shell":
        assert block["spin_density_reconstruction"]["status"] == "requires_explicit_occupation_convention"


@pytest.mark.parametrize("reported", ["RHF", "ROHF"])
def test_combined_header_uses_nearest_reported_reference_within_same_job(reported):
    data = page([0, 1], [(0, "N", "1s", [.5, .1])], occupations=[1, .25])
    lines = ["Program Version 6.1", "Hartree-Fock type HFTyp .... UHF", f"hf_type = {reported}",
             "MOLECULAR ORBITALS (RHF, ROHF)", *data, "MULLIKEN ANALYSIS"]
    block = MolecularOrbitalsModule({}).parse(lines)["blocks"][0]
    assert block["status"] == "complete" and block["header_reference_type"] == "RHF/ROHF"
    assert block["reported_reference_type"] == reported and block["resolved_reference_type"] == reported
    assert block["reference_source"]["line"] == 3
    assert block["channels"][0]["spin"] == "restricted"


def test_reported_reference_does_not_cross_job_boundary_or_infer_ks_from_dft_words():
    lines = ["HFTyp ROHF", "$new_job", "Program Version 6.1", "DFT density functional method", "MOLECULAR ORBITALS (RHF, ROHF)",
             *page([0], [(0, "N", "1s", [.5])], occupations=[1]), "MULLIKEN ANALYSIS"]
    block = MolecularOrbitalsModule({"is_uhf": False}).parse(lines)["blocks"][0]
    assert block["reported_reference_type"] is None and block["resolved_reference_type"] is None
    assert block["spin_layout"] == "unknown" and block["source"]["job_start_line"] == 3
    assert block["channels"][0]["spin"] == "restricted"


def test_conflicting_reported_reference_and_header_is_ambiguous():
    lines = ["HFTyp UKS", "MOLECULAR ORBITALS (RHF)", *page([0], [(0, "C", "1s", [1])]), "MULLIKEN ANALYSIS"]
    block = MolecularOrbitalsModule({}).parse(lines)["blocks"][0]
    assert block["status"] == "ambiguous"
    assert block["header_reference_type"] == "RHF" and block["reported_reference_type"] == "UKS"


def test_generic_header_uses_effective_unrestricted_reference_and_requires_both_spins():
    data = page([0], [(0, "H", "1s", [1])], occupations=[1])
    lines = ["HFTyp .... UHF", "MOLECULAR ORBITALS", "SPIN UP ORBITALS", *data, "MULLIKEN ANALYSIS"]
    block = MolecularOrbitalsModule({}).parse(lines)["blocks"][0]
    assert block["status"] != "complete"
    assert any(item["code"] == "incomplete_uhf_pair" for item in block["diagnostics"])
    paired = MolecularOrbitalsModule({}).parse(["HFTyp .... UHF", "MOLECULAR ORBITALS", *data, *data, "MULLIKEN ANALYSIS"])["blocks"][0]
    assert paired["status"] == "complete"
    assert [channel["spin"] for channel in paired["channels"]] == ["alpha", "beta"]


def test_input_requested_reference_and_high_spin_are_not_effective_output_evidence():
    lines = ["%scf", "HFTyp ROKS", "ROHF_case HIGHSPIN", "end", "| 4> HFTyp ROKS",
             "# HFTyp ROKS", "MOLECULAR ORBITALS (RHF, ROHF)",
             *page([0], [(0, "H", "1s", [1])], occupations=[1]), "MULLIKEN ANALYSIS"]
    block = MolecularOrbitalsModule({}).parse(lines)["blocks"][0]
    assert block["resolved_reference_type"] is None
    assert "rohf_case" not in block["state_context"]


def test_state_evidence_does_not_cross_reference_or_job_boundaries():
    data = page([0], [(0, "H", "1s", [1])], occupations=[1])
    lines = ["HFTyp .... ROHF", "ROHF case .... HIGHSPIN", "Number of Alpha Electrons ... 1",
             "Number of Beta Electrons ... 0", "HFTyp .... ROHF", "MOLECULAR ORBITALS (ROHF)", *data,
             "MULLIKEN ANALYSIS", "$new_job", "MOLECULAR ORBITALS (ROHF)", *data, "MULLIKEN ANALYSIS"]
    blocks = MolecularOrbitalsModule({}).parse(lines)["blocks"]
    assert all("rohf_case" not in block["state_context"] and "reported_alpha_electrons" not in block["state_context"] for block in blocks)


def test_reference_mentions_are_not_effective_declarations_and_casscf_replaces_prior_scf():
    data = page([0], [(0, "He", "1s", [1])])
    lines = ["Requested input HFTyp UHF", "MOLECULAR ORBITALS (RHF, ROHF)", *data, "MULLIKEN ANALYSIS",
             "HFTyp .... RHF", "HFTyp .... CASSCF", "MOLECULAR ORBITALS", *data, "MULLIKEN ANALYSIS"]
    blocks = MolecularOrbitalsModule({}).parse(lines)["blocks"]
    assert blocks[0]["reported_reference_type"] is None
    assert blocks[1]["resolved_reference_type"] == "CASSCF"
    assert blocks[1]["state_context"]["orbital_context"]["value"] == "multiconfigurational"


def test_natural_orbital_header_is_not_silently_reinterpreted_as_scf_coefficients():
    block = parse(page([0], [(0, "He", "1s", [1])]), "MOLECULAR ORBITALS (RHF NATURAL)")["blocks"][0]
    assert block["status"] == "unsupported"
    assert any(item["code"] == "unsupported_orbital_representation" for item in block["diagnostics"])


@pytest.mark.parametrize("printed,expected", [("X2C", "X2C"), ("DKH", "DKH"), ("DKH2", "DKH2"),
                                               ("DKH 2", "DKH2"), ("ZORA", "ZORA"), ("IORA", "IORA"),
                                               ("NONE", "NONE"), ("non-relativistic", "NONRELATIVISTIC")])
def test_relativistic_method_uses_effective_output_declaration_not_basis_name(printed, expected):
    data = page([0], [(0, "He", "1s", [1])])
    lines = [f"Relativistic Method            ... {printed}", "HFTyp .... RHF", "MOLECULAR ORBITALS (RHF)",
             *data, "MULLIKEN ANALYSIS"]
    block = MolecularOrbitalsModule({}).parse(lines)["blocks"][0]
    declaration = block["state_context"]["reported_relativistic_method"]
    assert declaration["value"] == expected and declaration["source_line"] == 1


@pytest.mark.parametrize("line", ["| 3> Relativistic Method ... X2C", "! X2C x2c-TZVPall", "Basis ... x2c-TZVPall",
                                 "# Relativistic Method ... X2C", "Requested Relativistic Method ... X2C"])
def test_relativistic_method_is_not_inferred_from_input_or_names(line):
    block = MolecularOrbitalsModule({}).parse([line, "MOLECULAR ORBITALS (RHF)",
                                              *page([0], [(0, "He", "1s", [1])]), "MULLIKEN ANALYSIS"])["blocks"][0]
    assert "reported_relativistic_method" not in block["state_context"]


def test_relativistic_method_snapshots_do_not_leak_across_sources_or_jobs():
    data = ["MOLECULAR ORBITALS (RHF)", *page([0], [(0, "He", "1s", [1])]), "MULLIKEN ANALYSIS"]
    lines = ["Relativistic Method ... X2C", *data, "Relativistic Method ... NONE", *data,
             "$new_job", *data, "Relativistic Method ... DKH2", "Relativistic Method ... UNKNOWN", *data]
    blocks = MolecularOrbitalsModule({}).parse(lines)["blocks"]
    assert [(block["state_context"].get("reported_relativistic_method") or {}).get("value") for block in blocks] == ["X2C", "NONE", None, None]


def test_nonzero_printed_underflow_is_not_silently_converted_into_printed_zero():
    data = page([0], [(0, "C", "1s", [.1])])
    data[-1] = "0C 1s 1e-999"
    channel = parse(data)["blocks"][0]["channels"][0]
    assert channel["coefficients"] == [[None]]
    assert any(item["code"] == "unrepresentable_value" for item in channel["diagnostics"])


@pytest.mark.parametrize("reported,header", [("RKS", "RHF, ROHF"), ("ROKS", "RHF, ROHF"), ("UKS", "UHF")])
def test_explicit_ks_reference_preserved_despite_generic_hf_layout_header(reported, header):
    data = page([0], [(0, "C", "1s", [1])], occupations=[1])
    lines = [f"HFTyp .... {reported}", f"MOLECULAR ORBITALS ({header})", *data,
             *(data if reported == "UKS" else []), "MULLIKEN ANALYSIS"]
    block = MolecularOrbitalsModule({}).parse(lines)["blocks"][0]
    assert block["status"] == "complete" and block["resolved_reference_type"] == reported
    assert block["reference_type"] == header.replace(", ", "/")


@pytest.mark.parametrize("values", [
    [-3.700910, 0., -6.454382, -1.383845, 0., 101.272251],
    [7.301888, -6.165830, 1.525573, 0., 100.680101, 0.],
    [0., 45.608535, 23.242717, 100.384200, 0., 0.],
    [0., -45.608535, -23.242717, 100.384200, 0., 0.],
])
def test_touching_fixed_width_positive_coefficients_remain_complete(values):
    # Real ORCA formatting from AsC.out, including coefficients exceeding 100.
    # The underline establishes exact cells even when whitespace disappears.
    alpha = page(list(range(6)), [(7, "C", "5s", [.1]*6)], occupations=[1,0,0,0,0,0])
    beta = page(list(range(6)), [(7, "C", "5s", values)], occupations=[1,0,0,0,0,0])
    block = parse(alpha + beta, "MOLECULAR ORBITALS (UHF)")["blocks"][0]
    assert block["status"] == "complete"
    channel = block["channels"][1]
    assert channel["spin"] == "beta" and channel["missing_coefficient_count"] == 0
    assert channel["coefficients"] == [values]
    assert channel["printed_precision"]["coefficients"]["decimal_places"] == [6]


def test_fixed_width_recovery_does_not_depend_on_orbital_index_digit_count():
    data = page([998,999,1000,1001], [(0,"As","5s",[0.,101.272251,0.,100.680101])])
    block = parse(data)["blocks"][0]
    assert block["status"] == "complete"
    assert block["channels"][0]["coefficients"] == [[0.,101.272251,0.,100.680101]]


@pytest.mark.parametrize("damage", ["missing_underline", "corrupt_cell", "extra_tail", "shifted_cell"])
def test_touching_values_require_independent_exact_column_boundaries(damage):
    data = page([0,1], [(0,"C","1s",[0.,101.272251])])
    if damage == "missing_underline":
        data.pop(3)
    elif damage == "corrupt_cell":
        data[-1] = data[-1].replace("101.272251", "101.2x2251")
    elif damage == "extra_tail":
        data[-1] += "9"
    elif damage == "shifted_cell":
        data[-1] = data[-1].replace("101.272251", " 101.272251")
    block = parse(data)["blocks"][0]
    # A whitespace-separated row is valid independently of fixed-width layout.
    if damage == "shifted_cell":
        assert block["status"] == "complete"
        assert block["channels"][0]["coefficients"] == [[0.,101.272251]]
    else:
        assert block["status"] == "partial"
        assert block["channels"][0]["missing_coefficient_count"] > 0
