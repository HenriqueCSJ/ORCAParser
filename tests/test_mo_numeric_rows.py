"""MO numeric rows preserve printed precision and exceptional column evidence."""
import math

import pytest

from orca_parser.modules.molecular_orbitals import _finish_precision, _new_precision, _numeric_values


@pytest.mark.parametrize("separator", [" ", "  ", "\t", "\n", "\u00a0"])
def test_whitespace_rows_preserve_values_signed_zero_and_fortran_precision(separator):
    text = separator.join(["+1.2500", "-0.000000", "2.50D-02", ".5E+1", "123."])
    precision, diagnostics = _new_precision(), []
    values = _numeric_values(text, 5, 17, "coefficients", precision, diagnostics)
    assert values == [1.25, -0.0, .025, 5., 123.]
    assert math.copysign(1., values[1]) == -1.
    assert not diagnostics
    assert _finish_precision(precision) == {
        "decimal_places": [0, 1, 2, 4, 6], "notation": ["fixed", "scientific"],
        "exponent_range": [-2, 1], "source": "printed tokens; no recovery of discarded digits"}


def test_signed_touching_values_keep_their_explicit_token_boundaries():
    precision, diagnostics = _new_precision(), []
    assert _numeric_values("0.1-0.2+0.3", 3, 8, "coefficients", precision, diagnostics) == [.1, -.2, .3]
    assert not diagnostics
    assert _finish_precision(precision)["decimal_places"] == [1]


def test_zero_with_extreme_exponents_is_printed_zero_while_nonzero_underflow_is_missing():
    precision, diagnostics = _new_precision(), []
    values = _numeric_values("0.0e-999 -0.00D+999 1e-999 -1D+999", 4, 8, "coefficients", precision, diagnostics)
    assert values == [0., -0., None, None]
    assert math.copysign(1., values[1]) == -1.
    assert [item["code"] for item in diagnostics] == ["unrepresentable_value", "nonfinite_value"]
    assert _finish_precision(precision)["exponent_range"] == [-999, 999]
    assert _finish_precision(precision)["decimal_places"] == [1, 2]


def test_shared_numeric_text_preserves_legacy_underflow_and_precision():
    fixed_underflow = "-0." + "0" * 350 + "1"
    text = f"-１.００D-９９９ 1.00E-999 １.1d-999 +0.000D+999 -0.0e-999 .１２D+1 1D+1234 ******** {fixed_underflow} １２.００"
    precision, diagnostics = _new_precision(), []
    values = _numeric_values(text, 10, 8, "coefficients", precision, diagnostics)
    assert values == [-0.0, None, None, 0.0, -0.0, 1.2, None, None, None, 12.0]
    assert [math.copysign(1.0, values[index]) for index in (0, 3, 4)] == [-1.0, 1.0, -1.0]
    assert [item["code"] for item in diagnostics] == [
        "unrepresentable_value", "unrepresentable_value", "nonfinite_value", "printed_overflow", "unrepresentable_value",
    ]
    assert all(item["raw_line"] == text for item in diagnostics)
    assert _finish_precision(precision) == {
        "decimal_places": [1, 2, 3], "notation": ["fixed", "scientific"], "exponent_range": [-999, 999],
        "source": "printed tokens; no recovery of discarded digits",
    }


def test_wide_row_with_missing_middle_value_uses_original_printed_positions():
    text = f"{1.:10.6f}" + " " * 10 + f"{-.25:10.6f}"
    precision, diagnostics = _new_precision(), []
    values = _numeric_values(text, 3, 8, "coefficients", precision, diagnostics,
                             centers=[4.5, 14.5, 24.5], column_spans=[(0,10),(10,20),(20,30)])
    assert values == [1., None, -.25]
    assert [item["code"] for item in diagnostics] == ["numeric_column_count"]
    assert diagnostics[0]["raw_line"] == text


@pytest.mark.parametrize("text,code", [("0.0 NaN 1.0", "malformed_numeric_row"),
    ("0.0 1e 1.0", "malformed_numeric_row"), ("0.0 (1,2) 1.0", "unsupported_complex_coefficients"),
    ("0.0 2.0i 1.0", "unsupported_complex_coefficients"), ("0.0 2.0x 1.0", "malformed_numeric_row")])
def test_malformed_whitespace_row_cannot_bypass_complete_validation(text, code):
    precision, diagnostics = _new_precision(), []
    assert _numeric_values(text, 3, 8, "coefficients", precision, diagnostics) == [None]*3
    assert diagnostics[0]["code"] == code
    assert _finish_precision(precision)["exponent_range"] is None


def test_overflow_markers_leave_other_valid_columns_and_precision_intact():
    precision, diagnostics = _new_precision(), []
    assert _numeric_values("1.000 ******** -0.25", 3, 8, "coefficients", precision, diagnostics) == [1., None, -.25]
    assert [item["code"] for item in diagnostics] == ["printed_overflow"]
    assert _finish_precision(precision)["decimal_places"] == [2, 3]
