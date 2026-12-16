"""Every printed real MO coefficient matrix, without reconstructing a density.

ORCA orbital and atom indices are retained exactly (zero based). Completeness
here concerns the *printed matrix*, not a complete wavefunction or sufficient
basis/geometry evidence for field evaluation. Independent print blocks never
repair one another, and missing coefficients are null rather than zero.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from ..parser_section_plugin import ParserSectionPlugin
from ..plugin_bundle import PluginBundle, PluginMetadata
from .base import BaseModule
from ..wavefunction_context import is_wavefunction_job_boundary, iter_wavefunction_output, update_wavefunction_state


_HEADER = re.compile(r"^\s*MOLECULAR ORBITALS\b(.*)$", re.IGNORECASE)
_INDEX_ROW = re.compile(r"^\s*\d+(?:\s+\d+)*\s*$")
_AO = re.compile(r"^\s*(?P<atom>\d+)\s*(?P<symbol>[A-Z][a-z]?)\s+(?P<label>\S+)(?:\s+(?P<values>.*))?$")
_REAL = r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][+-]?\d+)?"
_TOKEN = re.compile(_REAL + r"|\*+")
_SPACED_ROW = re.compile(r"\s*(?:" + _REAL + r"|\*+)(?:\s+(?:" + _REAL + r"|\*+))*\s*")
_ASCII_NONZERO_DIGIT = re.compile(r"[1-9]")
_SEPARATOR = re.compile(r"^[\s*=_-]+$")
_SPIN = re.compile(r"^(?:(?:SPIN[ -]*)?(UP|DOWN|ALPHA|BETA)(?:[ -]*SPIN)?(?:\s+ORBITALS?)?|SPIN\s+(ALPHA|BETA))(?:\s*:)?$", re.IGNORECASE)
_LABEL = re.compile(r"^\d+[spdfghiklmno](?:[a-zA-Z0-9+_()\-]*)$")
_COMPLEX = re.compile(r"(?:COMPLEX|SPINOR|KRAMERS|REAL\s*(?:AND|/)\s*IMAGINARY|IMAGINARY\s+PART)", re.IGNORECASE)
_REFERENCE = re.compile(r"\b(?:ROHF|ROKS|RHF|RKS|UHF|UKS|CASSCF)\b", re.IGNORECASE)
_UNRESTRICTED = {"UHF", "UKS"}
_RESTRICTED_CLOSED = {"RHF", "RKS"}
_RESTRICTED_OPEN = {"ROHF", "ROKS"}


def _reference_layout(reference: str | None) -> str:
    return "multiconfigurational" if reference == "CASSCF" else "unrestricted" if reference in _UNRESTRICTED else "restricted_closed_shell" if reference in _RESTRICTED_CLOSED else "restricted_open_shell" if reference in _RESTRICTED_OPEN else "unknown"


def _diagnostic(code: str, message: str, line: int, *, severity: str = "error", raw: str | None = None) -> dict[str, Any]:
    result = {"code": code, "message": message, "source_line": line, "severity": severity}
    if raw is not None:
        result["raw_line"] = raw
    return result


def _new_precision() -> dict[str, set]:
    return {"decimal_places": set(), "notation": set(), "exponents": set()}


def _finish_precision(precision: dict[str, set]) -> dict[str, Any]:
    return {"decimal_places": sorted(precision["decimal_places"]), "notation": sorted(precision["notation"]),
            "exponent_range": [min(precision["exponents"]), max(precision["exponents"])] if precision["exponents"] else None,
            "source": "printed tokens; no recovery of discarded digits"}


def _fixed_width_tokens(text: str, expected: int, spans: list[tuple[int, int]] | None, offset: int) -> list[str] | None:
    """Read touching coefficients only from independently printed column bounds.

    ORCA's fixed-width fields may touch at large positive values, for example
    ``0.000000101.272251``. The page's underline, not a guessed decimal split,
    establishes each field. Every cell and all surrounding text must validate.
    """
    if not spans or len(spans) != expected:
        return None
    padded = " " * offset + text
    if padded[:spans[0][0]].strip() or padded[spans[-1][1]:].strip():
        return None
    tokens = [padded[start:end].strip() for start, end in spans]
    if not all(re.fullmatch(_REAL + r"|\*+", token) for token in tokens):
        return None
    return tokens


def _numeric_values(text: str, expected: int, line: int, quantity: str, precision: dict[str, set],
                    diagnostics: list[dict], *, centers: list[float] | None = None, offset: int = 0,
                    column_spans: list[tuple[int, int]] | None = None) -> list[float | None]:
    # Common rows are fully validated before split() discards their positions.
    # Exceptional/touching/missing-column rows retain the positional parser.
    tokens = text.split() if _SPACED_ROW.fullmatch(text) else None
    matches = []
    malformed = False
    if tokens is None or len(tokens) != expected:
        matches = list(_TOKEN.finditer(text))
        previous = 0
        for index, match in enumerate(matches):
            gap = text[previous:match.start()]
            if gap.strip() or (index and not gap and not match.group().startswith(("+", "-"))):
                malformed = True
            previous = match.end()
        malformed = malformed or bool(text[previous:].strip())
        tokens = [match.group() for match in matches]
        if malformed or len(tokens) != expected:
            fixed_tokens = _fixed_width_tokens(text, expected, column_spans, offset)
            if fixed_tokens is not None:
                tokens, malformed = fixed_tokens, False
    if malformed:
        complex_value = bool(re.search(r"\d\s*[ijIJ]\b|\([^)]*,[^)]*\)", text))
        diagnostics.append(_diagnostic("unsupported_complex_coefficients" if complex_value else "malformed_numeric_row",
                                       f"{quantity} row contains unsupported complex values or malformed numeric tokens; no columns are guessed." if complex_value else f"Malformed {quantity} values; their column assignment is not trusted.",
                                       line, raw=text))
        return [None] * expected
    values = []
    decimal_places = precision["decimal_places"]
    notation = precision["notation"]
    exponents = precision["exponents"]
    for token in tokens:
        if "*" in token:
            values.append(None)
            diagnostics.append(_diagnostic("printed_overflow", f"{quantity} contains an overflow/unavailable marker.", line, raw=text))
            continue
        normalized = token.lower().replace("d", "e")
        value = float(normalized)
        mantissa, separator, exponent = normalized.partition("e")
        # Exponent digits do not distinguish printed zero from underflow.
        underflow = value == 0 and _ASCII_NONZERO_DIGIT.search(mantissa) is not None
        if not math.isfinite(value) or underflow:
            values.append(None)
            diagnostics.append(_diagnostic("unrepresentable_value" if underflow else "nonfinite_value", f"{quantity} contains a value outside finite float64 representation.", line, raw=text))
        else:
            values.append(value)
            point = mantissa.find(".")
            decimal_places.add(len(mantissa) - point - 1 if point >= 0 else 0)
            notation.add("scientific" if separator else "fixed")
            exponents.add(int(exponent) if separator else 0)
    if len(values) == expected:
        return values
    diagnostics.append(_diagnostic("numeric_column_count", f"{quantity} row has {len(values)} values for {expected} printed MO columns. Missing entries remain null.", line, raw=text))
    # Wide, aligned ORCA tables let surviving columns retain their actual place.
    # Compact/malformed tables do not provide enough evidence to guess a shift.
    if centers and len(centers) > 1 and min(b - a for a, b in zip(centers, centers[1:])) >= 8:
        result: list[float | None] = [None] * expected
        assigned = set()
        spacing = min(b - a for a, b in zip(centers, centers[1:]))
        for match, value in zip(matches, values):
            center = offset + (match.start() + match.end() - 1) / 2
            column = min(range(expected), key=lambda index: abs(centers[index] - center))
            if column in assigned or abs(centers[column] - center) > spacing / 2:
                return [None] * expected
            assigned.add(column)
            result[column] = value
        return result
    return [None] * expected


def _spin_label(line: str) -> str | None:
    match = _SPIN.fullmatch(line.strip().strip("*- "))
    if not match:
        return None
    label = (match.group(1) or match.group(2)).upper()
    return "alpha" if label in {"UP", "ALPHA"} else "beta"


def _next_content(lines: list[str], cursor: int, stop: int) -> int:
    while cursor < stop and not lines[cursor].strip():
        cursor += 1
    return cursor


def _parse_page(lines: list[str], cursor: int, stop: int, spin: str | None) -> tuple[dict, int]:
    start = cursor
    indices = [int(value) for value in lines[cursor].split()]
    centers = [(match.start() + match.end() - 1) / 2 for match in re.finditer(r"\d+", lines[cursor])]
    diagnostics: list[dict] = []
    precision = {key: _new_precision() for key in ("coefficients", "energies_Eh", "occupations")}
    if len(set(indices)) != len(indices) or indices != sorted(indices):
        diagnostics.append(_diagnostic("invalid_mo_columns", "Printed orbital columns repeat or are not in ascending order; every printed column is retained separately.", cursor + 1))
    cursor = _next_content(lines, cursor + 1, stop)
    energies = [None] * len(indices)
    occupations = [None] * len(indices)
    for key in ("energies_Eh", "occupations"):
        if cursor >= stop or _AO.match(lines[cursor]) or _SEPARATOR.fullmatch(lines[cursor]) or _spin_label(lines[cursor]):
            diagnostics.append(_diagnostic("missing_" + key, f"Printed MO page is missing its {key} row.", min(cursor + 1, stop)))
            continue
        parsed = _numeric_values(lines[cursor], len(indices), cursor + 1, key, precision[key], diagnostics, centers=centers)
        if key == "energies_Eh":
            energies = parsed
        else:
            occupations = parsed
        cursor = _next_content(lines, cursor + 1, stop)
    column_spans = None
    if cursor < stop and _SEPARATOR.fullmatch(lines[cursor]) and "-" in lines[cursor]:
        # The underline's right edges align with the fixed-width numeric cells.
        # Keep this fallback unavailable unless every printed column agrees.
        underlines = list(re.finditer(r"-+", lines[cursor]))
        ends = [match.end() for match in underlines]
        widths = {b - a for a, b in zip(ends, ends[1:])}
        width = next(iter(widths)) if len(widths) == 1 else 10 if len(ends) == 1 and len(underlines[0].group()) == 8 else None
        if len(ends) == len(indices) and width is not None and 8 <= width <= 32 and ends[0] >= width and all(len(match.group()) <= width for match in underlines):
            column_spans = [(end - width, end) for end in ends]
        cursor += 1
    rows = []
    occurrences: Counter = Counter()
    last = max(start, cursor - 1)
    column_count = len(indices)
    coefficient_precision = precision["coefficients"]
    while cursor < stop:
        line = lines[cursor]
        match = _AO.match(line)
        if not match:
            if not line.strip():
                cursor += 1
                continue
            # The block parser owns the next index row or spin header.
            break
        source_line = cursor + 1
        atom_index, symbol, label = int(match["atom"]), match["symbol"], match["label"]
        identity = (atom_index, symbol, label)
        occurrence = occurrences[identity]
        occurrences[identity] += 1
        if occurrence:
            diagnostics.append(_diagnostic("repeated_ao_identity", "AO label repeats within one MO page; rows are preserved separately by their occurrence.", source_line))
        if not _LABEL.fullmatch(label):
            diagnostics.append(_diagnostic("unsupported_ao_label", "AO label is not a recognized real ORCA shell/component label; it is retained without reinterpretation.", source_line, raw=label))
        raw_values = match["values"] or ""
        printed_end = match.start("values")
        if printed_end == -1:
            printed_end = len(line)
        row_values = _numeric_values(raw_values, column_count, source_line, "coefficients", coefficient_precision, diagnostics,
                                     centers=centers, offset=printed_end, column_spans=column_spans)
        rows.append({"identity": (*identity, occurrence), "atom_index": atom_index, "symbol": symbol, "label": label,
                     "printed_label": line[:printed_end].strip(), "source_line": source_line, "values": row_values})
        last = cursor
        cursor += 1
    if not rows:
        diagnostics.append(_diagnostic("missing_ao_rows", "MO column page has no readable AO coefficient rows.", start + 1))
    return {"mo_indices": indices, "energies_Eh": energies, "occupations": occupations, "rows": rows,
            "source": {"line_start": start + 1, "line_end": last + 1}, "spin_label": spin,
            "diagnostics": diagnostics, "precision": precision}, cursor


class _ChannelBuilder:
    """Transfer one page at a time into the channel's final AO rows."""

    def __init__(self, channel_id: str):
        self._id = channel_id
        self._last_spin: str | None = None
        self._indices: list[int] = []
        self._energies: list[float | None] = []
        self._occupations: list[float | None] = []
        self._ao_rows: list[dict] = []
        self._coefficients: list[list[float | None]] = []
        self._by_identity: dict[tuple, int] = {}
        self._first_order: list[tuple] = []
        self._column_blocks: list[dict] = []
        self._diagnostics: list[dict] = []
        self._alignment_diagnostics: list[dict] = []
        self._precision = {key: _new_precision() for key in ("coefficients", "energies_Eh", "occupations")}

    def starts_new_channel(self, page: dict) -> bool:
        spin = page["spin_label"]
        return (spin is not None and spin != self._last_spin) or bool(
            self._indices and page["mo_indices"] and page["mo_indices"][0] <= self._indices[-1]
        )

    def add_page(self, page: dict) -> None:
        rows = page["rows"]
        order = [row["identity"] for row in rows]
        if not self._column_blocks:
            self._first_order = order
        elif order != self._first_order:
            self._alignment_diagnostics.append(_diagnostic(
                "inconsistent_ao_rows",
                "AO identities/order differ between printed column pages. Missing cells stay null; rows are aligned only by exact printed identity and occurrence.",
                page["source"]["line_start"],
            ))

        position = len(self._indices)
        for row in rows:
            identity = row["identity"]
            index = self._by_identity.get(identity)
            if index is None:
                index = len(self._ao_rows)
                self._by_identity[identity] = index
                self._ao_rows.append({"row": index, **{key: row[key] for key in ("atom_index", "symbol", "label", "printed_label", "source_line")},
                                      "occurrence": identity[-1]})
                self._coefficients.append([])
            values = self._coefficients[index]
            if len(values) < position:
                values.extend([None] * (position - len(values)))
            values.extend(row["values"])

        self._last_spin = page["spin_label"]
        self._indices.extend(page["mo_indices"])
        self._energies.extend(page["energies_Eh"])
        self._occupations.extend(page["occupations"])
        self._column_blocks.append({"mo_indices": page["mo_indices"], "source": page["source"], "ao_row_count": len(rows)})
        self._diagnostics.extend(page["diagnostics"])
        for key, precision in self._precision.items():
            for item, values in precision.items():
                values.update(page["precision"][key][item])

    def finish(self) -> dict:
        width = len(self._indices)
        for row in self._coefficients:
            if len(row) < width:
                row.extend([None] * (width - len(row)))
        missing = sum(row.count(None) for row in self._coefficients)
        first_line = self._column_blocks[0]["source"]["line_start"]
        last_line = self._column_blocks[-1]["source"]["line_end"]
        diagnostics = self._diagnostics + self._alignment_diagnostics
        if any(index != self._indices[0] + offset for offset, index in enumerate(self._indices)):
            diagnostics.append(_diagnostic("noncontiguous_mo_indices", "Printed MO indices have gaps/repeats; unprinted columns are not invented.", first_line))
        unsupported = any(item["code"].startswith("unsupported_") for item in diagnostics)
        return {"id": self._id, "spin": "unassigned", "source": {"line_start": first_line, "line_end": last_line},
                "mo_indices": self._indices, "energies_Eh": self._energies, "occupations": self._occupations,
                "ao_rows": self._ao_rows, "coefficients": self._coefficients, "shape": [len(self._ao_rows), width],
                "missing_coefficient_count": missing, "column_blocks": self._column_blocks,
                "printed_precision": {key: _finish_precision(value) for key, value in self._precision.items()},
                "status": "unsupported" if unsupported else "partial" if diagnostics or missing else "complete",
                "diagnostics": diagnostics}


def _parse_block(lines: list[str], start: int, stop: int, number: int, job_start: int = 0, reported: dict | None = None,
                 state_context: dict | None = None) -> dict:
    header = lines[start].strip()
    upper = header.upper()
    header_references = list(dict.fromkeys(match.group().upper() for match in _REFERENCE.finditer(header)))
    reference = "/".join(header_references) if header_references else "unknown"
    reported_reference = reported["type"] if reported else None
    resolved = reported_reference or (header_references[0] if len(header_references) == 1 else None)
    spin_layout = _reference_layout(resolved)
    diagnostics = []
    if reported_reference and header_references and spin_layout not in {_reference_layout(item) for item in header_references}:
        diagnostics.append(_diagnostic("ambiguous_reference_identity", "The printed MO reference header disagrees with the nearest same-job reported reference. Neither declaration is replaced silently.", start + 1))
    if _COMPLEX.search(header):
        diagnostics.append(_diagnostic("unsupported_complex_header", "Complex/spinor orbital matrices are retained diagnostically; this section does not reinterpret them as real spatial coefficients.", start + 1, raw=header))
    if re.search(r"\b(?:NATURAL|TRANSITION|CORRESPONDING|QUASI[- ]RESTRICTED)\b", upper):
        diagnostics.append(_diagnostic("unsupported_orbital_representation", "This header identifies transformed or state-specific orbitals; they are not reinterpreted as canonical SCF spin orbitals.", start + 1, raw=header))
    cursor, spin = start + 1, None
    block_id = f"mo-block-{number}"
    channels = []
    explicit = []
    current = None
    ended_at_eof = False
    while cursor < stop:
        stripped = lines[cursor].strip()
        label = _spin_label(lines[cursor])
        if label:
            spin = label
            cursor += 1
            continue
        if not stripped or (_SEPARATOR.fullmatch(stripped) and current is None):
            cursor += 1
            continue
        if _INDEX_ROW.fullmatch(lines[cursor]):
            page, next_cursor = _parse_page(lines, cursor, stop, spin)
            if current is None or current.starts_new_channel(page):
                if current is not None:
                    channels.append(current.finish())
                current = _ChannelBuilder(f"{block_id}-channel-{len(channels) + 1}")
                explicit.append(page["spin_label"])
            current.add_page(page)
            del page
            cursor = max(cursor + 1, next_cursor)
            continue
        if _COMPLEX.search(stripped):
            diagnostics.append(_diagnostic("unsupported_complex_header", "Complex or imaginary-part coefficient representation is unsupported; no real/imaginary combination is inferred.", cursor + 1, raw=stripped))
        elif not _SEPARATOR.fullmatch(stripped) and not re.fullmatch(r"[A-Z0-9\s()/:.,+=_*\-]+", stripped):
            diagnostics.append(_diagnostic("unexpected_mo_line", "Unexpected text terminated the MO print block; no unrelated later numbers are interpreted as coefficients.", cursor + 1, raw=stripped))
        break
    if cursor >= stop and stop == len(lines):
        ended_at_eof = True
        diagnostics.append(_diagnostic("unterminated_mo_block", "The output ends inside/at the MO print block. Printed coefficients are retained, but completion is not established.", max(start + 1, stop)))
    if current is None:
        diagnostics.append(_diagnostic("missing_mo_columns", "MO header was found without readable coefficient column pages.", start + 1))
    else:
        channels.append(current.finish())
    spin_assignment = "unassigned"
    if channels and all(explicit):
        for channel, label in zip(channels, explicit):
            channel["spin"] = label
        spin_assignment = "explicit printed spin labels"
        if len(set(explicit)) != len(explicit):
            diagnostics.append(_diagnostic("ambiguous_repeated_spin", "A spin label occurs in multiple restarted tables inside one MO block; tables remain separate.", start + 1))
    elif (reference in _UNRESTRICTED or resolved in _UNRESTRICTED) and len(channels) == 2 and not any(explicit) and channels[0]["mo_indices"] and channels[1]["mo_indices"] and channels[0]["mo_indices"][0] == channels[1]["mo_indices"][0]:
        channels[0]["spin"], channels[1]["spin"] = "alpha", "beta"
        spin_assignment = "ORCA alpha then beta order with an explicit UHF/UKS reference; orbital-index restart"
    elif reference not in _UNRESTRICTED and resolved not in _UNRESTRICTED and len(channels) == 1 and not any(explicit):
        occupations = channels[0]["occupations"]
        declared_restricted = bool(header_references and all(value in _RESTRICTED_CLOSED | _RESTRICTED_OPEN | {"CASSCF"} for value in header_references)) or resolved in _RESTRICTED_CLOSED | _RESTRICTED_OPEN | {"CASSCF"}
        if declared_restricted or any(value is not None and value > 1 for value in occupations):
            channels[0]["spin"] = "restricted"
            spin_assignment = "shared spatial orbitals from printed reference declaration" if declared_restricted else "shared spatial orbitals inferred from occupations greater than one; reference not independently identified"
        else:
            diagnostics.append(_diagnostic("ambiguous_spin_assignment", "Unlabelled table lacks a restricted reference declaration or double occupation; alpha/beta/restricted identity is not guessed.", start + 1))
    elif channels:
        diagnostics.append(_diagnostic("ambiguous_spin_assignment", "Repeated MO indices or incomplete spin tables cannot be assigned unambiguously from this block's header and labels. Tables remain separate.", start + 1))
    if (reference in _UNRESTRICTED or resolved in _UNRESTRICTED) and {channel["spin"] for channel in channels} != {"alpha", "beta"}:
        diagnostics.append(_diagnostic("incomplete_uhf_pair", "An explicit UHF/UKS block requires identifiable alpha and beta tables; a complete block elsewhere is not substituted.", start + 1))
    if spin_layout in {"restricted_closed_shell", "restricted_open_shell", "multiconfigurational"} and any(channel["spin"] in {"alpha", "beta"} for channel in channels):
        diagnostics.append(_diagnostic("ambiguous_reference_spin_layout", "Separate spin-labelled coefficient tables contradict the declared shared spatial reference; both source declarations are retained.", start + 1))
    for channel in channels:
        maximum = 1 if channel["spin"] in {"alpha", "beta"} else 2
        if any(value is not None and (value < 0 or value > maximum + 1e-7) for value in channel["occupations"]):
            channel["diagnostics"].append(_diagnostic("invalid_occupation_range", f"Printed occupations lie outside [0,{maximum}] for the identified spatial/spin channel; values are retained unchanged.", channel["source"]["line_start"]))
            if channel["status"] == "complete":
                channel["status"] = "partial"
    unsupported = any(item["code"].startswith("unsupported_") for item in diagnostics) or any(channel["status"] == "unsupported" for channel in channels)
    ambiguous = any(item["code"].startswith("ambiguous_") for item in diagnostics)
    status = "unsupported" if unsupported else "ambiguous" if ambiguous else "partial" if diagnostics or any(channel["status"] != "complete" for channel in channels) else "complete"
    return {"id": block_id, "header": header, "reference_type": reference, "header_reference_type": reference,
            "reported_reference_type": reported_reference, "resolved_reference_type": resolved, "reference_source": reported,
            "state_context": state_context or {},
            "spin_layout": spin_layout,
            "spin_density_reconstruction": {"status": "requires_explicit_occupation_convention" if spin_layout in {"restricted_open_shell", "unknown"} else "not_evaluated",
                                            "note": "A shared spatial set is never duplicated into invented alpha/beta coefficients. Spin-density reconstruction requires an explicit occupation convention and independent numerical validation."},
            "source": {"line_start": start + 1, "line_end": channels[-1]["source"]["line_end"] if channels else min(cursor + 1, stop), "job_start_line": job_start + 1},
            "status": status, "spin_assignment": spin_assignment, "channels": channels, "diagnostics": diagnostics,
            "completeness_scope": "printed coefficient matrix only; basis size, linear dependence, occupations, geometry and wavefunction completeness require separate association",
            "terminated_by_eof": ended_at_eof}


class MolecularOrbitalsModule(BaseModule):
    name = "molecular_orbitals"

    def parse(self, lines: list[str]) -> dict | None:
        starts, contexts = [], {}
        job_start, reported, state_context = 0, None, {}
        for index, line in iter_wavefunction_output(lines):
            if is_wavefunction_job_boundary(line):
                job_start, reported, state_context = index, None, {}
            declaration = update_wavefunction_state(state_context, line, index + 1)
            if declaration:
                reported = declaration
            if _HEADER.match(line):
                starts.append(index)
                contexts[index] = (job_start, reported, dict(state_context))
        if not starts:
            return None
        return {"schema_version": 1, "index_base": 0, "source_line_base": 1,
                "coefficient_layout": "ao_rows_by_mo_columns", "energy_units": "Eh", "occupation_units": "electrons",
                "blocks": [_parse_block(lines, start, starts[index + 1] if index + 1 < len(starts) else len(lines), index + 1, *contexts[start]) for index, start in enumerate(starts)],
                "precision_note": "Coefficients and energies are rounded printed values; this parser does not recover unprinted precision or evaluate fields."}


PLUGIN_BUNDLE = PluginBundle(
    metadata=PluginMetadata(key="molecular_orbitals", name="Printed Molecular Orbitals",
                            short_help="Every printed MO coefficient matrix with source boundaries, spin identity, and precision.",
                            description="Self-registering molecular-orbital coefficient parser; preserves individual print blocks and diagnoses incomplete or unsupported matrices without field evaluation.",
                            docs_path="README.md", examples=("orca_parser job.out --sections molecular_orbitals",)),
    parser_sections=(ParserSectionPlugin("molecular_orbitals", MolecularOrbitalsModule, cache_version="1"),),
)
