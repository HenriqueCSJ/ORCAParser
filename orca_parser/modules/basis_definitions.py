"""Lossless orbital Gaussian basis definitions printed by ORCA PrintBasis.

This section retains input coefficients, their printed precision, and explicit
source associations. It does not normalize primitives or evaluate orbitals.
Auxiliary basis sections are deliberately excluded.
"""

from __future__ import annotations

from bisect import bisect_right
import math
import re
from typing import Any

from .base import BaseModule
from ..wavefunction_context import is_wavefunction_job_boundary
from ..parser_section_plugin import ParserSectionPlugin
from ..plugin_bundle import PluginBundle, PluginMetadata


_HEADER = "BASIS SET IN INPUT FORMAT"
_INFO = "BASIS SET INFORMATION"
_GEOMETRY = "CARTESIAN COORDINATES (A.U.)"
_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?$")
_SHELL = re.compile(r"^\s*([A-Za-z]+|\d+)\s+(\d+)\s*$")
_NEW = re.compile(r"^\s*NewGTO\s+(\S+)\s*$", re.I)
_MAP = re.compile(r"^\s*Atom\s+(\d+)\s*([A-Za-z]+)\s+basis set group\s*=>\s*(\d+)\s*$", re.I)
_GROUP = re.compile(r"^\s*Group\s+(\d+)\s+Type\s+(\S+)\s*:\s*(.*)$", re.I)
_ANGULAR = {letter: index for index, letter in enumerate("SPDFGHIKLMNOQRTUVWXYZ")}


def _diag(code: str, message: str, line: int, severity: str = "error") -> dict[str, Any]:
    return {"code": code, "severity": severity, "message": message, "source_line": line}


def _precision(token: str) -> dict[str, Any]:
    """Describe printed decimal resolution without asserting numerical accuracy."""
    significand, _, exponent = re.sub("[DdEe]", "e", token).partition("e")
    places = len(significand.partition(".")[2])
    power = int(exponent) if exponent else 0
    return {"decimal_places": places, "exponent": power, "decimal_resolution_power": power - places}


def _finite(token: str) -> float | None:
    try:
        value = float(token.replace("D", "E").replace("d", "e"))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _previous(indices: list[int], position: int, minimum: int) -> int | None:
    offset = bisect_right(indices, position - 1) - 1
    if offset < 0 or indices[offset] < minimum:
        return None
    return indices[offset]


def _geometry(lines: list[str], start: int | None, end: int) -> dict[str, Any]:
    if start is None:
        return {"status": "unknown", "units": "bohr", "atoms": [], "diagnostics": [
            _diag("missing_preceding_geometry", "No preceding A.U. geometry in this job segment.", end + 1)
        ]}
    atoms: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    cursor = start + 1
    while cursor < end:
        text = lines[cursor].strip()
        fields = text.split()
        if len(fields) >= 8 and fields[0].isdigit():
            values = [_finite(x) for x in fields[2:8]]
            if any(x is None for x in values):
                diagnostics.append(_diag("invalid_geometry_row", "Nonfinite or malformed A.U. coordinate row.", cursor + 1))
                break
            za, fragment, mass, x, y, z = values
            atoms.append({"index": int(fields[0]), "element": fields[1],
                          "atomic_number": int(za) if za.is_integer() else None,
                          "nuclear_charge": za, "ZA": za, "fragment": int(fragment) if fragment.is_integer() else fragment,
                          "mass": mass, "x": x, "y": y, "z": z,
                          "source_line": cursor + 1, "printed_coordinate_tokens": fields[5:8],
                          "printed_coordinate_precision": [_precision(v) for v in fields[5:8]]})
        elif atoms:
            break
        elif text and not set(text) <= {"-", " "} and not text.startswith("NO "):
            diagnostics.append(_diag("invalid_geometry_header", "A.U. geometry has no readable atom rows.", cursor + 1))
            break
        cursor += 1
    indexes = [a["index"] for a in atoms]
    if not atoms:
        diagnostics.append(_diag("empty_geometry", "No atoms in the preceding A.U. coordinate block.", start + 1))
    elif indexes != list(range(len(atoms))):
        diagnostics.append(_diag("geometry_atom_indices", "A.U. atom indices are duplicated, missing, or out of order.", start + 1))
    return {"status": "partial" if diagnostics else "available", "units": "bohr",
            "source_start_line": start + 1, "source_end_line": max(start + 1, cursor),
            "atoms": atoms, "diagnostics": diagnostics}


def find_geometry_before(lines: list[str], before_index0: int,
                         job_start_index0: int = 0) -> dict[str, Any]:
    """Return only the nearest preceding A.U. frame in the caller's job segment.

    The caller supplies the job boundary and a zero-based exclusive position.
    An absent or partial nearest frame is not replaced by an older geometry.
    """
    end = min(max(before_index0, 0), len(lines))
    first = max(job_start_index0, 0)
    start = next((i for i in range(end - 1, first - 1, -1)
                  if lines[i].strip() == _GEOMETRY), None)
    return _geometry(lines, start, end)


def _shell(lines: list[str], start: int, end: int, index: int) -> tuple[dict[str, Any], int]:
    match = _SHELL.fullmatch(lines[start])
    assert match is not None
    label, expected = match[1].upper(), int(match[2])
    momenta = ([0, 1] if label in {"SP", "L"} else
               [int(label)] if label.isdigit() else
               [_ANGULAR[label]] if label in _ANGULAR else [])
    diagnostics: list[dict[str, Any]] = []
    if not momenta:
        diagnostics.append(_diag("unknown_shell", f"Unrecognized shell {label}; primitives are retained.", start + 1))
    if expected < 1:
        diagnostics.append(_diag("empty_shell", "A shell must declare at least one primitive.", start + 1))
    primitives: list[dict[str, Any]] = []
    cursor = start + 1
    while cursor < end and len(primitives) < expected:
        fields = lines[cursor].split()
        if not fields or not fields[0].isdigit():
            break
        exponent = _finite(fields[1]) if len(fields) > 1 else None
        coefficients = [_finite(v) for v in fields[2:]]
        valid_tokens = len(fields) >= 3 and all(_NUMBER.fullmatch(v) for v in fields[1:])
        if not valid_tokens or exponent is None or exponent <= 0 or not coefficients or any(v is None for v in coefficients):
            diagnostics.append(_diag("invalid_primitive", "Primitive exponent/coefficients are missing, nonfinite, or invalid.", cursor + 1))
        primitives.append({"index": int(fields[0]), "exponent": exponent,
                           "coefficients": coefficients, "source_line": cursor + 1,
                           "raw_line": lines[cursor],
                           "printed_tokens": {"exponent": fields[1] if len(fields) > 1 else None, "coefficients": fields[2:]},
                           "printed_precision": {"exponent": _precision(fields[1]) if len(fields) > 1 and _NUMBER.fullmatch(fields[1]) else None,
                                                 "coefficients": [_precision(v) if _NUMBER.fullmatch(v) else None for v in fields[2:]]}})
        cursor += 1
    if len(primitives) != expected:
        diagnostics.append(_diag("truncated_primitive_rows", f"Expected {expected} primitive rows; read {len(primitives)}.", start + 1))
    if [p["index"] for p in primitives] != list(range(1, len(primitives) + 1)):
        diagnostics.append(_diag("primitive_row_indices", "Primitive row indices are not consecutive from one.", start + 1))
    widths = sorted({len(p["coefficients"]) for p in primitives})
    columns = widths[0] if len(widths) == 1 else None
    if len(widths) > 1:
        diagnostics.append(_diag("inconsistent_contraction_columns", "Primitive rows have different coefficient-column counts.", start + 1))
    if columns and ((label in {"SP", "L"} and columns != 2) or (label not in {"SP", "L"} and columns != 1)):
        diagnostics.append(_diag("multiple_contraction_columns", "Coefficient columns are retained; their contraction mapping is not inferred.", start + 1))
    return {"shell_index": index, "label": label, "angular_momenta": momenta,
            "primitive_count_expected": expected, "primitive_count_parsed": len(primitives),
            "primitives": primitives, "coefficient_columns": columns,
            "source_start_line": start + 1, "source_end_line": max(start + 1, cursor),
            "status": "partial" if diagnostics else "complete", "diagnostics": diagnostics}, cursor


def _definition(lines: list[str], start: int, end: int, index: int,
                members: list[int] | None = None,
                selector_context: dict[str, Any] | None = None) -> tuple[dict[str, Any], int]:
    match = _NEW.fullmatch(lines[start])
    if match:
        raw = match[1]
        selector: dict[str, Any] = {"raw": raw, "kind": "unknown"}
        if raw.isdigit():
            # ORCA NewGTO numeric selectors ordinarily denote atomic numbers.
            # Atom identity requires an explicit atom-specific printed context.
            selector.update(kind="atomic_number", atomic_number=int(raw))
            if selector_context and "atom_index" in selector_context:
                selector.update(kind="atom", atom_index=selector_context["atom_index"])
                selector.pop("atomic_number", None)
        elif re.fullmatch(r"[A-Z][a-z]?", raw):
            selector.update(kind="element", element=raw)
        cursor = start + 1
    else:
        selector = {"kind": "members", "raw": "Members", "atom_indices": members or []}
        cursor = start
    if members:
        selector["member_atom_indices"] = members
    if selector_context:
        selector["printed_context"] = selector_context
    shells: list[dict[str, Any]] = []
    diagnostics: list[dict[str, Any]] = []
    closed = False
    while cursor < end:
        text = lines[cursor].strip()
        if text.lower() in {"end", "end;"}:
            cursor += 1
            closed = True
            break
        if _NEW.fullmatch(lines[cursor]) or text.startswith("AUXILIARY/") or text in {_HEADER, _INFO, _GEOMETRY}:
            break
        if _SHELL.fullmatch(lines[cursor]):
            shell, cursor = _shell(lines, cursor, end, len(shells))
            shells.append(shell)
            continue
        if text and not text.startswith("#"):
            diagnostics.append(_diag("unexpected_definition_line", "Unrecognized line in basis definition: " + text[:160], cursor + 1))
        cursor += 1
    if not closed:
        diagnostics.append(_diag("unterminated_definition", "Basis definition has no explicit end marker.", start + 1))
    if not shells:
        diagnostics.append(_diag("missing_shells", "Basis definition contains no shells.", start + 1))
    if selector["kind"] == "unknown":
        diagnostics.append(_diag("unknown_selector", "NewGTO selector cannot be identified from its printed context.", start + 1))
    complete = not diagnostics and all(s["status"] == "complete" for s in shells)
    return {"definition_index": index, "selector": selector, "shells": shells,
            "source_start_line": start + 1, "source_end_line": max(start + 1, cursor),
            "coefficient_convention": "unmodified ORCA input coefficients",
            "status": "complete" if complete else "partial", "diagnostics": diagnostics}, cursor


def _resolve_mapping(block: dict[str, Any]) -> None:
    definitions = block["definitions"]
    atoms = block["geometry"]["atoms"]
    mappings = block["atom_group_mapping"]
    diagnostics = block["diagnostics"]
    map_by_index: dict[int, dict[str, Any]] = {}
    for row in mappings:
        if row["atom_index"] in map_by_index:
            diagnostics.append(_diag("duplicate_atom_group_mapping", "Atom has more than one printed group mapping.", row["source_line"]))
        map_by_index[row["atom_index"]] = row
    group_by_index: dict[int, dict[str, Any]] = {}
    for group in block["groups"]:
        if group["group_index"] in group_by_index:
            diagnostics.append(_diag("duplicate_group_description", "Group identifier has more than one description.", group["source_line"]))
        group_by_index[group["group_index"]] = group
    atom_indices = {a["index"] for a in atoms}
    for definition in definitions:
        selector = definition["selector"]
        members = selector.get("member_atom_indices", selector.get("atom_indices", []))
        if len(members) != len(set(members)) or not set(members).issubset(atom_indices):
            diagnostics.append(_diag("invalid_member_atom_indices", "Basis membership contains duplicate or unknown coordinate atom indices.", definition["source_start_line"]))
    resolved: list[dict[str, Any]] = []
    ao_count = 0
    for atom in atoms:
        index, element = atom["index"], atom["element"]
        explicit, general = [], []
        for definition in definitions:
            selector = definition["selector"]
            members = selector.get("member_atom_indices", selector.get("atom_indices", []))
            if members and index in members or selector["kind"] == "atom" and selector["atom_index"] == index:
                explicit.append(definition)
            elif selector["kind"] == "element" and selector.get("element") == element and not members:
                general.append(definition)
            elif selector["kind"] == "atomic_number" and selector["atomic_number"] == atom["atomic_number"] and not members:
                general.append(definition)
        candidates = explicit or general
        row = map_by_index.get(index)
        problems = []
        if row is None:
            problems.append("missing_atom_group_mapping")
        elif row["element"] != element:
            problems.append("atom_group_element_mismatch")
        elif row["group_index"] not in group_by_index:
            problems.append("missing_group_description")
        elif group_by_index[row["group_index"]]["element"] != element:
            problems.append("group_element_mismatch")
        if len(candidates) != 1:
            problems.append("ambiguous_atom_definition" if candidates else "missing_atom_definition")
        elif not explicit and len({r["group_index"] for r in mappings if r["element"] == element}) > 1:
            problems.append("ambiguous_element_groups")
        if len(candidates) == 1:
            context_element = candidates[0]["selector"].get("printed_context", {}).get("element")
            if context_element and context_element != element:
                problems.append("selector_context_element_mismatch")
        record: dict[str, Any] = {"atom_index": index, "element": element,
                                  "status": "unresolved" if problems else "resolved",
                                  "candidate_definition_indices": [d["definition_index"] for d in candidates]}
        if len(candidates) == 1:
            record["definition_index"] = candidates[0]["definition_index"]
            for shell in candidates[0]["shells"]:
                if shell["status"] == "complete":
                    ao_count += sum(2 * l + 1 for l in shell["angular_momenta"])
        for code in problems:
            diagnostics.append(_diag(code, f"Cannot unambiguously bind atom {index}{element} to its printed basis.", atom["source_line"]))
        resolved.append(record)
    if not atoms:
        diagnostics.append(_diag("basis_atom_mapping_unavailable", "No same-job coordinate atoms available to resolve basis definitions.", block["source_start_line"]))
    elif set(map_by_index) != {a["index"] for a in atoms}:
        diagnostics.append(_diag("atom_group_mapping_coverage", "Printed group mappings do not cover exactly the coordinate atom indices.", block["source_start_line"]))
    block["atom_definitions"] = resolved
    used = {d["definition_index"] for a in resolved for d in definitions
            if d["definition_index"] in a["candidate_definition_indices"]}
    for definition in definitions:
        if definition["definition_index"] not in used:
            diagnostics.append(_diag("unmatched_definition", "Printed definition is not associated with a coordinate atom.", definition["source_start_line"]))
    count_ok = block["geometry"]["status"] == "available" and bool(atoms) and all(a["status"] == "resolved" for a in resolved) and all(d["status"] == "complete" for d in definitions) and not diagnostics
    block["counts"] = {"definition_count": len(definitions), "coordinate_atom_count": len(atoms),
                       "mapped_atom_count": sum(a["status"] == "resolved" for a in resolved),
                       "spherical_ao_count": ao_count if count_ok else None,
                       "ao_count_convention": "derived assuming real spherical shells; validate against printed MO rows"}


class BasisDefinitionsModule(BaseModule):
    """Preserve every exact orbital PrintBasis block without selecting a final one."""

    name = "basis_definitions"

    def parse(self, lines: list[str]) -> dict[str, Any] | None:
        starts, infos, geometries, jobs = [], [], [], []
        for index, line in enumerate(lines):
            text = line.strip()
            if text == _HEADER:
                starts.append(index)
            elif text == _INFO:
                infos.append(index)
            elif text == _GEOMETRY:
                geometries.append(index)
            if is_wavefunction_job_boundary(line):
                jobs.append(index)
        if not starts:
            return None
        blocks = []
        for block_index, start in enumerate(starts):
            job_start = _previous(jobs, start, 0) or 0
            geom_start = _previous(geometries, start, job_start)
            info_start = _previous(infos, start, geom_start if geom_start is not None else job_start)
            next_job_pos = bisect_right(jobs, start)
            end = min(starts[block_index + 1] if block_index + 1 < len(starts) else len(lines),
                      jobs[next_job_pos] if next_job_pos < len(jobs) else len(lines))
            block: dict[str, Any] = {"block_index": block_index, "source_start_line": start + 1,
                                     "job_start_line": job_start + 1, "definitions": [],
                                     "groups": [], "atom_group_mapping": [], "diagnostics": [],
                                     "geometry": _geometry(lines, geom_start, start)}
            if info_start is None:
                block["diagnostics"].append(_diag("missing_basis_information", "No orbital basis information block in the current coordinate frame.", start + 1))
            else:
                block["information_source_start_line"] = info_start + 1
                for offset in range(info_start + 1, start):
                    if match := _GROUP.fullmatch(lines[offset]):
                        block["groups"].append({"group_index": int(match[1]), "element": match[2], "description": match[3], "source_line": offset + 1})
                    if match := _MAP.fullmatch(lines[offset]):
                        block["atom_group_mapping"].append({"atom_index": int(match[1]), "element": match[2], "group_index": int(match[3]), "source_line": offset + 1})
            cursor, members, selector_context = start + 1, None, None
            while cursor < end:
                text = lines[cursor].strip()
                if text.startswith("AUXILIARY/") or text in {_INFO, _GEOMETRY}:
                    break
                if "Members:" in text:
                    members = [int(v) for v in re.findall(r"\d+", text.split("Members:", 1)[1])]
                elif match := re.search(r"#\s*Basis set for element\s*:\s*([A-Z][a-z]?)\b", text, re.I):
                    selector_context = {"element": match[1], "source_line": cursor + 1, "raw_line": lines[cursor]}
                elif match := re.search(r"#\s*Basis set for atom\s*:\s*(\d+)\b", text, re.I):
                    selector_context = {"atom_index": int(match[1]), "source_line": cursor + 1, "raw_line": lines[cursor]}
                elif _NEW.fullmatch(lines[cursor]) or members is not None and _SHELL.fullmatch(lines[cursor]):
                    definition, cursor = _definition(lines, cursor, end, len(block["definitions"]), members, selector_context)
                    block["definitions"].append(definition)
                    members, selector_context = None, None
                    continue
                elif text and not text.startswith("#") and not set(text) <= {"-", " "}:
                    break
                cursor += 1
            block["source_end_line"] = max(start + 1, cursor)
            if not block["definitions"]:
                block["diagnostics"].append(_diag("missing_definitions", "Orbital basis header contains no readable definitions.", start + 1))
            _resolve_mapping(block)
            block["status"] = "complete" if not block["diagnostics"] and block["geometry"]["status"] == "available" and all(d["status"] == "complete" for d in block["definitions"]) else "partial"
            blocks.append(block)
        return {"schema_version": 1, "index_convention": "ORCA atoms are zero-based; source lines are one-based",
                "coefficient_convention": "unmodified ORCA input coefficients", "blocks": blocks,
                "summary": {"block_count": len(blocks), "complete_block_count": sum(b["status"] == "complete" for b in blocks)}}


PLUGIN_BUNDLE = PluginBundle(
    metadata=PluginMetadata(key="basis_definitions", name="Printed Orbital Basis Definitions",
                            short_help="Preserves orbital PrintBasis primitives, contractions, geometry, and mapping diagnostics."),
    parser_sections=(ParserSectionPlugin("basis_definitions", BasisDefinitionsModule, cache_version="1"),),
)
