"""Vibrational-frequency parser module.

Extracts ORCA harmonic-frequency output:
- vibrational frequencies, including zero/near-zero/imaginary modes
- normal-mode Cartesian displacement vectors from the printed mode table
- IR intensities and transition-dipole derivatives
- thermochemistry settings and energy correction summaries when printed
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ..output.csv_section_registry import CSVSectionPlugin
from ..output.markdown_section_registry import MarkdownSectionPlugin
from ..parser_section_plugin import ParserSectionAlias, ParserSectionPlugin
from ..plugin_bundle import PluginBundle, PluginMetadata
from .base import BaseModule


_FLOAT = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[EeDd][-+]?\d+)?"
_FREQUENCY_ROW_RE = re.compile(r"^\s*(\d+):\s+(" + _FLOAT + r")\s+cm\*\*-1\b", re.I)
_NORMAL_MODE_HEADER_RE = re.compile(r"^\s+((?:\d+\s+)+\d+)\s*$")
_NORMAL_MODE_ROW_RE = re.compile(r"^\s*(\d+)\s+(.+)$")
_IR_ROW_RE = re.compile(
    r"^\s*(\d+):\s+("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")\s+\(\s*("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")\s*\)\s*$",
    re.I,
)
_OVERTONE_ROW_RE = re.compile(
    r"^\s*(\d+(?:\+\d+)+):\s+("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")\s+\(\s*("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")\s*\)\s*$",
    re.I,
)
_RAMAN_ROW_RE = re.compile(
    r"^\s*(\d+):?\s+("
    + _FLOAT
    + r")\s+("
    + _FLOAT
    + r")(?:\s+("
    + _FLOAT
    + r"))?(?:\s+("
    + _FLOAT
    + r"))?",
    re.I,
)
_FIRST_VIBRATION_RE = re.compile(
    r"first frequency considered to be a vibration is\s+(\d+)",
    re.I,
)
_TOTAL_VIBRATION_RE = re.compile(
    r"total number of vibrations considered is\s+(\d+)",
    re.I,
)
_POINT_GROUP_RE = re.compile(
    r"Point Group:\s*([^,]+?)\s*,\s*Symmetry Number:\s*(\d+)",
    re.I,
)
_ROTATIONAL_CONSTANTS_RE = re.compile(
    r"Rotational constants in\s+(cm-1|MHz)\s*:\s*(.+)$",
    re.I,
)
_QRRHO_REFERENCE_RE = re.compile(
    r"reference frequency of\s+(" + _FLOAT + r")\s+cm-1",
    re.I,
)
_ROTATIONAL_ENTROPY_RE = re.compile(
    r"^\|\s*(sn=\s*\d+|Dinfh|Cinfv)\s*\|\s*S\(rot\)=\s*("
    + _FLOAT
    + r")\s+Eh\s+("
    + _FLOAT
    + r")\s+kcal/mol\|",
    re.I,
)
_SETTING_RE = re.compile(r"^\s*([A-Za-z][A-Za-z \-/]+?)\s+\.\.\.\s+(.+?)\s*$")
_THERMO_ENERGY_RE = re.compile(
    r"^\s*([A-Za-z][A-Za-z \-/()]+?)\s+\.\.\.\s+("
    + _FLOAT
    + r")\s+Eh(?:\s+("
    + _FLOAT
    + r")\s+kcal/mol)?",
    re.I,
)
_THERMO_TOTAL_RE = re.compile(
    r"^\s*(Total [A-Za-z][A-Za-z \-/()]+?)\s+("
    + _FLOAT
    + r")\s+Eh(?:\s+("
    + _FLOAT
    + r")\s+kcal/mol)?",
    re.I,
)
_VIB_ENERGY_RE = re.compile(
    r"^\s*freq\.\s+(" + _FLOAT + r")\s+E\(vib\)\s+\.\.\.\s+(" + _FLOAT + r")",
    re.I,
)

WriteCSV = Callable[[Path, str, List[Dict[str, Any]], List[str]], Path]


def _to_float(value: str) -> float:
    return float(value.replace("D", "E").replace("d", "e"))


def _floats(text: str) -> List[float]:
    return [_to_float(match) for match in re.findall(_FLOAT, text)]


def _normal_key(label: str) -> str:
    return (
        label.strip()
        .lower()
        .replace("/", "_")
        .replace("-", "_")
        .replace("(", "")
        .replace(")", "")
        .replace(" ", "_")
    )


class VibrationsModule(BaseModule):
    """Extract ORCA vibrational frequencies, normal modes, spectra, and thermochemistry.

    The parser keeps ORCA's printed mode numbering intact.  Fundamental IR and
    Raman rows remain available under their historical keys, while the
    ``spectra`` payload adds plot-oriented peak collections with units and
    source-quantity metadata for downstream spectral reconstruction.
    """

    name = "vibrations"

    def parse(self, lines: List[str]) -> Optional[Dict[str, Any]]:
        frequency_idx = self.find_last_line(lines, "VIBRATIONAL FREQUENCIES")
        ir_idx = self.find_last_line(lines, "IR SPECTRUM")
        overtone_idx = self.find_last_line(lines, "OVERTONES AND COMBINATION BANDS")
        raman_idx = self.find_last_line(lines, "RAMAN SPECTRUM")
        normal_idx = self.find_last_line(lines, "NORMAL MODES")
        thermo_idx = self.find_last_line(lines, "THERMOCHEMISTRY AT")
        if (
            frequency_idx == -1
            and ir_idx == -1
            and overtone_idx == -1
            and raman_idx == -1
            and normal_idx == -1
            and thermo_idx == -1
        ):
            return None

        frequencies = _parse_frequency_rows(lines, frequency_idx) if frequency_idx != -1 else []
        frequency_by_mode = {row["mode"]: row for row in frequencies}
        normal_modes = _parse_normal_modes(lines, normal_idx, len(frequencies)) if normal_idx != -1 else {}
        ir_rows = _parse_ir_spectrum(lines, ir_idx) if ir_idx != -1 else []
        overtone_rows = _parse_overtone_combination_bands(lines, overtone_idx) if overtone_idx != -1 else []
        raman_rows = _parse_raman_spectrum(lines, raman_idx) if raman_idx != -1 else []
        thermo = _parse_thermochemistry(lines, thermo_idx) if thermo_idx != -1 else {}
        count_metadata = _parse_vibration_count_metadata(lines, frequency_idx)
        first_vibration = count_metadata.get("first_vibration_mode")
        total_vibrations_considered = count_metadata.get("total_vibrations_considered")

        for ir_row in ir_rows:
            mode = ir_row["mode"]
            frequency_by_mode.setdefault(mode, {"mode": mode})
            frequency_by_mode[mode].update({
                "frequency_cm-1": ir_row["frequency_cm-1"],
                "epsilon_L_mol_cm": ir_row["epsilon_L_mol_cm"],
                "ir_intensity_km_mol": ir_row["ir_intensity_km_mol"],
                "transition_dipole_squared_au": ir_row["transition_dipole_squared_au"],
                "transition_dipole_derivative_au": ir_row["transition_dipole_derivative_au"],
            })
            frequency_by_mode[mode]["frequency_cm_1"] = ir_row["frequency_cm_1"]

        for raman_row in raman_rows:
            mode = raman_row["mode"]
            frequency_by_mode.setdefault(mode, {"mode": mode})
            frequency_by_mode[mode].update({
                "frequency_cm-1": raman_row["frequency_cm-1"],
                "frequency_cm_1": raman_row["frequency_cm_1"],
                "raman_activity": raman_row["raman_activity"],
                "raman_activity_A4_amu": raman_row["raman_activity_A4_amu"],
                "raman_depolarization": raman_row.get("raman_depolarization"),
                "raman_extra": raman_row.get("raman_extra"),
            })

        for mode, displacements in normal_modes.items():
            frequency_by_mode.setdefault(mode, {"mode": mode})
            frequency_by_mode[mode]["displacements"] = displacements
            frequency_by_mode[mode]["max_displacement"] = max(
                (vector["magnitude"] for vector in displacements),
                default=0.0,
            )

        modes = [
            _classify_mode(row, first_vibration_mode=first_vibration)
            for _mode, row in sorted(frequency_by_mode.items(), key=lambda item: item[0])
        ]
        vibrational_modes = [mode for mode in modes if mode.get("is_vibration")]
        ir_active = [
            mode for mode in vibrational_modes
            if (mode.get("ir_intensity_km_mol") or 0) > 0
        ]
        raman_active = [
            mode for mode in vibrational_modes
            if mode.get("raman_activity") is not None
        ]

        data: Dict[str, Any] = {
            "modes": modes,
            "n_modes": len(modes),
            "n_vibrations": total_vibrations_considered or len(vibrational_modes),
            "n_vibrations_from_modes": len(vibrational_modes),
            "n_ir_active": len(ir_active),
            "n_raman_active": len(raman_active),
            "n_raman_positive": sum(
                1
                for mode in raman_active
                if (mode.get("raman_activity") or 0) > 0
            ),
            "imaginary_modes": [mode for mode in modes if mode.get("classification") == "imaginary"],
            "near_zero_modes": [mode for mode in modes if mode.get("classification") == "near_zero"],
            "ir_spectrum": ir_rows,
            "ir_overtone_combination_bands": overtone_rows,
            "raman_spectrum": raman_rows,
            "spectra": _build_spectra_payload(ir_rows, raman_rows, overtone_rows),
            "thermochemistry": thermo,
        }
        if first_vibration is not None:
            data["first_vibration_mode"] = first_vibration
        if total_vibrations_considered is not None:
            data["total_vibrations_considered"] = total_vibrations_considered
        if frequencies:
            data["scaling_factor"] = _parse_scaling_factor(lines, frequency_idx)
        return data if modes or ir_rows or overtone_rows or raman_rows or thermo else None


def _parse_frequency_rows(lines: List[str], start: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in lines[start + 1:]:
        if rows and not line.strip():
            break
        match = _FREQUENCY_ROW_RE.match(line)
        if match:
            rows.append({
                "mode": int(match.group(1)),
                "frequency_cm-1": _to_float(match.group(2)),
                "frequency_cm_1": _to_float(match.group(2)),
            })
    return rows


def _parse_scaling_factor(lines: List[str], start: int) -> Optional[float]:
    for line in lines[start + 1:min(start + 10, len(lines))]:
        match = re.search(r"Scaling factor for frequencies\s*=\s*(" + _FLOAT + r")", line, re.I)
        if match:
            return _to_float(match.group(1))
    return None


def _parse_normal_modes(lines: List[str], start: int, n_modes: int) -> Dict[int, List[Dict[str, float]]]:
    values_by_mode: Dict[int, Dict[int, float]] = {}
    current_modes: List[int] = []
    expected_coords = n_modes if n_modes else None
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("IR SPECTRUM") or stripped.startswith("------------"):
            if values_by_mode:
                break
            continue
        header = _NORMAL_MODE_HEADER_RE.match(line)
        if header:
            current_modes = [int(value) for value in header.group(1).split()]
            for mode in current_modes:
                values_by_mode.setdefault(mode, {})
            continue
        row = _NORMAL_MODE_ROW_RE.match(line)
        if not row or not current_modes:
            continue
        coord = int(row.group(1))
        values = _floats(row.group(2))
        if len(values) < len(current_modes):
            continue
        for mode, value in zip(current_modes, values):
            values_by_mode.setdefault(mode, {})[coord] = value
        if expected_coords is not None and coord >= expected_coords - 1 and max(current_modes) >= n_modes - 1:
            break

    displacements_by_mode: Dict[int, List[Dict[str, float]]] = {}
    for mode, coord_values in values_by_mode.items():
        if not coord_values:
            continue
        max_coord = max(coord_values)
        vectors: List[Dict[str, float]] = []
        for atom_index in range((max_coord // 3) + 1):
            dx = coord_values.get(atom_index * 3, 0.0)
            dy = coord_values.get(atom_index * 3 + 1, 0.0)
            dz = coord_values.get(atom_index * 3 + 2, 0.0)
            magnitude = (dx * dx + dy * dy + dz * dz) ** 0.5
            vectors.append({
                "atom_index": atom_index,
                "dx": dx,
                "dy": dy,
                "dz": dz,
                "magnitude": magnitude,
            })
        displacements_by_mode[mode] = vectors
    return displacements_by_mode


def _parse_ir_spectrum(lines: List[str], start: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in lines[start + 1:]:
        match = _IR_ROW_RE.match(line)
        if match:
            frequency = _to_float(match.group(2))
            epsilon = _to_float(match.group(3))
            intensity = _to_float(match.group(4))
            t_squared = _to_float(match.group(5))
            rows.append({
                "mode": int(match.group(1)),
                "band_label": str(match.group(1)),
                "band_type": "fundamental",
                "frequency_cm-1": frequency,
                "frequency_cm_1": frequency,
                "epsilon_L_mol_cm": epsilon,
                "ir_intensity_km_mol": intensity,
                "transition_dipole_squared_au": t_squared,
                "transition_dipole_derivative_au": {
                    "x": _to_float(match.group(6)),
                    "y": _to_float(match.group(7)),
                    "z": _to_float(match.group(8)),
                },
            })
            continue
        if rows and (not line.strip() or line.startswith("* ") or "first frequency considered" in line.lower()):
            break
    return rows


def _parse_overtone_combination_bands(lines: List[str], start: int) -> List[Dict[str, Any]]:
    """Parse NEARIR overtone and combination-band rows when ORCA prints them."""

    rows: List[Dict[str, Any]] = []
    if start < 0:
        return rows
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped:
            if rows:
                break
            continue
        if set(stripped) <= {"-"} or "mode" in stripped.lower() or "freq" in stripped.lower():
            continue
        match = _OVERTONE_ROW_RE.match(line)
        if match:
            label = match.group(1)
            components = [int(value) for value in label.split("+")]
            frequency = _to_float(match.group(2))
            rows.append({
                "mode_label": label,
                "band_label": label,
                "band_type": "overtone" if len(set(components)) == 1 else "combination",
                "mode_components": components,
                "frequency_cm-1": frequency,
                "frequency_cm_1": frequency,
                "epsilon_L_mol_cm": _to_float(match.group(3)),
                "ir_intensity_km_mol": _to_float(match.group(4)),
                "transition_dipole_squared_au": _to_float(match.group(5)),
                "transition_dipole_derivative_au": {
                    "x": _to_float(match.group(6)),
                    "y": _to_float(match.group(7)),
                    "z": _to_float(match.group(8)),
                },
            })
            continue
        if rows and (stripped.startswith("*") or stripped.isupper()):
            break
    return rows


def _parse_raman_spectrum(lines: List[str], start: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in lines[start + 1:]:
        stripped = line.strip()
        if not stripped:
            if rows:
                break
            continue
        if (
            set(stripped) <= {"-"} or
            "mode" in stripped.lower() or
            "freq" in stripped.lower() or
            "activity" in stripped.lower()
        ):
            continue
        match = _RAMAN_ROW_RE.match(line)
        if match:
            frequency = _to_float(match.group(2))
            activity = _to_float(match.group(3))
            row: Dict[str, Any] = {
                "mode": int(match.group(1)),
                "frequency_cm-1": frequency,
                "frequency_cm_1": frequency,
                "raman_activity": activity,
                "raman_activity_A4_amu": activity,
            }
            if match.group(4) is not None:
                row["raman_depolarization"] = _to_float(match.group(4))
            if match.group(5) is not None:
                row["raman_extra"] = _to_float(match.group(5))
            rows.append(row)
            continue
        if rows and (stripped.startswith("*") or stripped.isupper()):
            break
    return rows


def _parse_vibration_count_metadata(lines: List[str], frequency_start: int) -> Dict[str, int]:
    """Return ORCA's own vibrational-mode cutoff/count metadata.

    Large molecules can print long IR and Raman tables before the summary
    lines.  Searching the whole frequency-output tail avoids undercounting
    low-frequency but thermochemistry-included modes.
    """

    start = max(frequency_start, 0)
    metadata: Dict[str, int] = {}
    for line in lines[start:]:
        first = _FIRST_VIBRATION_RE.search(line)
        if first:
            metadata["first_vibration_mode"] = int(first.group(1))
        total = _TOTAL_VIBRATION_RE.search(line)
        if total:
            metadata["total_vibrations_considered"] = int(total.group(1))
        if metadata.get("first_vibration_mode") is not None and metadata.get("total_vibrations_considered") is not None:
            break
    return metadata


def _parse_thermochemistry(lines: List[str], start: int) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "vibrational_energies": [],
        "assumptions": [],
        "notes": [],
        "formulas": {},
        "rotational_entropy_alternatives": [],
    }
    if start < 0:
        return data
    title_match = re.search(r"THERMOCHEMISTRY AT\s+(" + _FLOAT + r")K", lines[start], re.I)
    if title_match:
        data["temperature_K"] = _to_float(title_match.group(1))
    capture_assumptions = False
    active_note_index: Optional[int] = None
    for line in lines[start + 1:]:
        stripped = line.strip()
        if line.startswith("Timings for individual modules") or stripped.startswith("SUGGESTED CITATIONS"):
            break
        if not stripped:
            capture_assumptions = False
            active_note_index = None
            continue

        if "Throughout the following assumptions" in line:
            capture_assumptions = True
            continue
        if capture_assumptions:
            assumption = re.match(r"^\s*\((\d+)\)\s+(.+?)\s*$", line)
            if assumption:
                data["assumptions"].append({
                    "index": int(assumption.group(1)),
                    "text": assumption.group(2).strip(),
                })
                continue
            if data["assumptions"] and line.startswith("      "):
                data["assumptions"][-1]["text"] += " " + stripped
                continue
            capture_assumptions = False

        if stripped.startswith("Note:"):
            data["notes"].append(stripped[5:].strip())
            active_note_index = len(data["notes"]) - 1
            continue
        if active_note_index is not None and line.startswith(" "):
            data["notes"][active_note_index] += " " + stripped
            continue

        _parse_thermo_formula(stripped, data)

        point_group = _POINT_GROUP_RE.search(line)
        if point_group:
            data["point_group"] = point_group.group(1).strip()
            data["symmetry_number"] = int(point_group.group(2))
            continue

        rotational = _ROTATIONAL_CONSTANTS_RE.search(line)
        if rotational:
            values = _floats(rotational.group(2))
            if rotational.group(1).lower() == "mhz":
                data["rotational_constants_MHz"] = values
            else:
                data["rotational_constants_cm_1"] = values
            continue

        qrrho_reference = _QRRHO_REFERENCE_RE.search(line)
        if qrrho_reference:
            data["qrrho_reference_frequency_cm_1"] = _to_float(qrrho_reference.group(1))
            continue

        rotational_entropy = _ROTATIONAL_ENTROPY_RE.match(line)
        if rotational_entropy:
            data["rotational_entropy_alternatives"].append({
                "symmetry_label": " ".join(rotational_entropy.group(1).split()),
                "S_rot_Eh": _to_float(rotational_entropy.group(2)),
                "S_rot_kcal_mol": _to_float(rotational_entropy.group(3)),
            })
            continue

        setting = _SETTING_RE.match(line)
        if setting:
            key = _normal_key(setting.group(1))
            raw_value = setting.group(2).strip()
            data[key] = _coerce_thermo_value(raw_value)
            _store_numeric_unit_alias(data, key, data[key])
        vib = _VIB_ENERGY_RE.match(line)
        if vib:
            data["vibrational_energies"].append({
                "frequency_cm-1": _to_float(vib.group(1)),
                "frequency_cm_1": _to_float(vib.group(1)),
                "E_vib_kcal_mol": _to_float(vib.group(2)),
            })
            continue
        energy = _THERMO_ENERGY_RE.match(line) or _THERMO_TOTAL_RE.match(line)
        if energy:
            key = _normal_key(energy.group(1))
            data[f"{key}_Eh"] = _to_float(energy.group(2))
            if energy.group(3) is not None:
                data[f"{key}_kcal_mol"] = _to_float(energy.group(3))
            _store_thermo_energy_aliases(data, key, energy)
    return {key: value for key, value in data.items() if value not in ([], {}, None, "")}


def _coerce_thermo_value(raw_value: str) -> Any:
    value = raw_value.strip()
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    match = re.match(r"^(" + _FLOAT + r")\s*([A-Za-z][A-Za-z0-9/*^().+-]*)?", value)
    if match:
        numeric = _to_float(match.group(1))
        unit = match.group(2)
        return {"value": numeric, "unit": unit} if unit else numeric
    return value


def _parse_thermo_formula(stripped: str, data: Dict[str, Any]) -> None:
    """Capture compact formula statements that qualify thermochemical totals."""

    formulas = data.setdefault("formulas", {})
    if stripped.startswith("The inner energy is:"):
        formulas["inner_energy"] = stripped.split(":", 1)[1].strip()
    elif stripped.startswith("The enthalpy is"):
        formulas["enthalpy"] = stripped
    elif stripped.startswith("The entropy contributions are"):
        formulas["entropy"] = stripped
    elif stripped.startswith("The Gibbs free energy is"):
        formulas["gibbs_free_energy"] = stripped


def _store_numeric_unit_alias(data: Dict[str, Any], key: str, value: Any) -> None:
    """Add simple numeric aliases for unit-bearing thermochemistry settings."""

    if not isinstance(value, dict) or "value" not in value:
        return
    unit = str(value.get("unit", "")).lower()
    suffix_by_unit = {
        "k": "_K",
        "atm": "_atm",
        "amu": "_amu",
        "cm^-1": "_cm_1",
        "cm**-1": "_cm_1",
    }
    suffix = suffix_by_unit.get(unit)
    if suffix:
        data[f"{key}{suffix}"] = value["value"]


def _store_thermo_energy_aliases(data: Dict[str, Any], key: str, match: re.Match[str]) -> None:
    """Expose clearer aliases for ORCA labels whose punctuation normalizes poorly."""

    alias_by_key = {
        "g_eel": "gibbs_minus_electronic_energy",
    }
    alias = alias_by_key.get(key)
    if not alias:
        return
    data[f"{alias}_Eh"] = _to_float(match.group(2))
    if match.group(3) is not None:
        data[f"{alias}_kcal_mol"] = _to_float(match.group(3))


def _classify_mode(row: Dict[str, Any], *, first_vibration_mode: Optional[int] = None) -> Dict[str, Any]:
    frequency = row.get("frequency_cm-1")
    if not isinstance(frequency, (int, float)):
        row["classification"] = "unknown"
        row["is_vibration"] = False
        return row
    if frequency < -1.0:
        row["classification"] = "imaginary"
    elif first_vibration_mode is not None and row.get("mode", -1) >= first_vibration_mode:
        row["classification"] = "vibration"
    elif first_vibration_mode is not None and row.get("mode", -1) < first_vibration_mode:
        row["classification"] = "near_zero" if abs(frequency) < 20.0 else "translation_rotation"
    elif abs(frequency) < 20.0:
        row["classification"] = "near_zero"
    else:
        row["classification"] = "vibration"
    row["is_vibration"] = row["classification"] == "vibration"
    return row


def _build_spectra_payload(
    ir_rows: List[Dict[str, Any]],
    raman_rows: List[Dict[str, Any]],
    overtone_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build plot-oriented peak datasets without applying broadening."""

    spectra: Dict[str, Any] = {}
    if ir_rows or overtone_rows:
        peaks = [_ir_peak(row) for row in ir_rows] + [_ir_peak(row) for row in overtone_rows]
        spectra["ir"] = {
            "kind": "ir",
            "source": "IR SPECTRUM",
            "x_field": "frequency_cm_1",
            "x_unit": "cm^-1",
            "default_y_field": "epsilon_L_mol_cm",
            "default_y_unit": "L/(mol*cm)",
            "alternate_y_fields": {
                "ir_intensity_km_mol": "km/mol",
                "transition_dipole_squared_au": "a.u.",
            },
            "line_shape": "sticks",
            "plot_note": (
                "ORCA's orca_mapspc utility uses epsilon for IR plotting; "
                "integrated absorption coefficients remain available."
            ),
            "fundamental_count": len(ir_rows),
            "overtone_combination_count": len(overtone_rows),
            "peaks": peaks,
        }
    if raman_rows:
        spectra["raman_activity"] = {
            "kind": "raman",
            "source": "RAMAN SPECTRUM",
            "x_field": "frequency_cm_1",
            "x_unit": "cm^-1",
            "default_y_field": "raman_activity_A4_amu",
            "default_y_unit": "A^4/amu",
            "alternate_y_fields": {
                "raman_depolarization": "ratio",
            },
            "line_shape": "sticks",
            "plot_note": (
                "ORCA prints Raman scattering activities. Laser- and "
                "temperature-dependent Raman intensities must be derived from "
                "activity, excitation wavenumber, frequency, and temperature."
            ),
            "relative_intensity_formula": (
                "I_i proportional to ((nu0 - nu_i)^4 * S_i) / "
                "(nu_i * (1 - exp(-h*c*nu_i/(k*T))))"
            ),
            "peaks": [_raman_peak(row) for row in raman_rows],
        }
    return spectra


def _ir_peak(row: Dict[str, Any]) -> Dict[str, Any]:
    derivative = row.get("transition_dipole_derivative_au") or {}
    return {
        "mode": row.get("mode"),
        "mode_label": row.get("mode_label") or row.get("band_label") or str(row.get("mode", "")),
        "mode_components": row.get("mode_components"),
        "band_type": row.get("band_type", "fundamental"),
        "frequency_cm_1": row.get("frequency_cm_1", row.get("frequency_cm-1")),
        "epsilon_L_mol_cm": row.get("epsilon_L_mol_cm"),
        "ir_intensity_km_mol": row.get("ir_intensity_km_mol"),
        "transition_dipole_squared_au": row.get("transition_dipole_squared_au"),
        "tx_au": derivative.get("x"),
        "ty_au": derivative.get("y"),
        "tz_au": derivative.get("z"),
    }


def _raman_peak(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "mode": row.get("mode"),
        "frequency_cm_1": row.get("frequency_cm_1", row.get("frequency_cm-1")),
        "raman_activity_A4_amu": row.get("raman_activity_A4_amu", row.get("raman_activity")),
        "raman_depolarization": row.get("raman_depolarization"),
    }


def _write_vibrations_csv_section(
    data: Dict[str, Any],
    directory: Path,
    stem: str,
    write_csv: WriteCSV,
) -> List[Path]:
    """Write vibrational mode, spectral-stick, and thermochemistry CSV files."""

    vibrations = data.get("vibrations")
    if not vibrations:
        return []

    files: List[Path] = []
    modes = vibrations.get("modes") or []
    if modes:
        mode_rows = []
        for mode in modes:
            mode_rows.append({
                "mode": mode.get("mode"),
                "frequency_cm_1": mode.get("frequency_cm_1", mode.get("frequency_cm-1")),
                "classification": mode.get("classification"),
                "is_vibration": mode.get("is_vibration"),
                "ir_intensity_km_mol": mode.get("ir_intensity_km_mol", ""),
                "epsilon_L_mol_cm": mode.get("epsilon_L_mol_cm", ""),
                "transition_dipole_squared_au": mode.get("transition_dipole_squared_au", ""),
                "raman_activity_A4_amu": mode.get("raman_activity_A4_amu", mode.get("raman_activity", "")),
                "raman_depolarization": mode.get("raman_depolarization", ""),
                "max_displacement": mode.get("max_displacement", ""),
            })
        files.append(write_csv(
            directory,
            f"{stem}_vibrations_modes.csv",
            mode_rows,
            [
                "mode", "frequency_cm_1", "classification", "is_vibration",
                "ir_intensity_km_mol", "epsilon_L_mol_cm",
                "transition_dipole_squared_au", "raman_activity_A4_amu",
                "raman_depolarization", "max_displacement",
            ],
        ))

    ir_peaks = ((vibrations.get("spectra") or {}).get("ir") or {}).get("peaks") or []
    if ir_peaks:
        files.append(write_csv(
            directory,
            f"{stem}_vibrations_ir_sticks.csv",
            ir_peaks,
            [
                "mode", "mode_label", "mode_components", "band_type",
                "frequency_cm_1", "epsilon_L_mol_cm", "ir_intensity_km_mol",
                "transition_dipole_squared_au", "tx_au", "ty_au", "tz_au",
            ],
        ))

    raman_peaks = ((vibrations.get("spectra") or {}).get("raman_activity") or {}).get("peaks") or []
    if raman_peaks:
        files.append(write_csv(
            directory,
            f"{stem}_vibrations_raman_sticks.csv",
            raman_peaks,
            ["mode", "frequency_cm_1", "raman_activity_A4_amu", "raman_depolarization"],
        ))

    thermo = vibrations.get("thermochemistry") or {}
    thermo_rows = _thermochemistry_csv_rows(thermo)
    if thermo_rows:
        files.append(write_csv(
            directory,
            f"{stem}_vibrations_thermochemistry.csv",
            thermo_rows,
            ["key", "value", "unit"],
        ))

    vib_energies = thermo.get("vibrational_energies") or []
    if vib_energies:
        files.append(write_csv(
            directory,
            f"{stem}_vibrations_thermal_mode_energies.csv",
            vib_energies,
            ["frequency_cm_1", "frequency_cm-1", "E_vib_kcal_mol"],
        ))
    return files


def _thermochemistry_csv_rows(thermo: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten scalar thermochemistry settings and totals for CSV export."""

    rows: List[Dict[str, Any]] = []
    for key, value in thermo.items():
        if key in {"vibrational_energies", "assumptions", "notes", "formulas", "rotational_entropy_alternatives"}:
            continue
        if isinstance(value, dict) and "value" in value:
            rows.append({"key": key, "value": value.get("value"), "unit": value.get("unit", "")})
        elif isinstance(value, (str, int, float, bool)):
            rows.append({"key": key, "value": value, "unit": ""})
    return rows


def _render_vibrations_markdown_blocks(data: Dict[str, Any], helpers: Any, render_options: Any) -> List[str]:
    """Render a compact vibrations section for Markdown reports."""

    del render_options
    vibrations = data.get("vibrations")
    if not vibrations:
        return []

    h2 = "#" * (helpers.heading_level + 1)
    lines = [f"{h2} Vibrational Frequencies / IR / Raman"]
    bits = [
        f"modes={vibrations.get('n_modes')}",
        f"vibrations={vibrations.get('n_vibrations')}",
    ]
    if vibrations.get("first_vibration_mode") is not None:
        bits.append(f"first vibration={vibrations['first_vibration_mode']}")
    if vibrations.get("scaling_factor") is not None:
        bits.append(f"scale={helpers.format_number(vibrations['scaling_factor'])}")
    lines.append(" | ".join(bits))

    modes = vibrations.get("modes") or []
    rows = [("Mode", "freq (cm^-1)", "class", "IR (km/mol)", "Raman (A^4/amu)")]
    for mode in modes[:20]:
        rows.append((
            str(mode.get("mode", "")),
            helpers.format_number(mode.get("frequency_cm_1", mode.get("frequency_cm-1")), ".2f"),
            str(mode.get("classification", "")),
            helpers.format_number(mode.get("ir_intensity_km_mol"), ".2f"),
            helpers.format_number(mode.get("raman_activity_A4_amu", mode.get("raman_activity")), ".4f"),
        ))
    if len(rows) > 1:
        lines.append(helpers.make_table(rows))
    if len(modes) > 20:
        lines.append(f"*Showing first 20 of {len(modes)} parsed modes; JSON/CSV exports contain all rows.*")

    thermo = vibrations.get("thermochemistry") or {}
    if thermo:
        thermo_bits = []
        if thermo.get("temperature_K") is not None:
            thermo_bits.append(f"T={helpers.format_number(thermo.get('temperature_K'), '.2f')} K")
        if thermo.get("pressure_atm") is not None:
            thermo_bits.append(f"p={helpers.format_number(thermo.get('pressure_atm'), '.2f')} atm")
        if thermo.get("quasi_rrho") is not None:
            thermo_bits.append(f"Quasi-RRHO={thermo.get('quasi_rrho')}")
        if thermo.get("zero_point_energy_kcal_mol") is not None:
            thermo_bits.append(f"ZPE={helpers.format_number(thermo.get('zero_point_energy_kcal_mol'), '.2f')} kcal/mol")
        if thermo.get("final_gibbs_free_energy_Eh") is not None:
            thermo_bits.append(f"G={helpers.format_number(thermo.get('final_gibbs_free_energy_Eh'), '.8f')} Eh")
        if thermo_bits:
            lines.append("**Thermochemistry:** " + " | ".join(thermo_bits))

    return ["\n\n".join(lines)]


VIBRATIONS_CSV_SECTION_PLUGIN = CSVSectionPlugin(
    key="vibrations",
    order=165,
    render_files=_write_vibrations_csv_section,
)

VIBRATIONS_MARKDOWN_SECTION_PLUGIN = MarkdownSectionPlugin(
    key="vibrations",
    order=75,
    render_molecule_blocks=_render_vibrations_markdown_blocks,
)


PLUGIN_BUNDLE = PluginBundle(
    metadata=PluginMetadata(
        key="vibrations",
        name="Vibrational Frequencies",
        short_help="Built-in parser for ORCA vibrational frequencies, normal modes, IR spectra, and thermochemistry.",
        description=(
            "Self-registering parser module for frequency jobs. It exposes "
            "normal-mode displacement vectors, IR/Raman stick spectra, and "
            "thermochemistry metadata as structured data for Workbench "
            "visualization and export."
        ),
        docs_path="orca_workbench/PROPERTY_VISUALIZATION_STANDARD.md",
        examples=(
            "orca_parser freq.out --sections vibrations --json",
            "orca_workbench  # load a frequency output and inspect the Vibrations module",
        ),
    ),
    parser_sections=(
        ParserSectionPlugin("vibrations", VibrationsModule, cache_version="1"),
    ),
    parser_aliases=(
        ParserSectionAlias(name="freq", section_keys=("vibrations",)),
        ParserSectionAlias(name="vibrations", section_keys=("vibrations",)),
    ),
    markdown_sections=(
        VIBRATIONS_MARKDOWN_SECTION_PLUGIN,
    ),
    csv_sections=(
        VIBRATIONS_CSV_SECTION_PLUGIN,
    ),
)
