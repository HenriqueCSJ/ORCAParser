"""
Module for SCF total energy, convergence data, and DFT components.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from ..job_family_registry import CalculationFamilyPlugin
from ..parser_section_plugin import ParserSectionPlugin
from ..plugin_bundle import PluginBundle, PluginMetadata
from .base import BaseModule


_FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"


class SCFModule(BaseModule):
    """
    Extracts:
    - Total energy and energy components (nuclear repulsion, electronic, 1e, 2e)
    - Virial components (kinetic, potential)
    - DFT components (N_alpha, N_beta, XC, NL)
    - SCF convergence metrics
    - <S**2> for UHF
    """

    name = "scf"

    def parse(self, lines):
        data = {}

        # --- Total energy (from FINAL SINGLE POINT ENERGY) ---
        idx = self.find_last_line(lines, "FINAL SINGLE POINT ENERGY")
        if idx != -1:
            m = re.search(r"FINAL SINGLE POINT ENERGY\s+([-\d.]+)", lines[idx])
            if m:
                data["final_single_point_energy_Eh"] = float(m.group(1))

        # --- Energy components from the last TOTAL SCF ENERGY block ---
        idx = self.find_last_line(lines, "TOTAL SCF ENERGY")
        if idx != -1:
            for ln in lines[idx: idx + 25]:
                m = re.search(r"Total Energy\s+:\s+([-\d.]+)\s+Eh\s+([-\d.]+)\s+eV", ln)
                if m:
                    data["total_energy_Eh"] = float(m.group(1))
                    data["total_energy_eV"] = float(m.group(2))
                m = re.search(r"Nuclear Repulsion\s+:\s+([-\d.]+)\s+Eh", ln)
                if m:
                    data["nuclear_repulsion_Eh"] = float(m.group(1))
                m = re.search(r"Electronic Energy\s+:\s+([-\d.]+)\s+Eh", ln)
                if m:
                    data["electronic_energy_Eh"] = float(m.group(1))
                m = re.search(r"One Electron Energy:\s+([-\d.]+)\s+Eh", ln)
                if m:
                    data["one_electron_energy_Eh"] = float(m.group(1))
                m = re.search(r"Two Electron Energy:\s+([-\d.]+)\s+Eh", ln)
                if m:
                    data["two_electron_energy_Eh"] = float(m.group(1))
                m = re.search(r"Potential Energy\s+:\s+([-\d.]+)\s+Eh", ln)
                if m:
                    data["potential_energy_Eh"] = float(m.group(1))
                m = re.search(r"Kinetic Energy\s+:\s+([-\d.]+)\s+Eh", ln)
                if m:
                    data["kinetic_energy_Eh"] = float(m.group(1))
                m = re.search(r"Virial Ratio\s+:\s+([-\d.]+)", ln)
                if m:
                    data["virial_ratio"] = float(m.group(1))

        # --- DFT components ---
        dft = {}
        idx_dft = self.find_last_line(lines, "DFT components:")
        if idx_dft != -1:
            for ln in lines[idx_dft: idx_dft + 15]:
                m = re.search(r"N\(Alpha\)\s+:\s+([\d.]+)\s+electrons", ln)
                if m:
                    dft["N_alpha"] = float(m.group(1))
                m = re.search(r"N\(Beta\)\s+:\s+([\d.]+)\s+electrons", ln)
                if m:
                    dft["N_beta"] = float(m.group(1))
                m = re.search(r"N\(Total\)\s+:\s+([\d.]+)\s+electrons", ln)
                if m:
                    dft["N_total"] = float(m.group(1))
                m = re.search(r"E\(XC\)\s+:\s+([-\d.]+)\s+Eh", ln)
                if m:
                    dft["E_xc_Eh"] = float(m.group(1))
                m = re.search(r"NL Energy, E\(C,NL\)\s+:\s+([-\d.]+)\s+Eh", ln)
                if m:
                    dft["E_nl_Eh"] = float(m.group(1))
            if dft:
                data["dft_components"] = dft

        # --- NL dispersion energy ---
        idx_nl = self.find_last_line(lines, "NL    Energy:")
        if idx_nl != -1:
            m = re.search(r"NL\s+Energy:\s+([-\d.]+)", lines[idx_nl])
            if m:
                data["nl_dispersion_energy_Eh"] = float(m.group(1))

        # --- SCF convergence ---
        tolerances = _parse_scf_tolerance_block(lines)
        if tolerances:
            data["scf_tolerances"] = tolerances

        iteration_blocks = _parse_scf_iteration_blocks(lines)
        if iteration_blocks:
            data["scf_iteration_blocks"] = iteration_blocks
            final_block = iteration_blocks[-1]
            data["scf_iterations"] = final_block.get("rows", [])
            data["scf_algorithm_events"] = final_block.get("events", [])
            data["scf_algorithm_summary"] = {
                "block_count": len(iteration_blocks),
                "final_block_index": final_block.get("block_index"),
                "algorithms": final_block.get("algorithms", []),
                "convergence_signal": final_block.get("convergence_signal"),
                "final_iteration": (final_block.get("final_row") or {}).get("iteration"),
            }

        conv = {}
        idx_c = _find_last_exact_heading(lines, "SCF CONVERGENCE")
        if idx_c != -1:
            for ln in lines[idx_c: idx_c + 12]:
                m = re.search(r"Last Energy change\s+\.\.\.\s+(%s)\s+Tolerance\s+:\s+(%s)" % (_FLOAT_RE, _FLOAT_RE), ln, re.I)
                if m:
                    conv["last_energy_change"] = float(m.group(1))
                    conv["energy_tolerance"] = float(m.group(2))
                m = re.search(r"Last MAX-Density change\s+\.\.\.\s+(%s)\s+Tolerance\s+:\s+(%s)" % (_FLOAT_RE, _FLOAT_RE), ln, re.I)
                if m:
                    conv["last_max_density_change"] = float(m.group(1))
                    conv["max_density_tolerance"] = float(m.group(2))
                    conv["density_tolerance"] = conv["max_density_tolerance"]
                m = re.search(r"Last RMS-Density change\s+\.\.\.\s+(%s)\s+Tolerance\s+:\s+(%s)" % (_FLOAT_RE, _FLOAT_RE), ln, re.I)
                if m:
                    conv["last_rms_density_change"] = float(m.group(1))
                    conv["rms_density_tolerance"] = float(m.group(2))
                m = re.search(r"Last DIIS Error\s+\.\.\.\s+(%s)\s+Tolerance\s+:\s+(%s)" % (_FLOAT_RE, _FLOAT_RE), ln, re.I)
                if m:
                    conv["last_diis_error"] = float(m.group(1))
                    conv["diis_error_tolerance"] = float(m.group(2))
                m = re.search(r"Last Orbital Gradient\s+\.\.\.\s+(%s)\s+Tolerance\s+:\s+(%s)" % (_FLOAT_RE, _FLOAT_RE), ln, re.I)
                if m:
                    conv["last_orbital_gradient"] = float(m.group(1))
                    conv["orbital_gradient_tolerance"] = float(m.group(2))
                m = re.search(r"Last Orbital Rotation\s+\.\.\.\s+(%s)\s+Tolerance\s+:\s+(%s)" % (_FLOAT_RE, _FLOAT_RE), ln, re.I)
                if m:
                    conv["last_orbital_rotation"] = float(m.group(1))
                    conv["orbital_rotation_tolerance"] = float(m.group(2))
        if conv:
            data["scf_convergence"] = conv

        # Count SCF cycles
        idx_success = self.find_last_line(lines, "SCF CONVERGED AFTER")
        if idx_success != -1:
            m = re.search(r"SCF CONVERGED AFTER\s+(\d+)\s+CYCLES", lines[idx_success])
            if m:
                data["scf_cycles"] = int(m.group(1))

        # --- S**2 for UHF ---
        idx_s2 = self.find_last_line(lines, "Expectation value of <S**2>")
        if idx_s2 != -1:
            m = re.search(r"Expectation value of <S\*\*2>\s+:\s+([\d.]+)", lines[idx_s2])
            if m:
                data["s_squared"] = float(m.group(1))
                # Ideal S(S+1)
                mult = self.context.get("multiplicity")
                if mult:
                    s = (mult - 1) / 2
                    data["s_squared_ideal"] = s * (s + 1)
                    data["spin_contamination"] = data["s_squared"] - data["s_squared_ideal"]

        return data if data else None


def _find_last_exact_heading(lines: Sequence[str], heading: str) -> int:
    normalized = heading.strip().lower()
    for idx in range(len(lines) - 1, -1, -1):
        if lines[idx].strip().lower() == normalized:
            return idx
    return -1


def _parse_scf_tolerance_block(lines: Sequence[str]) -> Dict[str, Any]:
    idx = -1
    for pos, line in enumerate(lines):
        if line.strip().lower() == "convergence tolerance:":
            idx = pos
    if idx == -1:
        return {}
    tolerances: Dict[str, Any] = {}
    for line in lines[idx + 1: idx + 14]:
        if not line.strip():
            break
        value_match = re.search(r"\.\.\.\.\s+(?P<value>%s)" % _FLOAT_RE, line, re.I)
        if not value_match:
            continue
        value = float(value_match.group("value"))
        lower = line.lower()
        if "energy change" in lower and "1-el" not in lower:
            tolerances["energy_change_Eh"] = value
        elif "1-el" in lower or "one-electron" in lower:
            tolerances["one_electron_energy_change_Eh"] = value
        elif "orbital gradient" in lower:
            tolerances["orbital_gradient"] = value
        elif "orbital rotation" in lower:
            tolerances["orbital_rotation_angle"] = value
        elif "diis error" in lower:
            tolerances["diis_error"] = value
        elif "max-density" in lower or "max density" in lower:
            tolerances["max_density_change"] = value
        elif "rms-density" in lower or "rms density" in lower:
            tolerances["rms_density_change"] = value
    return tolerances


def _parse_scf_iteration_blocks(lines: Sequence[str]) -> List[Dict[str, Any]]:
    success_indices = [
        idx for idx, line in enumerate(lines)
        if re.search(r"SCF CONVERGED AFTER\s+\d+\s+CYCLES", line, re.I)
    ]
    blocks: List[Dict[str, Any]] = []
    previous_success = -1
    for success_idx in success_indices:
        marker_indices = [
            idx for idx in range(previous_success + 1, success_idx)
            if "D-I-I-S" in lines[idx].upper() or "S-O-S-C-F" in lines[idx].upper()
        ]
        start = marker_indices[0] if marker_indices else previous_success + 1
        window = lines[start: success_idx + 1]
        rows: List[Dict[str, Any]] = []
        events: List[Dict[str, Any]] = []
        algorithms: List[str] = []
        current_algorithm = ""
        convergence_signal = ""
        for offset, line in enumerate(window):
            upper = line.upper()
            absolute_line = start + offset + 1
            stripped = line.strip()
            if "D-I-I-S" in upper:
                current_algorithm = "DIIS"
                if current_algorithm not in algorithms:
                    algorithms.append(current_algorithm)
                continue
            if "S-O-S-C-F" in upper:
                current_algorithm = "SOSCF"
                if current_algorithm not in algorithms:
                    algorithms.append(current_algorithm)
                continue
            if "***" in line:
                event = stripped.strip("*").strip()
                if event and event.upper() not in {"SUCCESS", "SCF CONVERGED"}:
                    event_record: Dict[str, Any] = {
                        "line": absolute_line,
                        "event": re.sub(r"\s+", " ", event),
                    }
                    if rows:
                        event_record["after_iteration"] = rows[-1]["iteration"]
                    events.append(event_record)
                    if "signals convergence" in event.lower():
                        convergence_signal = event_record["event"]
                continue
            row = _parse_scf_iteration_row(line, current_algorithm)
            if row:
                row["line"] = absolute_line
                rows.append(row)
        match = re.search(r"SCF CONVERGED AFTER\s+(\d+)\s+CYCLES", lines[success_idx], re.I)
        if rows:
            blocks.append({
                "block_index": len(blocks) + 1,
                "line_start": rows[0]["line"],
                "line_end": success_idx + 1,
                "cycles": int(match.group(1)) if match else rows[-1]["iteration"],
                "algorithms": algorithms or sorted({str(row.get("algorithm")) for row in rows if row.get("algorithm")}),
                "events": events,
                "convergence_signal": convergence_signal,
                "rows": rows,
                "final_row": rows[-1],
            })
        previous_success = success_idx
    return blocks


def _parse_scf_iteration_row(line: str, algorithm: str) -> Optional[Dict[str, Any]]:
    tokens = line.split()
    if len(tokens) < 7 or not tokens[0].isdigit():
        return None
    try:
        values = [float(token) for token in tokens[1:]]
    except ValueError:
        return None
    row: Dict[str, Any] = {
        "iteration": int(tokens[0]),
        "energy_Eh": values[0],
        "delta_Eh": values[1],
        "rms_density_change": values[2],
        "max_density_change": values[3],
        "algorithm": algorithm or "SCF",
    }
    if algorithm == "DIIS" and len(values) >= 7:
        row["diis_error"] = values[4]
        row["damping"] = values[5]
        row["time_seconds"] = values[6]
    elif algorithm == "SOSCF" and len(values) >= 6:
        row["max_orbital_gradient"] = values[4]
        row["time_seconds"] = values[5]
    elif len(values) >= 6:
        row["error_or_gradient"] = values[4]
        row["time_seconds"] = values[-1]
    return row


def _matches_single_point(
    meta: Dict[str, Any],
    data: Dict[str, Any],
    context: Dict[str, Any],
    deltascf: Dict[str, Any],
    excited_state_optimization: Dict[str, Any],
) -> bool:
    """Match the ordinary single-point family from the SCF-owning module."""

    del data, context, deltascf, excited_state_optimization
    calc_type = str(meta.get("calculation_type", "")).strip().lower()
    return "single point" in calc_type or calc_type == ""


PLUGIN_BUNDLES = (
    PluginBundle(
        metadata=PluginMetadata(
            key="scf_section",
            name="SCF Section",
            short_help="Built-in SCF parser section owned by scf.py.",
            description=(
                "Self-registering built-in parser section for final single-point "
                "energy, SCF convergence metrics, and SCF/DFT energy components."
            ),
            docs_path="README.md",
            examples=(
                "orca_parser job.out --sections scf",
            ),
        ),
        parser_sections=(
            ParserSectionPlugin("scf", SCFModule, always_include=True, cache_version="1"),
        ),
    ),
    PluginBundle(
        metadata=PluginMetadata(
            key="single_point",
            name="Single Point Family",
            short_help="Built-in single-point calculation family owned by scf.py.",
            description=(
                "Self-registering built-in calculation family for ordinary "
                "single-point ORCA jobs."
            ),
            docs_path="README.md",
        ),
        calculation_families=(
            CalculationFamilyPlugin(
                cache_version="1",
                family="single_point",
                default_calculation_label="Single Point",
                matcher=_matches_single_point,
            ),
        ),
    ),
)
