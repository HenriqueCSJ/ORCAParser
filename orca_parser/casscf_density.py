"""Bind printed CASSCF active-space 1-RDMs to their actual spatial MOs.

This is source association, not density evaluation. It deliberately excludes
post-CASSCF corrected matrices and binary state-specific natural orbitals.
"""
from __future__ import annotations

import math
import re
from typing import Any

from .modules.casscf import CASSCFModule
from .wavefunction_context import is_wavefunction_job_boundary, iter_wavefunction_output


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _precision(matrix: dict) -> dict:
    return dict(matrix.get("printed_precision", {}))


def _matrix_valid(matrix: dict, n: int) -> bool:
    values = matrix.get("matrix", [])
    return (not matrix.get("diagnostics") and matrix.get("rows") == list(range(n))
            and matrix.get("columns") == list(range(n)) and len(values) == n
            and all(len(row) == n and all(_finite(value) for value in row) for row in values)
            and _finite(matrix.get("trace"))
            and abs(math.fsum(values[i][i] for i in range(n)) - matrix["trace"]) <= (n + 1) * 0.5e-6
            and all(values[i][j] == values[j][i] for i in range(n) for j in range(n)))


def bind_casscf_density(lines: list[str], mo: dict, state: dict, job_start: int) -> dict:
    """Resolve one original final CASSCF density without borrowing another set.

The bounded source must identify natural active MOs, inactive/active/external
partitions, root weights, a complete active electron 1-RDM, and matching printed
MO occupations. Spin data are independently optional and never reconstructed
from scalar occupations or CI configuration probabilities.
    """
    result: dict[str, Any] = {"status": "unmatched", "method": "CASSCF", "diagnostics": []}
    diagnostics = result["diagnostics"]
    stop = int(mo["source"]["line_start"]) - 1
    if mo.get("resolved_reference_type") != "CASSCF" or mo.get("spin_layout") != "multiconfigurational":
        diagnostics.append("The coefficient block is not identified as CASSCF spatial orbitals.")
        return result
    starts = [i for i, line in iter_wavefunction_output(lines[job_start:stop])
              if line.strip().strip("* -").upper() == "ORCA-CASSCF"]
    if not starts:
        diagnostics.append("No same-job CASSCF calculation boundary precedes these orbitals.")
        return result
    start = job_start + starts[-1]
    segment = [""] * (stop - start)
    for i, line in iter_wavefunction_output(lines[start:stop]):
        segment[i] = line
    if any(is_wavefunction_job_boundary(line) for line in segment[1:]):
        diagnostics.append("A job boundary separates the CASSCF setup and orbitals.")
        return result
    if any(line.strip() in {"NEVPT2 Results", "QD-NEVPT2 Results"}
           or "QD-NEVPT2:" in line for line in segment):
        diagnostics.append("The coefficient block follows post-CASSCF processing; the original active-space matrix is not paired across that boundary.")
        return result
    headings = {name: [i for i, line in enumerate(segment) if line.strip() == name] for name in
                ("SYSTEM-SPECIFIC SETTINGS:", "CI-STEP:", "FINAL ORBITALS:", "CASSCF RESULTS", "DENSITY MATRIX", "SPIN-DENSITY MATRIX")}
    required = ("SYSTEM-SPECIFIC SETTINGS:", "CI-STEP:", "FINAL ORBITALS:", "CASSCF RESULTS", "DENSITY MATRIX")
    if any(len(headings[name]) != 1 for name in required):
        diagnostics.append("A unique final CASSCF setup, results and electron density matrix are required for this orbital block.")
        return result
    final_idx = headings["FINAL ORBITALS:"][0]
    if not (headings["SYSTEM-SPECIFIC SETTINGS:"][0] < headings["CI-STEP:"][0] < final_idx
            < headings["CASSCF RESULTS"][0] < headings["DENSITY MATRIX"][0]):
        diagnostics.append("CASSCF setup, final results and density sections are not in the expected source order.")
        return result
    if not any(re.fullmatch(r"\s*Active\s+Orbitals\s*\.+\s*natural\s*", line, re.I)
               for line in segment[final_idx + 1:final_idx + 8]):
        diagnostics.append("Natural active orbitals are not explicitly identified; matrix-to-orbital association is unverified.")
        return result
    parser = CASSCFModule({})
    convergence = parser._parse_convergence(segment)
    iterations = convergence.get("macro_iterations", [])
    final_iteration = iterations[-1] if iterations else {}
    result_idx = headings["CASSCF RESULTS"][0]
    finalization_lines = [i for i, line in enumerate(segment[:result_idx])
                          if line.strip().strip(" -") == "FINALIZING ORBITALS"]
    macro_lines = [i for i, line in enumerate(segment[:result_idx])
                   if re.fullmatch(r"\s*MACRO-ITERATION\s+\d+:\s*", line)]
    if (not convergence.get("converged") or not finalization_lines or not macro_lines
            or finalization_lines[-1] >= macro_lines[-1]
            or final_iteration.get("phase") != "final_printing"
            or not final_iteration.get("all_densities_recomputed")):
        diagnostics.append("Converged orbital finalization and a completed final-printing density recomputation are required; setup options alone do not establish final CASSCF orbitals.")
        return result
    final_ci_lines = segment[macro_lines[-1]:result_idx]
    system = parser._parse_system_settings(segment)
    ci = parser._parse_ci_step(segment)
    ranges = {item["space"]: item for item in system.get("orbital_ranges", [])}
    n = system.get("number_of_active_orbitals")
    active_electrons = system.get("number_of_active_electrons")
    total_electrons = system.get("total_number_of_electrons")
    total_orbitals = system.get("total_number_of_orbitals")
    if not all(_finite(value) and value == int(value) and value >= 0
               for value in (n, active_electrons, total_electrons, total_orbitals)) or not n:
        diagnostics.append("Complete finite integer CASSCF electron/orbital counts are required.")
        return result
    n, total_orbitals = int(n), int(total_orbitals)
    if "active" not in ranges:
        diagnostics.append("The active-space orbital range is missing.")
        return result
    def indices(space: str) -> list[int]:
        value = ranges.get(space)
        if value is None:
            return []
        first, last, count = value["first_index"], value["last_index"], value["n_orbitals"]
        return list(range(first, last + 1)) if last - first + 1 == count else [-1]
    active, inactive, external = indices("active"), indices("internal"), indices("external")
    if (len(active) != n or inactive + active + external != list(range(total_orbitals))
            or 2 * len(inactive) + active_electrons != total_electrons):
        diagnostics.append("The printed inactive, active and external partitions/counts do not describe one complete CASSCF orbital space.")
        return result
    channels = mo.get("channels", [])
    if (mo.get("status") != "complete" or len(channels) != 1 or channels[0].get("spin") != "restricted"
            or channels[0].get("status") != "complete" or channels[0].get("mo_indices") != list(range(total_orbitals))):
        diagnostics.append("A complete shared spatial CASSCF coefficient set in the printed orbital order is required.")
        return result
    channel = channels[0]
    occupations = channel.get("occupations", [])
    density = parser._parse_matrix_at(segment, headings["DENSITY MATRIX"][0], trace_kind="electron")
    if not _matrix_valid(density, n) or abs(density["trace"] - active_electrons) > 0.5e-6:
        diagnostics.append("The original active-space electron matrix is incomplete, asymmetric, or inconsistent with its printed trace/electron count.")
        return result
    d = density["matrix"]
    final_occupations = final_iteration.get("active_occupations", [])
    if (len(final_occupations) != n or not all(_finite(value) for value in final_occupations)
            or any(abs(final_occupations[i] - d[i][i]) > 5.500001e-6 for i in range(n))):
        diagnostics.append("The finalized active occupations do not match the original electron 1-RDM; no orbital transformation is inferred from setup alone.")
        return result
    if (len(occupations) != total_orbitals or not all(_finite(value) for value in occupations)
            or any(occupations[i] != 2 for i in inactive) or any(occupations[i] != 0 for i in external)
            or any(abs(d[i][j]) > 0.5e-6 for i in range(n) for j in range(n) if i != j)
            or any(abs(occupations[index] - d[i][i]) > 5.500001e-6 for i, index in enumerate(active))):
        diagnostics.append("Printed natural-orbital occupations and the active 1-RDM do not establish the same orbital basis.")
        return result
    states = []
    blocks = ci.get("blocks", [])
    if (sum(line.strip() == "CI-PROBLEM SOLVED" for line in final_ci_lines) != len(blocks)
            or sum(line.strip() == "DENSITIES MADE" for line in final_ci_lines) != len(blocks)):
        diagnostics.append("The final printing iteration does not contain completed CI/density construction for every multiplicity block.")
        return result
    for block in blocks:
        roots = block.get("root_weights", [])
        mult = block.get("multiplicity")
        weight = block.get("weight")
        if (not _finite(mult) or int(mult) != mult or mult < 1 or not _finite(weight) or weight < 0
                or len(roots) != block.get("number_roots") or len({row["root"] for row in roots}) != len(roots)
                or sorted(row["root"] for row in roots) != list(range(len(roots)))
                or any(not _finite(row.get("weight")) or row["weight"] < 0 for row in roots)
                # ORCA block weights have four decimal places; individual root
                # weights have six. They are already GLOBAL weights, not values
                # to multiply by the block weight a second time.
                or abs(math.fsum(row["weight"] for row in roots) - weight) > 5e-5 + max(1, len(roots)) * 5e-7):
            diagnostics.append("CASSCF root weights and multiplicity blocks are incomplete or inconsistent; no state ensemble is inferred.")
            return result
        states.extend({"block": block["block_index"], "multiplicity": int(mult), "root": row["root"],
                       "weight": row["weight"]} for row in roots)
    if not states or len({(row["block"], row["root"]) for row in states}) != len(states) or abs(math.fsum(row["weight"] for row in states) - 1) > len(states) * 5e-7:
        diagnostics.append("Printed CASSCF state weights do not define a complete normalized ensemble.")
        return result
    spin, spin_diagnostics = None, []
    expected_spin_trace = math.fsum(row["weight"] * (row["multiplicity"] - 1) for row in states)
    if len(headings["SPIN-DENSITY MATRIX"]) == 1:
        candidate = parser._parse_matrix_at(segment, headings["SPIN-DENSITY MATRIX"][0], trace_kind="spin")
        if (_matrix_valid(candidate, n) and headings["DENSITY MATRIX"][0] < headings["SPIN-DENSITY MATRIX"][0]
                and abs(candidate["trace"] - expected_spin_trace) <= (len(states) + 1) * 5e-7):
            spin = candidate
        else:
            spin_diagnostics.append("The printed spin matrix is incomplete or inconsistent with the declared ensemble and maximum-Ms trace.")
    else:
        spin_diagnostics.append("No unique original CASSCF spin-density matrix accompanies these orbitals.")
    def source_line(name: str) -> int | None:
        return start + headings[name][0] + 1 if len(headings[name]) == 1 else None
    positive = [row for row in states if row["weight"] > 0]
    return {**result, "status": "matched", "scope": "state_specific" if len(positive) == 1 else "state_averaged",
            "orbital_basis": "printed_casscf_mos", "channel_id": channel["id"],
            "active_mo_indices": active, "inactive_mo_indices": inactive,
            "active_electrons": active_electrons, "active_orbitals": n,
            "electron_matrix": d, "spin_matrix": spin["matrix"] if spin else None,
            "electron_trace": density["trace"], "spin_trace": spin["trace"] if spin else None,
            "states": states, "convention": "alpha_minus_beta",
            "spin_projection": "maximum_ms" if len(positive) == 1 else "maximum_ms_ensemble",
            "expected_spin_trace": expected_spin_trace, "spin_diagnostics": spin_diagnostics,
            "source_lines": {"calculation": start + 1, "setup": source_line("SYSTEM-SPECIFIC SETTINGS:"),
                             "final_orbitals": source_line("FINAL ORBITALS:"), "electron_matrix": source_line("DENSITY MATRIX"),
                             "spin_matrix": source_line("SPIN-DENSITY MATRIX"), "mo_block": stop + 1,
                             "convergence": start + convergence["status_evidence"][-1]["source_line"],
                             "orbital_finalization": start + finalization_lines[-1] + 1,
                             "final_printing_iteration": start + macro_lines[-1] + 1},
            "orbital_finalization": "Converged final-printing density recomputation; finalized natural active occupations match the 1-RDM and printed spatial MOs.",
            "printed_precision": {"electron_matrix": _precision(density), "spin_matrix": _precision(spin) if spin else None},
            "precision_note": "Original printed CASSCF 1-RDMs and rounded spatial coefficients; no QD-NEVPT2 or selected-root substitution."}
