"""Associate printed wavefunction sections without choosing a scientific state.

These records establish source/data consistency, not numerical approval of a
reconstructed field. The evaluator must still validate AO normalization, phases,
overlap, precision and the density appropriate to the requested state.
"""
from __future__ import annotations

from bisect import bisect_right
import math
from typing import Any

from .modules.basis_definitions import find_geometry_before
from .casscf_density import bind_casscf_density
from .wavefunction_context import is_wavefunction_job_boundary, iter_wavefunction_output, update_wavefunction_state

def _high_spin_reconstruction(mo: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Resolve only an explicitly identified maximum-Ms shared spatial state."""
    result = dict(mo.get("spin_density_reconstruction") or {})
    if mo.get("spin_layout") != "restricted_open_shell":
        return result
    result.update(status="requires_explicit_occupation_convention", convention=None)
    case = (state.get("rohf_case") or {}).get("value")
    reference = mo.get("resolved_reference_type")
    # ORCA documents ROKS as high-spin only. An explicitly printed general ROHF
    # case still overrides that default: contradictory declarations fail closed.
    affirmative = case == "HIGHSPIN" or (reference == "ROKS" and case is None)
    if not affirmative:
        result["note"] = "A printed effective HIGHSPIN case (or explicit ROKS reference) and spin-population evidence are required; general ROHF coupling is not inferred."
        return result
    channels = mo.get("channels", [])
    alpha = (state.get("reported_alpha_electrons") or {}).get("value")
    beta = (state.get("reported_beta_electrons") or {}).get("value")
    multiplicity = (state.get("reported_multiplicity") or {}).get("value")
    electrons = (state.get("reported_electrons") or {}).get("value")
    values = (alpha, beta, multiplicity, electrons)
    if any(value is None or not math.isfinite(value) or value != int(value) for value in values):
        result["note"] = "High-spin reference identified, but exact same-job alpha/beta electron counts, multiplicity and total electron count are required. DFT quadrature integrals are not target occupations."
        return result
    if mo.get("status") != "complete" or len(channels) != 1 or channels[0].get("spin") != "restricted":
        return result
    channel = channels[0]
    occupations = channel.get("occupations", [])
    if not occupations or len(occupations) != len(channel.get("mo_indices", [])) or any(value not in (0.0, 1.0, 2.0) for value in occupations):
        result["note"] = "High-spin reconstruction requires complete integer 0/1/2 shared spatial occupations; fractional or missing occupations are not replaced."
        return result
    alpha_occupations = [min(value, 1.0) for value in occupations]
    beta_occupations = [max(value - 1.0, 0.0) for value in occupations]
    if not (alpha >= beta >= 0 and multiplicity >= 1 and alpha + beta == electrons
            and alpha - beta == multiplicity - 1 and math.fsum(alpha_occupations) == alpha
            and math.fsum(beta_occupations) == beta):
        result["note"] = "Printed high-spin reference, spatial occupations, spin populations and multiplicity do not identify one consistent maximum-Ms state."
        return result
    return {"status": "explicit_high_spin", "convention": "alpha_minus_beta", "spin_projection": "maximum_ms",
            "channel_id": channel["id"], "mo_indices": list(channel["mo_indices"]),
            "alpha_occupations": alpha_occupations, "beta_occupations": beta_occupations,
            "evidence": {key: state.get(key) for key in ("rohf_case", "reported_alpha_electrons", "reported_beta_electrons", "reported_multiplicity", "reported_electrons")},
            "reference_source": mo.get("reference_source"),
            "note": "Maximum-Ms high-spin SCF occupations resolved from affirmative effective output and complete shared spatial occupations; numerical field validation remains separate."}


def _expected_ao_rows(basis: dict[str, Any]) -> list[tuple[int, str, str]] | None:
    definitions = {item["definition_index"]: item for item in basis.get("definitions", [])}
    expected = []
    for atom in basis.get("atom_definitions", []):
        definition = definitions.get(atom.get("definition_index"))
        if atom.get("status") != "resolved" or not definition:
            return None
        counts: dict[int, int] = {}
        for shell in definition["shells"]:
            for angular in shell["angular_momenta"]:
                if not 0 <= angular <= 10:
                    return None
                counts[angular] = counts.get(angular, 0) + 1
                letter = "spdfghiklmno"[angular]
                components = [""] if angular == 0 else ["z", "x", "y"] if angular == 1 else ["z2", "xz", "yz", "x2y2", "xy"] if angular == 2 else ["0"] + [f"{sign}{m}" for m in range(1, angular + 1) for sign in ["+", "-"]]
                expected.extend((atom["atom_index"], atom["element"].upper(), f"{counts[angular]}{letter}{part}") for part in components)
    return expected or None


def build_wavefunction_sources(results: dict[str, Any], lines: list[str]) -> dict[str, Any] | None:
    mo_blocks = (results.get("molecular_orbitals") or {}).get("blocks", [])
    if not mo_blocks:
        return None
    basis_blocks = (results.get("basis_definitions") or {}).get("blocks", [])
    jobs, contexts = [0], {}
    # The MO parser already captured same-job state while reading the matrices.
    # Reuse it instead of rescanning multi-million-line PrintMOs output. The
    # fallback supports independently assembled/older structured parser records.
    if any("state_context" not in mo or "job_start_line" not in mo["source"] for mo in mo_blocks):
        starts = {int(mo["source"]["line_start"]) - 1 for mo in mo_blocks}
        state = {}
        for i, line in iter_wavefunction_output(lines):
            if is_wavefunction_job_boundary(line):
                jobs.append(i)
                state = {}
            update_wavefunction_state(state, line, i + 1)
            if i in starts:
                contexts[i] = dict(state)
    sources = []
    for mo in mo_blocks:
        start = int(mo["source"]["line_start"]) - 1
        state = mo.get("state_context", contexts.get(start, {}))
        job_start = int(mo["source"]["job_start_line"]) - 1 if "job_start_line" in mo["source"] else jobs[bisect_right(jobs, start) - 1]
        preceding = [basis for basis in basis_blocks if job_start < basis["source_start_line"] <= start + 1]
        basis = max(preceding, key=lambda item: item["source_start_line"]) if preceding else None
        geometry = find_geometry_before(lines, start, job_start)
        diagnostics = []
        if mo.get("status") != "complete":
            diagnostics.append("The selected printed MO block is partial or ambiguous; no older block was substituted.")
        casscf_density = None
        if (state.get("orbital_context") or {}).get("value") == "multiconfigurational" or mo.get("resolved_reference_type") == "CASSCF":
            casscf_density = bind_casscf_density(lines, mo, state, job_start)
            if casscf_density.get("status") != "matched":
                diagnostics.append("These multiconfigurational orbitals do not have a matched printed CASSCF 1-RDM; SCF occupations are not substituted.")
                diagnostics.extend(casscf_density.get("diagnostics", []))
        if not basis:
            diagnostics.append("No preceding orbital basis definition in this job segment. PrintBasis is required.")
        elif basis.get("status") != "complete":
            diagnostics.append("The nearest preceding orbital basis definition is incomplete or ambiguous.")
        if geometry.get("status") != "available":
            diagnostics.append("No complete preceding A.U. geometry in this job segment.")
        expected_ao = (basis.get("counts") or {}).get("spherical_ao_count") if basis else None
        expected_rows = _expected_ao_rows(basis) if basis else None
        geometry_atoms = {(atom["index"], atom["element"].upper()) for atom in geometry.get("atoms", [])}
        basis_atoms = {(atom["index"], atom["element"].upper()) for atom in (basis or {}).get("geometry", {}).get("atoms", [])}
        if basis and geometry_atoms != basis_atoms:
            diagnostics.append("The basis and current coordinate atom identities differ.")
        channel_spins = [channel.get("spin") for channel in mo.get("channels", [])]
        layout = mo.get("spin_layout")
        if layout == "unrestricted" and sorted(str(value) for value in channel_spins) != ["alpha", "beta"]:
            diagnostics.append("An unrestricted source requires exactly one alpha and one beta coefficient channel.")
        elif layout in {"restricted_closed_shell", "restricted_open_shell", "multiconfigurational"} and channel_spins != ["restricted"]:
            diagnostics.append("A restricted source requires exactly one shared spatial coefficient channel.")
        channels = []
        occupation_sum = 0.0
        occupations_available = bool(mo.get("channels"))
        for channel in mo.get("channels", []):
            ao_rows = channel.get("ao_rows", [])
            ao_atoms = {(row["atom_index"], row["symbol"].upper()) for row in ao_rows}
            if expected_ao is None or len(ao_rows) != expected_ao:
                diagnostics.append(f"Channel {channel['id']}: AO row count does not match the resolved spherical basis.")
            if ao_atoms != geometry_atoms:
                diagnostics.append(f"Channel {channel['id']}: AO atom identities do not match the current coordinates.")
            printed_rows = [(row["atom_index"], row["symbol"].upper(), row["label"].lower()) for row in ao_rows]
            if expected_rows is None or printed_rows != expected_rows:
                diagnostics.append(f"Channel {channel['id']}: per-atom shell/component order is not verified against the printed basis.")
            if channel.get("status") != "complete":
                diagnostics.append(f"Channel {channel['id']}: the printed coefficient matrix is incomplete or unsupported.")
            occupations = channel.get("occupations", [])
            finite = len(occupations) == len(channel.get("mo_indices", [])) and all(
                isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= value <= (1 if channel.get("spin") in {"alpha", "beta"} else 2) for value in occupations
            )
            occupations_available = occupations_available and finite
            if not finite:
                diagnostics.append(f"Channel {channel['id']}: complete finite occupations within the physical spin/spatial range are unavailable.")
            if finite:
                occupation_sum += math.fsum(occupations)
            channels.append({"id": channel["id"], "spin": channel.get("spin"), "shape": channel.get("shape"),
                             "status": channel.get("status"), "occupation_sum": math.fsum(occupations) if finite else None})
        expected_electrons = (state.get("reported_electrons") or {}).get("value")
        electron_line = (state.get("reported_electrons") or {}).get("source_line")
        if expected_electrons is None or not math.isfinite(expected_electrons) or expected_electrons < 0:
            diagnostics.append("No finite nonnegative same-job reported electron count is available.")
        electron_count_matches = None
        if occupations_available and expected_electrons is not None:
            # This is only a gross printed-data completeness check. It neither
            # normalizes occupations nor certifies the reconstructed integral.
            electron_count_matches = abs(occupation_sum - expected_electrons) <= 0.01
            if not electron_count_matches:
                diagnostics.append("Summed printed occupations disagree with the same-job reported electron count.")
        spin_matches = None
        reported_spins = {spin: (state.get(f"reported_{spin}_electrons") or {}).get("value") for spin in ("alpha", "beta")}
        if layout == "unrestricted" and all(value is not None for value in reported_spins.values()) and occupations_available:
            channel_sums = {channel["spin"]: channel["occupation_sum"] for channel in channels}
            spin_matches = all(math.isfinite(value) and value >= 0 and spin in channel_sums and abs(channel_sums[spin] - value) <= 0.01 for spin, value in reported_spins.items())
            if not spin_matches:
                diagnostics.append("Alpha/beta printed occupations disagree with the same-job exact reported spin electron counts.")
        spin_reconstruction = _high_spin_reconstruction(mo, state)
        sources.append({
            "mo_block_id": mo["id"], "mo_source": mo["source"], "job_start_line": job_start + 1,
            "reported_reference_type": mo.get("reported_reference_type"),
            "resolved_reference_type": mo.get("resolved_reference_type"), "spin_layout": mo.get("spin_layout"),
            "spin_density_reconstruction": spin_reconstruction,
            "casscf_density": casscf_density,
            "basis_block_index": basis.get("block_index") if basis else None,
            "basis_source_start_line": basis.get("source_start_line") if basis else None,
            "geometry": geometry, "channels": channels, "expected_ao_count": expected_ao,
            "occupation_sum": occupation_sum if occupations_available else None,
            "reported_electrons": expected_electrons, "reported_electrons_source_line": electron_line,
            "reported_alpha_electrons": reported_spins["alpha"], "reported_beta_electrons": reported_spins["beta"],
            "reported_spin_electrons_source_lines": {spin: (state.get(f"reported_{spin}_electrons") or {}).get("source_line") for spin in ("alpha", "beta")},
            "spin_electron_count_matches": spin_matches,
            "reported_multiplicity": (state.get("reported_multiplicity") or {}).get("value"),
            "reported_multiplicity_source_line": (state.get("reported_multiplicity") or {}).get("source_line"),
            "reported_relativistic_method": (state.get("reported_relativistic_method") or {}).get("value"),
            "reported_relativistic_method_source_line": (state.get("reported_relativistic_method") or {}).get("source_line"),
            "electron_count_matches": electron_count_matches,
            "status": "printed_data_consistent" if not diagnostics else "incomplete_or_inconsistent",
            "association": "nearest preceding orbital basis and current geometry within the same job segment",
            "numerical_field_validation": "not_performed", "diagnostics": diagnostics,
        })
    return {"schema_version": 1, "sources": sources, "selected_source": None,
            "generation_preference": "internal_from_complete_printed_data",
            "field_evaluation": "not_performed_by_parser",
            "precision_note": "Printed coefficients and coordinates are rounded; source consistency does not establish binary-wavefunction precision.",
            "density_scope_note": "SCF occupations do not provide arbitrary correlated, transition or selected-state density matrices. Matched original CASSCF active-space 1-RDMs retain their explicit state or ensemble scope."}
