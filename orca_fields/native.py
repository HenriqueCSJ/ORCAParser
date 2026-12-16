"""Evaluate explicit saved AO density matrices exported by ORCA, without guessing a state."""
from __future__ import annotations

import math
import numpy as np


def native_components(record, channels, overlap, reported_electrons):
    if record.get("status") != "native_data_consistent":
        raise ValueError("Saved fields require a validated native wavefunction export.")
    selected = record.get("selected_density_name")
    source_label = record.get("source_label") or record.get("source_name", "Saved wavefunction")
    context = {"method": record.get("native_hf_type"), "scope": "saved_orbitals", "label": source_label,
               "orbital_file": record.get("source_name"), "native_header": record.get("orca_header")}
    components, validation = {}, {}
    if not selected:
        natural = record.get("natural_orbital_source")
        if natural is not None:
            context.update(method=natural.get("method_token"), scope=natural.get("scope", "saved_orbitals"),
                           root=natural.get("root"), root_token=natural.get("root_token"),
                           multiplicity=natural.get("multiplicity"), native_hf_type=record.get("native_hf_type"),
                           natural_orbital_source=natural)
        # Natural occupations or a genuine saved SCF set determine electron
        # density; they never supply a general correlated spin decomposition.
        can_use_occupations = (record.get("natural_orbital_source") is not None or
                              record.get("native_hf_type") in {"RHF", "RKS", "UHF", "UKS", "ROHF", "ROKS"})
        if record.get("binary_profile"):
            # A raw derivative vector does not establish natural occupations.
            can_use_occupations = False
        occupancy_sum = math.fsum(float(n) for channel in channels for n in channel["occupations"])
        valid_ranges = all((channel["occupations"] >= 0).all() and
                           (channel["occupations"] <= (1 if channel["spin"] in {"alpha", "beta"} else 2)).all()
                           for channel in channels)
        if can_use_occupations and not valid_ranges:
            can_use_occupations = False
            validation["density_unavailable_reason"] = "Saved occupations exceed their spin-channel bounds. Orbital amplitudes remain available; select an explicit valid AO density for electron density."
        if can_use_occupations and (reported_electrons is None or abs(occupancy_sum - reported_electrons) > 1e-6 * max(1, reported_electrons)):
            can_use_occupations = False
            validation["density_unavailable_reason"] = (
                f"Saved orbital occupations sum to {occupancy_sum:.12g}; the independent electron count is "
                f"{reported_electrons if reported_electrons is not None else 'unknown'}. "
                "These occupations cannot define a validated electron density. Select the exact saved AO density record instead. Orbital amplitudes remain available.")
        if can_use_occupations:
            components["electron-density"] = [(c["coefficients"][:, c["occupations"] != 0].copy(),
                                                c["occupations"][c["occupations"] != 0].copy()) for c in channels]
        context["evaluation"] = "Saved orbital amplitudes and explicit occupancies; no inferred spin occupations"
        return components, validation, context

    densities = record.get("densities", {})
    density = densities.get(selected)
    if not density or density.get("status") != "available" or density.get("basis") != "ao":
        raise ValueError("The exact selected saved AO density was not exported completely.")
    kind = density.get("kind")
    if kind not in {"electron-density", "spin-density"}:
        raise ValueError("This saved density has no supported scalar electron/spin interpretation.")
    # S=L L^T. L^T P L is the density in an orthonormal AO representation;
    # solving L^T C=U retains the complete original AO quadratic form.
    chol = np.linalg.cholesky(overlap)
    def matrix(item):
        if np.iscomplexobj(item.get("matrix")):
            raise ValueError("A complex saved density cannot be cast to a real scalar field.")
        value = np.asarray(item.get("matrix"), dtype=np.float64)
        if value.shape != overlap.shape or not np.isfinite(value).all():
            raise ValueError("Saved density dimensions must match the complete native AO basis.")
        asymmetry = float(np.max(np.abs(value - value.T)))
        if asymmetry > 2e-12 * max(1., float(np.max(np.abs(value)))):
            raise ValueError("Saved AO density is not symmetric within native floating-point precision.")
        symmetric = (value + value.T) / 2
        return symmetric, (chol.T @ symmetric) @ chol, asymmetry
    ao, orthogonal, asymmetry = matrix(density)
    weights, rotation = np.linalg.eigh(orthogonal)
    analytic = float(np.einsum("ij,ji->", ao, overlap))
    expected = reported_electrons if kind == "electron-density" else density.get("multiplicity")
    if kind == "spin-density" and expected is not None:
        expected -= 1
    if expected is not None and abs(analytic - expected) > 1e-6 * max(1, reported_electrons or abs(expected)):
        raise ValueError(f"Saved {kind} trace {analytic:.10g} disagrees with the selected state's expected {expected:g}.")
    bounds = {}
    if kind == "electron-density":
        lower, upper = float(weights.min()), float(weights.max())
        if lower < -2e-7 or upper > 2 + 2e-7:
            raise ValueError(
                f"Saved electron density failed validation: occupation bounds [0, 2], "
                f"observed [{lower:.6g}, {upper:.6g}]; AO density trace {analytic:.8g} electrons."
            )
        bounds["electron_occupation_range"] = [lower, upper]
    else:
        if weights.min() < -1 - 2e-7 or weights.max() > 1 + 2e-7:
            raise ValueError("Saved spin density exceeds the supported occupation-difference bounds [-1,1].")
        bounds["spin_occupation_difference_range"] = [float(weights.min()), float(weights.max())]
        companion = densities.get(selected[:-1] + "p") if selected.endswith((".r", "scfr")) else None
        if companion:
            _, total, _ = matrix(companion)
            for sign, spin in ((1, "alpha"), (-1, "beta")):
                eig = np.linalg.eigvalsh((total + sign * orthogonal) / 2)
                if eig.min() < -2e-7 or eig.max() > 1 + 2e-7:
                    raise ValueError("Saved alpha/beta density matrices exceed the supported [0,1] occupation bounds.")
                bounds[f"{spin}_occupation_range"] = [float(eig.min()), float(eig.max())]
    # Retain every eigenvalue, including small signed values. No hidden rank
    # cutoff, density renormalization or natural-occupation clipping is used.
    coefficients = np.linalg.solve(chol.T, rotation)
    components[kind] = [(np.ascontiguousarray(coefficients), np.ascontiguousarray(weights))]
    context.update({"scope": density.get("scope"), "method": density.get("method_token"),
                    "label": record.get("source_label") or density.get("label") or selected,
                    "density_name": selected, "root": density.get("root"), "multiplicity": density.get("multiplicity"),
                    "evaluation": "Full saved AO density matrix; all eigenvalues retained"})
    validation.update({"density_matrix_validation": {"status": "passed", "selected_name": selected,
                       "basis": "ao", "analytic_trace": analytic, "expected_trace": expected,
                       "max_mirror_roundoff": asymmetry, "matrices_rescaled_or_clipped": False, **bounds}})
    if kind == "electron-density":
        validation.update(occupation_sum=expected, integrated_electrons_analytic=analytic)
    else:
        validation.update(spin_occupation_difference=expected,
                          integrated_spin_electrons_analytic=analytic)
    if expected is None:
        validation["density_matrix_validation"]["trace_expectation"] = "not independently established"
    return components, validation, context
