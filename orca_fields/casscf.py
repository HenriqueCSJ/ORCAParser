"""Numerical CAS density validation; consumes Parser-owned source associations."""
from __future__ import annotations

import math
import numpy as np


def casscf_components(record, channel, gram, reported_electrons):
    """Retain complete MO-basis 1-RDMs via their real spectral decomposition.

    The eigenvectors are only an evaluation factorization, not newly assigned
    physical CAS orbitals. Original printed MOs remain the orbital-view source.
    """
    if (not isinstance(record, dict) or record.get("status") != "matched" or record.get("method") != "CASSCF"
            or record.get("orbital_basis") != "printed_casscf_mos"
            or record.get("scope") not in {"state_averaged", "state_specific"} or not record.get("source_lines")):
        raise ValueError("CASSCF density needs an explicitly matched original CAS matrix and printed MO basis.")
    indices = channel["mo_indices"]
    if record.get("channel_id") != channel["id"]:
        raise ValueError("CASSCF matrices must identify the exact printed spatial-orbital channel.")
    active, inactive = record.get("active_mo_indices"), record.get("inactive_mo_indices")
    for name, values in (("active", active), ("inactive", inactive)):
        if (not isinstance(values, list) or (name == "active" and not values) or
                any(isinstance(i, bool) or not isinstance(i, int) or i not in indices for i in values) or len(set(values)) != len(values)):
            raise ValueError(f"CASSCF {name} orbitals need explicit unique indices in the matched MO block.")
    if set(active) & set(inactive):
        raise ValueError("CASSCF active and inactive orbital spaces overlap.")
    if len(active) > 256:
        raise ValueError("The internal CAS matrix evaluator supports at most 256 active orbitals.")
    a = [indices.index(i) for i in active]; core = [indices.index(i) for i in inactive]
    occupied_space = set(active + inactive)
    external = [i for i, index in enumerate(indices) if index not in occupied_space]
    occupations = channel["occupations"]
    if (core and not np.all(occupations[core] == 2)) or (external and not np.all(occupations[external] == 0)):
        raise ValueError("CASSCF inactive/active/external partition disagrees with the printed orbital occupations.")
    states = record.get("states")
    if not isinstance(states, list) or not states:
        raise ValueError("CASSCF density requires explicit selected-state or ensemble identity.")
    keys, weights, spin_targets = [], [], []
    for state in states:
        if not isinstance(state, dict) or any(isinstance(state.get(k), bool) or not isinstance(state.get(k), int) or state[k] < minimum
                                              for k, minimum in (("block", 0), ("root", 0), ("multiplicity", 1))):
            raise ValueError("CAS block, root and multiplicity identities must be explicit integers.")
        weight = state.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("CAS ensemble weights must be finite probabilities.")
        keys.append((state["block"], state["root"])); weights.append(weight)
        spin_targets.append(weight * (state["multiplicity"] - 1))
    if len(set(keys)) != len(keys) or abs(math.fsum(weights) - 1) > 1e-5:
        raise ValueError("CAS states must be unique and their printed global weights must sum to one.")
    positive_states = [state for state in states if state["weight"] > 0]
    if record["scope"] == "state_specific" and len(positive_states) != 1:
        raise ValueError("A state-specific density cannot be assigned an ensemble of roots.")
    if record["scope"] == "state_averaged" and len(positive_states) < 2:
        raise ValueError("A state-averaged density requires more than one contributing root.")

    def matrix(name):
        raw = record.get(name)
        if np.iscomplexobj(raw):
            raise ValueError("Complex CAS density matrices are unsupported by the real-orbital evaluator.")
        m = np.asarray(raw, dtype=np.float64)
        if m.shape != (len(a), len(a)) or not np.isfinite(m).all():
            raise ValueError(f"CASSCF {name} must be a complete finite active-space matrix.")
        precision = (record.get("printed_precision") or {}).get(name) or {}
        decimals = precision.get("decimal_places") or []
        exponents = precision.get("exponent_range") or [0, 0]
        if (not decimals or any(isinstance(d, bool) or not isinstance(d, int) or not 4 <= d <= 324 for d in decimals)
                or len(exponents) != 2 or any(isinstance(e, bool) or not isinstance(e, int) for e in exponents)):
            raise ValueError("CAS density matrices require explicit printed precision of at least four decimal places.")
        resolution = 10. ** (max(exponents) - min(decimals))
        if not math.isfinite(resolution) or not 0 < resolution <= 1e-4:
            raise ValueError("CAS matrix resolution is unsupported.")
        # No symmetrization of conflicting values: matching printed mirrors
        # must define one real symmetric matrix before eigh can be used.
        if not np.array_equal(m, m.T):
            raise ValueError(f"CASSCF {name} is asymmetric; mirrored entries are not silently averaged.")
        return m, max(1e-10, len(a) * resolution)

    electron, electron_tolerance = matrix("electron_matrix")
    eigen = np.linalg.eigvalsh(electron)
    if eigen.min() < -electron_tolerance or eigen.max() > 2 + electron_tolerance:
        raise ValueError("CASSCF electron 1-RDM eigenvalues must lie between zero and two within printed precision.")
    electron_trace = float(np.trace(electron))
    declared_trace = record.get("electron_trace")
    if (isinstance(declared_trace, bool) or not isinstance(declared_trace, (int, float)) or not math.isfinite(declared_trace)
            or abs(electron_trace - declared_trace) > electron_tolerance
            or abs(electron_trace + 2 * len(core) - reported_electrons) > electron_tolerance):
        raise ValueError("CASSCF active matrix trace plus inactive pairs must reproduce the matched electron count.")
    if np.max(np.abs(np.diag(electron) - occupations[a])) > max(electron_tolerance, 1e-4):
        raise ValueError("CASSCF active matrix and printed orbital occupations do not identify the same orbital basis.")

    coefficients = channel["coefficients"]
    ca = coefficients[:, a]
    active_gram = gram[np.ix_(a, a)]
    def decompose(m):
        values, rotation = np.linalg.eigh(m)
        # Signed weights, including small rounded negatives, are retained.
        return np.ascontiguousarray(ca @ rotation), np.ascontiguousarray(values)
    components = {"electron-density": [(np.ascontiguousarray(coefficients[:, core]), np.full(len(core), 2.)), decompose(electron)]}
    analytic_electrons = 2 * math.fsum(float(gram[i, i]) for i in core) + float(np.einsum("ij,ji->", electron, active_gram))
    spin_trace = analytic_spin = None
    if record.get("spin_matrix") is not None:
        expected_projection = "maximum_ms_ensemble" if record["scope"] == "state_averaged" else "maximum_ms"
        if record.get("convention") != "alpha_minus_beta" or record.get("spin_projection") != expected_projection:
            raise ValueError("CAS spin density requires an explicit alpha-minus-beta maximum-Ms convention for its states.")
        spin, spin_tolerance = matrix("spin_matrix")
        tolerance = max(electron_tolerance, spin_tolerance)
        for sign in (1, -1):
            occupations_spin = np.linalg.eigvalsh((electron + sign * spin) / 2)
            if occupations_spin.min() < -tolerance or occupations_spin.max() > 1 + tolerance:
                raise ValueError("CASSCF alpha/beta 1-RDM eigenvalues exceed physical [0,1] bounds.")
        spin_trace = float(np.trace(spin)); declared_spin = record.get("spin_trace")
        if (isinstance(declared_spin, bool) or not isinstance(declared_spin, (int, float)) or not math.isfinite(declared_spin)
                or abs(spin_trace - declared_spin) > tolerance or abs(spin_trace - math.fsum(spin_targets)) > tolerance):
            raise ValueError("CASSCF spin trace must match its printed matrix and weighted maximum-Ms state ensemble.")
        components["spin-density"] = [decompose(spin)]
        analytic_spin = float(np.einsum("ij,ji->", spin, active_gram))
    label = f"CASSCF CAS({declared_trace:g},{len(a)}) · " + (f"state average · {len(positive_states)} states" if record["scope"] == "state_averaged" else f"root {positive_states[0]['root']} · multiplicity {positive_states[0]['multiplicity']}")
    context = {"method": "CASSCF", "scope": record["scope"], "label": label,
               "active_electrons": declared_trace, "active_orbitals": len(a), "states": states,
               "spin_source": "printed_active_space_density_matrix" if spin_trace is not None else None,
               "source_lines": record["source_lines"], "spin_projection": record.get("spin_projection"),
               "evaluation": "Full real active-space 1-RDM; off-diagonal terms retained by spectral factorization",
               "orbital_amplitude_source": "Original printed CAS orbitals, not the numerical density factorization"}
    validation = {"occupation_sum": electron_trace + 2 * len(core), "integrated_electrons_analytic": analytic_electrons,
                  "spin_occupation_difference": spin_trace, "integrated_spin_electrons_analytic": analytic_spin,
                  "density_matrix_validation": {"status": "passed", "electron_trace_active": electron_trace,
                     "spin_trace_active": spin_trace, "inactive_electrons": 2 * len(core),
                     "electron_eigenvalue_range": [float(eigen.min()), float(eigen.max())],
                     "trace_method": "Tr(D C_active^T S_AO C_active) plus inactive pairs; full off-diagonal contraction",
                     "matrices_rescaled_or_clipped": False}}
    return components, validation, context
