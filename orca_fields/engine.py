"""Bounded native-compiled Gaussian evaluation with explicit scientific checks."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Callable
from uuid import uuid4

import numpy as np
from threadpoolctl import threadpool_limits

from orca_parser.cube import BOHR_ANGSTROM, Volume
from .angular import HARMONICS
from .casscf import casscf_components
from .native import native_components
from .kernels import accumulate_density, evaluate_aos, overlap_shell_rows

MAX_AOS = 4096
SUPPORTED_MAX_ANGULAR_MOMENTUM = 4
MAX_GRID_POINTS = 8_000_000
DEFAULT_WORKING_BYTES = 256 * 1024 * 1024
_BLAS_LOCK = threading.Lock()


class FieldError(ValueError):
    """Unsupported or numerically inconsistent input; no silent repair."""


class FieldCancelled(RuntimeError):
    """The caller cancelled an unfinished field; no partial field is returned."""


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise FieldCancelled("Internal field generation was cancelled.")


def _report(progress, fraction, message):
    if progress is not None:
        progress(float(fraction), message)


@contextmanager
def _controlled_blas(threads, cancel=None):
    # threadpoolctl changes process-wide BLAS state. Serialize these contexts;
    # native AO workers remain independent and no nested BLAS pool is spawned.
    while not _BLAS_LOCK.acquire(timeout=0.1):
        _check_cancel(cancel)
    try:
        _check_cancel(cancel)
        with threadpool_limits(limits=threads, user_api="blas"):
            yield
    finally:
        _BLAS_LOCK.release()


def _integer(value, name, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not minimum <= int(value) <= maximum:
        raise FieldError(f"{name} must be an integer between {minimum} and {maximum}.")
    return int(value)


def _array(value, name, shape=None):
    try:
        # NumPy casts complex ndarrays to real with only a warning. This route
        # implements real orbitals, so even a zero-imaginary complex container
        # must not quietly pass as a supported complex/spinor representation.
        if np.iscomplexobj(value):
            raise FieldError(f"{name} must contain complete real numerical values; complex representations are unsupported.")
        result = np.asarray(value, dtype=np.float64)
    except FieldError:
        raise
    except (ValueError, TypeError, OverflowError) as exc:
        raise FieldError(f"{name} must contain complete real numerical values.") from exc
    if (shape is not None and result.shape != shape) or not np.isfinite(result).all():
        raise FieldError(f"{name} has missing, nonfinite, or incompatible values.")
    return np.ascontiguousarray(result)


def _electron_count(value, name):
    if isinstance(value, (bool, str)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise FieldError(f"{name} must be a finite nonnegative electron count.")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise FieldError(f"{name} must be a finite nonnegative electron count.")
    return result


@dataclass
class PreparedWavefunction:
    mo_block_id: str
    reference_type: str
    spin_layout: str
    atoms: tuple
    centers: np.ndarray
    angular: np.ndarray
    primitive_starts: np.ndarray
    exponents: np.ndarray
    radial: np.ndarray
    ao_starts: np.ndarray
    term_counts: np.ndarray
    powers: np.ndarray
    factors: np.ndarray
    overlap: np.ndarray
    channels: list[dict]
    validation: dict
    source: dict
    timings: dict
    density_components: dict | None = None

    @property
    def n_ao(self):
        return int(self.ao_starts[-1])

    @property
    def memory_bytes(self):
        arrays = (self.centers, self.angular, self.primitive_starts, self.exponents, self.radial,
                  self.ao_starts, self.term_counts, self.powers, self.factors, self.overlap)
        return sum(a.nbytes for a in arrays) + sum(c.nbytes + w.nbytes for entries in (self.density_components or {}).values() for c, w in entries) + sum(
            c[key].nbytes for c in self.channels
            for key in ("coefficients", "occupations", "orbital_norms", "spin_occupations") if key in c)

    def summary(self):
        kinds = ["electron-density", "orbital"]
        if self.spin_layout in {"unrestricted", "restricted_closed_shell"} or self.source.get("spin_density_reconstruction", {}).get("status") == "explicit_high_spin":
            kinds.insert(1, "spin-density")
        if self.spin_layout in {"multiconfigurational", "saved_orbitals"}:
            kinds = ["orbital", *(self.density_components or {})]
        return {"mo_block_id": self.mo_block_id, "reference_type": self.reference_type,
                "spin_layout": self.spin_layout, "n_atoms": len(self.atoms), "n_ao": self.n_ao,
                "n_shells": len(self.angular), "max_angular_momentum": int(max(self.angular)),
                "supported_kinds": kinds, "memory_bytes": self.memory_bytes,
                "channels": [{"id": c["id"], "spin": c["spin"], "mo_indices": c["mo_indices"],
                              "occupations": c["occupations"].tolist()} for c in self.channels],
                "validation": self.validation, "timings": self.timings,
                "precision_note": "Full-precision native ORCA parameter export." if self.spin_layout == "saved_orbitals" else "Reconstructed from printed coefficients; no recovery of unprinted digits.",
                "density_scope": self.source.get("density_context", {}).get("label", "Selected real SCF orbital representation and its printed occupations.")}

    def _components(self, kind, channel, orbital_index):
        if kind not in self.summary()["supported_kinds"]:
            if self.spin_layout == "saved_orbitals" and kind != "orbital" and self.validation.get("density_unavailable_reason"):
                raise FieldError(self.validation["density_unavailable_reason"])
            if kind == "spin-density" and self.spin_layout == "restricted_open_shell":
                raise FieldError("ROHF/ROKS spin density needs an explicit spin-occupation convention; total spatial occupations alone are insufficient.")
            raise FieldError("Supported internal fields are electron-density, spin-density, and orbital.")
        if kind == "orbital":
            matches = [c for c in self.channels if channel in (c["id"], c["spin"])] if channel is not None else self.channels
            if len(matches) != 1:
                raise FieldError("Select an explicit alpha or beta channel for an unrestricted orbital.")
            selected = matches[0]
            if isinstance(orbital_index, bool) or not isinstance(orbital_index, (int, np.integer)) or orbital_index not in selected["mo_indices"]:
                raise FieldError("Select an available zero-based ORCA orbital number.")
            position = selected["mo_indices"].index(int(orbital_index))
            return [(selected["coefficients"][:, position:position + 1], np.ones(1))]
        if channel is not None or orbital_index is not None:
            raise FieldError("Density generation uses the complete spin representation; channel/orbital selection applies only to orbital amplitudes.")
        if self.spin_layout in {"multiconfigurational", "saved_orbitals"}:
            return self.density_components[kind]
        if kind == "spin-density" and self.spin_layout == "restricted_closed_shell":
            return []
        result = []
        for c in self.channels:
            populations = c["spin_occupations"] if kind == "spin-density" and self.spin_layout == "restricted_open_shell" else c["occupations"]
            mask = populations != 0
            weights = populations[mask].copy()
            if kind == "spin-density" and c["spin"] == "beta":
                weights *= -1
            result.append((np.ascontiguousarray(c["coefficients"][:, mask]), weights))
        return result

    def field_validation(self, kind, channel=None, orbital_index=None):
        """All-space expectations of the selected quantity, independent of a grid."""
        if kind == "orbital":
            selected = next(c for c in self.channels if channel in (c["id"], c["spin"]) or channel is None)
            index = selected["mo_indices"].index(int(orbital_index))
            analytic = float(selected["orbital_norms"][index])
            expected, quantity, units = 1.0, "orbital_probability_integral", "dimensionless"
        elif kind == "spin-density":
            analytic = self.validation["integrated_spin_electrons_analytic"]
            expected = self.validation["spin_occupation_difference"]
            quantity, units = "alpha_minus_beta_electron_integral", "e"
        else:
            analytic = self.validation["integrated_electrons_analytic"]
            expected = self.validation["occupation_sum"]
            quantity, units = "electron_integral", "e"
        return {"quantity": quantity, "integrated_quantity": "squared_orbital_amplitude" if kind == "orbital" else kind,
                "analytic_integral": analytic, "expected_integral": expected,
                "absolute_error": abs(analytic - expected) if expected is not None else None, "integral_units": units,
                "method": "All-space analytical Gaussian overlap; no grid quadrature or renormalization"}

    def _batch(self, points, components, kind, cancel):
        _check_cancel(cancel)
        if not components:
            return np.zeros(len(points), dtype=np.float64)
        ao = evaluate_aos(points, self.centers, self.primitive_starts, self.exponents, self.radial,
                          self.ao_starts, self.term_counts, self.powers, self.factors)
        _check_cancel(cancel)
        values = np.zeros(len(points), dtype=np.float64)
        correction = np.zeros(len(points), dtype=np.float64)
        for coefficients, weights in components:
            psi = ao @ coefficients
            if kind == "orbital":
                values[:] = psi[:, 0]
            else:
                # Retain the compensation across both spin channels. Summing
                # each positive channel first can lose a small spin difference.
                accumulate_density(psi, weights, values, correction)
            _check_cancel(cancel)
        return values + correction

    def evaluate_points(self, points_bohr, kind, channel=None, orbital_index=None, workers=4,
                        *, progress=None, cancel=None, batch_points=2048,
                        max_working_bytes=DEFAULT_WORKING_BYTES):
        """Evaluate arbitrary Cartesian points (bohr); returns float64 field values."""
        points = _array(points_bohr, "Field points")
        if points.ndim != 2 or points.shape[1] != 3 or len(points) > MAX_GRID_POINTS:
            raise FieldError("Field points must be an N by 3 array within the grid-point limit.")
        components = self._components(kind, channel, orbital_index)
        return self._evaluate(len(points), lambda a, b: points[a:b], components, kind, workers,
                              progress, cancel, batch_points, max_working_bytes)

    def _evaluate(self, count, point_factory, components, kind, workers, progress, cancel, batch_points, max_working_bytes):
        workers = _integer(workers, "CPU worker count", 1, 16)
        batch_points = _integer(batch_points, "Batch point count", 1, 65536)
        max_working_bytes = _integer(max_working_bytes, "Working-memory limit", 1024 * 1024, 4 * 1024 ** 3)
        columns = max((c.shape[1] for c, _ in components), default=0)
        # Native AO, contraction result, coordinates, field and temporary vectors.
        bytes_per_point = 8 * (self.n_ao + columns + 12)
        # The authoritative result remains float64; rendering may make its own
        # reduced-precision transport buffer without replacing these samples.
        static_bytes = count * 8 + sum(c.nbytes + w.nbytes for c, w in components)
        available = max_working_bytes - static_bytes
        if available < workers * bytes_per_point:
            raise FieldError("The requested field exceeds the working-memory limit; reduce grid size or CPU workers.")
        batch_points = min(batch_points, max(1, available // (workers * bytes_per_point)))
        result = np.empty(count, dtype=np.float64)
        _check_cancel(cancel)
        # Compile once before entering workers; later calls use the on-disk cache.
        if components and count:
            self._batch(point_factory(0, min(1, count)), components, kind, cancel)
        done_points, next_start = 0, 0
        with _controlled_blas(1, cancel):
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="orca-field") as pool:
                pending = {}
                try:
                    while next_start < count or pending:
                        _check_cancel(cancel)
                        while next_start < count and len(pending) < workers:
                            end = min(count, next_start + batch_points)
                            future = pool.submit(self._batch, point_factory(next_start, end), components, kind, cancel)
                            pending[future] = (next_start, end)
                            next_start = end
                        completed, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                        for future in completed:
                            start, end = pending.pop(future)
                            result[start:end] = future.result()
                            done_points += end - start
                            _report(progress, done_points / max(1, count), f"Evaluated {done_points:,} of {count:,} grid points")
                except BaseException:
                    for future in pending:
                        future.cancel()
                    raise
        _check_cancel(cancel)
        if not np.isfinite(result).all():
            raise FieldError("The generated field contains nonfinite values; no partial field was retained.")
        return result


def prepare_wavefunction(data: dict, mo_block_id: str, *, progress=None, cancel=None) -> PreparedWavefunction:
    """Validate one explicit Parser source and construct normalized AO kernels."""
    started = time.perf_counter()
    _check_cancel(cancel)
    sources = (data.get("wavefunction_sources") or {}).get("sources", [])
    matches = [s for s in sources if s.get("mo_block_id") == mo_block_id]
    if len(matches) != 1 or matches[0].get("status") not in {"printed_data_consistent", "native_data_consistent"}:
        raise FieldError("Choose a complete, unambiguous printed wavefunction source with matched basis and geometry.")
    source = matches[0]
    blocks = [m for m in (data.get("molecular_orbitals") or {}).get("blocks", []) if m.get("id") == mo_block_id]
    bases = [b for b in (data.get("basis_definitions") or {}).get("blocks", []) if b.get("block_index") == source.get("basis_block_index")]
    if len(blocks) != 1 or len(bases) != 1 or blocks[0].get("status") != "complete" or bases[0].get("status") != "complete":
        raise FieldError("Selected printed orbital or basis block is missing, ambiguous, or incomplete.")
    mo, basis = blocks[0], bases[0]
    reference = mo.get("resolved_reference_type")
    layout = mo.get("spin_layout")
    layouts = {"RHF": "restricted_closed_shell", "RKS": "restricted_closed_shell", "UHF": "unrestricted",
               "UKS": "unrestricted", "ROHF": "restricted_open_shell", "ROKS": "restricted_open_shell", "CASSCF": "multiconfigurational",
               "SAVED": "saved_orbitals"}
    if reference not in layouts or layouts[reference] != layout:
        raise FieldError("The selected block does not resolve a supported SCF or matched CASSCF representation.")
    geometry = source.get("geometry") or {}
    if geometry.get("status") != "available" or geometry.get("units") != "bohr":
        raise FieldError("A complete matched geometry in bohr is required.")
    atoms = geometry.get("atoms", [])
    if not atoms or [a["index"] for a in atoms] != list(range(len(atoms))):
        raise FieldError("Geometry atom indices must be complete zero-based ORCA indices.")
    positions = _array([[a[axis] for axis in ("x", "y", "z")] for a in atoms], "Atomic coordinates", (len(atoms), 3))
    definitions = {d["definition_index"]: d for d in basis.get("definitions", [])}
    mapped = basis.get("atom_definitions", [])
    if [a.get("atom_index") for a in mapped] != list(range(len(atoms))):
        raise FieldError("Every atom must have one resolved basis assignment in ORCA order.")
    centers, angular, primitive_starts, exponents, radial, ao_starts, polynomials = [], [], [0], [], [], [0], []
    expected_rows = []
    for assignment, atom, position in zip(mapped, atoms, positions):
        if assignment.get("status") != "resolved" or assignment.get("element", "").upper() != atom["element"].upper():
            raise FieldError("Basis assignment does not match the selected coordinate atom identities.")
        definition = definitions.get(assignment.get("definition_index"))
        if not definition or definition.get("status") != "complete":
            raise FieldError("An assigned orbital basis definition is incomplete.")
        counts = {}
        for shell in definition.get("shells", []):
            _check_cancel(cancel)
            momenta = shell.get("angular_momenta", [])
            if shell.get("status") != "complete" or not momenta or any(l not in HARMONICS for l in momenta):
                raise FieldError("Internal evaluation supports complete real spherical s, p, d, f, and g shells; higher or unsupported shells are unavailable.")
            if momenta not in ([0, 1], [0], [1], [2], [3], [4]):
                raise FieldError("The printed combined-shell contraction convention is unsupported.")
            primitives = shell.get("primitives", [])
            if not primitives or len(primitives) > 128 or len(primitives) != shell.get("primitive_count_expected"):
                raise FieldError("Shell primitive count is incomplete or exceeds the 128-primitive limit.")
            alpha = _array([p["exponent"] for p in primitives], "Primitive exponents")
            cs = _array([p["coefficients"] for p in primitives], "Primitive coefficients", (len(primitives), len(momenta)))
            if (alpha <= 0).any():
                raise FieldError("Gaussian exponents must be positive.")
            for column, ell in enumerate(momenta):
                counts[ell] = counts.get(ell, 0) + 1
                components = [""] if ell == 0 else ["z", "x", "y"] if ell == 1 else ["z2", "xz", "yz", "x2y2", "xy"] if ell == 2 else ["0"] + [f"{sign}{m}" for m in range(1, ell + 1) for sign in ("+", "-")]
                expected_rows.extend((atom["index"], atom["element"].upper(), f"{counts[ell]}{'spdfg'[ell]}{part}") for part in components)
                c = cs[:, column]
                primitive_overlap = (2 * np.sqrt(alpha[:, None] * alpha[None, :]) / (alpha[:, None] + alpha[None, :])) ** (ell + 1.5)
                norm2 = float(c @ primitive_overlap @ c)
                if not math.isfinite(norm2) or norm2 <= 1e-20:
                    raise FieldError("A contracted shell has zero or numerically invalid norm.")
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    normalization = np.sqrt(2 * (2 * alpha) ** (ell + 1.5) / math.gamma(ell + 1.5))
                    normalized_radial = c * normalization / math.sqrt(norm2)
                if not np.isfinite(normalized_radial).all():
                    raise FieldError("Gaussian primitive normalization exceeds the finite float64 range.")
                centers.append(position)
                angular.append(ell)
                exponents.extend(alpha)
                radial.extend(normalized_radial)
                primitive_starts.append(len(exponents))
                polynomials.extend(HARMONICS[ell])
                ao_starts.append(len(polynomials))
    n_ao = len(polynomials)
    if not 0 < n_ao <= MAX_AOS or source.get("expected_ao_count") != n_ao:
        raise FieldError(f"The matched basis must contain at most {MAX_AOS} AOs with verified dimensions.")
    term_counts = np.array([len(p) for p in polynomials], dtype=np.int64)
    powers = np.zeros((n_ao, int(max(term_counts)), 3), dtype=np.int64)
    factors = np.zeros((n_ao, int(max(term_counts))), dtype=np.float64)
    for i, poly in enumerate(polynomials):
        for t, (power, factor) in enumerate(poly.items()):
            powers[i, t], factors[i, t] = power, factor
    channels = []
    for channel in mo.get("channels", []):
        rows = [(r["atom_index"], r["symbol"].upper(), r["label"].lower()) for r in channel.get("ao_rows", [])]
        if channel.get("status") != "complete" or rows != expected_rows:
            raise FieldError("Printed AO order or identity does not match the resolved spherical basis.")
        indices = channel.get("mo_indices", [])
        if not indices or len(indices) > n_ao or len(set(indices)) != len(indices) or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in indices):
            raise FieldError("Orbital numbers must be explicit, unique, nonnegative ORCA indices.")
        coeff = _array(channel.get("coefficients"), "MO coefficients", (n_ao, len(indices)))
        occ = _array(channel.get("occupations"), "Orbital occupations", (len(indices),))
        maximum = 1.0 if channel.get("spin") in {"alpha", "beta"} else 2.0
        if layout != "saved_orbitals" and ((occ < 0).any() or (occ > maximum).any()):
            raise FieldError("Printed occupations exceed this reference's supported spin convention.")
        precision = (channel.get("printed_precision") or {}).get("coefficients") or {}
        if layout == "saved_orbitals":
            precision = {"decimal_places": [16], "exponent_range": [0, 0]}
        decimals = precision.get("decimal_places") or []
        exponents_range = precision.get("exponent_range") or [0, 0]
        if not decimals or any(isinstance(d, bool) or not isinstance(d, int) or d < 4 or d > 324 for d in decimals):
            raise FieldError("At least four printed MO coefficient decimals and their precision metadata are required.")
        if len(exponents_range) != 2 or any(isinstance(e, bool) or not isinstance(e, int) for e in exponents_range):
            raise FieldError("Printed coefficient precision metadata has an invalid exponent range.")
        try:
            resolution = 10.0 ** (max(exponents_range) - min(decimals))
        except OverflowError as exc:
            raise FieldError("Printed coefficient precision is outside the finite float64 range.") from exc
        if not math.isfinite(resolution) or resolution <= 0:
            raise FieldError("Printed coefficient precision is outside the finite float64 range.")
        channels.append({"id": channel["id"], "spin": channel.get("spin"), "mo_indices": list(indices),
                         "coefficients": coeff.copy(), "occupations": occ.copy(), "coefficient_resolution": resolution})
    spins = [c["spin"] for c in channels]
    unrestricted = layout == "unrestricted" or (layout == "saved_orbitals" and len(spins) == 2)
    if (unrestricted and (len(spins) != 2 or set(spins) != {"alpha", "beta"})) or (not unrestricted and spins != ["restricted"]):
        raise FieldError("The selected reference needs exactly its own spatial or alpha/beta channels.")
    if len({c["id"] for c in channels}) != len(channels):
        raise FieldError("Spin channel identities must be unique.")
    occupation_sum = math.fsum(float(n) for c in channels for n in c["occupations"])
    reported = None if layout == "saved_orbitals" and source.get("reported_electrons") is None else _electron_count(source.get("reported_electrons"), "Reported electron count")
    if layout != "saved_orbitals" and abs(occupation_sum - reported) > 0.01:
        raise FieldError("Complete printed occupations must agree with the same-job reported electron count.")
    reported_spin = {spin: source.get(f"reported_{spin}_electrons") for spin in ("alpha", "beta")}
    if layout in {"multiconfigurational", "saved_orbitals"}:
        # The SCF guess's spin counts/multiplicity are not the CAS ensemble.
        reported_spin = {"alpha": None, "beta": None}
    for spin, value in reported_spin.items():
        if value is not None:
            reported_spin[spin] = _electron_count(value, f"Reported {spin} electron count")
            if layout == "unrestricted":
                occupation = math.fsum(next(c["occupations"] for c in channels if c["spin"] == spin))
                if abs(occupation - value) > 0.01:
                    raise FieldError(f"Printed {spin} occupations disagree with the same-job reported {spin} electron count.")
            elif layout == "restricted_closed_shell" and abs(occupation_sum / 2 - value) > 0.01:
                raise FieldError("A restricted closed-shell representation requires equal alpha and beta electron counts.")
    if all(value is not None for value in reported_spin.values()) and abs(math.fsum(reported_spin.values()) - reported) > 0.01:
        raise FieldError("Reported alpha and beta electron counts disagree with the total electron count.")
    spin_reconstruction = source.get("spin_density_reconstruction") or {}
    if layout == "restricted_open_shell" and spin_reconstruction.get("status") == "explicit_high_spin":
        selected = channels[0]
        if (spin_reconstruction.get("convention") != "alpha_minus_beta" or spin_reconstruction.get("spin_projection") != "maximum_ms"
                or spin_reconstruction.get("channel_id") != selected["id"] or spin_reconstruction.get("mo_indices") != selected["mo_indices"]
                or not spin_reconstruction.get("evidence") or any(value is None for value in reported_spin.values())):
            raise FieldError("Restricted spin reconstruction needs explicit matched high-spin evidence and alpha/beta electron counts.")
        alpha_occ = _array(spin_reconstruction.get("alpha_occupations"), "High-spin alpha occupations", selected["occupations"].shape)
        beta_occ = _array(spin_reconstruction.get("beta_occupations"), "High-spin beta occupations", selected["occupations"].shape)
        if (not np.isin(alpha_occ, (0., 1.)).all() or not np.isin(beta_occ, (0., 1.)).all()
                or (beta_occ > alpha_occ).any() or not np.array_equal(alpha_occ + beta_occ, selected["occupations"])
                or abs(math.fsum(alpha_occ) - reported_spin["alpha"]) > 1e-8
                or abs(math.fsum(beta_occ) - reported_spin["beta"]) > 1e-8):
            raise FieldError("Explicit high-spin occupations do not reproduce the selected spatial occupations and spin electron counts.")
        multiplicity = source.get("reported_multiplicity")
        if isinstance(multiplicity, bool) or not isinstance(multiplicity, int) or multiplicity < 2 or abs(reported_spin["alpha"] - reported_spin["beta"] - (multiplicity - 1)) > 1e-8:
            raise FieldError("Explicit high-spin orientation must agree with the same-job reported multiplicity.")
        selected["spin_occupations"] = alpha_occ - beta_occ
    prepared = PreparedWavefunction(mo_block_id, reference, layout,
        tuple((int(a.get("atomic_number") or 0), float(a.get("nuclear_charge", 0)), *(position * BOHR_ANGSTROM)) for a, position in zip(atoms, positions)),
        np.array(centers), np.array(angular, dtype=np.int64), np.array(primitive_starts, dtype=np.int64),
        np.array(exponents), np.array(radial), np.array(ao_starts, dtype=np.int64), term_counts, powers, factors,
        np.zeros((n_ao, n_ao)), channels, {},
        {"route": "internal-printed-wavefunction", "mo_block_id": mo_block_id,
         "basis_block_index": source["basis_block_index"], "mo_source": source.get("mo_source"),
         "geometry_source_line": geometry.get("source_start_line"), "reference_type": reference, "spin_layout": layout,
         "reported_relativistic_method": source.get("reported_relativistic_method"),
         "spin_density_reconstruction": spin_reconstruction}, {})
    overlap_started = time.perf_counter()
    for first in range(0, len(angular), 8):
        _check_cancel(cancel)
        last = min(first + 8, len(angular))
        overlap_shell_rows(first, last, prepared.centers, prepared.angular, prepared.primitive_starts,
                           prepared.exponents, prepared.radial, prepared.ao_starts,
                           term_counts, powers, factors, prepared.overlap)
        _report(progress, 0.7 * last / len(angular), "Validating analytical Gaussian overlaps")
    overlap_elapsed = time.perf_counter() - overlap_started
    if not np.isfinite(prepared.overlap).all():
        raise FieldError("Analytical overlaps exceed the finite float64 range.")
    checks = []
    cas_validation = cas_context = None
    with _controlled_blas(4, cancel):
        for channel in channels:
            _check_cancel(cancel)
            coefficients = channel["coefficients"]
            transformed = prepared.overlap @ coefficients
            gram = coefficients.T @ transformed
            if not np.isfinite(gram).all():
                raise FieldError("The orbital overlap matrix is nonfinite; coefficients were not repaired.")
            error = np.abs(gram - np.eye(gram.shape[0]))
            # A coefficient rounding envelope gives a scale-aware diagnostic.
            # Keep an absolute guard so low precision cannot excuse wrong phases.
            half_unit = channel["coefficient_resolution"] / 2
            first_order = 2 * half_unit * float(np.max(np.sum(np.abs(transformed), axis=0)))
            second_order = half_unit ** 2 * float(np.sum(np.abs(prepared.overlap)))
            tolerance = 2e-6 if layout == "saved_orbitals" else min(0.005, max(2e-5, 8 * (first_order + second_order)))
            maximum_error = float(error.max())
            if maximum_error > tolerance:
                raise FieldError(f"Channel {channel['id']} fails analytical C^T S C normalization: maximum deviation {maximum_error:.6g}, tolerance {tolerance:.6g}. Coefficients were not repaired.")
            norms = np.diag(gram).copy()
            norms.setflags(write=False)
            channel["orbital_norms"] = norms
            trace = math.fsum(float(n * norm) for n, norm in zip(channel["occupations"], norms))
            population = math.fsum(channel["occupations"])
            checks.append({"channel": channel["id"], "spin": channel["spin"], "max_orthonormality_error": maximum_error,
                           "rms_orthonormality_error": float(np.sqrt(np.mean(error ** 2))),
                           "tolerance": tolerance, "coefficient_resolution": channel["coefficient_resolution"],
                           "occupation_sum": population, "integrated_electrons_analytic": trace,
                           "analytic_electron_error": trace - population})
            if layout == "multiconfigurational":
                try:
                    prepared.density_components, cas_validation, cas_context = casscf_components(source.get("casscf_density"), channel, gram, reported)
                except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as exc:
                    raise FieldError(str(exc)) from exc
    if layout == "unrestricted":
        spin_population = math.fsum((1 if c["spin"] == "alpha" else -1) * c["occupation_sum"] for c in checks)
        spin_trace = math.fsum((1 if c["spin"] == "alpha" else -1) * float(n * norm)
                              for c in channels for n, norm in zip(c["occupations"], c["orbital_norms"]))
    elif layout == "restricted_closed_shell":
        spin_population = spin_trace = 0.0
    elif "spin_occupations" in channels[0]:
        spin_population = math.fsum(channels[0]["spin_occupations"])
        spin_trace = math.fsum(float(n * norm) for n, norm in zip(channels[0]["spin_occupations"], channels[0]["orbital_norms"]))
    else:
        spin_population = spin_trace = None
    prepared.validation = {"status": "passed", "method": "Analytical Gaussian overlap and full C^T S C; no MO renormalization",
                           "channels": checks, "reported_electrons": reported, "occupation_sum": occupation_sum,
                           "integrated_electrons_analytic": math.fsum(c["integrated_electrons_analytic"] for c in checks),
                           "spin_occupation_difference": spin_population,
                           "integrated_spin_electrons_analytic": spin_trace,
                           "reported_alpha_electrons": reported_spin["alpha"], "reported_beta_electrons": reported_spin["beta"],
                           "basis_normalization": "Normalized spherical primitives and normalized contracted shells",
                           "precision_limit": "Printed coefficients and coordinates; not binary-wavefunction precision"}
    if cas_validation is not None:
        prepared.validation.update(cas_validation)
        prepared.source["density_context"] = cas_context
    if layout == "saved_orbitals":
        try:
            with _controlled_blas(4, cancel):
                prepared.density_components, native_validation, native_context = native_components(
                    source.get("native_wavefunction", {}), channels, prepared.overlap, reported)
        except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as exc:
            raise FieldError(str(exc)) from exc
        prepared.validation.update(native_validation)
        prepared.validation["precision_limit"] = "Native ORCA float64 parameters; finite-basis and numerical integration limits remain"
        prepared.source.update(route="internal-saved-wavefunction", density_context=native_context,
                               native_export=source.get("native_export", {}),
                               expected_count_source=source.get("expected_count_source"),
                               output_context_binding=(source.get("native_wavefunction") or {}).get("output_context_binding"))
    prepared.timings = {"prepare_seconds": time.perf_counter() - started, "overlap_seconds": overlap_elapsed}
    _check_cancel(cancel)
    _report(progress, 1.0, "Selected wavefunction passed analytical overlap checks")
    return prepared


def generate_field(prepared: PreparedWavefunction, *, kind: str,
                   shape=(64, 64, 64), padding_angstrom=3.0, channel=None, orbital_index=None,
                   origin_angstrom=None, axes_angstrom=None, workers=4, progress=None, cancel=None,
                   max_grid_points=MAX_GRID_POINTS, max_working_bytes=DEFAULT_WORKING_BYTES,
                   batch_points=2048) -> Volume:
    """Generate one scalar grid internally; all geometry vectors are Angstrom."""
    started = time.perf_counter()
    if not isinstance(prepared, PreparedWavefunction):
        raise FieldError("Prepare one verified printed wavefunction before generating a field.")
    if not isinstance(shape, (tuple, list)) or len(shape) != 3:
        raise FieldError("Grid shape must have three integer dimensions.")
    shape = tuple(_integer(n, "Grid dimension", 2, 512) for n in shape)
    max_grid_points = _integer(max_grid_points, "Grid-point limit", 8, MAX_GRID_POINTS)
    count = math.prod(shape)
    if count > max_grid_points:
        raise FieldError(f"Requested grid exceeds the {max_grid_points:,}-point limit.")
    components = prepared._components(kind, channel, orbital_index)
    if (origin_angstrom is None) != (axes_angstrom is None):
        raise FieldError("An explicit grid needs both origin and three step vectors.")
    if origin_angstrom is None:
        if isinstance(padding_angstrom, bool) or not isinstance(padding_angstrom, (int, float)) or not math.isfinite(padding_angstrom) or not 0.1 <= padding_angstrom <= 20:
            raise FieldError("Grid padding must be between 0.1 and 20 Angstrom.")
        coordinates = np.array([atom[2:] for atom in prepared.atoms])
        origin = coordinates.min(axis=0) - padding_angstrom
        high = coordinates.max(axis=0) + padding_angstrom
        axes = np.diag((high - origin) / (np.asarray(shape) - 1))
    else:
        origin = _array(origin_angstrom, "Grid origin", (3,)).copy()
        axes = _array(axes_angstrom, "Grid step vectors", (3, 3)).copy()
    determinant = float(np.linalg.det(axes))
    if not np.isfinite(origin).all() or not np.isfinite(axes).all() or not math.isfinite(determinant) or abs(determinant) < 1e-15 or np.linalg.cond(axes) > 1e10:
        raise FieldError("Grid step vectors must span a finite, well-conditioned three-dimensional volume.")
    def point_factory(start, end):
        indices = np.arange(start, end, dtype=np.int64)
        x, remainder = np.divmod(indices, shape[1] * shape[2])
        y, z = np.divmod(remainder, shape[2])
        return np.ascontiguousarray((origin + x[:, None] * axes[0] + y[:, None] * axes[1] + z[:, None] * axes[2]) / BOHR_ANGSTROM)
    values = prepared._evaluate(count, point_factory, components, kind, workers, progress, cancel,
                                 batch_points, max_working_bytes).reshape(shape)
    selected_spin = next((item["spin"] for item in prepared.channels
                          if channel in (item["id"], item["spin"])), prepared.channels[0]["spin"])
    title = f"{prepared.mo_block_id} · " + (f"{selected_spin} MO {orbital_index}" if kind == "orbital" else "electron density" if kind == "electron-density" else "α − β spin density")
    cas_context = prepared.source.get("density_context")
    saved = prepared.spin_layout == "saved_orbitals"
    if cas_context:
        title = f"{cas_context['label']} · " + (f"MO {orbital_index}" if kind == "orbital" else "electron density" if kind == "electron-density" else "α − β spin density")
    relativistic_method = prepared.source.get("reported_relativistic_method")
    relativistic = relativistic_method not in (None, "NONE", "NONRELATIVISTIC")
    if relativistic:
        title += f" · {relativistic_method} orbital representation"
    source = {**prepared.source, "field_kind": kind, "channel": channel, "orbital_index": orbital_index,
              "engine": "Numba native Gaussian kernels + NumPy BLAS", "evaluation_precision": "float64",
              "storage_precision": "float64", "density_summation": "Neumaier compensated float64 across orbital and spin contributions",
              "cpu_workers": int(workers), "gpu_generation": False, "validation": prepared.validation,
              "field_validation": prepared.field_validation(kind, channel, orbital_index),
              "source_fidelity": "printed_orbital_representation; identity with a saved binary density is not established",
              "relativistic_property_picture_change": "not_applied",
              "grid_convergence": "not_assessed",
              "grid_point_count": count, "working_memory_limit_bytes": max_working_bytes,
              "density_scope": cas_context["label"] if cas_context else "Selected printed SCF orbital representation; not a general correlated or transition density"}
    warnings = ["Reconstructed from rounded printed coefficients and coordinates.",
                "Printed orbitals can differ from the saved binary density even when their normalization passes; this field represents the selected printed block.",
                "Electron counts refer to the electrons represented by this basis; no ECP core density is added.",
                "Finite-grid integrals depend on box extent and grid spacing; values are not renormalized."]
    if saved:
        warnings[:2] = ["Generated from native ORCA-exported basis, coordinates and the explicitly selected saved orbital/density record."]
        source["source_fidelity"] = "native ORCA binary export; selected saved source"
        if prepared.source.get("native_export", {}).get("utility") == "orca_parser.binary":
            warnings[0] = "Read directly from the saved GBW and selected binary record."
            source["source_fidelity"] = "orca_parser.binary; direct float64 source"
        if kind != "orbital" and source["field_validation"]["expected_integral"] is None:
            warnings.append("The expected electron/spin count could not be independently associated with this saved source. The analytical trace is reported without claiming particle or spin conservation.")
    if relativistic:
        warnings.append(f"{relativistic_method} orbital-representation field: relativistic property picture-change transformations are not applied. This is not a validated fully transformed relativistic density.")
    if kind == "spin-density" and prepared.spin_layout == "restricted_closed_shell":
        warnings.append("This closed-shell restricted representation has exactly zero spin density.")
    elif kind == "spin-density":
        if not saved:
            warnings.append("Spin density retains printed matrix and orbital rounding; features below that uncertainty are not quantitative." if cas_context else "Subtracting alpha and beta densities amplifies printed-coefficient rounding; features below that uncertainty are not quantitative.")
        warnings.append("The spin convention is alpha minus beta electron number density, not magnetization or the local expectation of S squared.")
        if prepared.spin_layout == "restricted_open_shell":
            warnings.append("Restricted high-spin reconstruction has analytical test coverage; an independent native high-spin reference has not yet been validated.")
    if cas_context and not saved:
        warnings.append("CASSCF density from the matched full active-space 1-RDM and inactive pairs; this is not a full NEVPT2 or spin-orbit density.")
        if cas_context["scope"] == "state_averaged":
            warnings.append("This is the printed weighted state ensemble, not an individual CAS root. Root-specific saved densities need their own matched source.")
    _check_cancel(cancel)
    values.setflags(write=False)
    origin.setflags(write=False)
    axes.setflags(write=False)
    return Volume(uuid4().hex, title, kind, "bohr^-3/2" if kind == "orbital" else "e/bohr^3",
                  values, origin, axes, prepared.atoms, source, warnings,
                  {**prepared.timings, "generation_seconds": time.perf_counter() - started})
