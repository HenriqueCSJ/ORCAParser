"""ORCAParser's single Gaussian CUBE reader and scalar-grid data model.

Samples retain their declared field units and C (Z-fastest) order. Coordinates
are normalized to Angstrom. No resampling, normalization, electronic-structure
calculation, or display rendering is performed by this reader.

NumPy is optional: normal ORCA output parsing does not require this module or
its numerical dependency. Importing this module without NumPy is also safe;
calling the grid reader then produces an actionable dependency error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
import math
from pathlib import Path
import re
import time
from typing import Any
from uuid import uuid4
import warnings

try:
    import numpy as np
except ImportError:
    np = None

__all__ = [
    "BOHR_ANGSTROM", "DEFAULT_INPUT_BYTES", "DEFAULT_GRID_POINTS", "Volume",
    "VolumeError", "VolumeDependencyError", "parse_cube", "read_cube",
    "finite_number", "integer", "require_numpy",
]

BOHR_ANGSTROM = 0.529177210903
DEFAULT_INPUT_BYTES = 256 * 1024 * 1024
DEFAULT_GRID_POINTS = 32_000_000


def _trapezoid_sum(values: Any) -> float | None:
    """Integrate nodal samples over their endpoint box, in grid-index units."""
    if min(values.shape) < 2:
        return None  # A singleton axis supplies no sampled integration extent.
    reduced = values
    for _ in range(3):
        reduced = (reduced.sum(axis=-1, dtype=np.float64)
                   - 0.5 * (reduced[..., 0] + reduced[..., -1]))
    return float(reduced)


class VolumeError(ValueError):
    """Actionable input or compatibility problem."""


class VolumeDependencyError(RuntimeError):
    """Optional native numerical dependency is unavailable."""


def require_numpy():
    if np is None:
        raise VolumeDependencyError("CUBE parsing requires the optional NumPy dependency. Install numpy in the ORCAParser Python environment.")
    return np


def finite_number(value: Any, name: str) -> float:
    try:
        if isinstance(value, str):
            value = value.replace("D", "E").replace("d", "e")
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise VolumeError(f"{name} must be a finite number.") from exc
    if not math.isfinite(result):
        raise VolumeError(f"{name} must be a finite number.")
    return result


def integer(value: Any, name: str) -> int:
    number = finite_number(value, name)
    if not number.is_integer():
        raise VolumeError(f"{name} must be an integer.")
    return int(number)


@dataclass
class Volume:
    id: str
    label: str
    kind: str
    units: str
    values: Any
    origin: Any
    axes: Any
    atoms: tuple[tuple[int, float, float, float, float], ...]
    source: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    original_cube: str | None = None
    _statistics: dict[str, Any] = field(default_factory=dict)

    @cached_property
    def memory_bytes(self) -> int:
        return self.values.nbytes + (len(self.original_cube.encode("utf-8")) if self.original_cube is not None else 0)

    def metadata(self) -> dict[str, Any]:
        if not self._statistics:
            minimum, maximum = float(self.values.min()), float(self.values.max())
            voxel = abs(float(np.linalg.det(self.axes)))
            integral_volume = voxel
            normalized_unit = self.units.lower().replace(" ", "").replace("³", "^3")
            integral_units = f"{self.units} * angstrom^3"
            if normalized_unit in {"e/bohr^3", "electron/bohr^3", "electrons/bohr^3"}:
                integral_volume /= BOHR_ANGSTROM ** 3
                integral_units = "e"
            elif normalized_unit in {"e/angstrom^3", "electron/angstrom^3", "electrons/angstrom^3"}:
                integral_units = "e"
            elif normalized_unit in {"bohr^-3", "1/bohr^3"}:
                integral_volume /= BOHR_ANGSTROM ** 3
                integral_units = "dimensionless"
            elif normalized_unit in {"angstrom^-3", "1/angstrom^3"}:
                integral_units = "dimensionless"
            peak = max(abs(minimum), abs(maximum))
            trapezoid = _trapezoid_sum(self.values)
            self._statistics = {
                "min": minimum, "max": maximum,
                "integral": float(self.values.sum(dtype=np.float64) * integral_volume),
                "integral_units": integral_units,
                "integral_method": "rectangular voxel sum; finite grid, without renormalization",
                "integral_trapezoid": None if trapezoid is None else trapezoid * integral_volume,
                "integral_trapezoid_method": "Composite trapezoidal quadrature over the sampled endpoint box; no renormalization",
                "sampling_assessment": "Grid spacing and box-extent convergence have not been established by this single grid.",
                "storage_precision": str(self.values.dtype),
                "voxel_volume": voxel, "voxel_volume_units": "angstrom^3",
                "suggested_isovalue": min(0.03, peak * 0.2) if peak > 0 else 0.01,
            }
            if self.kind in {"orbital", "orbital_amplitude"}:
                norm_volume = (voxel / BOHR_ANGSTROM ** 3 if normalized_unit == "bohr^-3/2"
                               else voxel if normalized_unit == "angstrom^-3/2" else None)
                if norm_volume is not None:
                    norm_sum = _trapezoid_sum(np.square(self.values, dtype=np.float64))
                    self._statistics.update(
                        orbital_norm=None if norm_sum is None else norm_sum * norm_volume,
                        orbital_norm_units="dimensionless",
                        orbital_norm_method="Integral of |psi|^2 by composite trapezoidal quadrature; no occupation factor or renormalization",
                    )
        return {
            "id": self.id, "label": self.label, "kind": self.kind, "units": self.units,
            "shape": list(self.values.shape), "origin_angstrom": self.origin.tolist(),
            "axes_angstrom": self.axes.tolist(), "coordinate_units": "angstrom",
            "atoms": [{"atomic_number": atom[0], "x": atom[2], "y": atom[3], "z": atom[4]} for atom in self.atoms],
            "source": dict(self.source), "warnings": list(self.warnings), "timings": dict(self.timings),
            **self._statistics,
        }


def parse_cube(text: str, *, label: str = "CUBE field", kind: str = "unknown", units: str = "unknown",
               path: str | None = None, max_input_bytes: int = DEFAULT_INPUT_BYTES,
               max_grid_points: int = DEFAULT_GRID_POINTS) -> Volume:
    """Parse one scalar CUBE dataset, including a single negative-NATOMS orbital."""
    require_numpy()
    started = time.perf_counter()
    if len(text.encode("utf-8")) > max_input_bytes:
        raise VolumeError(f"CUBE input exceeds the {max_input_bytes // (1024 * 1024)} MiB limit. Export a smaller grid or crop it in the source program.")
    # StringIO(text) expands ASCII to a mutable four-byte character buffer on
    # CPython. At tens of millions of samples that copy dwarfs the float grid.
    # Only the few header lines need text iteration; scan them without a copy.
    cursor = 0

    def readline() -> str:
        nonlocal cursor
        end = text.find("\n", cursor)
        end = len(text) if end < 0 else end + 1
        line = text[cursor:end]
        cursor = end
        return line

    comments = [readline().rstrip("\r\n"), readline().rstrip("\r\n")]

    def fields(count: int, description: str) -> list[str]:
        row = readline().split()
        if len(row) < count:
            raise VolumeError(f"Truncated CUBE {description}.")
        return row

    header = fields(4, "origin header")
    atom_count = integer(header[0], "CUBE atom count")
    if abs(atom_count) > 100_000:
        raise VolumeError("CUBE atom count exceeds the 100,000 atom limit.")
    if len(header) > 5 or (len(header) == 5 and integer(header[4], "CUBE dataset count") != 1):
        raise VolumeError("Multiple CUBE datasets are not supported yet. Export the required orbital or scalar field to a separate single-dataset CUBE file.")
    origin = np.array([finite_number(token.replace("D", "E").replace("d", "e"), "CUBE origin") for token in header[1:4]], dtype=np.float64)
    counts, axes = [], []
    for axis in range(3):
        row = fields(4, f"axis {axis}")
        count = integer(row[0], f"CUBE axis {axis} count")
        if count == 0 or len(row) != 4:
            raise VolumeError("Each CUBE grid axis requires a nonzero integer count and three vector components.")
        counts.append(count)
        axes.append([finite_number(token.replace("D", "E").replace("d", "e"), "CUBE axis vector") for token in row[1:4]])
    if not (all(count > 0 for count in counts) or all(count < 0 for count in counts)):
        raise VolumeError("Mixed positive/negative CUBE axis counts have ambiguous coordinate units. Use consistently Bohr or Angstrom axes.")
    shape = tuple(abs(count) for count in counts)
    number = math.prod(shape)
    if number > max_grid_points:
        raise VolumeError(f"Grid has {number:,} samples; the current limit is {max_grid_points:,}. Use a coarser or cropped source grid.")
    factor = BOHR_ANGSTROM if counts[0] > 0 else 1.0
    origin *= factor
    axes = np.array(axes, dtype=np.float64) * factor
    determinant = float(np.linalg.det(axes))
    if not np.isfinite(origin).all() or not np.isfinite(axes).all() or not math.isfinite(determinant) or abs(determinant) < 1e-15 or np.linalg.cond(axes) > 1e10:
        raise VolumeError("CUBE axes must form a finite, invertible three-dimensional grid.")
    atoms = []
    for index in range(abs(atom_count)):
        row = fields(5, f"atom {index}")
        if len(row) != 5:
            raise VolumeError(f"CUBE atom {index} requires atomic number, charge, and three coordinates.")
        atomic_number = integer(row[0], "CUBE atomic number")
        if not 0 <= atomic_number <= 118:
            raise VolumeError(f"Unsupported atomic number {atomic_number} in CUBE atom {index}.")
        charge = finite_number(row[1], "CUBE atomic charge")
        coordinates = [finite_number(token.replace("D", "E").replace("d", "e"), "CUBE atom coordinate") * factor for token in row[2:5]]
        atoms.append((atomic_number, charge, *coordinates))
    dataset_id = None
    if atom_count < 0:
        row = fields(1, "orbital dataset identifiers")
        if integer(row[0], "CUBE orbital dataset count") != 1:
            raise VolumeError("This CUBE contains multiple orbitals. Export one orbital per CUBE file; interleaved datasets are not silently combined.")
        if len(row) == 1:
            row += fields(1, "orbital dataset identifier")
        if len(row) != 2:
            raise VolumeError("Malformed single-orbital CUBE dataset identifier line.")
        dataset_id = integer(row[1], "CUBE orbital dataset identifier")
    body = text[cursor:].replace("D", "E").replace("d", "e")
    if re.search(r"[^0-9eE+\-.\s]", body):
        raise VolumeError("CUBE data contains a nonnumeric or nonfinite sample.")
    values = _parse_scalar_values(body, number)
    if not np.isfinite(values).all():
        raise VolumeError("CUBE samples must be finite and representable as float64.")
    values = values.reshape(shape)
    values.setflags(write=False)
    source = {"type": "cube", "comments": comments, "coordinate_units_in_file": "bohr" if factor != 1 else "angstrom"}
    if path is not None:
        source["path"] = path
    if dataset_id is not None:
        source["dataset_id"] = dataset_id
    messages = ["CUBE files do not encode field units; supply the units of this field before interpreting integrals."] if units == "unknown" else []
    volume = Volume(uuid4().hex, label, kind, units, values, origin, axes, tuple(atoms), source, messages, original_cube=text)
    volume.metadata()  # Compute reductions once, inside the measured load.
    volume.timings["load_ms"] = (time.perf_counter() - started) * 1000
    return volume


def _parse_scalar_values(body: str, number: int) -> Any:
    """Bound native ASCII conversion batches, avoiding Windows scanner slowdown.

    Some NumPy/Windows builds scale poorly for a single huge fromstring call.
    Whole-token 1 MiB batches retain native float conversion and bound scratch
    memory; this is not a Python loop over samples.
    """
    values = np.empty(number, dtype=np.float64)
    position = count = 0
    while position < len(body):
        end = min(position + 1024 * 1024, len(body))
        boundary = end
        while end < len(body) and not body[end].isspace():
            end += 1
            if end - boundary > 1024:
                raise VolumeError("Malformed CUBE sample exceeds the numeric token length limit.")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                chunk = np.fromstring(body[position:end], dtype=np.float64, sep=" ")
        except (ValueError, Warning) as exc:
            raise VolumeError("Malformed numeric CUBE sample. Every grid point must contain one finite value.") from exc
        next_count = count + chunk.size
        if next_count > number:
            raise VolumeError(f"CUBE grid declares {number:,} samples but contains extra data. Multi-dataset values are not accepted.")
        values[count:next_count] = chunk
        count = next_count
        position = end
    if count != number:
        raise VolumeError(f"CUBE grid declares {number:,} samples but contains {count:,}. Truncated and multi-dataset values are not accepted.")
    return values


def read_cube(path: str | Path, *, label: str | None = None, kind: str = "unknown", units: str = "unknown",
              max_input_bytes: int = DEFAULT_INPUT_BYTES, max_grid_points: int = DEFAULT_GRID_POINTS) -> Volume:
    """Read a bounded scalar CUBE file through the same public text grammar.

    The source text is retained in the returned field, so later source-file
    changes cannot silently change an already parsed field or its export.
    """
    source = Path(path).expanduser().resolve()
    if source.suffix.lower() not in {".cube", ".cub"}:
        raise VolumeError("Select a Gaussian CUBE file (.cube or .cub). Generate one from the ORCA wavefunction before loading it.")
    if not source.is_file():
        raise VolumeError("The requested CUBE file does not exist or is not a regular file.")
    if source.stat().st_size > max_input_bytes:
        raise VolumeError("CUBE file exceeds the input size limit. Use a coarser or cropped grid.")
    try:
        with source.open("rb") as handle:
            raw = handle.read(max_input_bytes + 1)
        if len(raw) > max_input_bytes:
            raise VolumeError("CUBE file exceeds the input size limit.")
        text = raw.decode("utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise VolumeError(f"Cannot read the CUBE file: {exc}") from exc
    return parse_cube(text, label=label or source.name, kind=kind, units=units, path=str(source),
                      max_input_bytes=max_input_bytes, max_grid_points=max_grid_points)
