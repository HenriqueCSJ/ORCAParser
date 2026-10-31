"""Native-array operations and rendering services for parsed scalar fields.

The CUBE grammar and immutable field model belong to ORCAParser. Workbench
reuses that public reader and adds visualization, field operations and bounded
session caches; it does not maintain an independent input grammar.
"""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import base64
import io
import math
import threading
import time
from typing import Any, Iterator
from uuid import uuid4

from orca_parser.cube import (
    BOHR_ANGSTROM, DEFAULT_INPUT_BYTES, DEFAULT_GRID_POINTS,
    Volume, VolumeError, VolumeDependencyError, parse_cube, read_cube,
    finite_number as _finite_number, integer as _integer,
    require_numpy as _numpy,
)

try:
    import numpy as np
except ImportError:
    np = None

MAX_SURFACE_CELLS = 200_000


def _array64(array: Any, dtype: str = "<f4", *, allow_nan: bool = False) -> str:
    with np.errstate(over="ignore", invalid="ignore"):
        encoded = np.asarray(array, dtype=dtype)
    if (np.isinf(encoded).any() if allow_nan else not np.isfinite(encoded).all()):
        raise VolumeError("This field exceeds the rendering precision range. The authoritative values are unchanged; scale explicitly for display.")
    return base64.b64encode(encoded.tobytes(order="C")).decode("ascii")


def _derived_source(operation: str, equation: str, inputs: list[Volume]) -> dict:
    """Keep a flat source history, avoiding exponential nesting on A + A."""
    records = {}
    parents = []
    for role, volume in zip(("A", "B"), inputs):
        source = deepcopy(volume.source)
        for record in source.pop("source_records", []):
            records[record["id"]] = record
        record = {"id": volume.id, "label": volume.label, "kind": volume.kind,
                  "units": volume.units, "source": source, "warnings": list(volume.warnings)}
        records[volume.id] = record
        parents.append({"id": volume.id, "label": volume.label, "role": role})
    return {"type": "operation", "operation": operation, "equation": equation,
            "parents": parents, "source_records": list(records.values()), "storage_precision": "float64"}


def _compatible(a: Volume, b: Volume, *, check_units: bool) -> None:
    if a.values.shape != b.values.shape or not np.allclose(a.origin, b.origin, rtol=0, atol=1e-7) or not np.allclose(a.axes, b.axes, rtol=0, atol=1e-9):
        raise VolumeError("The fields have different grids (shape, origin, or axis vectors). Generate both on the same grid; no automatic resampling is performed.")
    if len(a.atoms) != len(b.atoms) or any(first[0] != second[0] for first, second in zip(a.atoms, b.atoms)):
        raise VolumeError("The fields have different atom identities or atom order.")
    if a.atoms and not np.allclose(np.asarray(a.atoms)[:, 2:], np.asarray(b.atoms)[:, 2:], rtol=0, atol=1e-6):
        raise VolumeError("The fields have different atomic coordinates. Geometry alignment is required before combining them.")
    if check_units and a.units != b.units:
        raise VolumeError(f"The fields have different units ({a.units!r} and {b.units!r}). Explicitly reconcile units before arithmetic.")
    if check_units and a.units == "unknown":
        raise VolumeError("Binary field arithmetic requires known, matching units. Reload both fields with their documented units.")


def operate(a: Volume, operation: str, b: Volume | None = None, factor: float | None = None) -> Volume:
    started = time.perf_counter()
    binary = {"add", "subtract", "multiply", "divide"}
    if operation not in binary | {"scale", "absolute", "square"}:
        raise VolumeError(f"Unsupported volume operation: {operation}.")
    if operation in binary:
        if b is None:
            raise VolumeError(f"{operation} requires a second field.")
        _compatible(a, b, check_units=True)
    unit = a.units
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if operation == "add":
            values, equation = np.add(a.values, b.values, dtype=np.float64), "A + B"
        elif operation == "subtract":
            values, equation = np.subtract(a.values, b.values, dtype=np.float64), "A - B"
        elif operation == "multiply":
            values, equation, unit = np.multiply(a.values, b.values, dtype=np.float64), "A * B", f"({a.units})^2"
        elif operation == "divide":
            if np.any(b.values == 0):
                raise VolumeError("Division by zero occurs in the denominator field. No masking or replacement is applied automatically.")
            values, equation, unit = np.divide(a.values, b.values, dtype=np.float64), "A / B", "dimensionless"
        elif operation == "scale":
            factor = _finite_number(factor, "Scale factor")
            values, equation = np.multiply(a.values, factor, dtype=np.float64), f"({factor:.17g}) * A"
        elif operation == "absolute":
            values, equation = np.abs(a.values, dtype=np.float64), "abs(A)"
        else:
            values, equation, unit = np.square(a.values, dtype=np.float64), "A^2", f"({a.units})^2"
    if operation in {"square", "multiply"}:
        unit = {"bohr^-3/2": "bohr^-3", "angstrom^-3/2": "angstrom^-3"}.get(a.units, unit)
    if not np.isfinite(values).all():
        raise VolumeError("The operation produces nonfinite float64 values. Change the operation or scale the inputs explicitly.")
    values.setflags(write=False)
    inputs = [a, b] if b is not None and operation in binary else [a]
    notes = []
    if operation == "square" and a.kind in {"orbital", "orbital_amplitude"}:
        notes.append("Squared orbital amplitude is an orbital contribution. No occupancy, normalization, or sum over other orbitals has been applied.")
    notes.extend(dict.fromkeys(note for volume in inputs for note in volume.warnings))
    result = Volume(uuid4().hex, f"{equation}: {a.label}", "derived", unit, values, a.origin.copy(), a.axes.copy(), a.atoms,
                    _derived_source(operation, equation, inputs), notes)
    result.metadata()
    result.timings["operation_ms"] = (time.perf_counter() - started) * 1000
    return result


def surface_mesh(volume: Volume, *, isovalue: float, sign: str = "both", step_size: int = 1,
                 mapping: Volume | None = None) -> dict[str, Any]:
    """Cython marching cubes, with normals transformed for the physical skew grid."""
    started = time.perf_counter()
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise VolumeDependencyError("3D density surfaces require scikit-image. Install scikit-image and scipy in the Workbench Python environment.") from exc
    level = _finite_number(isovalue, "Isovalue")
    if level <= 0:
        raise VolumeError("Isovalue must be greater than zero; use sign to choose positive, negative, or both surfaces.")
    if sign not in {"positive", "negative", "both"}:
        raise VolumeError("Surface sign must be positive, negative, or both.")
    if step_size not in {1, 2, 3, 4} or isinstance(step_size, bool):
        raise VolumeError("Surface step_size must be 1, 2, 3, or 4.")
    if min(volume.values.shape) < 2:
        raise VolumeError("3D surfaces require at least two samples on every grid axis. This grid can still be inspected as a 2D slice.")
    if mapping is not None:
        _compatible(volume, mapping, check_units=False)
        try:
            from scipy.ndimage import map_coordinates
        except ImportError as exc:
            raise VolumeDependencyError("Surface color mapping requires scipy. Install scipy in the Workbench Python environment.") from exc
    meshes, notes = [], []
    inverse_transpose = np.linalg.inv(volume.axes).T
    for multiplier in ([1, -1] if sign == "both" else [1 if sign == "positive" else -1]):
        _check_surface_complexity(volume.values, multiplier * level, step_size)
        # The Cython implementation currently requests a writable buffer even
        # though it only reads it. Keep the retained scientific array immutable.
        field = volume.values.copy() if multiplier == 1 else -volume.values
        low, high = float(field.min()), float(field.max())
        if not low < level < high:
            notes.append(f"No {multiplier * level:g} isosurface lies inside this field's value range.")
            continue
        try:
            # ascent aligns triangle winding with the supplied outward normals.
            positions, faces, normals, _ = marching_cubes(field, level=level, step_size=step_size, allow_degenerate=False, gradient_direction="ascent")
        except ValueError as exc:
            if "surface" in str(exc).lower():
                notes.append(f"No {multiplier * level:g} surface was resolved at grid stride {step_size}; try stride 1.")
                continue
            raise VolumeError(f"Surface generation failed: {exc}") from exc
        mesh = {"level": multiplier * level, "vertex_count": len(positions), "triangle_count": len(faces)}
        if mapping is not None:
            mapped = map_coordinates(mapping.values, positions.T, order=1, mode="nearest", prefilter=False)
            mesh.update(values=_array64(mapped), mapping_units=mapping.units, mapped_min=float(mapped.min()), mapped_max=float(mapped.max()))
        physical_positions = positions @ volume.axes + volume.origin
        physical_normals = normals @ inverse_transpose
        lengths = np.linalg.norm(physical_normals, axis=1)
        physical_normals /= np.maximum(lengths[:, None], np.finfo(np.float64).tiny)
        if np.linalg.det(volume.axes) < 0:
            faces = faces[:, [0, 2, 1]]
        mesh.update(positions=_array64(physical_positions), normals=_array64(physical_normals), indices=_array64(faces, "<u4"))
        meshes.append(mesh)
    return {"id": volume.id, "meshes": meshes, "units": volume.units, "coordinate_units": "angstrom",
            "mapping_id": mapping.id if mapping else None, "step_size": step_size,
            "warnings": notes, "timings": {"mesh_ms": (time.perf_counter() - started) * 1000}, "cache_hit": False}


def _check_surface_complexity(values: Any, level: float, step_size: int) -> None:
    """Bound topology before Cython can allocate millions of triangles.

    Small slabs limit scratch arrays even for long, thin grids. The limit is on
    crossing cells, not atoms or scalar samples, and never silently drops a lobe.
    """
    sampled = values[::step_size, ::step_size, ::step_size]
    if math.prod(max(0, size - 1) for size in sampled.shape) <= MAX_SURFACE_CELLS:
        return
    sampled = np.moveaxis(sampled, int(np.argmax(sampled.shape)), 0)
    cells = 0
    for start in range(0, sampled.shape[0] - 1, 8):
        end = min(start + 8, sampled.shape[0] - 1)
        low = sampled[start:end, :-1, :-1].copy()
        high = low.copy()
        for first, second, third in ((0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)):
            corner = sampled[start + first:end + first, second:sampled.shape[1] - 1 + second, third:sampled.shape[2] - 1 + third]
            np.minimum(low, corner, out=low)
            np.maximum(high, corner, out=high)
        cells += int(np.count_nonzero((low < level) & (high >= level)))
        if cells > MAX_SURFACE_CELLS:
            raise VolumeError("This cutoff crosses more than 200,000 grid cells. Increase surface stride or the absolute cutoff to bound mesh memory; no portion of the surface has been discarded.")


def plane_slice(volume: Volume, *, axis: int, index: int) -> dict[str, Any]:
    started = time.perf_counter()
    if axis not in (0, 1, 2) or isinstance(axis, bool):
        raise VolumeError("Slice axis must be 0, 1, or 2.")
    if isinstance(index, bool) or int(index) != index or not 0 <= index < volume.values.shape[axis]:
        raise VolumeError(f"Slice index must be an integer from 0 to {volume.values.shape[axis] - 1}.")
    remaining = [dimension for dimension in range(3) if dimension != axis]
    width, height = (volume.values.shape[dimension] for dimension in remaining)
    plane = np.take(volume.values, index, axis=axis).T  # row-major: x fast, then y.
    origin = volume.origin + index * volume.axes[axis]
    u = (width - 1) * volume.axes[remaining[0]]
    v = (height - 1) * volume.axes[remaining[1]]
    return {"id": volume.id, "axis": axis, "index": index, "width": width, "height": height,
            "values": _array64(plane, "<f8"), "value_dtype": "float64", "corners_angstrom": [origin.tolist(), (origin + u).tolist(), (origin + u + v).tolist(), (origin + v).tolist()],
            "in_plane_axes": remaining, "min": float(plane.min()), "max": float(plane.max()), "units": volume.units,
            "coordinate_units": "angstrom", "timings": {"slice_ms": (time.perf_counter() - started) * 1000}}


def planar_section(volume: Volume, *, origin_angstrom, u_angstrom, v_angstrom,
                   width: int, height: int) -> dict[str, Any]:
    """Sample a physical parallelogram from retained samples, without extrapolation.

    U and V are full edge vectors, not pixel steps. Both endpoints are sampled;
    the returned float64 array has shape (height, width), with U varying fastest.
    Missing values outside the source sample envelope remain NaN in the binary
    payload. Trilinear interpolation cannot add physical resolution to the grid.
    """
    started = time.perf_counter()
    for size, name in ((width, "width"), (height, "height")):
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or not 2 <= size <= 512:
            raise VolumeError(f"Section {name} must be an integer between 2 and 512.")
    width, height = int(width), int(height)

    def vector(value, name):
        try:
            if np.iscomplexobj(value):
                raise ValueError("complex vector")
            result = np.asarray(value, dtype=np.float64)
        except (ValueError, TypeError, OverflowError) as exc:
            raise VolumeError(f"Section {name} must contain three finite real coordinates in Angstrom.") from exc
        if result.shape != (3,) or not np.isfinite(result).all():
            raise VolumeError(f"Section {name} must contain three finite real coordinates in Angstrom.")
        return result

    origin = vector(origin_angstrom, "origin")
    u, v = vector(u_angstrom, "U span"), vector(v_angstrom, "V span")
    u_length, v_length = math.hypot(*u), math.hypot(*v)
    if (not 0 < u_length < math.inf or not 0 < v_length < math.inf
            or np.linalg.norm(np.cross(u / u_length, v / v_length)) <= 1e-12):
        raise VolumeError("Section spans must be finite, nonzero, and noncollinear.")
    with np.errstate(over="ignore", invalid="ignore"):
        corners = np.array([origin, origin + u, origin + u + v, origin + v])
    if not np.isfinite(corners).all():
        raise VolumeError("Section corner coordinates exceed the finite float64 range.")
    try:
        from scipy.ndimage import map_coordinates
    except ImportError as exc:
        raise VolumeDependencyError("Arbitrary planar sections require scipy. Install scipy in the Workbench Python environment.") from exc

    # The source's axis vectors are rows: r = origin + index @ axes.
    # Transform the three plane vectors once, preserving skew and handedness.
    with np.errstate(over="ignore", invalid="ignore"):
        try:
            grid_origin, grid_u, grid_v = np.linalg.solve(volume.axes.T, np.array([origin - volume.origin, u, v]).T).T
        except np.linalg.LinAlgError as exc:
            raise VolumeError("The source grid axes must be invertible for a planar section.") from exc
        indices = (grid_origin[:, None, None]
                   + grid_u[:, None, None] * np.linspace(0., 1., width)[None, None, :]
                   + grid_v[:, None, None] * np.linspace(0., 1., height)[None, :, None])
    if not np.isfinite(indices).all():
        raise VolumeError("Section coordinates cannot be represented in the source grid's finite index space.")
    high = np.asarray(volume.values.shape, dtype=np.float64) - 1
    # Only absorb floating-point transform roundoff at the exact boundary.
    # This is an index-space tolerance of 64 ulps at the grid extent, not an
    # extrapolation distance: every point outside it remains explicitly missing.
    edge_tolerance = 64 * np.finfo(np.float64).eps * np.maximum(1., high)
    valid = np.all((indices >= -edge_tolerance[:, None, None])
                   & (indices <= (high + edge_tolerance)[:, None, None]), axis=0)
    values = np.full((height, width), np.nan, dtype=np.float64)
    if valid.any():
        coordinates = indices[:, valid]
        coordinates = np.minimum(np.maximum(coordinates, 0.), high[:, None])
        values[valid] = map_coordinates(volume.values, coordinates, output=np.float64,
                                       order=1, mode="constant", cval=np.nan, prefilter=False)
        if not np.isfinite(values[valid]).all():
            raise VolumeError("Section interpolation produced a nonfinite value inside the source grid.")
    valid_count = int(np.count_nonzero(valid))
    return {"id": volume.id, "axis": None, "index": None, "in_plane_axes": [],
            "width": width, "height": height, "values": _array64(values, "<f8", allow_nan=True),
            "value_dtype": "float64", "corners_angstrom": corners.tolist(),
            "min": float(values[valid].min()) if valid_count else None,
            "max": float(values[valid].max()) if valid_count else None,
            "valid_count": valid_count, "missing_count": width * height - valid_count,
            "units": volume.units, "coordinate_units": "angstrom",
            "interpolation": {"method": "trilinear", "source_grid": "retained scalar samples",
                              "outside_domain": "NaN", "new_wavefunction_evaluation": False,
                              "boundary_tolerance_grid_indices": edge_tolerance.tolist()},
            "timings": {"slice_ms": (time.perf_counter() - started) * 1000}}


def resample(volume: Volume, shape: tuple[int, int, int], *, max_grid_points: int = DEFAULT_GRID_POINTS) -> Volume:
    """Explicit trilinear interpolation, preserving the physical grid envelope."""
    started = time.perf_counter()
    try:
        from scipy.ndimage import affine_transform
    except ImportError as exc:
        raise VolumeDependencyError("Grid resampling requires scipy. Install scipy in the Workbench Python environment.") from exc
    if len(shape) != 3 or any(isinstance(value, bool) or _integer(value, "Grid dimension") < 2 for value in shape):
        raise VolumeError("A resampled grid requires three integer dimensions of at least 2.")
    shape = tuple(int(value) for value in shape)
    if math.prod(shape) > max_grid_points:
        raise VolumeError(f"Resampled grid exceeds the {max_grid_points:,} sample limit.")
    if min(volume.values.shape) < 2:
        raise VolumeError("Resampling a one-sample grid axis would invent an extent. Load a three-dimensional grid with at least two samples per axis.")
    ratio = (np.asarray(volume.values.shape, dtype=np.float64) - 1) / (np.asarray(shape, dtype=np.float64) - 1)
    values = affine_transform(volume.values, np.diag(ratio), output_shape=shape, output=np.float64, order=1, mode="nearest", prefilter=False)
    values.setflags(write=False)
    result = Volume(uuid4().hex, f"{volume.label} [{shape[0]} x {shape[1]} x {shape[2]}]", volume.kind, volume.units,
                    values, volume.origin.copy(), volume.axes * ratio[:, None], volume.atoms,
                    {**_derived_source("resample", "F_new(r) = trilinear interpolation of A(r); same physical grid extent", [volume]),
                     "type": "resample", "method": "trilinear", "original_shape": list(volume.values.shape)},
                    ["Explicit trilinear resampling; no renormalization or new wavefunction evaluation. Increasing grid dimensions does not add physical resolution.",
                     "Resampling can change the finite-grid integral; inspect the integral before using the derived field quantitatively.",
                     *volume.warnings])
    result.metadata()
    result.timings["resample_ms"] = (time.perf_counter() - started) * 1000
    return result


def cube_chunks(volume: Volume) -> Iterator[str]:
    """Export the untouched original or a scalar CUBE of the complete derived grid."""
    if volume.original_cube is not None:
        yield volume.original_cube
        return
    title = volume.label.replace("\n", " ").replace("\r", " ")[:200]
    yield f"ORCA Workbench: {title}\nField units: {volume.units}; {volume.source.get('equation', '')}; no renormalization\n"
    origin = volume.origin / BOHR_ANGSTROM
    yield f"{len(volume.atoms):5d} {origin[0]:.16E} {origin[1]:.16E} {origin[2]:.16E}\n"
    for count, axis in zip(volume.values.shape, volume.axes / BOHR_ANGSTROM):
        yield f"{count:5d} {axis[0]:.16E} {axis[1]:.16E} {axis[2]:.16E}\n"
    for atomic_number, charge, x, y, z in volume.atoms:
        yield f"{atomic_number:5d} {charge:.16E} {x / BOHR_ANGSTROM:.16E} {y / BOHR_ANGSTROM:.16E} {z / BOHR_ANGSTROM:.16E}\n"
    flat = volume.values.ravel()
    for start in range(0, flat.size, 6 * 4096):
        chunk = flat[start:start + 6 * 4096]
        end = chunk.size - chunk.size % 6
        output = io.StringIO()
        if end:
            np.savetxt(output, chunk[:end].reshape(-1, 6), fmt="%.16E")
        if end < chunk.size:
            output.write(" ".join(f"{float(value):.16E}" for value in chunk[end:]) + "\n")
        yield output.getvalue()


class VolumeStore:
    """Session-local LRU: bounded source grids and separately bounded encoded meshes."""

    def __init__(self, *, max_bytes: int = 512 * 1024 * 1024, mesh_bytes: int = 128 * 1024 * 1024,
                 max_input_bytes: int = DEFAULT_INPUT_BYTES, max_grid_points: int = DEFAULT_GRID_POINTS,
                 max_volumes: int = 32, max_meshes: int = 64):
        self.max_bytes, self.mesh_bytes = max_bytes, mesh_bytes
        self.max_volumes, self.max_meshes = max_volumes, max_meshes
        self.max_input_bytes, self.max_grid_points = max_input_bytes, max_grid_points
        self._volumes: OrderedDict[str, Volume] = OrderedDict()
        self._meshes: OrderedDict[tuple, tuple[dict, int]] = OrderedDict()
        self._volume_size = self._mesh_size = 0
        self._lock = threading.RLock()
        self._compute_lock = threading.Lock()  # Bound concurrent large transient arrays.

    def add(self, volume: Volume) -> dict[str, Any]:
        size = volume.memory_bytes
        if size > self.max_bytes:
            raise VolumeError("This grid and its source exceed the in-memory volume budget. Use a smaller source grid.")
        with self._lock:
            existing = self._volumes.pop(volume.id, None)
            if existing is not None:
                self._volume_size -= existing.memory_bytes
            while self._volumes and (self._volume_size + size > self.max_bytes or len(self._volumes) >= self.max_volumes):
                old_id, old = self._volumes.popitem(last=False)
                self._volume_size -= old.memory_bytes
                for key in list(self._meshes):
                    if old_id in (key[0], key[-1]):
                        self._mesh_size -= self._meshes.pop(key)[1]
            self._volumes[volume.id] = volume
            self._volume_size += size
        return volume.metadata()

    def get(self, volume_id: str) -> Volume:
        with self._lock:
            if volume_id not in self._volumes:
                raise KeyError("Field not found in this session; it may have been evicted from the bounded cache. Reload the CUBE file.")
            self._volumes.move_to_end(volume_id)
            return self._volumes[volume_id]

    def load(self, *, path: str | None = None, cube_text: str | None = None, kind: str = "unknown", label: str | None = None, units: str = "unknown") -> dict[str, Any]:
        if (path is None) == (cube_text is None):
            raise VolumeError("Provide exactly one of path or cube_text.")
        with self._compute_lock:
            if path is not None:
                volume = read_cube(path, label=label, kind=kind, units=units,
                                   max_input_bytes=self.max_input_bytes, max_grid_points=self.max_grid_points)
                return self.add(volume)
            return self.add(parse_cube(cube_text, label=label or "Imported CUBE field", kind=kind, units=units,
                                       max_input_bytes=self.max_input_bytes, max_grid_points=self.max_grid_points))

    def mesh(self, volume_id: str, **kwargs) -> dict[str, Any]:
        with self._compute_lock:
            volume = self.get(volume_id)
            mapping_id = kwargs.pop("mapping_id", None)
            mapping = self.get(mapping_id) if mapping_id else None
            key = (volume_id, kwargs.get("isovalue"), kwargs.get("sign", "both"), kwargs.get("step_size", 1), mapping_id)
            with self._lock:
                if key in self._meshes:
                    self._meshes.move_to_end(key)
                    cached = self._meshes[key][0]
                    return {**cached, "cache_hit": True, "timings": {"mesh_ms": 0.0, "original_mesh_ms": cached["timings"]["mesh_ms"]}}
            result = surface_mesh(volume, mapping=mapping, **kwargs)
            size = sum(len(value) for mesh in result["meshes"] for value in mesh.values() if isinstance(value, str))
            if size <= self.mesh_bytes:
                with self._lock:
                    while self._meshes and (self._mesh_size + size > self.mesh_bytes or len(self._meshes) >= self.max_meshes):
                        _, (_, old_size) = self._meshes.popitem(last=False)
                        self._mesh_size -= old_size
                    self._meshes[key] = (result, size)
                    self._mesh_size += size
            return result

    def operate(self, a_id: str, operation: str, b_id: str | None = None, factor: float | None = None) -> dict[str, Any]:
        with self._compute_lock:
            a, b = self.get(a_id), self.get(b_id) if b_id else None
            return self.add(operate(a, operation, b, factor))

    def resample(self, volume_id: str, shape: tuple[int, int, int]) -> dict[str, Any]:
        with self._compute_lock:
            return self.add(resample(self.get(volume_id), shape, max_grid_points=self.max_grid_points))
