"""Analytic fields verify geometry, signed semantics, CUBE order, and API bounds."""

import base64
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orca_workbench.volume_api import install_volume_routes
from orca_workbench.volumes import (
    BOHR_ANGSTROM, VolumeError, VolumeStore, cube_chunks, operate, parse_cube,
    plane_slice, resample, surface_mesh,
)


def cube(values, *, origin=(0, 0, 0), axes=None, angstrom=True, atoms=((6, 6, 0, 0, 0),), orbital=None):
    axes = np.eye(3) if axes is None else np.asarray(axes)
    factor = 1 if angstrom else BOHR_ANGSTROM
    lines = ["Analytic test field, not a calculation", "z index varies fastest"]
    count = -len(atoms) if orbital is not None else len(atoms)
    lines.append(f"{count} " + " ".join(str(value / factor) for value in origin))
    for number, axis in zip(values.shape, axes):
        lines.append(f"{-number if angstrom else number} " + " ".join(str(value / factor) for value in axis))
    for atomic_number, charge, x, y, z in atoms:
        lines.append(f"{atomic_number} {charge} {x / factor} {y / factor} {z / factor}")
    if orbital is not None:
        lines.append(f"1 {orbital}")
    lines.append(" ".join(f"{value:.16E}" for value in values.ravel()))
    return "\n".join(lines) + "\n"


def decode(encoded, dtype="<f4", columns=None):
    values = np.frombuffer(base64.b64decode(encoded), dtype=dtype)
    return values.reshape(-1, columns) if columns else values


def test_cube_z_fastest_bohr_geometry_units_and_original_export():
    values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    axes = np.array([[0.3, 0, 0], [0.1, 0.4, 0], [0, 0.1, 0.5]])
    original = cube(values, axes=axes, origin=(1, 2, 3), angstrom=False, atoms=((8, 8, 0.5, 1, 2),))
    volume = parse_cube(original, units="e/bohr^3")
    np.testing.assert_array_equal(volume.values, values)
    np.testing.assert_allclose(volume.origin, [1, 2, 3])
    np.testing.assert_allclose(volume.axes, axes)
    assert volume.atoms[0] == (8, 8, 0.5, 1, 2)
    metadata = volume.metadata()
    assert metadata["integral_units"] == "e"
    assert metadata["integral"] == pytest.approx(values.sum() * np.linalg.det(axes) / BOHR_ANGSTROM ** 3)
    assert "rectangular" in metadata["integral_method"]
    assert "".join(cube_chunks(volume)) == original
    assert not volume.values.flags.writeable


def test_angstrom_negative_counts_single_orbital_and_fortran_exponents():
    text = cube(np.arange(8.0).reshape(2, 2, 2), orbital=31).replace("E+", "D+")
    volume = parse_cube(text, kind="orbital", units="bohr^-3/2")
    assert volume.source["dataset_id"] == 31
    assert volume.source["coordinate_units_in_file"] == "angstrom"
    assert volume.values[1, 1, 1] == 7


@pytest.mark.parametrize("change,match", [
    (lambda text: text.rsplit(" ", 1)[0], "samples"),
    (lambda text: text + " 42", "samples"),
    (lambda text: text + " junk", "nonnumeric"),
    (lambda text: text.replace("7.0000000000000000E+00", "nan"), "nonfinite"),
    (lambda text: text.replace("7.0000000000000000E+00", "1e999"), "finite"),
    (lambda text: text.replace("7.0000000000000000E+00", "7.0.0"), "Malformed"),
    (lambda text: text.replace("-2 1.0 0.0 0.0", "2 1.0 0.0 0.0"), "Mixed"),
    (lambda text: text.replace("-2 1.0 0.0 0.0", "-2 0 0 0"), "invertible"),
])
def test_malformed_or_ambiguous_cube_is_rejected(change, match):
    text = cube(np.arange(8.0).reshape(2, 2, 2))
    with pytest.raises(VolumeError, match=match):
        parse_cube(change(text))


def test_multi_dataset_cubes_rejected_actionably_and_size_bounded():
    text = cube(np.arange(8.0).reshape(2, 2, 2), orbital=7)
    with pytest.raises(VolumeError, match="multiple orbitals"):
        parse_cube(text.replace("1 7\n", "2 7 8\n"))
    with pytest.raises(VolumeError, match="Multiple CUBE datasets"):
        parse_cube(text.replace("-1 0.0 0.0 0.0", "-1 0.0 0.0 0.0 2"))
    with pytest.raises(VolumeError, match="limit"):
        parse_cube(text, max_grid_points=4)
    with pytest.raises(VolumeError, match="limit"):
        parse_cube(text, max_input_bytes=32)


def test_native_chunk_parser_keeps_complete_tokens_and_rejects_extra_tail():
    values = np.linspace(-4.5, 3.5, 51 ** 3, dtype=np.float32).reshape(51, 51, 51)
    text = cube(values)
    assert len(text) > 1024 * 1024
    np.testing.assert_array_equal(parse_cube(text).values, values)
    with pytest.raises(VolumeError, match="extra data"):
        parse_cube(text + " 1.25")


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_slice_order_and_skew_physical_corners(axis):
    values = np.fromfunction(lambda i, j, k: 100 * i + 10 * j + k, (3, 4, 5))
    axes = np.array([[0.2, 0.1, 0], [0, 0.4, 0.1], [0.2, 0, 0.6]])
    volume = parse_cube(cube(values, axes=axes, origin=(1, -1, 2)))
    result = plane_slice(volume, axis=axis, index=1)
    expected = np.take(values, 1, axis=axis).T
    assert result["value_dtype"] == "float64"
    np.testing.assert_array_equal(decode(result["values"], "<f8").reshape(result["height"], result["width"]), expected)
    dimensions = [dimension for dimension in range(3) if dimension != axis]
    start = volume.origin + axes[axis]
    np.testing.assert_allclose(result["corners_angstrom"][0], start)
    np.testing.assert_allclose(result["corners_angstrom"][1], start + (result["width"] - 1) * axes[dimensions[0]])
    np.testing.assert_allclose(result["corners_angstrom"][3], start + (result["height"] - 1) * axes[dimensions[1]])
    with pytest.raises(VolumeError, match="Slice index"):
        plane_slice(volume, axis=axis, index=values.shape[axis])


@pytest.mark.parametrize("handedness", [1, -1])
def test_skew_mesh_plane_positions_normals_winding_and_trilinear_mapping(handedness):
    pytest.importorskip("skimage")
    pytest.importorskip("scipy")
    shape = (20, 18, 16)
    axes = np.array([[0.2 * handedness, 0.07, 0], [0, 0.22, 0.08], [0.03, 0, 0.25]])
    origin = np.array([-2, -2, -2])
    positions = np.moveaxis(np.indices(shape), 0, -1) @ axes + origin
    gradient = np.array([0.4, 0.6, -0.2])
    field = positions @ gradient
    mapped = positions @ np.array([0.5, -0.3, 0.8]) + 2
    volume = parse_cube(cube(field, axes=axes, origin=origin), units="e/bohr^3")
    mapping = parse_cube(cube(mapped, axes=axes, origin=origin), units="Eh/e")
    result = surface_mesh(volume, isovalue=0.3, sign="both", mapping=mapping)
    assert len(result["meshes"]) == 2
    for mesh in result["meshes"]:
        xyz = decode(mesh["positions"], columns=3)
        normals = decode(mesh["normals"], columns=3)
        faces = decode(mesh["indices"], "<u4", 3)
        np.testing.assert_allclose(xyz @ gradient, mesh["level"], atol=4e-7)
        expected_normals = -np.sign(mesh["level"]) * gradient / np.linalg.norm(gradient)
        np.testing.assert_allclose(normals, np.broadcast_to(expected_normals, normals.shape), atol=2e-6)
        face_normals = np.cross(xyz[faces[:, 1]] - xyz[faces[:, 0]], xyz[faces[:, 2]] - xyz[faces[:, 0]])
        assert np.all(np.sum(face_normals * normals[faces[:, 0]], axis=1) >= -1e-8)
        np.testing.assert_allclose(decode(mesh["values"]), xyz @ [0.5, -0.3, 0.8] + 2, atol=1e-6)
    empty = surface_mesh(volume, isovalue=100, sign="both")
    assert empty["meshes"] == [] and len(empty["warnings"]) == 2


def test_analytic_sphere_radius_matches_cutoff_and_stride():
    pytest.importorskip("skimage")
    axes = np.eye(3) * 0.1
    origin = np.full(3, -2.0)
    coordinates = np.moveaxis(np.indices((41, 41, 41)), 0, -1) @ axes + origin
    gaussian = np.exp(-np.square(coordinates).sum(axis=-1))
    volume = parse_cube(cube(gaussian, axes=axes, origin=origin), units="e/angstrom^3")
    fine = surface_mesh(volume, isovalue=np.exp(-1), sign="positive")
    coarse = surface_mesh(volume, isovalue=np.exp(-1), sign="positive", step_size=2)
    for mesh in (fine["meshes"][0], coarse["meshes"][0]):
        vertices = decode(mesh["positions"], columns=3)
        assert np.max(np.abs(np.linalg.norm(vertices, axis=1) - 1)) < 0.007
        normals = decode(mesh["normals"], columns=3)
        assert np.min(np.sum(normals * vertices, axis=1)) > 0.98
    assert coarse["meshes"][0]["triangle_count"] < fine["meshes"][0]["triangle_count"]


def test_operations_exact_semantics_and_roundtrip_no_normalization():
    first = parse_cube(cube(np.arange(1, 25.0).reshape(2, 3, 4)), units="e/bohr^3", label="first")
    second = parse_cube(cube(np.ones((2, 3, 4)) * 2), units="e/bohr^3", label="second")
    for operation, expected in [("add", first.values + 2), ("subtract", first.values - 2), ("multiply", first.values * 2), ("divide", first.values / 2)]:
        result = operate(first, operation, second)
        np.testing.assert_array_equal(result.values, expected)
        assert result.source["parents"][0]["role"] == "A"
        assert result.source["parents"][1]["role"] == "B"
    difference = operate(first, "subtract", second)
    assert difference.source["equation"] == "A - B"
    roundtrip = parse_cube("".join(cube_chunks(difference)), units=difference.units)
    np.testing.assert_array_equal(roundtrip.values, difference.values)
    np.testing.assert_allclose(roundtrip.axes, difference.axes, atol=1e-12)
    np.testing.assert_array_equal(operate(first, "scale", factor=-2).values, -2 * first.values)
    np.testing.assert_array_equal(operate(difference, "absolute").values, np.abs(difference.values))
    orbital = parse_cube(cube(np.ones((2, 3, 4))), kind="orbital", units="bohr^-3/2")
    square = operate(orbital, "square")
    assert "occupancy" in square.warnings[0]
    assert square.kind == "derived"


@pytest.mark.parametrize("change,match", [
    ({"origin": (0.01, 0, 0)}, "different grids"),
    ({"axes": np.eye(3) * 1.01}, "different grids"),
    ({"atoms": ((8, 8, 0, 0, 0),)}, "atom identities"),
    ({"atoms": ((6, 6, 0.1, 0, 0),)}, "atomic coordinates"),
])
def test_operations_refuse_silent_grid_and_atom_alignment(change, match):
    first = parse_cube(cube(np.ones((3, 3, 3))), units="e/bohr^3")
    second = parse_cube(cube(np.ones((3, 3, 3)), **change), units="e/bohr^3")
    with pytest.raises(VolumeError, match=match):
        operate(first, "subtract", second)


def test_operations_refuse_unknown_or_mismatched_units_zero_division_and_overflow():
    unknown = parse_cube(cube(np.ones((2, 2, 2))))
    with pytest.raises(VolumeError, match="known"):
        operate(unknown, "add", unknown)
    first = parse_cube(cube(np.ones((2, 2, 2))), units="e/bohr^3")
    other = parse_cube(cube(np.ones((2, 2, 2))), units="Eh/e")
    with pytest.raises(VolumeError, match="different units"):
        operate(first, "multiply", other)
    zero = parse_cube(cube(np.zeros((2, 2, 2))), units="e/bohr^3")
    with pytest.raises(VolumeError, match="Division by zero"):
        operate(first, "divide", zero)
    with pytest.raises(VolumeError, match="nonfinite"):
        operate(operate(first, "scale", factor=1e200), "square")


def test_small_density_difference_survives_import_operations_slice_and_export():
    a = parse_cube(cube(np.full((2, 2, 2), 1.00000001)), units="e/bohr^3")
    b = parse_cube(cube(np.ones((2, 2, 2))), units="e/bohr^3")
    delta = operate(a, "subtract", b)
    assert delta.values.dtype == np.float64
    np.testing.assert_array_equal(delta.values, np.full((2, 2, 2), 1.00000001 - 1))
    np.testing.assert_array_equal(parse_cube("".join(cube_chunks(delta))).values, delta.values)
    sliced = plane_slice(delta, axis=2, index=0)
    np.testing.assert_array_equal(decode(sliced["values"], "<f8"), delta.values[:, :, 0].T.ravel())
    np.testing.assert_array_equal(operate(delta, "scale", factor=1).values, delta.values)


def test_derived_fields_preserve_warnings_and_flat_source_history():
    a = parse_cube(cube(np.ones((3, 3, 3))), units="e/bohr^3")
    a.source.update(mo_block_id="mo-block-2", validation={"status": "passed"})
    a.warnings = ["Printed precision", "Spin native comparison incomplete"]
    b = parse_cube(cube(np.ones((3, 3, 3))), units="e/bohr^3")
    b.warnings = ["Independent source limitation", "Printed precision"]
    derived = operate(a, "subtract", b)
    for output in (derived, operate(derived, "scale", factor=2), resample(derived, (4, 4, 4))):
        assert all(note in output.warnings for note in a.warnings + b.warnings)
        record = next(record for record in output.source["source_records"] if record["id"] == a.id)
        assert record["source"]["mo_block_id"] == "mo-block-2"
        assert record["source"]["validation"]["status"] == "passed"
        assert all("source_records" not in r["source"] for r in output.source["source_records"])
    doubled = operate(derived, "add", derived)
    assert len(doubled.source["source_records"]) == 3


def test_orbital_norm_uses_squared_amplitude_and_bohr_volume_without_occupation():
    orbital = parse_cube(cube(np.ones((3, 3, 3)), axes=np.eye(3)*BOHR_ANGSTROM), kind="orbital", units="bohr^-3/2")
    metadata = orbital.metadata()
    assert metadata["orbital_norm"] == pytest.approx(8)
    assert metadata["orbital_norm_units"] == "dimensionless"
    square = operate(orbital, "square")
    assert square.units == "bohr^-3"
    assert square.metadata()["integral_units"] == "dimensionless"
    assert square.metadata()["integral_trapezoid"] == pytest.approx(8)
    assert square.metadata()["integral"] == pytest.approx(27)


def test_endpoint_box_quadrature_for_linear_field_on_skew_grid():
    values = np.fromfunction(lambda i,j,k: 1+i+2*j+3*k, (3,4,5))
    axes = np.array([[.2,.1,0], [0,.3,.1], [.1,0,.4]])
    volume = parse_cube(cube(values,axes=axes), units="e/angstrom^3")
    expected = 2*3*4*abs(np.linalg.det(axes))*(1+1+3+6)
    assert volume.metadata()["integral_trapezoid"] == pytest.approx(expected)
    singleton = parse_cube(cube(np.ones((1,3,3))))
    assert singleton.metadata()["integral_trapezoid"] is None


def test_cache_bounds_thread_safety_and_reload_semantics(tmp_path):
    text = cube(np.ones((2, 2, 2)))
    size = parse_cube(text).memory_bytes
    store = VolumeStore(max_bytes=size * 2)
    source = tmp_path / "field.cube"
    source.write_bytes(text.encode("utf-8"))
    first = store.load(path=str(source))
    source.write_text("source changed after import")
    assert "".join(cube_chunks(store.get(first["id"]))) == text
    with ThreadPoolExecutor(max_workers=4) as executor:
        imported = list(executor.map(lambda _: store.load(cube_text=text), range(4)))
    assert len(store._volumes) == 2 and store._volume_size <= size * 2
    with pytest.raises(KeyError, match="evicted"):
        store.get(first["id"])
    assert store.get(imported[-1]["id"])
    with pytest.raises(VolumeError, match="exactly one"):
        store.load(path=str(source), cube_text=text)
    limited = VolumeStore(max_volumes=1)
    old = limited.load(cube_text=text)
    limited.load(cube_text=text)
    with pytest.raises(KeyError):
        limited.get(old["id"])


def test_api_mesh_cache_slice_operations_export_and_errors():
    pytest.importorskip("skimage")
    app = FastAPI()
    store = install_volume_routes(app)
    client = TestClient(app)
    values = np.indices((8, 9, 10))[0].astype(float) - 3
    text = cube(values)
    response = client.post("/api/volumes/load", json={"cube_text": text, "units": "e/bohr^3", "label": "spin density"})
    assert response.status_code == 200, response.text
    loaded = response.json()
    identity = loaded["id"]
    assert client.get(f"/api/volumes/{identity}").json()["shape"] == [8, 9, 10]
    request = {"isovalue": 0.2, "sign": "both", "step_size": 1}
    first = client.post(f"/api/volumes/{identity}/mesh", json=request).json()
    second = client.post(f"/api/volumes/{identity}/mesh", json=request).json()
    assert not first["cache_hit"] and second["cache_hit"]
    assert first["meshes"] == second["meshes"] and len(first["meshes"]) == 2
    sliced = client.post(f"/api/volumes/{identity}/slice", json={"axis": 0, "index": 3})
    assert sliced.status_code == 200 and sliced.json()["width"] == 9
    output = client.get(f"/api/volumes/{identity}/cube")
    assert output.text == text and "spin_density.cube" in output.headers["content-disposition"]
    derived = client.post("/api/volumes/operate", json={"a_id": identity, "operation": "square"})
    assert derived.status_code == 200
    assert store.get(derived.json()["id"]).original_cube is None
    resampled = client.post(f"/api/volumes/{identity}/resample", json={"shape": [4, 5, 6]})
    assert resampled.status_code == 200 and resampled.json()["shape"] == [4, 5, 6]
    assert client.get("/api/volumes/missing").status_code == 404
    assert client.post(f"/api/volumes/{identity}/mesh", json={"isovalue": -1}).status_code == 422
    assert client.post(f"/api/volumes/{identity}/slice", json={"axis": 1, "index": 50}).status_code == 422
    assert client.post("/api/volumes/load", json={"cube_text": "not a cube"}).status_code == 422


def test_explicit_resampling_preserves_skew_extent_and_linear_scalar_field():
    pytest.importorskip("scipy")
    shape = (7, 8, 9)
    axes = np.array([[0.2, 0, 0.1], [0.04, 0.3, 0], [0, 0.1, 0.4]])
    origin = np.array([-1, 2, -3])
    coordinates = np.moveaxis(np.indices(shape), 0, -1) @ axes + origin
    values = coordinates @ [0.5, 0.3, -0.2] + 1
    volume = parse_cube(cube(values, axes=axes, origin=origin), units="Eh/e")
    derived = resample(volume, (13, 5, 15))
    expected_coordinates = np.moveaxis(np.indices(derived.values.shape), 0, -1) @ derived.axes + derived.origin
    np.testing.assert_allclose(derived.values, expected_coordinates @ [0.5, 0.3, -0.2] + 1, atol=4e-7)
    np.testing.assert_allclose((np.asarray(shape) - 1)[:, None] * axes, (np.asarray(derived.values.shape) - 1)[:, None] * derived.axes)
    assert derived.source["method"] == "trilinear" and "no renormalization" in derived.warnings[0]
    assert derived.atoms == volume.atoms and derived.units == volume.units
    with pytest.raises(VolumeError, match="at least 2"):
        resample(volume, (1, 2, 3))
    with pytest.raises(VolumeError, match="sample limit"):
        resample(volume, (100, 100, 100), max_grid_points=100)


def test_complex_surface_is_rejected_before_unbounded_triangle_allocation(monkeypatch):
    from orca_workbench import volumes
    pytest.importorskip("skimage")
    monkeypatch.setattr(volumes, "MAX_SURFACE_CELLS", 100)
    checkerboard = np.indices((15, 15, 15)).sum(axis=0) % 2
    volume = parse_cube(cube(checkerboard))
    with pytest.raises(VolumeError, match="Increase surface stride"):
        surface_mesh(volume, isovalue=0.5, sign="positive")
