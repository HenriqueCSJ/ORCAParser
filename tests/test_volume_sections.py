"""Physical arbitrary-plane geometry, bounded interpolation, and HTTP semantics."""

import base64
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from orca_parser.cube import Volume
from orca_workbench.volume_api import install_volume_routes
from orca_workbench.volumes import VolumeError, planar_section, plane_slice


def field(values, *, axes=None, origin=None):
    values = np.asarray(values, dtype=np.float64)
    values.setflags(write=False)
    return Volume("section-fixture", "Software section fixture", "unknown", "test-unit", values,
                  np.zeros(3) if origin is None else np.asarray(origin, dtype=np.float64),
                  np.eye(3) if axes is None else np.asarray(axes, dtype=np.float64), (), {})


def decode(section):
    return np.frombuffer(base64.b64decode(section["values"]), dtype="<f8").reshape(section["height"], section["width"])


def request(**changes):
    return {"origin_angstrom": [0., 0., 1.], "u_angstrom": [2., 0., 0.],
            "v_angstrom": [0., 2., 0.], "width": 3, "height": 3, **changes}


@pytest.mark.parametrize("handedness", [-1., 1.])
def test_oblique_section_exact_affine_physical_field_on_skew_grid(handedness):
    axes = np.array([[.21 * handedness, .04, -.02], [.05, .32, .08], [-.01, .03, .24]])
    origin = np.array([-1.7, .31, 2.4])
    shape = (8, 7, 6)
    positions = np.moveaxis(np.indices(shape), 0, -1) @ axes + origin
    gradient = np.array([2., -3., 1.])
    volume = field(positions @ gradient + 5., axes=axes, origin=origin)
    plane_origin = np.array([.4, .7, .3]) @ axes + origin
    u = np.array([5.7, .3, .9]) @ axes
    v = np.array([.5, 4.1, 2.8]) @ axes
    result = planar_section(volume, origin_angstrom=plane_origin, u_angstrom=u, v_angstrom=v, width=23, height=19)
    points = plane_origin + np.linspace(0, 1, 23)[None, :, None] * u + np.linspace(0, 1, 19)[:, None, None] * v
    np.testing.assert_allclose(decode(result), points @ gradient + 5., rtol=2.e-14, atol=2.e-14)
    np.testing.assert_array_equal(result["corners_angstrom"], [plane_origin, plane_origin+u, plane_origin+u+v, plane_origin+v])
    assert result["valid_count"] == 23*19 and result["missing_count"] == 0
    assert result["value_dtype"] == "float64" and result["coordinate_units"] == "angstrom"
    assert result["units"] == "test-unit"
    assert result["interpolation"]["method"] == "trilinear"
    assert result["interpolation"]["new_wavefunction_evaluation"] is False


def test_trilinear_cross_terms_are_reconstructed_at_fractional_grid_coordinates():
    def function(i, j, k):
        return 1.3 + .7*i - .9*j + 1.1*k + .2*i*j - .4*i*k + .3*j*k + .6*i*j*k
    axes = np.array([[.5, .1, 0.], [-.07, .4, .03], [.04, .01, -.6]])
    origin = np.array([.21, -1.31, .53])
    volume = field(np.fromfunction(function, (6, 5, 7)), axes=axes, origin=origin)
    grid_o, grid_u, grid_v = np.array([.2, .3, .4]), np.array([3.1, .4, 1.3]), np.array([.7, 2.1, 2.2])
    result = planar_section(volume, origin_angstrom=origin+grid_o@axes, u_angstrom=grid_u@axes, v_angstrom=grid_v@axes, width=14, height=17)
    indices = grid_o + np.linspace(0, 1, 14)[None, :, None]*grid_u + np.linspace(0, 1, 17)[:, None, None]*grid_v
    np.testing.assert_allclose(decode(result), function(*np.moveaxis(indices, -1, 0)), atol=8.e-14, rtol=2.e-14)


def test_outside_grid_is_missing_not_zero_or_clamped():
    result = planar_section(field(np.full((3, 3, 3), 17.)), **request(origin_angstrom=[-1., 0., 1.], u_angstrom=[4., 0., 0.], width=5))
    values = decode(result)
    assert np.isnan(values[:, [0, 4]]).all()
    np.testing.assert_array_equal(values[:, 1:4], 17.)
    assert result["valid_count"] == 9 and result["missing_count"] == 6
    assert result["min"] == result["max"] == 17.
    assert result["interpolation"]["outside_domain"] == "NaN"
    # A genuinely outside point must remain missing even very near the edge.
    near = planar_section(field(np.ones((3, 3, 3))), **request(origin_angstrom=[-1.e-8, 0., 1.]))
    assert np.isnan(decode(near)[:, 0]).all()


def test_all_missing_section_has_null_extrema_and_binary_nan_only():
    result = planar_section(field(np.ones((3, 3, 3))), **request(origin_angstrom=[20., 0., 1.]))
    assert np.isnan(decode(result)).all()
    assert result["valid_count"] == 0 and result["missing_count"] == 9
    assert result["min"] is None and result["max"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("edge", [0, -1])
def test_exact_skew_grid_boundary_matches_native_slice(axis, edge):
    values = np.arange(4*5*6, dtype=np.float64).reshape(4, 5, 6) + 1.e-8
    axes = np.array([[-.27, .01, .03], [.07, .38, -.09], [.02, -.06, .44]])
    volume = field(values, axes=axes, origin=[-.57, 1.83, .71])
    index = 0 if edge == 0 else values.shape[axis]-1
    native = plane_slice(volume, axis=axis, index=index)
    o, x, _, y = np.array(native["corners_angstrom"])
    sampled = planar_section(volume, origin_angstrom=o, u_angstrom=x-o, v_angstrom=y-o, width=native["width"], height=native["height"])
    assert sampled["missing_count"] == 0
    np.testing.assert_allclose(decode(sampled), decode(native), atol=6.e-13, rtol=2.e-14)


def test_singleton_grid_axis_has_no_invented_thickness():
    volume = field(np.arange(12.).reshape(1, 3, 4))
    section = planar_section(volume, **request(origin_angstrom=[0., 0., 0.], u_angstrom=[0., 2., 0.], v_angstrom=[0., 0., 3.], width=3, height=4))
    np.testing.assert_array_equal(decode(section), volume.values[0].T)
    outside = planar_section(volume, **request(origin_angstrom=[1.e-7, 0., 0.], u_angstrom=[0., 2., 0.], v_angstrom=[0., 0., 3.], width=3, height=4))
    assert outside["valid_count"] == 0


@pytest.mark.parametrize("changes", [
    {"width":1}, {"height":513}, {"width":100000000}, {"width":True}, {"height":2.5},
    {"origin_angstrom":[0., 0.]}, {"origin_angstrom":[0., 0., float("nan")]},
    {"u_angstrom":[1., 0., float("inf")]}, {"u_angstrom":[0., 0., 0.]},
    {"u_angstrom":[0., 4., 0.]}, {"u_angstrom":[1.e-14, 4., 0.]},
    {"v_angstrom":np.array([0., 1.+1.j, 0.])},
    {"origin_angstrom":[1.e308, 0., 0.], "u_angstrom":[1.e308, 0., 0.]},
])
def test_section_rejects_invalid_or_unbounded_request_before_sampling(changes, monkeypatch):
    import scipy.ndimage
    monkeypatch.setattr(scipy.ndimage, "map_coordinates", lambda *args, **kwargs: pytest.fail("invalid section was sampled"))
    with pytest.raises(VolumeError):
        planar_section(field(np.ones((3, 3, 3))), **request(**changes))


def test_maximum_bounded_section_is_supported_and_preserves_small_signal():
    volume = field(np.full((3, 3, 3), 1.e-12))
    result = planar_section(volume, **request(width=512, height=512))
    assert result["valid_count"] == 512**2 and result["missing_count"] == 0
    np.testing.assert_allclose(decode(result), 1.e-12, atol=0, rtol=3.e-16)


def test_section_api_matches_sampling_and_reports_errors_without_changing_native_slice():
    app = FastAPI()
    store = install_volume_routes(app)
    volume = field(np.fromfunction(lambda i,j,k: 1+i+2*j+3*k, (3, 3, 3)))
    store.add(volume)
    client = TestClient(app)
    url = f"/api/volumes/{volume.id}/section"
    response = client.post(url, json=request())
    assert response.status_code == 200, response.text
    np.testing.assert_array_equal(decode(response.json()), volume.values[:, :, 1].T)
    missing = client.post(url, json=request(origin_angstrom=[10., 0., 1.]))
    assert missing.status_code == 200 and missing.json()["min"] is None
    assert np.isnan(decode(missing.json())).all()
    for changes in ({"width":513}, {"width":True}, {"height":2.5}, {"width":"3"},
                    {"origin_angstrom":[0., 0.]}, {"u_angstrom":[0., 4., 0.]},
                    {"origin_angstrom":[False, 0., 0.]}, {"u_angstrom":["2", 0., 0.]}):
        assert client.post(url, json=request(**changes)).status_code == 422
    for literal in ("NaN", "Infinity"):
        body = json.dumps(request()).replace('"width": 3', f'"width": {literal}')
        assert client.post(url, content=body, headers={"Content-Type":"application/json"}).status_code == 422
    assert client.post("/api/volumes/missing/section", json=request()).status_code == 404
    native = client.post(f"/api/volumes/{volume.id}/slice", json={"axis":2, "index":1})
    assert native.status_code == 200
    assert native.json()["axis"] == 2 and "interpolation" not in native.json()
    np.testing.assert_array_equal(decode(native.json()), volume.values[:, :, 1].T)
