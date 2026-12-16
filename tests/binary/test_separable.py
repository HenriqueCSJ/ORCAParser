"""Regression tests independent of ORCA, its archive or the benchmark machine."""

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import numpy as np

from orca_parser.binary import fields
from orca_parser.binary.gbw import Shell
from orca_parser.binary.harmonics import solid
from orca_parser.binary.separable import cartesian
from .test_gbw import mock
from orca_parser.binary.gbw import read


def system():
    rng = np.random.default_rng(7714)
    xyz = rng.normal(size=(2, 3))
    first = 0
    shells = []
    for atom in range(2):
        for l in range(5):
            shells.append(Shell(atom, l, first, np.array([0.16, 0.82, 3.4]), np.array([0.4, -0.25, 0.57])))
            first += 2 * l + 1
    c = rng.normal(size=(2, first, first))
    c[:, :, 8] = 0.0
    return SimpleNamespace(xyz=xyz, shells=shells, C=c, n=first)


class TestSeparable(unittest.TestCase):
    def test_harmonics(self):
        x, y, z = np.random.default_rng(1).normal(size=(3, 80))
        for (powers, t), s in zip(cartesian(), solid(x, y, z), strict=True):
            m = np.stack([x**a * y**b * z**c for a, b, c in powers], axis=1)
            np.testing.assert_allclose(m @ t, np.array(s).T, rtol=1e-12, atol=1e-12)

    def test_rectangular_two_channels(self):
        g = system()
        axes = [np.linspace(-1.4, 2.3, n) for n in (9, 7, 13)]
        X = np.meshgrid(*axes, indexing="ij")
        ao = []
        for sh in g.shells:
            d = [coord - center for coord, center in zip(X, g.xyz[sh.atom])]
            r2 = sum(x * x for x in d)
            radial = sh.scale * sum(c * np.exp(-a * r2) for a, c in zip(sh.exp, sh.coef))
            ao.extend(radial * value for value in solid(*d)[sh.l])
        direct = np.stack(ao, axis=-1)
        for channel in (0, 1):
            for ids in ([25, 8, 19, 0, 14], [1], [8]):
                v = fields.orbital_grids(g, ids, axes, channel)
                self.assertEqual(v.dtype, np.float64)
                np.testing.assert_allclose(v, direct @ g.C[channel][:, ids], rtol=2e-12, atol=2e-13)

    def test_nonuniform_invalid_axes(self):
        g = system()
        for ax in [([1.0], [2.0], [np.nan]), ([1.0], [], [1.0]), ([1.0], [2.0])]:
            with self.assertRaises(ValueError):
                fields.orbital_grids(g, [0], ax)

    def test_cube_layout(self):
        with TemporaryDirectory() as directory:
            p = Path(directory) / "test.gbw"
            p.write_bytes(mock())
            g = read(p)
            for dtype in ("f4", "f8"):
                for n in (5, 6, 7, 12, 13):
                    shape = (3, 4, n)
                    axes = [np.arange(k) for k in shape]
                    data = np.random.default_rng(n).normal(size=(*shape, 2)).astype(dtype)[:, :, :, 1]
                    f = p.with_suffix(f".{dtype}_{n}.cube")
                    fields.cube(f, g, axes, data, "z fastest")
                    expected = "".join(
                        f"{x: .7E}" + ("\n" if j % 6 == 0 or j == n else " ")
                        for row in data.reshape(-1, n)
                        for j, x in enumerate(row, 1)
                    )
                    self.assertEqual(
                        b"".join(f.read_bytes().splitlines(keepends=True)[7:]), expected.encode()
                    )

    def test_stream_roundtrip(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            p = folder / "test.gbw"
            p.write_bytes(mock())
            g = read(p)
            axes = fields.axes_for(g, 0.2, 2.0)
            normal = fields.sample(g, [0], axes)
            values = normal["mo"][..., 0]
            fields.cube(folder / "old.cube", g, axes, values, "MO 0 channel 0, signed amplitude")
            summary = fields.stream_cubes(g, [0], axes, folder / "stream")
            self.assertEqual(
                (folder / "old.cube").read_bytes(), (folder / "stream" / "mo_0_ch0.cube").read_bytes()
            )
            self.assertAlmostEqual(summary["norm2"][0], float((values.astype(float) ** 2).sum() * 0.2**3))
            with self.assertRaises(FileExistsError):
                fields.stream_cubes(g, [0], axes, folder / "stream")
            with self.assertRaises(ValueError):
                fields.stream_cubes(g, [0], axes, folder / "none", spin_only=True)
            self.assertFalse((folder / "none").exists())

    def test_spin_stream(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            p = folder / "test.gbw"
            p.write_bytes(mock())
            g = read(p)
            axes = fields.axes_for(g, 0.2, 2.0)
            spin = fields.orbital_grids(g, [0], axes)[..., 0] ** 2
            fields.cube(folder / "ref.cube", g, axes, spin.astype("f4"), "Spin alpha-beta, mult 2, root 0")
            with patch.object(fields, "spin_weights", return_value=(1.0, 0.0, np.eye(1))):
                summary = fields.stream_cubes(g, [0], axes, folder / "exp", 2, 0, spin_only=True)
            self.assertAlmostEqual(summary["grid_spin"], summary["norm2"][0], places=6)
            self.assertEqual(
                (folder / "ref.cube").read_bytes(), (folder / "exp" / "spin_m2_r0.cube").read_bytes()
            )
            self.assertEqual(len(list((folder / "exp").iterdir())), 1)

    def test_validate_state_first(self):
        g = system()
        with patch.object(fields, "slabs", side_effect=AssertionError("premature work")):
            with self.assertRaisesRegex(ValueError, "common spatial"):
                fields.sample(g, [0], np.ones((3, 5)), 3, 0)


if __name__ == "__main__":
    unittest.main()
