"""Portable synthetic regression tests for both accepted layouts and negative cases."""

from pathlib import Path
import unittest, tempfile, struct
import numpy as np
from orca_parser.binary.gbw import read
from orca_parser.binary.fields import axes_for, orbital_grids, cube


def mock(old=False, sets=1):
    a, g, m = 192, 1024, 1152
    b = bytearray(m + (8 if old else 12) + 32 * sets)
    if old:
        struct.pack_into("<5q", b, 0, 40, g, a, m, 0)
    else:
        struct.pack_into("<9q", b, 0, -1, 0, 0, 72, g, a, m, 0, 0)
    struct.pack_into("<6d2i", b, g + 4, 0, 0, 0, 1, 0, 1.008, 1, 0)
    struct.pack_into("<i", b, g, 1)
    struct.pack_into("<8i", b, a, 6, 1, 0, 1, 0, 0, 1, 0)
    struct.pack_into("<d", b, a + 32, 0.45)
    struct.pack_into("<d", b, a + 328, (0.9 / np.pi) ** 0.75)
    struct.pack_into("<2i", b, m, sets, 1)
    for i in range(sets):
        struct.pack_into("<3d2i", b, m + (8 if old else 12) + 32 * i, 1, 1 - i, -0.3 + i, 0, 0)
    return b


class TestGBW(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.p = Path(self.d.name) / "test.gbw"

    def load(self, body):
        self.p.write_bytes(body)
        return read(self.p)

    def test_profile(self):
        for old in (False, True):
            for n in [1, 2]:
                g = self.load(mock(old, n))
                self.assertEqual(g.C.shape, (n, 1, 1))
                self.assertAlmostEqual(g.occ.sum(), 1)
                self.assertAlmostEqual(g.energy[-1, 0], n - 1.3)
                np.testing.assert_allclose(g.overlap(), np.eye(1))

    def test_analytic(self):
        g = self.load(mock())
        axes = axes_for(g, 0.4, 2)
        values = orbital_grids(g, [0], axes)
        r2 = sum(v * v for v in np.meshgrid(*axes, indexing="ij"))
        np.testing.assert_allclose(values[:, :, :, 0], (0.9 / np.pi) ** 0.75 * np.exp(-0.45 * r2), atol=1e-13)
        f = self.p.with_suffix(".cube")
        cube(f, g, axes, values[:, :, :, 0], "1s")
        with self.assertRaises(FileExistsError):
            cube(f, g, axes, values[:, :, :, 0], "1s")

    def test_bad_grid_request(self):
        g = self.load(mock())
        for ids in [[0, 0], [1], [-1], []]:
            with self.assertRaises(ValueError):
                orbital_grids(g, ids, axes_for(g, 0.5, 2))

    def test_inconsistent_header(self):
        for i in [0, 24, 32, 40, 48, 192 + 4, 192 + 16, 192 + 24, 1024, 1152, 1152 + 8]:
            b = mock()
            struct.pack_into("<i", b, i, 999)
            with self.assertRaises(ValueError):
                self.load(b)

    def test_damage(self):
        for b in [mock() + bytes(2), mock()[:-1], b"gbw", mock()[:1120]]:
            with self.assertRaises(ValueError):
                self.load(b)
        b = mock()
        struct.pack_into("<d", b, 192 + 32, float("nan"))
        with self.assertRaises(ValueError):
            self.load(b)


if __name__ == "__main__":
    unittest.main()
