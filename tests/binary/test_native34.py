"""Cross-check optimized kernels on all lane positions, tails and unaligned buffers."""

from concurrent.futures import ThreadPoolExecutor
import unittest
import numpy as np
from orca_parser.binary import orca_kernels as kernels
from orca_parser.binary.gbw import check_finite
from orca_parser.binary.density_reader import checked_matrix


class _Source:
    name = "test"

    def __init__(self, x):
        self.array = x

    def matrix(self):
        return self.array


class NativeBoundaryTests(unittest.TestCase):
    def test_finite_every_lane(self):
        for count in (3, 4, 15, 16, 17, 35, 64):
            c = np.ndarray((1, 1, count), dtype="<f8", buffer=bytearray(1 + 8 * count), offset=1)
            c.fill(np.finfo(float).max)
            check_finite(c)
            for i in range(count):
                c[0, 0, i] = [np.inf, -np.inf, np.nan][i % 3]
                with self.assertRaises(ValueError):
                    check_finite(c)
                c[0, 0, i] = 0

    def test_symmetry_every_lane(self):
        for n in (4, 7, 8, 35):
            a = np.ndarray((n, n), dtype="<f8", buffer=bytearray(8 * n * n + 3), offset=3)
            block = _Source(a)
            checked_matrix(block)
            for i in range(n):
                for j in range(n):
                    a[i, j] = np.nan if i == j else (np.inf, -2.0e-8, np.nan)[(i + j) % 3]
                    with self.assertRaises(ValueError):
                        checked_matrix(block)
                    a[i, j] = 0

    def test_signed_boundaries(self):
        for n in (4, 33, 64, 127, 534):
            a = np.eye(n)
            for i, j in ((0, 1), (n - 1, n - 2), (1, n - 1)):
                for sign in (-1.0, 1.0):
                    a[i, j] = sign * 1.0e-8
                    checked_matrix(_Source(a.T))
                    if kernels.ENGINE == "native":
                        self.assertFalse(kernels.symmetry_scan(a, strict=True))
                    a[i, j] = 0
                a[i, j] = a[j, i] = np.finfo(float).max
                checked_matrix(_Source(a))
                a[i, j] *= -1.0
                with self.assertRaises(ValueError):
                    checked_matrix(_Source(a))
                a[i, j] = a[j, i] = 0

    def test_independent_threads(self):
        def one(i):
            with np.errstate(over="ignore", invalid="ignore"):
                rng = np.random.default_rng(32 + i)
                n = 29 + i
                sample = rng.standard_normal((n, n))
                a = sample + sample.T
                if i % 2:
                    a[-3, 1] = np.nan
                try:
                    checked_matrix(_Source(a))
                except ValueError:
                    return i % 2 == 1
                return i % 2 == 0

        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertTrue(all(pool.map(one, range(50))))
