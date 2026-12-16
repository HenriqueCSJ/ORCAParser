"""State-local array ownership and exact reconstruction checks."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from orca_parser.binary import read_densities as rd
from orca_parser.binary.qd_density import QD


def tiny(n):
    g = SimpleNamespace(n=n, C=np.eye(n)[None, :, :], occ=np.array([2.0, 1.0, 1.0]))
    return rd.ActiveSpace(g, np.eye(n), 1, 2)


def matrices(n, delta=0.0):
    p, r = np.zeros((2, n, n))
    p[0, 0], p[1, 1], p[2, 2] = 2.0, 1.25, 0.75
    r[1, 1], r[2, 2] = 0.25, 0.75
    p[-1, -1] = delta
    r[0, 0] = 2 * delta
    return p, r


class StateBuffers(unittest.TestCase):
    def test_projection_keeps_both_residuals(self):
        for n in (5, 9, 5):
            space = tiny(n)
            p, r = matrices(n, 1.0e-8)
            x, y = p.copy(), r.copy()
            first = space.project(p, r)
            self.assertEqual(first["max_ao_residual"], 2.0e-8)
            self.assertTrue(np.array_equal(p, x) and np.array_equal(r, y))
            for bad in (p, r):
                keep = bad[-1, -1]
                bad[-1, -1] = 1.0e-6
                with self.assertRaisesRegex(ValueError, "reproduce"):
                    space.project(p, r)
                bad[-1, -1] = keep
            self.assertTrue(np.array_equal(first["active_density"], x[1:3, 1:3]))
            self.assertTrue(np.array_equal(first["active_spin"], y[1:3, 1:3]))

    def test_scratch_not_shared_across_threads(self):
        space = tiny(9)
        barrier = Barrier(4)
        mm = np.matmul

        def concurrent_mm(a, b, out):
            barrier.wait(timeout=10)
            return mm(a, b, out=out)

        def job(i):
            p, r = matrices(9, (i + 1) * 1.0e-8)
            val = space.project(p, r)
            return val["max_ao_residual"], rd._ao_scratch.work

        with patch.object(rd.np, "matmul", concurrent_mm), ThreadPoolExecutor(4) as pool:
            result = list(pool.map(job, range(4)))
        self.assertEqual(len({id(work) for _, work in result}), 4)
        for i, (residual, _) in enumerate(result):
            self.assertEqual(residual, 2 * (i + 1) * 1.0e-8)

    def test_cache_limit_and_reentry(self):
        space = tiny(5)
        p, r = matrices(5, 1.0e-8)
        space.project(p, r)
        first = rd._ao_scratch.work
        mm = np.matmul
        nested = []

        def call(a, b, out):
            if not nested:
                nested.append(True)
                space.project(p, r)
                self.assertIsNot(out, rd._ao_scratch.work)
            return mm(a, b, out=out)

        with patch.object(rd.np, "matmul", call):
            space.project(p, r)
        self.assertIs(rd._ao_scratch.work, first)
        with patch.object(rd, "_MAX_SCRATCH_BYTES", 1):
            space.project(p, r)
        self.assertFalse(hasattr(rd._ao_scratch, "work"))

    def test_qd_result_owns_charge_matrix(self):
        bundle = QD.__new__(QD)
        bundle.indices = np.arange(2)
        bundle.index = {(1, 0): (0, "state.natorbs", np.array([1.0, 1.0]))}
        bundle.core = np.zeros((2, 2))
        bundle.S = bundle.Ca = np.eye(2)
        bundle.A = np.eye(2)[None, :, :]
        bundle.nocc = np.array([[1.0, 1.0]])
        bundle.R = np.zeros_like(bundle.A)
        bundle.g = SimpleNamespace(Z=np.array([1, 1]), n=2)
        bundle.starts = np.array([0, 1])
        bundle.mull = {(1, 0): np.zeros((2, 2))}
        bundle.active_offset = bundle.spin_offset = 0
        bundle.N = 2
        first = bundle.state(1, 0)[1]["p"]
        second = bundle.state(1, 0)[1]["p"]
        first[:] = 0.0
        self.assertTrue(np.array_equal(second, np.eye(2)))
        self.assertFalse(bundle.core.any())
