"""Portable checks of indexed density layouts, AO reconstruction and QD guards."""

from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import io
import struct
import unittest
import numpy as np
from orca_parser.binary.density_reader import read_container, read_index, checked_matrix
from orca_parser.binary.read_densities import main, ActiveSpace
from orca_parser.binary.qd_density import populations, QD


class DensityProfiles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name) / "job.densities"
        self.info = self.d.with_suffix(".densitiesinfo")

    def write(self, legacy=False, closed=False):
        mat = np.array([[0.5, 0.2], [0.2, 0.5]])
        rows = [("scfp", 1, mat), ("P0.tmp", 5, mat)]
        if not closed:
            rows = [("scfp", 1, mat * 2), ("scfr", 2, mat * 0), ("P0.tmp", 5, mat), ("P1.tmp", 6, mat)]
        buf = struct.pack("<I512s", len(rows), b"job")
        data = b""
        for label, code, x in rows:
            buf += struct.pack("<512sq", ("job." + label).encode(), len(data))
            if not legacy:
                buf += struct.pack("<q", -1)
            buf += struct.pack("<iiiB12i72x", 2, 2, 8, 0, 1, code, 1, 3, 1, 1, -1, -1, -1, -1, 1, 0)
            data += x.astype("<f8").tobytes()
        self.info.write_bytes(buf)
        self.d.write_bytes(data)

    def test_legacy_and_current(self):
        for old in (True, False):
            self.write(old)
            b = read_container(self.d)
            self.assertEqual(b["job.scfr"].offset, 32)
            with self.assertRaises(ValueError):
                read_index(self.d)
            self.assertEqual(checked_matrix(b["job.scfp"])[0, 0], 1.0)
            self.assertEqual(b["job.P1.tmp"].channel, "P1")

    def test_no_invented_spin(self):
        self.write(closed=True)
        self.assertEqual(set(read_container(self.info)), {"job.scfp", "job.P0.tmp"})

    def test_corrupt_scf(self):
        self.write()
        buf = bytearray(self.info.read_bytes())
        struct.pack_into("<i", buf, 516 + 541 + 4, 2)
        self.info.write_bytes(buf)
        with self.assertRaises(ValueError):
            read_container(self.d)

    def test_nonfinite_matrix(self):
        self.write()
        buf = bytearray(self.d.read_bytes())
        struct.pack_into("<d", buf, 0, float("nan"))
        self.d.write_bytes(buf)
        with self.assertRaises(ValueError):
            checked_matrix(read_container(self.d)["job.scfp"])

    def test_cli_matrix(self):
        self.write()
        dest = self.d.with_suffix(".npz")
        with (
            patch("sys.argv", ["read_densities.py", str(self.d), "matrix", str(dest), "--name", "scfp"]),
            redirect_stdout(io.StringIO()),
        ):
            main()
            with self.assertRaises(FileExistsError):
                main()
        with np.load(dest, allow_pickle=False) as x:
            self.assertEqual(x["name"], "job.scfp")
            self.assertEqual(x["matrix"].shape, (2, 2))

    def test_projection(self):
        g = SimpleNamespace(C=np.eye(4)[None, :, :], n=4, occ=np.array([[2, 1, 1, 0]]))
        p = np.diag([2.0, 1.8, 0.2, 0])
        r = np.diag([0.0, 0.15, -0.15, 0])
        space = ActiveSpace(g, np.eye(4), 1, 2)
        report = space.project(p, r)
        np.testing.assert_allclose(report["nocc"], [1.8, 0.2])
        self.assertEqual(report["natural_coefficients"].shape, (4, 2))
        with self.assertRaises(ValueError):
            ActiveSpace(g, np.eye(4), 1, 1).project(p, r)
        r[3, 3] = 1.0e-3
        with self.assertRaises(ValueError):
            space.project(p, r)

    def test_labels(self):
        p = self.d.with_suffix(".out")
        text = (
            "State-specific QD-NEVPT2 population analysis\nBLOCK 0 (Multiplicity 2):\nRoot 0:\n"
            "MULLIKEN ATOMIC CHARGES AND SPIN DENSITIES\n----\n 0 C : -0.000000 1.000000\n"
            "Sum of atomic charges : 0.0\n"
        )
        p.write_text(text)
        self.assertEqual(populations(p, 1, 1)[2, 0][0, 1], 1.0)
        p.write_text(text.replace("Root 0:", "unknown"))
        with self.assertRaises(ValueError):
            populations(p, 1, 1)
        p.write_text(text + text)
        with self.assertRaises(ValueError):
            populations(p, 1, 1)

    def test_unindexed_guard(self):
        self.write()
        with self.assertRaises(ValueError):
            QD(self.d)
        self.info.unlink()
        with self.assertRaises(FileNotFoundError):
            read_container(self.d)

    def test_qd_check_rejects_wrong_spin_even_when_trace_matches(self):
        q = QD.__new__(QD)
        q.indices = np.arange(2)
        q.index = {(2, 0): (0, "test.natorbs", np.array([1.0, 0.0]))}
        q.S = q.Ca = np.eye(2)
        q.A = np.diag([1.0, 0.0])[None, :, :]
        q.R = np.diag([0.0, 1.0])[None, :, :]
        q.core = np.zeros((2, 2))
        q.N = 1
        q.g = SimpleNamespace(Z=np.array([1.0, 1.0]), n=2)
        q.starts = np.array([0, 1])
        q.mull = {(2, 0): np.array([[0.0, 1.0], [1.0, 0.0]])}
        q.active_offset = q.spin_offset = 0
        q.nocc = np.array([[1.0, 0.0]])
        with self.assertRaises(ValueError):
            q.state(2, 0)
        q.R = q.A
        self.assertEqual(q.state(2, 0)[0]["max_spin_error"], 0.0)


if __name__ == "__main__":
    unittest.main()
