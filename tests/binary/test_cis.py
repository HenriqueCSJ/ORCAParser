"""Synthetic restricted TDA examples with asymmetric dimensions and signed amplitudes."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from orca_parser.binary.cis_reader import inspect_cis, read_cis
from orca_parser.binary.orca_io import ChangedInput


def sample():
    data = bytearray(struct.pack("<9i", 2, 3, 4, 5, 7, -1, -1, -1, -1))
    for k, coeff in enumerate(((0, 0.6, 0, 0, 0, -0.8), (0, 0, 1, 0, 0, 0))):
        data.extend(struct.pack("<6id8s6d", 6, 0, 1, 0, k, 0, 0.24 - 0.02 * k, b"\xff" * 8, *coeff))
    return data


TEXT = """TD-DFT/TDA EXCITED STATES (SINGLETS)
the weight of the individual excitations are printed if larger than 1.0e-02
STATE  1:  E=   0.240000 au      6.530 eV  Mult 1
     3a ->   6a  :     0.360000 (c=  0.60000000)
     4a ->   7a  :     0.640000 (c= -0.80000000)
STATE  2:  E=   0.220000 au      5.986 eV  Mult 1
     3a ->   7a  :     1.000000 (c=  1.00000000)

Storing amplitudes in GBW file ...
"""


class CisTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name) / "job.cis"
        self.ref = self.p.with_suffix(".out")
        self.target = self.p.with_suffix(".npz")
        self.p.write_bytes(sample())
        self.ref.write_text(TEXT, encoding="ascii")

    def test_state_and_order(self):
        idx = read_cis(self.p)
        self.assertEqual(idx.shape, (2, 3))
        self.assertEqual(idx.states[1].number, 2)
        vector = idx.state(1)
        self.assertEqual(vector[1, 2], -0.8)
        self.assertFalse(vector.flags.writeable)
        with self.assertRaises(ValueError):
            idx.state(0)
        with self.assertRaises(ValueError):
            idx.state(2, mult=3)
        full = inspect_cis(self.p)
        self.assertTrue(full["full_coefficient_scan"])
        self.assertEqual(full["states"][0]["dominant_virtual"], 7)

    def test_concurrent_reads_and_stale_index(self):
        idx = read_cis(self.p)
        with ThreadPoolExecutor(max_workers=4) as pool:
            answers = list(pool.map(idx.state, [1, 2] * 10))
        self.assertEqual([x[0, 2] for x in answers], [0, 1] * 10)
        self.p.write_bytes(b"replaced")
        with self.assertRaises(ChangedInput):
            idx.state(1)

    def test_malformed_binary(self):
        for offset, value in (
            (0, -1),
            (4, 4),
            (12, 4),
            (20, 3),
            (36, 5),
            (40, 2),
            (44, 3),
            (140, 0),
            (52, 1),
        ):
            obj = sample()
            struct.pack_into("<i", obj, offset, value)
            self.p.write_bytes(obj)
            with self.subTest(offset=offset), self.assertRaises(ValueError):
                read_cis(self.p)
        for data in (sample()[:24], sample()[:-1], sample() + b"extra"):
            self.p.write_bytes(data)
            with self.assertRaises(ValueError):
                read_cis(self.p)

    def test_invalid_energy_and_vector(self):
        for offset, value in ((60, float("nan")), (76, float("inf")), (84, 0), (76, 0.4)):
            obj = sample()
            struct.pack_into("<d", obj, offset, value)
            self.p.write_bytes(obj)
            if offset != 60:
                result = inspect_cis(self.p, check=False)
                self.assertFalse(result["full_coefficient_scan"])
            with self.assertRaises(ValueError):
                inspect_cis(self.p, state=1, export=self.target)
            self.assertFalse(self.target.exists())

    def test_final_reference_and_export(self):
        self.ref.write_text(TEXT.replace("0.240000", "0.140000") + TEXT, encoding="ascii")
        report = inspect_cis(self.p, reference=self.ref)
        self.assertEqual(report["states"][0]["comparison"]["printed_pairs"], 2)
        summary = inspect_cis(self.p, state=1, reference=self.ref, export=self.target)
        self.assertFalse(summary["full_coefficient_scan"])
        with np.load(self.target, allow_pickle=False) as f:
            self.assertTrue(np.array_equal(f["coefficients"], read_cis(self.p).state(1)))
            self.assertEqual(f["occupied"].tolist(), [3, 4])
        with self.assertRaises(FileExistsError):
            inspect_cis(self.p, state=2, export=self.target)
        with self.assertRaises(ValueError):
            inspect_cis(self.p, export=self.target)
        with self.assertRaises(ValueError):
            inspect_cis(self.p, check=False, reference=self.ref)

    def test_reference_mismatch(self):
        for old, new in (
            ("-0.80000000", "0.80000000"),
            ("0.240000", "0.250000"),
            ("0.640000", "0.340000"),
            ("4a ->", "1a ->"),
            ("3a ->", "3b ->"),
            ("STATE  2:", "STATE  3:"),
            ("0.360000 (c=  0.60000000)", "?"),
        ):
            self.ref.write_text(TEXT.replace(old, new), encoding="ascii")
            with self.subTest(old=old), self.assertRaises(ValueError):
                inspect_cis(self.p, state=1, reference=self.ref, export=self.target)
            self.assertFalse(self.target.exists())
        self.ref.write_text("\n".join(s for s in TEXT.splitlines() if "4a ->" not in s), encoding="ascii")
        with self.assertRaises(ValueError):
            inspect_cis(self.p, reference=self.ref)


if __name__ == "__main__":
    unittest.main()
