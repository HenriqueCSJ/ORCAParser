"""Small format checks independent of the calculation archive."""

from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import unittest

import numpy as np
from orca_parser.binary.density_reader import metric_from_coefficients, read_index


class ReaderTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.gbw = Path(work.name) / "sample.gbw"
        self.info = self.gbw.with_suffix(".densitiesinfo")
        self.data = self.gbw.with_suffix(".densities")
        buf = bytearray(516 + 4 * 661)
        struct.pack_into("<I", buf, 0, 4)
        buf[4:10] = b"sample"
        names = ("sample.scfp", "Tdens-CAS.mult.3.root.0.p", "Tdens-CAS.mult.3.root.0.r", "sample.scfr")
        for i, name in enumerate(names):
            at = 516 + i * 661
            buf[at : at + len(name)] = name.encode()
            buf[at + len(name) + 1 : at + 512] = b"\xff" * (511 - len(name))
            struct.pack_into("<qqiii", buf, at + 512, i * 32, -1, 2, 2, 8)
            flags = (2, 0, 0, -1, -1, 3, 0) if name.startswith("Tdens") else (4, -1, -1, -1, -1, -1, -1)
            struct.pack_into(
                "<12i", buf, at + 541, flags[0], 1 if name.endswith("p") else 2, 1, 2, 1, 1, *flags[1:]
            )
        self.info.write_bytes(buf)
        self.data.write_bytes(np.arange(16, dtype="<f8").tobytes())

    def test_map(self):
        for path in (self.gbw, self.info, self.data):
            b = read_index(path)["Tdens-CAS.mult.3.root.0.r"]
            self.assertEqual((b.offset, b.mult, b.root, b.channel), (64, 3, 0, "r"))
            mat = b.matrix()
            self.assertFalse(mat.flags.writeable)
            self.assertEqual(mat[1, 1], 11)
            self.assertEqual(b.trace(np.eye(2)), 19.0)
            del mat

    def test_short_file(self):
        self.data.write_bytes(self.data.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            read_index(self.gbw)

    def test_broken_header(self):
        self.info.write_bytes(self.info.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            read_index(self.gbw)

    def test_spoof_root(self):
        meta = bytearray(self.info.read_bytes())
        struct.pack_into("<i", meta, 516 + 661 + 541 + 24, 99)
        self.info.write_bytes(meta)
        with self.assertRaises(ValueError):
            read_index(self.gbw)

    def test_overlap_blocks(self):
        meta = bytearray(self.info.read_bytes())
        struct.pack_into("<q", meta, 516 + 661 + 512, 0)
        self.info.write_bytes(meta)
        with self.assertRaises(ValueError):
            read_index(self.gbw)

    def test_metric(self):
        c = np.array([[1.0, -0.75], [0.0, 1.25]])
        np.testing.assert_allclose(metric_from_coefficients(c), [[1, 0.6], [0.6, 1]])
        with self.assertRaises(ValueError):
            metric_from_coefficients(c.T)
        with self.assertRaises(ValueError):
            metric_from_coefficients(c[:, :1])


if __name__ == "__main__":
    unittest.main()
