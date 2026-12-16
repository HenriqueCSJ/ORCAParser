"""Portable format, metadata, parent and CLI tests. No ORCA installation."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import struct
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from orca_parser.binary.gbw import read
from orca_parser.binary.fields import sample, axes_for
from orca_parser.binary.orbital_checks import (
    check_output,
    check_parent,
    paired_weights,
    parse_output,
    output_for,
)
from orca_parser.binary.read_gbw import main
from .test_gbw import mock


def two(old=False, weights=(0.8, 0.8)):
    g, a, m = 96, 192, 1500
    b = bytearray(m + (8 if old else 12) + 80)
    if old:
        struct.pack_into("<5q", b, 0, 40, g, a, m, 0)
    else:
        struct.pack_into("<9q", b, 0, -1, 0, 0, 72, g, a, m, 0, 0)
    struct.pack_into("<i6d2i", b, g, 1, 0, 0, 0, 1, 0, 1, 1, 0)
    struct.pack_into("<4i", b, a, 6, 1, 0, 2)
    for i in range(2):
        start = a + 16 + 608 * i
        struct.pack_into("<4id", b, start, 0, i, 1, 0, 0.4 + i)
        struct.pack_into("<d", b, start + 312, 1.0)
    struct.pack_into("<2i", b, m, 1, 2)
    struct.pack_into("<8d4i", b, m + (8 if old else 12), 1.0, 0.0, 0.0, 1.0, *weights, -3.0, -2.0, 1, 2, 3, 4)
    return b


NTO = """NATURAL TRANSITION ORBITALS FOR STATE 1
Natural Transition Orbitals were saved in demo.s1.nto
 3.421 eV
  0a -> 1a : n= 0.80000000
"""


class Derivatives(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "demo.out"
        self.out.write_text(NTO)

    def write(self, ext="s1.nto", data=None):
        p = self.root / ("demo." + ext)
        p.write_bytes(two() if data is None else data)
        return p

    def cli(self, *args):
        data = StringIO()
        with patch("sys.argv", ["read_gbw.py", *map(str, args)]), redirect_stdout(data):
            main()
        return json.loads(data.getvalue()) if data.getvalue() else None

    def test_reverse_layout(self):
        for old in (False, True):
            g = read(self.write("QRO", two(old)))
            self.assertEqual(g.layout, "geometry-basis-MO")
            self.assertEqual(g.kind, "qro")
            self.assertEqual(g.meta[0, 1, 1], 4)
            self.assertEqual(g.energy[0, 0], -3)

    def test_wrong_boundary(self):
        for pos, val in ((32, 192), (40, 120), (48, 1200), (32, 1498)):
            b = two()
            struct.pack_into("<q", b, pos, val)
            with self.assertRaises(ValueError):
                read(self.write(data=b))
        b = mock()
        struct.pack_into("<q", b, 32, 400)
        b[400:460] = b[1024:1084]
        with self.assertRaises(ValueError):
            read(self.write(data=b))

    def test_declared_extension(self):
        b = two()
        struct.pack_into("<q", b, 64, len(b))
        self.assertEqual(read(self.write("gbw", b + bytes(100))).trailing_bytes, 100)
        for d in (b + bytes(5), two() + bytes(100)):
            with self.assertRaises(ValueError):
                read(self.write("gbw", d))
        struct.pack_into("<q", b, 64, len(b) - 1)
        with self.assertRaises(ValueError):
            read(self.write("gbw", b + bytes(100)))

    def test_compound_suffix(self):
        g = read(self.write("loc.gbw"))
        self.assertEqual(g.kind, "loc")
        self.assertEqual(g.vector_names, ("raw_vector1", "raw_vector2"))
        with self.assertRaises(ValueError):
            g.require_state_source()

    def test_safe_defaults(self):
        p = self.write("mystery")
        g = read(p, mapped=True)
        self.assertFalse(g.C.flags.writeable)
        self.assertEqual(g.vector_names, ("raw_vector1", "raw_vector2"))
        self.assertEqual(read(p, kind="uno").vector_names, ("occupations", "raw_vector2"))
        with self.assertRaises(ValueError):
            g.require_state_source()
        with self.assertRaises(ValueError):
            read(self.write("loc")).require_state_source()

    def test_ghost(self):
        b = two()
        struct.pack_into("<d", b, 96 + 4 + 24, 0.0)
        p = self.write("gbw", b)
        with self.assertRaises(ValueError):
            read(p)
        g = read(p, allow_ghosts=True)
        self.assertTrue(g.ghosts[0])
        with self.assertRaises(ValueError):
            g.require_state_source()

    def test_fast_mode(self):
        b = two()
        struct.pack_into("<d", b, 1512, float("nan"))
        p = self.write(data=b)
        with self.assertRaises(ValueError):
            read(p)
        g = read(p, mapped=True, check=False)
        self.assertFalse(g.checked)
        with self.assertRaises(ValueError):
            g.columns([0])
        self.assertEqual(g.columns([1]).shape, (2, 1))

    def test_signed_spin_vector(self):
        p = self.write("unso", two(weights=(-0.8, 0.8)))
        self.assertEqual(read(p).vector_names[0], "spin_weights")
        with self.assertRaises(ValueError):
            read(p, kind="gbw")

    def test_pairs(self):
        g = read(self.write())
        self.assertEqual(output_for(g.source), self.out)
        self.assertEqual(check_output(g)["pairs"][0]["hole"], 0)
        self.assertEqual(paired_weights(g, 1)["pairs"][0]["particle"], 1)
        with self.assertRaises(ValueError):
            g.overlap()
        with self.assertRaises(ValueError):
            paired_weights(g, 0)
        with self.assertRaises(ValueError):
            paired_weights(g, 1, threshold=1.0)
        shifted = read(self.write(data=two(weights=(0.75, 0.8))))
        self.assertFalse(check_output(shifted)["ok"])
        with self.assertRaises(ValueError):
            paired_weights(shifted, 1)

    def test_duplicate_state_and_name(self):
        for bad in (NTO + NTO, NTO.replace("STATE 1", "STATE 2")):
            self.out.write_text(bad)
            with self.assertRaises(ValueError):
                parse_output(self.out, "nto")

    def test_zero_columns(self):
        b = two()
        struct.pack_into("<d", b, 1512, 0.0)
        g = read(self.write(data=b))
        with self.assertRaises(ValueError):
            check_output(g)
        with self.assertRaises(ValueError):
            sample(g, [0], axes_for(g, 0.4, 1))
        with self.assertRaises(ValueError):
            check_parent(g, read(self.write("gbw")))
        h = sample(g, [1], axes_for(g, 0.4, 1))
        self.assertIn("nto_weights", h)
        self.assertNotIn("occupations", h)

    def test_parent(self):
        m = read(self.write("gbw"))
        g = read(self.write())
        self.assertTrue(check_parent(g, m)["ok"])
        b = two()
        struct.pack_into("<d", b, 100, 2.0)
        with self.assertRaises(ValueError):
            check_parent(read(self.write(data=b)), m)
        b = two()
        struct.pack_into("<d", b, 224, 2.0)
        with self.assertRaises(ValueError):
            check_parent(read(self.write(data=b)), m)

    def test_density_consistency(self):
        g = read(self.write("gbw", mock(sets=2)))
        for k in ("uno", "unso"):
            t = read(self.write(k, mock()))
            self.assertEqual(check_parent(t, g)["max_density_error"], 0)
            t.occ[0, 0] = 0
            self.assertFalse(check_parent(t, g)["ok"])

    def test_qro(self):
        p = self.write("qro", two(weights=(2, 0)))
        body = (
            "Quasi-Restricted Orbitals were saved in demo.qro\n"
            "Orbital Energies of Quasi-Restricted MO's\n"
            " 0( 2) :  -3.000000 a.u.\n 1( 0) :  -2.000000 a.u.\n"
        )
        self.out.write_text(body)
        self.assertTrue(check_output(read(p))["ok"])
        self.out.write_text(body.replace(" 1(", " 2("))
        with self.assertRaises(ValueError):
            check_output(read(p))

    def test_raw_and_printed(self):
        p = self.write("mult.2.iroot.0.QD-NEVPT2.natorbs")
        self.out.write_text(
            " Active 0 - 1 ( 2 orbitals)\nBLOCK 0 (Multiplicity 2)\n"
            " Root 0:\n N(occ) = 0.80000 0.20000\n ---> stored as " + p.name + "\n"
        )
        g = read(p)
        report = check_output(g)
        self.assertEqual(report["mismatched_indices"], [1])
        target = self.root / "test.npz"
        with self.assertRaises(SystemExit) as err:
            self.cli(p, "extract", target, "--out", self.out)
        self.assertEqual(err.exception.code, 2)
        with np.load(target, allow_pickle=False) as v:
            self.assertEqual(v["raw_vector1"][0, 1], 0.8)
            self.assertEqual(v["printed_Nocc"][1], 0.2)
            self.assertFalse(v["occupations_match"])
            self.assertNotIn("occupations", v)

    def test_export_pair(self):
        p = self.write()
        target = self.root / "pair.npz"
        self.cli(p, "extract", target, "--pair", 1)
        with np.load(target, allow_pickle=False) as v:
            self.assertEqual(v["C"].shape, (1, 2, 2))
            self.assertEqual(v["mo_indices"].tolist(), [0, 1])
            self.assertEqual(v["particle_index"], 1)
            self.assertEqual(v["printed_nto_weight"], 0.8)
            self.assertNotIn("energies_Eh", v)
        with self.assertRaises(FileExistsError):
            self.cli(p, "extract", target, "--pair", 1)
        with self.assertRaises(ValueError):
            self.cli(p, "extract", target, "--pair", 0)

    def test_selection(self):
        p = self.write("gbw", mock(sets=2))
        dest = self.root / "beta.npz"
        self.cli(p, "extract", dest, "--mo", "0", "--channel", 1)
        with np.load(dest, allow_pickle=False) as v:
            self.assertEqual(v["channels"].tolist(), [1])
            self.assertEqual(v["occupations"][0, 0], 0)
            self.assertEqual(v["raw_metadata"].shape, (1, 2, 1))
        self.assertFalse(self.cli(p, "info", "--fast")["full_coefficient_scan"])


if __name__ == "__main__":
    unittest.main()
