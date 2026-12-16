"""Small synthetic ORCA companions. No external engine or reference data."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from orca_parser.binary.companion_reader import read, supports, summary


_HESS = """$orca_hessian_file
$hessian
3
0 1
0 1 2
1 2 5
2 3 4
2
0 3
1 4
2 6
$vibrational_frequencies
3
0 -1.5
1 0
2 2.9
$atoms
1
H 1.008 0 1 2
$end
"""
_PROP = """*************************************************
******************* ORCA 6.1.1 ******************
*************************************************
$Geometry
 &GeometryIndex 1
 &NAtoms [&Type "Integer"] 1
 &CartesianCoordinates [&Type "Coordinates", &Dim(1,4), &Units "Bohr"]
 C(1) 1.1 2 3
$End
$Single_Point_Data
 &GeometryIndex 1
 &FinalEnergy [&Type "Double"] -37.3 "Final energy"
 &Converged [&Type "Boolean"] true
$End
$Hessian
 &GeometryIndex 1
 &HESSIAN [&Type "ArrayOfDoubles", &Dim (3,3)] "The Hessian"
0 1 2

0 1 2 3
1 2 5 4
2 3 4 6
$End
"""
_ENG = """#
# Number of atoms
1
# The current total energy in Eh
-37.3
# The current gradient in Eh/bohr
1
-0.1
2
# The atomic numbers and current coordinates in Bohr
6 0.0 1.0 2.0
"""


def _opt():
    b = struct.pack("<3d7i2q", 0.1, -1e-9, 1000, 1, 0, 0, 1, 0, 0, 0, 1, 6)
    b += struct.pack("<6d", 1, 2, 3, 4, 5, 6)
    b += struct.pack("<14i", 0, 0, 0, 0, -1, -1, 0, 0, 1, 0, 0, 0, 0, 1)
    b += struct.pack("<qqd", 0, 1, -37.3)
    b += struct.pack("<qq6d", 1, 6, 1, 0.1, 0.2, -1, -0.1, -0.2)
    b += struct.pack("<qqd", 1, 1, 2) + struct.pack("<qqd", 1, 1, 0.1)
    return b + bytes(16)


class CompanionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def src(self, ext, body):
        path = self.root / ("case" + ext)
        path.write_bytes(body if isinstance(body, bytes) else body.encode())
        return path

    def test_hessian_slabs(self):
        obj = read(self.src(".hess", _HESS))
        np.testing.assert_array_equal(obj.arrays["hessian"], [[1, 2, 3], [2, 5, 4], [3, 4, 6]])
        self.assertEqual(obj.metadata["minimum_cm1"], -1.5)
        with self.assertRaises(ValueError):
            obj.arrays["hessian"][0, 0] = 2

    def test_hessian_reject(self):
        for blob in (
            _HESS[:-6],
            _HESS.replace("0 1\n", "0 2\n"),
            _HESS.replace("0 1 2\n1", "0 1 3\n1"),
            _HESS.replace("1 2 5", "1 2 nan"),
            _HESS.replace("3\n0 1", "30000000\n0 1"),
        ):
            with self.assertRaises(ValueError):
                read(self.src(".hess", blob))

    def test_property(self):
        p = self.src(".property.txt", _PROP)
        obj = read(p)
        self.assertEqual(obj.metadata["last_energy_Eh"], -37.3)
        self.assertEqual(obj.arrays["xyz_bohr"].shape, (1, 1, 3))
        np.testing.assert_array_equal(
            obj.arrays["Hessian_hessian"], read(self.src(".hess", _HESS)).arrays["hessian"]
        )
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertTrue(all(x == obj.metadata for x in pool.map(summary, [p] * 8)))

    def test_property_reject(self):
        for blob in (
            _PROP[:-6],
            _PROP.replace("Bohr", "nm"),
            _PROP.replace("3,3", "9999999,9999999"),
            _PROP.replace("-37.3", "inf"),
            _PROP.replace("2 3 4 6", "0 3 4 6"),
            "\0bad",
        ):
            with self.assertRaises(ValueError):
                read(self.src(".property.txt", blob))

    def test_legacy_property(self):
        blob = "!PROPERTIES!\n$ SCF_Energy\n SCF Energy: -76\n!GEOMETRIES!\n"
        blob += "Number of atoms: 1 \n Geometry Index: 1 \n Coordinates:\n 0 C 1 2 3\n"
        obj = read(self.src("_property.txt", blob))
        self.assertEqual(obj.arrays["scf_energy"][0], -76)
        self.assertIn("xyz_raw", obj.arrays)
        self.assertNotIn("xyz_bohr", obj.arrays)
        self.assertFalse(supports("unrelated.txt"))

    def test_engrad_export(self):
        obj = read(self.src(".engrad", _ENG))
        target = self.root / "gradient.npz"
        obj.save(target)
        with np.load(target, allow_pickle=False) as data:
            self.assertEqual(json.loads(data["metadata_json"].item())["energy_Eh"], -37.3)
            np.testing.assert_array_equal(data["gradient_Eh_bohr"], [[1, -0.1, 2]])
        with self.assertRaises(FileExistsError):
            obj.save(target)
        with self.assertRaises(ValueError):
            read(self.src(".engrad", _ENG.replace("1.0", "NaN")))

    def test_opt_history(self):
        obj = read(self.src(".opt", _opt()))
        self.assertEqual(obj.arrays["energy_Eh"][0], -37.3)
        np.testing.assert_array_equal(obj.arrays["xyz_bohr"], [[[1, 2, 3], [4, 5, 6]]])
        self.assertEqual(obj.arrays["gradient_Eh_bohr"][0, 1, 2], -0.2)

    def test_opt_reject(self):
        b = _opt()
        for raw in (
            b[:-1],
            b + b"\0",
            b"$legacy" + b,
            b[:68] + struct.pack("<d", float("nan")) + b[76:],
            b[:52] + struct.pack("<q", 999999999) + b[60:],
            b[:-16] + bytes([1]) * 16,
        ):
            with self.assertRaises(ValueError):
                read(self.src(".opt", raw))
