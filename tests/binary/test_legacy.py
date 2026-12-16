"""Regression and rejection cases for the narrow ORCA 5.0.3 hydrogen profile."""

import io
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np

from orca_parser.binary.gbw import read
from .test_formats import two


def two_hydrogens(*, modern=False):
    """Two ten-shell H blocks, each with exactly one nonzero opaque word."""
    exponents = (
        190.69169,
        28.605532,
        6.5095943,
        1.8412455,
        0.59853725,
        0.21397624,
        0.080316286,
        2.292,
        0.838,
        0.292,
        2.062,
        0.662,
        1.397,
    )
    coefficients = (
        0.19539551943609335,
        0.3636605440146187,
        0.612836556303589,
        0.9148894972451831,
        0.4849851938234363,
        0.2242251153390548,
        0.10752583044399641,
        4.019836178398805,
        1.1428654695654925,
        0.305962817974644,
        10.115217842262354,
        1.3850694971441344,
        12.097398667479029,
    )
    n = 60
    g, a, m = 96, 256, 12544
    stride, header = (56, 12) if modern else (68, 8)
    raw = bytearray(m + header + 8 * n * n + 24 * n)
    if modern:
        struct.pack_into("<9q", raw, 0, -1, 0, 0, 72, g, a, m, 0, 0)
    else:
        struct.pack_into("<5q", raw, 0, 40, g, a, m, 0)
    struct.pack_into("<i", raw, g, 2)
    struct.pack_into("<2i", raw, a, 5, 2)
    offset = a + 8
    start = 0
    for atom in range(2):
        struct.pack_into("<6d2i", raw, g + 4 + atom * stride, 0, 0, 1.5 * atom, 1, 0, 1.008, 1, 0)
        struct.pack_into("<2i", raw, offset, atom, 10)
        offset += 8
        j = 0
        for i, l in enumerate((0, 0, 0, 0, 1, 1, 1, 2, 2, 3)):
            k = 4 if i == 0 else 1
            struct.pack_into("<4i", raw, offset, l, start, k, 539913573 if i == 1 else 0)
            struct.pack_into("<%dd" % k, raw, offset + 16, *exponents[j : j + k])
            struct.pack_into("<%dd" % k, raw, offset + 312, *coefficients[j : j + k])
            offset += 608
            start += 2 * l + 1
            j += k
    struct.pack_into("<2i", raw, m, 1, n)
    np.ndarray((n, n), dtype="<f8", buffer=raw, offset=m + header)[:] = np.eye(n)
    return raw


class LegacyHydrogen(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "no_special_name.gbw"

    def decode(self, raw, **kwargs):
        self.path.write_bytes(raw)
        return read(self.path, buffered=True, **kwargs)

    def test_legacy_export_preserves_opaque_fields(self):
        g = self.decode(two_hydrogens())
        self.assertEqual((g.profile, g.basis_variant), ("ptr40", "ptr40-H-QZVP-em"))
        self.assertEqual(g.n, 60)
        self.assertEqual(g.shells[11].exp[0], 0.59853725)
        output = io.BytesIO()
        g.save(output, [2])
        output.seek(0)
        with np.load(output, allow_pickle=False) as data:
            self.assertEqual(data["basis_variant"].item(), g.basis_variant)
            self.assertEqual(data["opaque_shell_words"].tolist(), [0, 539913573, *([0] * 8)] * 2)

    def test_standard_ptr40_still_accepted(self):
        body = two_hydrogens()
        for i in (0, 1):
            struct.pack_into("<i", body, 272 + i * (6080 + 8) + 608 + 12, 0)
        g = self.decode(body)
        self.assertEqual((g.basis_variant, g.opaque_shell_words), ("standard", ()))

    def test_wrong_record_rejected_even_during_metadata_scan(self):
        flag = 272 + 608 + 12
        for offset, fmt, val in (
            (256, "i", 6),  # different basis header
            (100 + 48, "i", 6),  # wrong atom
            (100 + 24, "d", 0.0),  # ghost
            (flag, "i", 0),  # partial H signature
            (flag, "i", 539913572),  # different word
            (flag + 608, "i", 539913573),  # stray nonzero word
            (flag - 12, "i", 1),  # different angular momentum
            (flag - 4, "i", 2),  # different primitive count
            (flag + 4, "d", 0.59853726),  # different exponent
            (flag + 300, "d", 0.48),  # different coefficient
            (272 + 16, "d", 190.69168),  # changed first contraction
            (272 + 9 * 608 + 312, "d", 1.0),  # changed last contraction
            (flag - 8, "i", 99999),  # inconsistent AO offset
        ):
            with self.subTest(offset=offset, val=val):
                body = two_hydrogens()
                struct.pack_into("<" + fmt, body, offset, val)
                if val == 6 and offset == 148:
                    struct.pack_into("<d", body, 124, 6.0)
                with self.assertRaises(ValueError):
                    self.decode(body, allow_ghosts=True, check=False)

    def test_layout_and_small_unrelated_basis_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported or inconsistent shell"):
            self.decode(two_hydrogens(modern=True))
        raw = two(old=True)
        struct.pack_into("<i", raw, 192, 5)
        struct.pack_into("<i", raw, 192 + 16 + 608 + 12, 539913573)
        with self.assertRaisesRegex(ValueError, "unsupported or inconsistent shell"):
            self.decode(raw)


if __name__ == "__main__":
    unittest.main()
