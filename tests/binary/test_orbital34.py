"""The read-only fast path validates exactly the basis that it reuses."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
import numpy as np

from orca_parser.binary.gbw import Shell, read
from .test_formats import two


class BasisReuse(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.f = Path(tmp.name) / "a.gbw"
        self.f.write_bytes(two())

    def load(self):
        return read(self.f, buffered=True, readonly=True)

    def test_lazy_readonly_but_tuple_compatible(self):
        a, b = self.load(), self.load()
        self.assertNotIn("shells", a.__dict__)
        self.assertIsInstance(a.shells, tuple)
        self.assertIs(a.shells, a.shells)
        self.assertIsNot(a.shells, b.shells)
        self.assertIsInstance(a.shells[0], Shell)
        self.assertEqual([s.first for s in a.shells], [0, 1])
        for array in (a.shells[0].exp, a.shells[0].coef):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
            array.shape = (1, 1)
        self.assertEqual(b.shells[0].exp.shape, (1,))
        self.assertEqual(b.shells[0].coef.shape, (1,))
        self.assertIs(replace(b).shells, b.shells)
        c = read(self.f)
        c.shells[0].exp[0] = 4.2
        self.assertEqual(self.load().shells[0].exp[0], 0.4)
        self.assertEqual(read(self.f).shells[0].exp[0], 0.4)

    def test_cache_uses_contents_and_full_context(self):
        a = self.load()
        data = two()
        struct.pack_into("<d", data, 224, 2.1)
        struct.pack_into("<d", data, 100, 7.2)
        self.f.write_bytes(data)
        b = self.load()
        self.assertEqual(b.xyz[0, 0], 7.2)
        self.assertEqual(b.shells[0].exp[0], 2.1)
        self.assertEqual(a.shells[0].exp[0], 0.4)
        # An invalid primitive or wrong AO start must fail even on a cache hit
        # for the same path, dimensions and file size, before accessing shells.
        for position, fmt, value in ((224, "d", float("nan")), (520, "d", 0.0), (212, "i", 1)):
            data = two()
            struct.pack_into("<" + fmt, data, position, value)
            self.f.write_bytes(data)
            with self.assertRaises(ValueError):
                self.load()

    def test_concurrent_first_access(self):
        obj = self.load()
        gate = Barrier(8)

        def task(_):
            gate.wait(timeout=10)
            return obj.shells

        with ThreadPoolExecutor(8) as pool:
            snapshots = list(pool.map(task, range(8)))
        self.assertTrue(all(x is snapshots[0] for x in snapshots))
        self.assertTrue(all(not s.exp.flags.writeable for s in obj.shells))

    def test_export_tracks_writable_shell_changes_only(self):
        def dump(g):
            buf = io.BytesIO()
            g.save(buf, compressed=False)
            buf.seek(0)
            with np.load(buf, allow_pickle=False) as f:
                return {k: f[k] for k in f.files}

        source = self.load()
        a = dump(source)
        self.assertNotIn("shells", source.__dict__)
        g = read(self.f)
        b = dump(g)
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        g.shells[0].coef[0] = 2.0
        self.assertEqual(dump(g)["stored_coefficients"][0], 2.0)
        self.assertEqual(dump(self.load())["stored_coefficients"][0], 1.0)
