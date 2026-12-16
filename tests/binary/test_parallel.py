"""Failure injection and concurrency tests, all using synthetic files."""

import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from orca_parser.binary.gbw import read
from .test_formats import two
from .test_gbw import mock
from .test_density_profiles import DensityProfiles as _Fixture
from orca_parser.binary.density_reader import read_container, checked_matrix
from orca_parser.binary.orca_io import ChangedInput, atomic_output, staged, guard
from orca_parser.binary.orca_batch import main, checked_read, read_many, ordered_map, density_map
from orca_parser.binary import read_gbw

_write_fixture = _Fixture.write
del _Fixture


class ParallelTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.p = self.root / "x.gbw"
        self.p.write_bytes(two())
        self.d = self.root / "job.densities"
        self.info = self.root / "job.densitiesinfo"
        _write_fixture(self)

    def batch(self, *args):
        with patch("sys.argv", ["orca_batch", *map(str, args)]):
            return main()

    def test_readonly(self):
        for b in (True, False):
            g = checked_read(self.p, buffered=b)
            for array in (
                g.C,
                g.charge,
                g.xyz,
                g.occ,
                g.energy,
                g.meta,
                g.Z,
                g.shells[0].exp,
                g.shells[0].coef,
            ):
                with self.assertRaises(ValueError):
                    array.flat[0] = 0
            self.assertEqual(g.columns([0]).shape, (2, 1))
            del g, array
        with self.assertRaises(ValueError):
            read(self.p, mapped=True, buffered=True)

    def test_unsupported_shell_context(self):
        import struct

        data = two()
        struct.pack_into("<i", data, 220, 123456)
        self.p.write_bytes(data)
        with self.assertRaisesRegex(ValueError, r"x\.gbw: .*atom 0, shell 0, AO 0 .*flag=123456"):
            list(read_many([self.p], workers=2))

    def test_padded_primitive_slots(self):
        import struct

        data = two()
        struct.pack_into("<d", data, 232, float("nan"))
        self.p.write_bytes(data)
        self.assertEqual(read(self.p).n, 2)
        struct.pack_into("<d", data, 224, float("nan"))
        self.p.write_bytes(data)
        with self.assertRaises(ValueError):
            read(self.p)

    def test_same_input_eight_workers(self):
        jobs = [self.p] * 64

        def f(g):
            return g.C.tobytes(), g.occ.tobytes(), g.energy.tobytes()

        seq = list(read_many(jobs, workers=1, transform=f))
        out = list(read_many(jobs, workers=8, pending=9, transform=f))
        self.assertEqual(seq, out)

    def test_ordered_backpressure(self):
        release = Event()
        consumed = []

        def source():
            for i in range(100):
                consumed.append(i)
                yield i

        def job(i):
            if i == 1:
                release.set()
            if i == 0:
                self.assertTrue(release.wait(timeout=5))
            return i

        r = ordered_map(job, source(), workers=2, pending=3)
        self.assertEqual(next(r), 0)
        self.assertEqual(consumed, [0, 1, 2])
        self.assertEqual(next(r), 1)
        r.close()
        self.assertEqual(len(consumed), 4)
        for kw in ({"workers": 0}, {"pending": 0}, {"workers": -1}):
            with self.assertRaises(ValueError):
                list(ordered_map(str, [1], **kw))

    def test_density_map(self):
        def summarize(name, D):
            self.assertFalse(D.flags.writeable)
            return name, D.tolist()

        a = list(density_map(self.d, summarize))
        self.assertEqual(a, list(density_map(self.d, summarize, workers=3)))
        keys = [t[0] for t in a][::-1]
        self.assertEqual(a[::-1], list(density_map(self.d, summarize, names=keys, workers=3)))
        self.d.unlink()  # previous worker resources have been released

    def test_stale_index(self):
        b = read_container(self.d)
        tmp = self.root / "other"
        tmp.write_bytes(bytes(self.d.stat().st_size))
        os.replace(tmp, self.d)
        with self.assertRaises(ChangedInput):
            b["job.scfp"].matrix()

    def test_mutating_source_cannot_publish(self):
        dest = self.root / "report"
        peer = self.root / "other"
        peer.write_bytes(bytes(self.p.stat().st_size))
        if os.name == "nt":
            with guard([self.p]) as validate:
                with self.assertRaises(OSError):
                    os.replace(peer, self.p)
                with self.assertRaises(OSError):
                    self.p.open("r+b").close()
                validate()
        else:
            with self.assertRaises(ChangedInput):
                with guard([self.p]) as validate, atomic_output(dest, validate=validate) as fp:
                    fp.write(b"x")
                    os.replace(peer, self.p)
            self.assertFalse(dest.exists())

    def test_truncated_block_fails(self):
        b = read_container(self.d)
        self.d.write_bytes(b"x")
        with self.assertRaises(ChangedInput):
            checked_matrix(b["job.scfp"])

    def test_nonfinite_outside_first_tile(self):
        n = 300
        from types import SimpleNamespace

        x = np.eye(n)
        block = SimpleNamespace(matrix=lambda: x, name="junk")
        for value in (1.0, np.nan, np.inf):
            x[0, n - 1] = value
            with self.assertRaises(ValueError):
                checked_matrix(block)
            x.fill(0)
        x[-1, -1] = np.inf
        with self.assertRaises(ValueError):
            checked_matrix(block)

    def test_concurrent_publish(self):
        # All writers reach the barrier before a single one can commit.
        for directory in (False, True):
            dest = self.root / ("dir" if directory else "data.bin")
            ready = Barrier(8)

            def write(i):
                try:
                    with staged(dest, directory=directory) as tmp:
                        if directory:
                            tmp.mkdir()
                        (tmp / "payload" if directory else tmp).write_bytes(bytes([i]) * 1024)
                        ready.wait(timeout=10)
                    return i
                except (FileExistsError, PermissionError):
                    return None

            with ThreadPoolExecutor(max_workers=8) as pool:
                winners = [v for v in pool.map(write, range(8)) if v is not None]
            self.assertEqual(len(winners), 1)
            self.assertEqual((dest / "payload" if directory else dest).read_bytes(), bytes(winners) * 1024)
            self.assertFalse(list(self.root.glob(".orca-stage-*")))

    def test_broken_writer_and_corrupt_member(self):
        dest = self.root / "test.npz"
        with self.assertRaises(OSError):
            with atomic_output(dest) as f:
                f.write(b"partial")
                self.assertFalse(dest.exists())
                raise OSError("disk interrupted")
        self.assertFalse(dest.exists())
        bad = self.root / "bad.gbw"
        bad.write_bytes(mock()[:-1])
        target = self.root / "batch"
        with self.assertRaisesRegex(ValueError, "bad.gbw"):
            self.batch("files", self.p, bad, self.p, "-j", "3", "--export", target)
        self.assertFalse(target.exists())
        self.assertFalse(list(self.root.glob(".orca-stage-*")))

    def test_duplicate_basename_and_no_clobber(self):
        other = self.root / "other" / self.p.name
        other.parent.mkdir()
        other.write_bytes(mock())
        dest = self.root / "export"
        args = ("files", self.p, other, self.p, "-j", 4, "--export", dest, "--uncompressed")
        self.assertEqual(self.batch(*args), 0)
        rows = list(map(json.loads, (dest / "index.jsonl").read_text(encoding="utf8").splitlines()))
        self.assertEqual([x["nAO"] for x in rows], [2, 1, 2])
        self.assertEqual(len({x["npz"] for x in rows}), 3)
        with self.assertRaises(FileExistsError):
            self.batch(*args)
        with np.load(dest / rows[1]["npz"], allow_pickle=False) as a:
            self.assertEqual(a["C"].shape, (1, 1, 1))

    def test_partial_metadata_and_stride(self):
        p = self.root / "t.gbw"
        p.write_bytes(mock(sets=2))
        report = self.root / "records.jsonl"
        self.assertEqual(self.batch("files", p, "--mo", "0", "--channel", "1", "--fast", "--out", report), 0)
        a = json.loads(report.read_text(encoding="utf8"))
        self.assertFalse(a["full_coefficient_scan"])
        self.assertEqual(a["occupations"], [[0.0]])
        g = read(p)
        g.save(self.root / "direct.npz")
        with self.assertRaises(FileExistsError):
            g.save(self.root / "direct.npz")

    def test_cube_directory_is_transactional(self):
        target = self.root / "cubes"

        def fail(g, ids, axes, dest, *pos):
            dest.mkdir()
            (dest / "broken.cube").write_text("partial")
            self.assertFalse(target.exists())
            raise OSError("disk interrupted")

        with (
            patch("sys.argv", ["read_gbw.py", str(self.p), "grid", str(target), "--mo", "0", "--cube-only"]),
            patch.object(read_gbw, "stream_cubes", fail),
        ):
            with self.assertRaises(OSError):
                read_gbw.main()
        self.assertFalse(target.exists())
        self.assertFalse(list(self.root.glob(".orca-stage-*")))


if __name__ == "__main__":
    unittest.main()
