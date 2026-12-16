"""Parity and race testing for 3.4 cache hits, NPZ export and state sessions."""

import io
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
import zipfile
import numpy as np

from orca_parser.binary import orca_batch as batch
from orca_parser.binary import orca_npz
from .test_formats import two
from .test_density_profiles import DensityProfiles as _Fixture

_write = _Fixture.write
del _Fixture


class FastArchives(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.f = self.root / "x.gbw"
        self.f.write_bytes(two())
        self.db = self.root / "x.sqlite"
        self.d = self.root / "job.densities"
        self.info = self.d.with_suffix(".densitiesinfo")
        _write(self)

    def invoke(self, *args):
        with patch("sys.argv", ["orca_batch.py", *map(str, args)]):
            self.assertEqual(batch.main(), 0)

    def test_numpy_free_cache(self):
        self.invoke("files", self.f, "--index", self.db, "--out", self.root / "summary")
        cmd = [
            sys.executable,
            "-B",
            "-S",
            "-m",
            "orca_parser.binary",
            "files",
            str(self.f),
            "--index",
            str(self.db),
            "--stats",
        ]
        p = subprocess.run(cmd, capture_output=True, check=True)
        self.assertEqual(json.loads(p.stdout)["nAO"], 2)
        self.assertEqual(json.loads(p.stderr)["cache"]["hits"], 1)

    def test_mixed_hit_miss_order_stale_and_over_64(self):
        other = self.root / "y.gbw"
        other.write_bytes(two(weights=(0.1, 0.9)))
        args = ["--index", self.db, "--mo", 0, "-j", "auto"]
        self.invoke("files", self.f, *args, "--out", self.root / "first")
        self.invoke("files", *[self.f] * 64, other, self.f, *args, "--out", self.root / "second")
        rows = [json.loads(l) for l in (self.root / "second").read_bytes().splitlines()]
        self.assertEqual([r["index"] for r in rows], list(range(66)))
        self.assertEqual([r["occupations"][0][0] for r in rows], [0.8] * 64 + [0.1, 0.8])
        other.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.invoke("files", self.f, other, *args, "--out", self.root / "corrupt")
        self.assertFalse((self.root / "corrupt").exists())

    def test_npz_threaded_roundtrip(self):
        def check(i):
            data = np.random.default_rng(i).normal(size=(180, 231))
            out = io.BytesIO()
            fields = dict(normal=data, transposed=data.T, view=data[::2, :], name="ρ", number=3)
            orca_npz.savez_compressed(out, **fields)
            out.seek(0)
            with zipfile.ZipFile(out) as z:
                self.assertIsNone(z.testzip())
                self.assertTrue(all(r.compress_type == zipfile.ZIP_DEFLATED for r in z.infolist()))
            out.seek(0)
            with np.load(out, allow_pickle=False) as z:
                for k, v in fields.items():
                    self.assertTrue(np.array_equal(v, z[k]))

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(check, range(9)))
        with patch.object(orca_npz, "_API", None):
            check(10)

    def test_duplicate_matrix_exports_independent(self):
        dest = self.root / "batch"
        self.invoke(
            "matrices",
            self.d,
            "--name",
            "job.P0.tmp",
            "--name",
            "job.scfp",
            "--name",
            "job.P0.tmp",
            "--export",
            dest,
            "-j",
            3,
        )
        lines = [json.loads(line) for line in (dest / "index.jsonl").read_bytes().splitlines()]
        self.assertEqual([x["index"] for x in lines], [0, 1, 2])
        self.assertEqual(len({x["npz"] for x in lines}), 3)
        for x in lines:
            with np.load(dest / x["npz"], allow_pickle=False) as z:
                self.assertEqual(z["name"].item(), x["name"])
                self.assertEqual(z["matrix"].max(), x["maximum"])

    def test_compression_failure_does_not_commit(self):
        dest = self.root / "broken"

        def fail(*args, **kwargs):
            raise OSError("disk error")

        with patch("orca_parser.binary.orca_npz.savez_compressed", new=fail):
            with self.assertRaises(OSError):
                self.invoke("matrices", self.d, "--export", dest, "-j", 4)
        self.assertFalse(dest.exists())
        self.assertFalse(list(self.root.glob(".orca-stage-*")))

    def test_matrix_session(self):
        with batch.open_matrices(self.d) as matrices:
            with ThreadPoolExecutor(4) as pool:
                values = list(pool.map(matrices.matrix, ["job.scfp", "job.scfr"] * 8))
            self.assertTrue(all(not a.flags.writeable for a in values))
            self.assertEqual([a.max() for a in values], [1.0, 0.0] * 8)
            with self.assertRaises(KeyError):
                matrices.matrix("missing")
        with self.assertRaises(RuntimeError):
            matrices.matrix("job.scfp")

    def test_close_waits_and_metadata_is_private(self):
        entered = Event()
        resume = Event()
        xyz = np.ones((3, 3))

        def read(key):
            entered.set()
            resume.wait(8)
            return dict(root=key[1]), dict(xyz_bohr=xyz)

        session = batch._States([(3, 0)], read, lambda: None)
        with self.assertRaises(KeyError):
            session.state(3, 1)
        with ThreadPoolExecutor(max_workers=2) as pool:
            job = pool.submit(session.state, 3, 0)
            self.assertTrue(entered.wait(5))
            close = pool.submit(session._close)
            self.assertFalse(close.done())
            resume.set()
            _, arrays = job.result(timeout=5)
            close.result(timeout=5)
        arrays["xyz_bohr"][0] = 42
        self.assertTrue((xyz == 1).all())
        with self.assertRaises(RuntimeError):
            session.state(3, 0)
