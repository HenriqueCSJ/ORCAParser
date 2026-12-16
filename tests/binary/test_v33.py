"""Regression tests for the cache, adaptive scheduler and optimized kernels."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

import numpy as np
from .test_formats import two
from .test_density_profiles import DensityProfiles as _Fixture
from orca_parser.binary.orca_batch import ordered_map, read_many, main
from orca_parser.binary.orca_io import ChangedInput
from orca_parser.binary.orca_index import SummaryIndex
from orca_parser.binary.orca_schedule import MiB
from orca_parser.binary import orca_kernels as kernels
from orca_parser.binary.gbw import check_finite
from orca_parser.binary.density_reader import checked_matrix

_write = _Fixture.write
del _Fixture


class Batch33(unittest.TestCase):
    def setUp(self):
        here = TemporaryDirectory()
        self.addCleanup(here.cleanup)
        self.root = Path(here.name)
        self.p = self.root / "test.gbw"
        self.p.write_bytes(two())
        self.db = self.root / "archive.sqlite"

    def run_cli(self, *items):
        with patch("sys.argv", ["orca_batch", *map(str, items)]):
            return main()

    def test_cache_ordinal_and_options(self):
        f = self.root / "other.gbw"
        f.write_bytes(two(weights=(0.3, 0.7)))
        a, b, c = [self.root / name for name in ["a", "b", "c"]]
        args = ["--index", self.db, "-j", "auto", "--mo", "0"]
        self.run_cli("files", self.p, f, *args, "--out", a)
        with patch(
            "orca_parser.binary.orca_batch.checked_read", side_effect=AssertionError("expected cached result")
        ):
            self.run_cli("files", f, self.p, f, *args, "--out", b)
        records = [json.loads(x) for x in b.read_text(encoding="utf8").splitlines()]
        self.assertEqual([r["index"] for r in records], [0, 1, 2])
        self.assertEqual([r["occupations"][0][0] for r in records], [0.3, 0.8, 0.3])
        self.run_cli("files", self.p, "--index", self.db, "--mo", "1", "--out", c)
        self.assertEqual(json.loads(c.read_bytes())["mo"], [1])
        with self.assertRaises(ValueError):
            self.run_cli("files", self.p, *args, "--fast")
        with self.assertRaises(ValueError):
            self.run_cli("files", self.p, *args, "--export", self.root / "npz")

    def test_changed_input_and_refresh(self):
        def compute():
            return {"size": self.p.stat().st_size}

        with SummaryIndex(self.db) as db:
            old = db.get([self.p], {}, compute)
            self.assertEqual(db.get([self.p], {}, lambda: None), old)
        with SummaryIndex(self.db, refresh=True) as db:
            self.assertEqual(db.get([self.p], {}, compute), old)
            self.assertEqual(db.stats()["misses"], 1)
        other = self.root / "replacement"
        other.write_bytes(two(weights=(0.7, 0.9)))
        os.replace(other, self.p)
        with SummaryIndex(self.db) as db:
            self.assertEqual(db.get([self.p], {}, lambda: {"new": True}), {"new": True})

            def mutate():
                self.p.write_bytes(b"broken")
                return {"bad": True}

            with self.assertRaises(ChangedInput):
                db.get([self.p], ["mutate"], mutate)
        self.p.unlink()
        with SummaryIndex(self.db) as db, self.assertRaises(FileNotFoundError):
            db.get([self.p], {}, compute)

    def test_density_pair_invalidation(self):
        self.d = self.root / "job.densities"
        self.info = self.d.with_suffix(".densitiesinfo")
        _write(self)
        args = ["matrices", self.d, "--index", self.db, "-j", "auto"]
        a, b = self.root / "a", self.root / "b"
        self.run_cli(*args, "--out", a)
        with patch("orca_parser.binary.orca_batch.density_map", side_effect=AssertionError("miss")):
            self.run_cli(*args, "--out", b)
            subset = self.root / "subset"
            self.run_cli(*args, "--name", "job.P1.tmp", "--name", "job.scfp", "--out", subset)
            rows = [json.loads(x) for x in subset.read_text(encoding="utf8").splitlines()]
            self.assertEqual([(x["index"], x["name"]) for x in rows], [(0, "job.P1.tmp"), (1, "job.scfp")])
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.info.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.run_cli(*args, "--out", self.root / "c")
        self.assertFalse((self.root / "c").exists())
        _write(self)
        self.d.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            self.run_cli(*args, "--out", self.root / "d")

    def test_simultaneous_database_creation(self):
        gate = Barrier(5)

        def task(i):
            gate.wait(timeout=10)
            with SummaryIndex(self.db) as db:
                return db.get([self.p], [i], lambda: i)

        with ThreadPoolExecutor(5) as pool:
            self.assertEqual(list(pool.map(task, range(5))), list(range(5)))
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM summaries").fetchone()[0], 5)

    def test_unrelated_database(self):
        with closing(sqlite3.connect(self.db)) as c:
            c.execute("CREATE TABLE existing (id INT)")
        old = self.db.read_bytes()
        with self.assertRaises(ValueError):
            SummaryIndex(self.db)
        self.assertEqual(self.db.read_bytes(), old)

    def test_automatic_stream(self):
        seen = []
        report = {}

        def task(x):
            seen.append(x)
            return x

        with patch("orca_parser.binary.orca_schedule.available", return_value=512 * MiB):
            values = list(
                ordered_map(
                    task, range(65), workers="auto", report=report, cost=lambda n: MiB, pending=5, ram_mib=3
                )
            )
        self.assertEqual(values, list(range(65)))
        self.assertEqual(sorted(seen), values)
        self.assertLessEqual(report["peak_estimated_bytes"], 3 * MiB)
        self.assertLessEqual(report["workers"], 3)
        with closing(
            read_many([self.p] * 11, workers="auto", report=report, ram_mib=1, transform=lambda g: g.n)
        ) as it:
            self.assertEqual(list(it), [2] * 11)
        self.assertEqual(report["oversized"], 11)
        self.assertEqual(report["workers"], 1)

    def test_auto_failure_and_early_close(self):
        def job(n):
            if n == 20:
                raise ValueError("bad")
            return n

        with self.assertRaisesRegex(ValueError, "bad"):
            list(ordered_map(job, range(50), workers="auto"))
        it = iter(range(50))
        with closing(ordered_map(job, it, workers="auto", pending=1)) as seq:
            self.assertEqual(next(seq), 0)
        self.assertEqual(next(it), 1)
        for opts in ({"pending": 0}, {"ram_mib": 0}):
            with self.assertRaises(ValueError):
                list(ordered_map(job, it, workers="auto", **opts))

    def test_unaligned_coefficient_validation(self):
        for pos in (0, 9, 128):
            raw = bytearray(129 * 8 + 4)
            c = np.ndarray((1, 3, 43), dtype="<f8", buffer=raw, offset=4)
            c.fill(1.0)
            check_finite(c)
            for bad in (np.nan, np.inf, -np.inf):
                c.flat[pos] = bad
                with self.assertRaises(ValueError):
                    check_finite(c)
        x = np.zeros((1, 12, 12))[:, :, ::2]
        x[0, 5, 3] = np.nan
        with self.assertRaises(ValueError):
            check_finite(x)

    def test_symmetry_matches_portable(self):
        class B:
            name = "sample"

            def matrix(self):
                return a

        for n in (1, 31, 32, 33, 127, 130, 534):
            a = np.eye(n)
            self.assertIs(checked_matrix(B()), a)
            if n > 1:
                a[0, -1] = 1.0e-8
                self.assertIs(checked_matrix(B()), a)
                if kernels.ENGINE == "native":
                    self.assertFalse(kernels.symmetry_scan(a, strict=True))
                a[0, -1] = np.nextafter(1.0e-8, 1.0)
                with self.assertRaises(ValueError):
                    checked_matrix(B())
                a[0, -1] = 0
            for val in [np.inf, -np.inf, np.nan]:
                a[-1, -1] = val
                with self.assertRaises(ValueError):
                    checked_matrix(B())
