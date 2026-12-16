"""Lossless snapshots, authenticated primitive IO, sharing and residency races."""
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import hmac
import os
from pathlib import Path
import pickle
import sqlite3
import struct
import threading
import weakref

import pytest

from orca_parser.source_inputs import InputRecord
from orca_workbench import calculation_archive as archive_module
from orca_workbench.calculation_archive import CalculationArchive, SnapshotError, UnsupportedSnapshot, primitive_graph_bytes
from orca_workbench.result_cache import CanonicalCalculation
from orca_workbench.service import WorkbenchSummary


def calculation(marker=1):
    shared = [{"root": 0, "spin": "alpha", "value": -0.0}, {"root": 2, "spin": "beta", "value": 1e-310}]
    data = {"rows": shared, "snapshot": {"same_rows": shared}, "shape": (1943, 1943),
            "integer_keys": {1: "one", 10**70: "large"}, "bytes": b"\x00\xff", "marker": marker}
    return CanonicalCalculation(data=data, summary=WorkbenchSummary(source_file="job.out", file_name="job.out", parsed_sections=("rows",)),
        warnings=("retained warning",), provenance_text="Original source context\n",
        inputs=(InputRecord("primary", "D:/not-opened.out", (17, "a" * 64, "D:/resolved.out")),))


def cold(archive, value):
    reference = archive.put(value)
    archive.clear_unpinned()
    return reference


def test_lossless_roundtrip_and_cross_restart_without_source_reads(tmp_path, monkeypatch):
    value = calculation()
    with CalculationArchive(tmp_path) as archive:
        reference = archive.put(value)
        assert archive.put(value) is reference and archive.info()["writes"] == 1
    def no_source(*args, **kwargs):
        raise AssertionError("Snapshot loading must not reparse source files")
    monkeypatch.setattr("orca_parser.ORCAParser.parse", no_source)
    with CalculationArchive(tmp_path) as archive:
        restored = archive.get(reference.identifier)
        assert restored.data == value.data and restored.summary == value.summary
        assert restored.data["rows"] is restored.data["snapshot"]["same_rows"]
        assert type(restored.data["shape"]) is tuple
        assert struct.pack("!d", restored.data["rows"][0]["value"]) == struct.pack("!d", -0.0)
        assert restored.inputs == value.inputs and restored.warnings == value.warnings
        assert restored.provenance_text == value.provenance_text
        assert archive.info()["loads"] == 1


def test_nan_payload_bits_are_preserved(tmp_path):
    value = calculation()
    value.data["nan"] = struct.unpack("!d", bytes.fromhex("7ff8000000000042"))[0]
    with CalculationArchive(tmp_path) as archive:
        ref = archive.put(value)
    with CalculationArchive(tmp_path) as archive:
        assert struct.pack("!d", archive.get(ref).data["nan"]).hex() == "7ff8000000000042"


def test_snapshot_writes_and_cold_loads_are_deduplicated(tmp_path, monkeypatch):
    value = calculation()
    archive = CalculationArchive(tmp_path)
    original = archive._write
    entered, release = threading.Event(), threading.Event()
    def blocked(value):
        entered.set()
        assert release.wait(10)
        return original(value)
    monkeypatch.setattr(archive, "_write", blocked)
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending = [pool.submit(archive.put, value) for _ in range(8)]
        try:
            assert entered.wait(5)
            assert archive.info()["pending_writes"] == 1
        finally:
            release.set()
        references = [future.result(10) for future in pending]
    assert len(set(references)) == 1 and archive.info()["writes"] == 1
    archive.close()
    with CalculationArchive(tmp_path) as restored:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: restored.get(references[0]), range(8)))
        assert all(item is results[0] for item in results) and restored.info()["loads"] == 1


def test_lru_and_lease_preserve_one_active_owner(tmp_path):
    sample = calculation()
    weight = primitive_graph_bytes(sample.data) + 70 * 1024
    with CalculationArchive(tmp_path, resident_budget_bytes=weight) as archive:
        one = archive.put(sample)
        two = archive.put(calculation(2))
        assert archive.info()["resident_calculations"] <= 1
        del sample
        gc.collect()
        with archive.pin(one) as active:
            with archive.pin(two):
                assert archive.info()["active_leases"] == 2
                assert archive.get(one) is active
            assert archive.get(one) is active
        assert archive.info()["estimated_resident_bytes"] <= weight
        archive.clear_unpinned()
        assert archive.info()["resident_calculations"] == 0


def test_zero_budget_does_not_retain_scientific_payloads(tmp_path):
    with CalculationArchive(tmp_path, resident_budget_bytes=0) as archive:
        value = calculation()
        ref = archive.put(value)
        original = weakref.ref(value)
        del value
        gc.collect()
        assert original() is None and archive.info()["estimated_resident_bytes"] == 0
        loaded = archive.get(ref)
        assert loaded.data["marker"] == 1
        assert archive.get(ref) is loaded
        observed = weakref.ref(loaded)
        del loaded
        gc.collect()
        assert observed() is None


@pytest.mark.parametrize("kind", ["payload", "signature", "truncated", "trailing"])
def test_corruption_never_publishes_partial_values_and_can_retry(tmp_path, kind):
    value = calculation()
    with CalculationArchive(tmp_path) as archive:
        ref = archive.put(value)
    path = tmp_path / "objects" / (ref.identifier + ".snapshot")
    original = path.read_bytes()
    raw = bytearray(original)
    if kind == "payload": raw[-3] ^= 1
    elif kind == "signature": raw[len(archive_module.MAGIC)] ^= 1
    elif kind == "truncated": raw = raw[:-8]
    else: raw.extend(b"unexpected")
    path.write_bytes(raw)
    with CalculationArchive(tmp_path) as archive:
        with pytest.raises(SnapshotError):
            archive.get(ref)
        assert archive.info()["loads"] == archive.info()["pending_loads"] == 0
        path.write_bytes(original)
        assert archive.get(ref).data == value.data


def test_unsupported_objects_are_never_reduced(tmp_path):
    calls = []
    class Unsafe:
        def __reduce__(self):
            calls.append(True)
            return eval, ("1+1",)
    value = calculation()
    value.data["unsupported"] = Unsafe()
    with CalculationArchive(tmp_path) as archive:
        with pytest.raises(UnsupportedSnapshot):
            archive.put(value)
        assert not calls and archive.info()["snapshots"] == 0
        assert not list((tmp_path / "objects").iterdir())


def test_global_pickle_injection_is_blocked_even_with_a_valid_integrity_tag(tmp_path):
    with CalculationArchive(tmp_path) as archive:
        ref = archive.put(calculation())
    # The application cannot open arbitrary classes/functions through snapshots.
    raw = pickle.dumps(eval)
    key = (tmp_path / ".snapshot-key").read_bytes()
    signature = hmac.new(key, archive_module.MAGIC + raw, hashlib.sha256).digest()
    path = tmp_path / "objects" / (ref.identifier + ".snapshot")
    path.write_bytes(archive_module.MAGIC + signature + raw)
    with sqlite3.connect(tmp_path / "catalog.sqlite3") as db:
        db.execute("UPDATE snapshots SET blob_bytes=? WHERE id=?", (len(archive_module.MAGIC) + 32 + len(raw), ref.identifier))
    with CalculationArchive(tmp_path) as archive:
        with pytest.raises(SnapshotError, match="executable"):
            archive.get(ref)


def test_write_failure_preserves_previous_snapshot_and_clears_pending(tmp_path, monkeypatch):
    with CalculationArchive(tmp_path) as archive:
        one = archive.put(calculation())
        original_replace = archive_module.os.replace
        monkeypatch.setattr(archive_module.os, "replace", lambda *args: (_ for _ in ()).throw(OSError("fixture replace failure")))
        with pytest.raises(OSError):
            archive.put(calculation(2))
        assert archive.info()["snapshots"] == 1 and archive.info()["pending_writes"] == 0
        assert archive.get(one).data["marker"] == 1
        assert len(list((tmp_path / "objects").iterdir())) == 1
        monkeypatch.setattr(archive_module.os, "replace", original_replace)
        assert archive.put(calculation(2))


def test_close_during_write_finishes_the_atomic_save_and_reopens(tmp_path, monkeypatch):
    archive = CalculationArchive(tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = archive._write
    def blocked(value):
        entered.set()
        assert release.wait(10)
        return original(value)
    monkeypatch.setattr(archive, "_write", blocked)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(archive.put, calculation())
        assert entered.wait(5)
        archive.close()
        release.set()
        reference = pending.result(10)
    assert archive.info()["closed"] and archive.info()["resident_calculations"] == 0
    with CalculationArchive(tmp_path) as reopened:
        assert reopened.get(reference).data["marker"] == 1


def test_unrelated_database_and_missing_key_are_preserved(tmp_path):
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    with sqlite3.connect(foreign / "catalog.sqlite3") as db:
        db.execute("CREATE TABLE important (value TEXT)")
        db.execute("INSERT INTO important VALUES ('preserve')")
    with pytest.raises(SnapshotError, match="unrelated"):
        CalculationArchive(foreign)
    with sqlite3.connect(foreign / "catalog.sqlite3") as db:
        assert db.execute("SELECT value FROM important").fetchone()[0] == "preserve"
    with CalculationArchive(tmp_path / "archive") as archive:
        archive.put(calculation())
    (tmp_path / "archive" / ".snapshot-key").unlink()
    with pytest.raises(SnapshotError, match="key is missing"):
        CalculationArchive(tmp_path / "archive")


def test_identifiers_cannot_escape_the_managed_directory(tmp_path):
    with CalculationArchive(tmp_path) as archive:
        for identifier in ["../source.out", "D:/source.out", "a" * 31, "x" * 32]:
            with pytest.raises(SnapshotError):
                archive.get(identifier)


def test_multiple_archive_instances_share_committed_storage(tmp_path):
    with ThreadPoolExecutor(max_workers=2) as pool:
        archives = list(pool.map(lambda _: CalculationArchive(tmp_path, resident_budget_bytes=0), range(2)))
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            one, two = list(pool.map(lambda index: archives[index].put(calculation(index)), range(2)))
        assert one.identifier != two.identifier
        assert archives[0].get(two).data["marker"] == 1
        assert archives[1].get(one).data["marker"] == 0
        assert archives[0].info()["snapshots"] == archives[1].info()["snapshots"] == 2
    finally:
        for archive in archives:
            archive.close()


def test_no_unbounded_dead_owner_bookkeeping(tmp_path):
    with CalculationArchive(tmp_path, resident_budget_bytes=0) as archive:
        for index in range(60):
            archive.put(calculation(index))
        gc.collect()
        assert archive.info()["snapshots"] == 60
        assert archive.info()["resident_calculations"] == archive.info()["weak_owners"] == 0
        assert not archive._weights


def test_values_added_after_size_validation_cannot_execute_reduce(tmp_path, monkeypatch):
    calls = []
    class Unsafe:
        def __reduce__(self):
            calls.append(True)
            return eval, ("1+1",)
    original = archive_module.primitive_graph_bytes
    def mutate(payload):
        weight = original(payload)
        payload["data"]["late"] = Unsafe()
        return weight
    monkeypatch.setattr(archive_module, "primitive_graph_bytes", mutate)
    with CalculationArchive(tmp_path) as archive:
        with pytest.raises(UnsupportedSnapshot):
            archive.put(calculation())
        assert not calls and archive.info()["snapshots"] == 0
        assert not list((tmp_path / "objects").iterdir())


def test_slow_view_destruction_does_not_hold_the_metadata_lock(tmp_path):
    entered, release = threading.Event(), threading.Event()
    class View:
        def __del__(self):
            entered.set()
            release.wait(10)
    archive = CalculationArchive(tmp_path)
    value = calculation()
    value.views.get("test", View)
    archive.put(value)
    del value
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(archive.clear_unpinned)
        try:
            assert entered.wait(5)
            assert archive.info()["resident_calculations"] == 0
            assert archive._lock.acquire(timeout=1)
            archive._lock.release()
        finally:
            release.set()
        pending.result(5)
    assert archive.info()["retiring_bytes"] == 0
    archive.close()
