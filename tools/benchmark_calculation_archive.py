"""Snapshot IO controls on retained complete D: captures, without reparsing.

Read and verify existing captured data outside timing. Every sample uses a fresh
archive and zero strong cache budget; forced cold reads must reconstruct complete
values while same-owner reads must avoid disk IO. Reports stay outside Git.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter
import weakref


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--expected-report", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--trials", type=int, default=3)
    args = cli.parse_args()
    if args.trials < 1 or args.out.exists() or args.out.resolve().is_relative_to(args.source_root.resolve()):
        cli.error("Use positive trials and a new external report path.")
    sys.path.insert(0, str(args.source_root.resolve()))
    from orca_parser import ORCAParser
    from orca_workbench.calculation_archive import CalculationArchive
    from orca_workbench.result_cache import CanonicalCalculation
    from orca_workbench.service import WorkbenchSummary
    import psutil
    import orca_workbench.calculation_archive as source
    assert Path(source.__file__).resolve().is_relative_to(args.source_root.resolve())
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected = json.loads(args.expected_report.read_text(encoding="utf-8"))["complete_data_digests"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    directory = args.out.parent / (args.out.stem + "-archives")
    directory.mkdir(exist_ok=False)
    process = psutil.Process()
    def no_parse(*args, **kwargs):
        raise AssertionError("Snapshot controls must not rerun scientific extraction.")
    ORCAParser.parse = no_parse
    report = {"schema_version": 1, "status": "running", "samples": [],
        "method": "Retained D: captures; rotated cases; fresh archive/sample; zero strong budget; parse forbidden; full checks outside timing",
        "limits": ["This is snapshot IO, not a current-source-validated service reopen or session recovery",
                   "Original capture JSON does not preserve original container aliases; separate exact-graph tests do",
                   "Estimated Python value weight can overcount atomic aliases; not RSS or allocator memory",
                   "RSS readings are phase endpoints, not sampled peaks; host/OS caches uncontrolled",
                   "Captured source dependency freshness is unknown here; diagnostic artifacts marked non-reusable"]}
    try:
        for trial in range(1, args.trials + 1):
            offset = (trial - 1) % len(cases)
            for case in cases[offset:] + cases[:offset]:
                data = json.loads(Path(case["data"]).read_text(encoding="utf-8"))
                fixture = json.loads(Path(case["fixture"]).read_text(encoding="utf-8"))
                assert digest(data) == expected[case["case"]]
                summary_data = fixture["job"]["summary"]
                summary_data["parsed_sections"] = tuple(summary_data["parsed_sections"])
                value = CanonicalCalculation(data=data, summary=WorkbenchSummary(**summary_data),
                    warnings=tuple(fixture["provenance"]["warnings"]),
                    provenance_text=fixture["provenance"]["text"], reusable=False)
                del fixture, summary_data
                weak = weakref.ref(value)
                root = directory / f"trial-{trial}-{case['case']}"
                with CalculationArchive(root, resident_budget_bytes=0) as archive:
                    before_rss = process.memory_info().rss
                    started = perf_counter()
                    reference = archive.put(value)
                    write_seconds = perf_counter() - started
                    after_write_rss = process.memory_info().rss
                    archive.clear_unpinned()
                    del value, data
                    gc.collect()
                    assert weak() is None and archive.info()["weak_owners"] == 0
                    after_drop_rss = process.memory_info().rss
                    started = perf_counter()
                    restored = archive.get(reference)
                    load_seconds = perf_counter() - started
                    after_load_rss = process.memory_info().rss
                    assert digest(restored.data) == expected[case["case"]]
                    started = perf_counter()
                    same = archive.get(reference)
                    warm_seconds = perf_counter() - started
                    assert same is restored and archive.info()["loads"] == archive.info()["writes"] == 1
                    assert archive.info()["estimated_resident_bytes"] == 0 and not restored.reusable
                    row = {"case": case["case"], "trial": trial, "write_seconds": write_seconds,
                        "cold_load_seconds": load_seconds, "same_owner_seconds": warm_seconds,
                        "blob_bytes": reference.blob_bytes, "estimated_resident_bytes": reference.estimated_resident_bytes,
                        "rss_before_write": before_rss, "rss_after_write": after_write_rss,
                        "rss_after_drop": after_drop_rss, "rss_after_load": after_load_rss,
                        "canonical_data_digest": expected[case["case"]], "archive": archive.info()}
                    del same, restored
                    gc.collect()
                    assert archive.info()["weak_owners"] == 0
                    report["samples"].append(row)
                    print(json.dumps({"case": row["case"], "trial": trial,
                        "write_ms": round(write_seconds * 1000, 3), "load_ms": round(load_seconds * 1000, 3),
                        "blob_bytes": reference.blob_bytes}), flush=True)
                args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["summaries"] = [{"case": case["case"],
            "median_write_seconds": statistics.median(row["write_seconds"] for row in report["samples"] if row["case"] == case["case"]),
            "median_cold_load_seconds": statistics.median(row["cold_load_seconds"] for row in report["samples"] if row["case"] == case["case"]),
            "median_same_owner_seconds": statistics.median(row["same_owner_seconds"] for row in report["samples"] if row["case"] == case["case"])} for case in cases]
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
