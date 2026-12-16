"""Real-output first/repeated opens, with complete data checks outside timing.

The driver also runs against an earlier checkout without the cache. It performs
no ORCA calculations or exports and writes reports only outside the repository.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter
from unittest.mock import patch


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--trials", type=int, default=3)
    cli.add_argument("--reopens", type=int, default=1)
    cli.add_argument("--cache", choices=("on", "off"), required=True)
    args = cli.parse_args()
    if args.trials < 1 or args.reopens < 1:
        cli.error("Use positive trial/reopen counts")
    root = args.source_root.resolve()
    if args.out.resolve().is_relative_to(root):
        cli.error("Reports belong outside the source checkout")
    sys.path.insert(0, str(root))
    from orca_workbench import server, service
    from orca_parser import ORCAParser
    assert Path(service.__file__).resolve().is_relative_to(root)
    cache_type = getattr(service, "ResultCache", None)
    if args.cache == "on" and cache_type is None:
        cli.error("This checkout has no result cache")
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = {"schema_version": 1, "source_root": str(root), "cache": args.cache,
        "trials_per_case": args.trials, "reopens_per_trial": args.reopens,
        "method": "Round-robin cases, fresh per-trial cache; first result retained during reopens; no exports/calculations; complete digest/identity checks after timing",
        "limits": ["OS caches/scheduling uncontrolled; no cold-disk claim", "Cache reopens include full source/dependency freshness checks",
                   "Service and catalog/supporting-view timing are separate; no browser/network/compression", "Retained raw-line bytes are logical object sizes, not measured process memory"],
        "samples": [], "summaries": []}
    expected = {}
    counters = {}

    def counted(function, name):
        def call(*args, **kwargs):
            counters[name] = counters.get(name, 0) + 1
            return function(*args, **kwargs)
        return call

    with ExitStack() as stack:
        stack.enter_context(patch.object(ORCAParser, "parse", counted(ORCAParser.parse, "parse")))
        for name in ["collect_warnings", "build_workbench_summary", "build_provenance_text"]:
            stack.enter_context(patch.object(service, name, counted(getattr(service, name), name)))
        stack.enter_context(patch.object(server.PropertyViewIndex, "_walk", counted(server.PropertyViewIndex._walk, "catalog_walk")))
        stack.enter_context(patch.object(server, "snapshot_view_objects", counted(server.snapshot_view_objects, "snapshots")))
        for trial in range(1, args.trials + 1):
            for item in entries:
                name, path = item["case"], Path(item["path"])
                before = path.stat()
                cache = cache_type() if args.cache == "on" else None
                held, jobs = [], []
                base_data, base_layout = None, None
                for opening in range(args.reopens + 1):
                    counts = dict(counters)
                    events = []
                    keywords = {"progress_callback": lambda stage, message: events.append(stage)}
                    if cache is not None:
                        keywords["result_cache"] = cache
                    start = perf_counter()
                    result = service.parse_orca_file(path, **keywords)
                    elapsed = perf_counter() - start
                    assert result.status == "parsed", result.error
                    held.append(result)
                    # Model/view timing is separate from scientific extraction.
                    job = server.StoredJob(f"bench-{name}-{trial}-{opening}", "benchmark", path)
                    job.finish(result)
                    jobs.append(job)
                    view_start = perf_counter()
                    index = job.property_index()
                    job.supporting_views()
                    view_seconds = perf_counter() - view_start
                    assert index.catalog["job"]["id"] == job.id and index.revision == 1
                    if opening == 0:
                        base_data, base_layout = result.data, index
                    elif cache is not None:
                        assert result.data is base_data and index._tables is base_layout._tables
                        assert index._queries is base_layout._queries
                    canonical = json.dumps(result.data, sort_keys=True, default=str, separators=(",", ":")).encode()
                    digest = hashlib.sha256(canonical).hexdigest()
                    expected.setdefault(name, digest)
                    assert expected[name] == digest, f"Complete data changed: {name}"
                    lines = getattr(result.parser, "_lines", [])
                    raw_bytes = sys.getsizeof(lines) + sum(sys.getsizeof(line) for line in lines)
                    row = {"case": name, "trial": trial, "opening": opening, "phase": "first" if opening == 0 else "reopen",
                           "seconds": elapsed, "views_seconds": view_seconds, "stages": events,
                           "calls": {key: value - counts.get(key, 0) for key, value in counters.items()},
                           "retained_source_lines": len(lines), "retained_source_line_object_bytes": raw_bytes,
                           "canonical_data_digest": digest, "canonical_json_bytes": len(canonical),
                           "same_data_owner": result.data is base_data, "cache_info": cache.info() if cache is not None else None}
                    if cache is not None and opening:
                        assert row["calls"].get("parse", 0) == 0
                        assert all(row["calls"].get(key, 0) == 0 for key in
                                   ["collect_warnings", "build_workbench_summary", "build_provenance_text", "catalog_walk", "snapshots"])
                    report["samples"].append(row)
                    print(json.dumps({"case": name, "trial": trial, "opening": opening, "seconds": round(elapsed, 5),
                                      "views_ms": round(view_seconds * 1000, 3), "parse_calls": row["calls"].get("parse", 0)}), flush=True)
                    del canonical
                after = path.stat()
                assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), "Source changed during benchmark"
                if cache is not None:
                    assert cache.info()["builds"] == 1
                report["summaries"] = summarize(report["samples"])
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
                held.clear(); jobs.clear()
                result = job = index = cache = base_data = base_layout = None
                gc.collect()
    report["status"] = "passed"
    report["complete_data_digests"] = expected
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


def summarize(samples):
    groups = {}
    for item in samples:
        groups.setdefault((item["case"], item["phase"]), []).append(item)
    return [{"case": name, "phase": phase, "samples_seconds": [row["seconds"] for row in rows],
             "median_seconds": statistics.median(row["seconds"] for row in rows),
             "median_views_seconds": statistics.median(row["views_seconds"] for row in rows)}
            for (name, phase), rows in groups.items()]


if __name__ == "__main__":
    main()
