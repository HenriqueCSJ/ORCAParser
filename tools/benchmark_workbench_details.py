"""Reproducible result-loading benchmark; private input lists/results stay external.

Run the same harness against a checkpoint with --source-root and the working
tree. Fresh parser instances; OS file caches are uncontrolled. No ORCA exports
or scientific calculations are run. Payload digests permit exact comparisons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter
from unittest.mock import patch


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--inputs-file", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--repeats", type=int, default=7)
    args = cli.parse_args()
    if args.repeats < 2:
        cli.error("Use at least two request samples.")
    sys.path.insert(0, str(args.source_root.resolve()))
    from fastapi.testclient import TestClient
    from orca_workbench import server, service

    report = {"source_root": str(args.source_root.resolve()), "request_repeats": args.repeats,
              "method": "fresh parser; no exports; TestClient full response; OS caches uncontrolled", "results": []}
    for name in json.loads(args.inputs_file.read_text(encoding="utf-8")):
        path = Path(name)
        started = perf_counter()
        result = service.parse_orca_file(path, export_options=None)
        parse_seconds = perf_counter() - started
        if result.status != "parsed":
            raise RuntimeError(f"Benchmark parse failed: {path}: {result.error}")
        row = {"path": str(path), "bytes": path.stat().st_size, "parse_seconds": parse_seconds,
               "canonical_data_digest": digest(result.data), "warning_count": len(result.warnings), "endpoints": {}}
        app = server.create_app()
        store = app.state.workbench_store
        job = server.StoredJob("benchmark", "benchmark", path)
        job.finish(result)
        store._jobs[job.id] = job
        try:
            with TestClient(app) as client:
                for endpoint in ["provenance", "snapshots", "properties"]:
                    samples = []
                    expected = None
                    with patch.object(service, "collect_warnings", wraps=service.collect_warnings) as warnings:
                        for _ in range(args.repeats):
                            started = perf_counter()
                            response = client.get(f"/api/jobs/{job.id}/{endpoint}")
                            samples.append(perf_counter() - started)
                            response.raise_for_status()
                            payload = digest(response.json())
                            if expected is not None and payload != expected:
                                raise AssertionError(f"Unstable {endpoint} payload")
                            expected = payload
                    row["endpoints"][endpoint] = {"samples_seconds": samples, "median_seconds": statistics.median(samples),
                        "maximum_seconds": max(samples), "response_bytes": len(response.content),
                        "payload_digest": expected, "warning_tree_walks": warnings.call_count}
        finally:
            store._executor.shutdown(wait=True)
        result.parser.release_source_lines()
        report["results"].append(row)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"file": path.name, "parse_seconds": round(parse_seconds, 3),
            "endpoint_medians_ms": {k: round(v["median_seconds"] * 1000, 2) for k,v in row["endpoints"].items()}}), flush=True)


if __name__ == "__main__":
    main()
