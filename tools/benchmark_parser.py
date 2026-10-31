"""Fresh-instance parser benchmark with lightweight stage timers and exact data checks.

Private input selections and JSON reports must be supplied outside the checkout.
The OS file cache is uncontrolled; this does not claim cold-disk measurements.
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
    cli.add_argument("--inputs-file", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--repeats", type=int, default=3)
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error("At least one sample is required.")
    sys.path.insert(0, str(args.source_root.resolve()))
    from orca_workbench import service
    from orca_parser import ORCAParser
    from orca_parser.parser_section_registry import get_registered_parser_section_plugins

    report = {"source_root": str(args.source_root.resolve()), "python": sys.version.split()[0],
              "method": "fresh instances, lightweight inclusive stage timers, no exports, OS cache uncontrolled", "results": []}
    for name in json.loads(args.inputs_file.read_text(encoding="utf-8")):
        path = Path(name)
        row = {"path": str(path), "bytes": path.stat().st_size, "samples": []}
        expected = None
        for repeat in range(args.repeats):
            gc.collect()
            before = path.stat()
            times = {}
            def timed(function, key):
                def call(*positional, **keywords):
                    start = perf_counter()
                    try:
                        return function(*positional, **keywords)
                    finally:
                        times[key] = times.get(key, 0.0) + perf_counter() - start
                return call
            with ExitStack() as stack:
                stack.enter_context(patch.object(ORCAParser, "parse", timed(ORCAParser.parse, "parser")))
                for attribute in ["collect_warnings", "build_workbench_summary", "build_provenance_text"]:
                    stack.enter_context(patch.object(service, attribute, timed(getattr(service, attribute), attribute)))
                seen = set()
                for plugin in get_registered_parser_section_plugins():
                    cls = plugin.module_class
                    if cls not in seen:
                        stack.enter_context(patch.object(cls, "parse", timed(cls.parse, "plugin:" + plugin.key)))
                        seen.add(cls)
                start = perf_counter()
                result = service.parse_orca_file(path, export_options=None)
                elapsed = perf_counter() - start
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError("Input changed during benchmark")
            errors = [key for key in result.data if key.endswith("_parse_error")]
            if result.status != "parsed" or errors:
                raise RuntimeError(f"Parser regression: {result.error or errors}")
            if repeat == 0:
                # Reuse parser metadata to make retained heavy sections inspectable.
                row["mo_blocks"] = [
                    {"id": block.get("id"), "status": block.get("status"),
                     "channels": [{"spin": channel.get("spin"), "shape": channel.get("shape"),
                         "status": channel.get("status"),
                         "missing_coefficient_count": channel.get("missing_coefficient_count"),
                         "printed_precision": channel.get("printed_precision")}
                         for channel in block.get("channels", [])]}
                    for block in (result.data.get("molecular_orbitals") or {}).get("blocks", [])
                ]
            canonical = json.dumps(result.data, sort_keys=True, default=str, separators=(",", ":")).encode()
            fingerprint = hashlib.sha256(canonical).hexdigest()
            if expected is not None and fingerprint != expected:
                raise AssertionError("Unstable canonical parser data")
            expected = fingerprint
            row["samples"].append({"seconds": elapsed, "stages_seconds": times})
            result.parser.release_source_lines()
            del canonical, result
            print(json.dumps({"file": path.name, "sample": repeat + 1, "seconds": round(elapsed, 3),
                "provenance_prepare_ms": round(times.get("build_provenance_text", 0) * 1000, 3)}), flush=True)
        row.update(canonical_data_digest=expected, median_seconds=statistics.median(sample["seconds"] for sample in row["samples"]))
        report["results"].append(row)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
