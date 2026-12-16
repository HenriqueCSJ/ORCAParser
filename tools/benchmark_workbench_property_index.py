"""Compare catalog construction from retained responses, alternating source roots.

No parser, HTTP, browser, export, or ORCA calculation is run. Every sample is
reported; fixtures and reports stay outside Git. This measures construction
cost, not complete instrument loading or scientific artifact validity.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter


def load_index(root, name):
    spec = importlib.util.spec_from_file_location(name, root / "orca_workbench/property_views.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.PropertyViewIndex


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--before-root", type=Path, required=True)
    cli.add_argument("--after-root", type=Path, required=True)
    cli.add_argument("--fixtures-dir", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--repeats", type=int, default=9)
    args = cli.parse_args()
    assert args.repeats >= 3
    assert not args.out.resolve().is_relative_to(args.after_root.resolve())
    classes = {name: load_index(root.resolve(), f"property_index_{name}")
               for name, root in (("before", args.before_root), ("after", args.after_root))}
    report = {"before_root": str(args.before_root.resolve()), "after_root": str(args.after_root.resolve()),
              "method": "preloaded retained responses; fresh index per sample; alternating before/after order; no exclusions; OS scheduling uncontrolled", "cases": []}
    for name in ("casscf", "tddft", "frequencies"):
        fixture = json.loads((args.fixtures_dir / f"{name}.json").read_text(encoding="utf-8"))
        payload, job = fixture["properties"], fixture["job"]
        unchanged = json.dumps(payload, ensure_ascii=False)
        samples = {key: [] for key in classes}
        for trial in range(args.repeats):
            indexes = {}
            for key in (("before", "after") if trial % 2 == 0 else ("after", "before")):
                start = perf_counter()
                index = classes[key](payload, job["result_revision"], job)
                elapsed = (perf_counter() - start) * 1000
                samples[key].append(elapsed)
                indexes[key] = index
            old, new = (indexes[key].catalog["tables"] for key in ("before", "after"))
            assert new[:len(old)] == old, "Legacy table metadata changed"
            assert json.dumps(payload, ensure_ascii=False) == unchanged
            del indexes, index
        report["cases"].append({"case": name, "table_counts": {"before": len(old), "after": len(new)},
                                "samples_ms": samples, "medians_ms": {key: statistics.median(value) for key, value in samples.items()}})
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
