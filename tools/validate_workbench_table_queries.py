"""Prepare independent JS/Python query controls from retained response fixtures.

No ORCA parsing/calculations or scientific artifact approval. Every original
table is paged completely and queried globally; output contains source positions
and specs, never another copy of the complete scientific records.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import random
import struct
import sys


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--fixtures-dir", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    assert not args.out.resolve().is_relative_to(args.source_root.resolve())
    sys.path.insert(0, str(args.source_root.resolve()))
    from orca_workbench.property_views import PropertyViewIndex
    from orca_workbench.table_queries import search_text
    report = {"method": "retained responses; complete pages and global query source positions; actual JS owner checks separately", "cases": []}
    for name in ("casscf", "tddft", "frequencies"):
        fixture = json.loads((args.fixtures_dir / f"{name}.json").read_text(encoding="utf-8"))
        payload = fixture["properties"]
        original = json.dumps(payload, ensure_ascii=False)
        index = PropertyViewIndex(payload, fixture["catalog"]["revision"], fixture["job"])
        assert index.catalog == fixture["catalog"]
        queries, records = [], 0
        for descriptor in index.catalog["tables"]:
            table_id = descriptor["id"]
            old = index.table(table_id, limit=10000)
            assert old["total_rows"] <= 10000
            page = index.query_table(table_id, limit=10000)
            assert page["rows"] == old["rows"] and page["source_rows"] == old["source_rows"]
            assert all(a is b for a, b in zip(page["rows"], old["rows"]))
            records += len(old["rows"])
            last = old["rows"][-1]
            text = next((search_text(last.get(column))[:40] for column in descriptor["columns"]
                         if isinstance(last.get(column), (str, int, float)) and search_text(last.get(column)).strip()), "")
            specs = [("", None, False), (text, None, False), ("absent_control_7d53", None, False),
                     ("", descriptor["columns"][0], False), ("", descriptor["columns"][0], True),
                     ("", descriptor["columns"][-1], False)]
            for term, sort, descending in specs:
                result = index.query_table(table_id, limit=10000, query=term, sort=sort, descending=descending)
                queries.append({"table": table_id, "spec": {key: result["query"][key] for key in ("text", "sort", "descending")},
                                "source_rows": result["source_rows"], "matched_rows": result["matched_rows"]})
        assert json.dumps(payload, ensure_ascii=False) == original
        report["cases"].append({"case": name, "tables": len(index.catalog["tables"]), "records": records, "queries": queries})
    rng = random.Random(20261031)
    values = [None, False, True, -0.0, 1.0, 1e-6, 1e-7, 1e20, 1e21, 1000000000000000100,
              9007199254740993, {"10": 1.0, "2": -0.0, "u": "µ Δ", "nested": [None, False, 1e-7]}]
    for _ in range(20000):
        value = struct.unpack(">d", rng.randbytes(8))[0]
        if math.isfinite(value):
            values.append(value)
    report["cell_text"] = {"values": values, "expected": [search_text(value) for value in values]}
    args.out.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({"cases": [{key: value for key, value in case.items() if key != "queries"}
                               | {"queries": len(case["queries"])} for case in report["cases"]], "cell_text_cases": len(values)}))


if __name__ == "__main__":
    main()
