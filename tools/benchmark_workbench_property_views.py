"""Measure complete HTTP responses from saved canonical data, without parsing.

The fixture directory contains manifest.json and CASE.json/CASE-canonical.json
from a previously verified parser run. Reports and optional reconstructed table
data must stay outside Git. Timing does not include browser rendering or parsing.
The same driver supports an older source root for full-response controls.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--fixtures-dir", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--projection-out", type=Path)
    cli.add_argument("--repeats", type=int, default=7)
    cli.add_argument("--full-only", action="store_true", help="Measure the legacy path without building/retaining scoped views")
    args = cli.parse_args()
    if args.repeats < 3:
        cli.error("Use at least three request samples.")
    sys.path.insert(0, str(args.source_root.resolve()))
    from fastapi.testclient import TestClient
    from orca_workbench import server, service
    assert Path(server.__file__).resolve().is_relative_to(args.source_root.resolve()), "Wrong source root imported"

    report = {
        "source_root": str(args.source_root.resolve()),
        "repeats": args.repeats,
        "full_only": args.full_only,
        "method": "Saved verified canonical data; complete TestClient responses; rotated endpoint order; cold catalog separate; no browser, network, ORCA parse or exports; OS scheduling uncontrolled",
        "cases": [],
    }
    projections = {"cases": []}
    for entry in json.loads((args.fixtures_dir / "manifest.json").read_text(encoding="utf-8")):
        name = entry["case"]
        fixture = json.loads((args.fixtures_dir / f"{name}.json").read_text(encoding="utf-8"))
        data = json.loads((args.fixtures_dir / f"{name}-canonical.json").read_text(encoding="utf-8"))
        assert server._parsed_property_payload(data) == fixture["properties"], f"Fixtures disagree: {name}"
        # Canonical comparison files sort keys. Restore the original captured
        # response's nested member/column order before replaying the full tree;
        # the browser's stable table identities depend on that order.
        data.update(fixture["properties"]["properties"])
        app = server.create_app()
        store = app.state.workbench_store
        job = server.StoredJob("benchmark", "benchmark", Path(entry["path"]))
        job.finish(service.WorkbenchResult(
            path=job.path, status="parsed", data=data,
            summary=service.WorkbenchSummary(**fixture["job"]["summary"]),
            warnings=fixture["job"].get("warnings", []),
        ))
        store._jobs[job.id] = job
        row = {"case": name, "source_bytes": entry["bytes"], "endpoints": {}}
        try:
            with TestClient(app) as client:
                url = f"/api/jobs/{job.id}/properties"
                # Untimed equivalence and transport capability negotiation.
                full = client.get(url)
                full.raise_for_status()
                assert full.json() == fixture["properties"], f"Full payload changed: {name}"
                catalog = {}
                cold_seconds = None
                if not args.full_only:
                    started = perf_counter()
                    first_catalog = client.get(url, headers={"X-Workbench-View": "catalog"})
                    cold_seconds = perf_counter() - started
                    first_catalog.raise_for_status()
                    catalog = first_catalog.json()
                scoped = catalog.get("schema") == "orca-workbench/property-catalog.v1"
                row["scoped_protocol"] = scoped
                specs = {"full": {}}
                if scoped:
                    row["cold_catalog_seconds"] = cold_seconds
                    revision = catalog["revision"]
                    section = {"frequencies": "vibrations"}.get(name, name)
                    assert section in catalog["property_keys"]
                    largest = max(catalog["tables"], key=lambda table: table["row_count"])
                    row["section_key"] = section
                    row["paged_table_id"] = largest["id"]
                    row["paged_table_rows"] = largest["row_count"]
                    row["table_count"] = len(catalog["tables"])
                    specs.update({
                        "catalog": {"headers": {"X-Workbench-View": "catalog"}},
                        "section": {"params": {"keys": section, "revision": revision}},
                        "table_page_200": {"params": {"table": largest["id"], "revision": revision, "limit": 200}},
                    })
                    if catalog.get("property_fields", {}).get("schema") == "orca-workbench/property-fields.v1":
                        description = next(item for item in catalog["sections"] if item["key"] == section)
                        if description["kind"] == "object":
                            field_groups = {"fields_all": description["fields"]}
                            if "spectra" in description["fields"]:
                                field_groups["fields_spectra"] = ["spectra"]
                                field_groups["fields_analysis"] = [field for field in description["fields"] if field != "spectra"]
                            for label, fields in field_groups.items():
                                specs[label] = {"method": "POST", "url": f"/api/jobs/{job.id}/property-fields",
                                                "json": {"revision": revision, "property_key": section, "fields": fields}}
                    if catalog.get("table_queries", {}).get("schema") == "orca-workbench/table-query.v1":
                        query = {"view": "table-query", "table": largest["id"], "revision": revision, "limit": 50}
                        specs.update({
                            "table_query_50": {"params": query},
                            "table_sorted_50": {"params": {**query, "sort": largest["columns"][0]}},
                            "table_search_50": {"params": {**query, "q": "absent_search_control_7d53"}},
                        })
                        row["cold_query_seconds"] = {}
                        for key in ("table_query_50", "table_sorted_50", "table_search_50"):
                            started = perf_counter()
                            response = client.get(url, **specs[key])
                            row["cold_query_seconds"][key] = perf_counter() - started
                            response.raise_for_status()
                samples = {key: [] for key in specs}
                bodies = {}
                names = list(specs)
                for trial in range(args.repeats):
                    order = names[trial % len(names):] + names[:trial % len(names)]
                    for key in order:
                        started = perf_counter()
                        spec = specs[key]
                        response = client.request(spec.get("method", "GET"), spec.get("url", url),
                                                  **{key: value for key, value in spec.items() if key not in {"method", "url"}})
                        elapsed = perf_counter() - started
                        response.raise_for_status()
                        if key in bodies:
                            assert response.content == bodies[key], f"Unstable response: {name}/{key}"
                        bodies[key] = response.content
                        samples[key].append(elapsed)
                for key in names:
                    row["endpoints"][key] = {
                        "samples_seconds": samples[key],
                        "median_seconds": statistics.median(samples[key]),
                        "maximum_seconds": max(samples[key]),
                        "response_bytes": len(bodies[key]),
                    }
                # Correctness follows timing; this work cannot inflate samples.
                if scoped:
                    assembled = {}
                    for key in catalog["property_keys"]:
                        response = client.get(url, params={"keys": key, "revision": revision})
                        response.raise_for_status()
                        payload = response.json()
                        assert payload["revision"] == revision and payload["property_keys"] == [key]
                        assembled.update(payload["properties"])
                    assert assembled == fixture["properties"]["properties"], f"Section reconstruction changed: {name}"
                    if catalog.get("property_fields"):
                        for description in catalog["sections"]:
                            if description["kind"] != "object":
                                continue
                            projected = {}
                            for fields in [description["fields"][::2], description["fields"][1::2]]:
                                response = client.post(f"/api/jobs/{job.id}/property-fields", json={
                                    "revision": revision, "property_key": description["key"], "fields": fields})
                                response.raise_for_status()
                                payload = response.json()
                                assert payload["field_names"] == fields
                                projected.update(payload["fields"])
                            assert projected == assembled[description["key"]], f"Field reconstruction changed: {name}/{description['key']}"
                        row["full_and_field_reconstruction_equal"] = True
                    tables = []
                    for descriptor in catalog["tables"]:
                        records, source_rows = [], []
                        for offset in range(0, descriptor["row_count"], 10000):
                            response = client.get(url, params={"table": descriptor["id"], "revision": revision, "offset": offset, "limit": 10000})
                            response.raise_for_status()
                            page = response.json()
                            assert page["revision"] == revision and page["table"] == descriptor
                            assert page["total_rows"] == descriptor["row_count"]
                            records.extend(page["rows"])
                            source_rows.extend(page["source_rows"])
                        assert len(records) == descriptor["row_count"]
                        tables.append({**descriptor, "rows": records, "source_rows": source_rows})
                    row["full_and_section_reconstruction_equal"] = True
                    projections["cases"].append({"case": name, "tables": tables, "catalog": catalog})
        finally:
            store._executor.shutdown(wait=True)
        report["cases"].append(row)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if args.projection_out:
            args.projection_out.parent.mkdir(parents=True, exist_ok=True)
            args.projection_out.write_text(json.dumps(projections, separators=(",", ":")), encoding="utf-8")
        print(json.dumps({"case": name, "scoped": scoped, "endpoint_medians_ms": {
            key: round(value["median_seconds"] * 1000, 3) for key, value in row["endpoints"].items()
        }, "response_bytes": {key: value["response_bytes"] for key, value in row["endpoints"].items()}}), flush=True)
        del data, fixture, app, store, job
        gc.collect()


if __name__ == "__main__":
    main()
