"""Scoped transport preserves full data, table identity and result ownership."""

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import threading

from fastapi.testclient import TestClient
from fastapi.encoders import jsonable_encoder
import pytest

from orca_workbench import server
from orca_workbench.property_views import PropertyViewIndex, parsed_property_payload
from orca_workbench.service import WorkbenchResult, WorkbenchSummary


def result(label="a"):
    return WorkbenchResult(
        path=Path(f"{label}.out"), status="parsed",
        summary=WorkbenchSummary(source_file=f"{label}.out", file_name=f"{label}.out"),
        data={
            "source_file": label,
            "context": {"private": "hidden"},
            "molecular_orbitals": {"coefficients": [[1.0]]},
            "basis_definitions": {"primitives": [1.0]},
            "nbo_parse_error": "hidden error",
            "empty": [],
            "job_snapshot": {"label": label},
            "scf": {"energy": -1.2000000000000002, "iterations": [
                {"iteration": 7, "energy": -0.0, "text": "1.234567890123456789"},
                {"iteration": 9, "energy": 1e-310, "missing": None},
            ]},
            "extension": {"a.b": [False, {"atom": 0, "value": 0.0}, None, {},
                                      {"atom": 4, "extra": [1, 2]}]},
        },
    )


@pytest.fixture
def api():
    app = server.create_app()
    store = app.state.workbench_store
    item = result()
    job = server.StoredJob("a", "batch", item.path)
    job.finish(item)
    store._jobs[job.id] = job
    try:
        with TestClient(app) as client:
            yield client, job
    finally:
        store._executor.shutdown(wait=True)


def test_legacy_full_route_remains_exact_and_does_not_build_catalog(api, monkeypatch):
    client, job = api
    def forbidden(*args):
        raise AssertionError("Legacy full requests must not construct a catalog")
    monkeypatch.setattr(server, "PropertyViewIndex", forbidden)
    expected = parsed_property_payload(job.result.data)
    for params in ({}, {"view": "full"}):
        response = client.get("/api/jobs/a/properties", params=params)
        assert response.status_code == 200
        assert response.json() == expected
        assert "schema" not in response.json()
    assert client.get("/api/jobs/a").json()["result_revision"] == 1


def test_catalog_is_compact_anchored_and_scopes_preserve_complete_values(api):
    client, job = api
    url = "/api/jobs/a/properties"
    response = client.get(url, headers={"X-Workbench-View": "catalog"})
    catalog = response.json()
    assert response.status_code == 200
    assert catalog["schema"] == "orca-workbench/property-catalog.v1"
    assert catalog["revision"] == catalog["job"]["result_revision"] == 1
    assert catalog["job"] == jsonable_encoder(server.job_payload(job))
    assert catalog["property_keys"] == ["job_snapshot", "scf", "extension"]
    assert catalog["retained_backend_sections"] == ["molecular_orbitals", "basis_definitions"]
    assert catalog["sections"][1] == {"key": "scf", "kind": "object", "fields": ["energy", "iterations"]}
    assert all("rows" not in table for table in catalog["tables"])
    assert "1.234567890123456789" not in response.text
    assert "coefficients" not in response.text
    assert client.get(url, params={"view": "catalog"}).json() == catalog

    scoped = client.get(url, params=[("keys", "extension"), ("keys", "scf"), ("keys", "scf"), ("revision", 1)])
    assert scoped.status_code == 200
    assert scoped.json()["property_keys"] == ["scf", "extension"]
    assert scoped.json()["properties"] == {key: job.result.data[key] for key in ["scf", "extension"]}
    whole = client.get(url, params={"view": "scope", "revision": 1}).json()
    assert whole["properties"] == client.get(url).json()["properties"]
    assert job.property_index().scope([])["properties"] == {}


def test_complete_field_projection_retains_native_order_references_and_precision(api):
    client, job = api
    index = job.property_index()
    assert index.catalog["property_fields"] == {"schema": "orca-workbench/property-fields.v1"}
    projected = index.fields("scf", ["iterations", "energy", "energy"])
    assert projected["field_names"] == ["energy", "iterations"]
    assert projected["fields"]["iterations"] is job.result.data["scf"]["iterations"]
    assert math.copysign(1, projected["fields"]["iterations"][0]["energy"]) == -1
    response = client.post("/api/jobs/a/property-fields", json={"revision": 1, "property_key": "scf", "fields": ["iterations"]})
    assert response.status_code == 200
    assert response.json() == {"schema": "orca-workbench/property-fields.v1", "revision": 1,
                               "property_key": "scf", "field_names": ["iterations"],
                               "fields": {"iterations": job.result.data["scf"]["iterations"]}}
    assert math.copysign(1, response.json()["fields"]["iterations"][0]["energy"]) == -1
    dotted = client.post("/api/jobs/a/property-fields", json={"revision": 1, "property_key": "extension", "fields": ["a.b"]})
    assert dotted.json()["fields"]["a.b"] == job.result.data["extension"]["a.b"]
    assert index.fields("scf", [])["fields"] == {}


@pytest.mark.parametrize("key,fields,status", [
    ("molecular_orbitals", ["coefficients"], 400), ("absent", [], 400),
    ("scf", ["missing"], 400), ("scf", ["iterations", "missing"], 400),
])
def test_field_projection_rejects_hidden_or_unavailable_members(api, key, fields, status):
    client, _ = api
    assert client.post("/api/jobs/a/property-fields", json={"revision": 1, "property_key": key, "fields": fields}).status_code == status


def test_fields_validate_revision_before_and_after_projection(api, monkeypatch):
    client, job = api
    url, body = "/api/jobs/a/property-fields", {"revision": 1, "property_key": "scf", "fields": ["energy"]}
    assert client.post(url, json={**body, "revision": 0}).status_code == 409
    assert client.post(url, json={"property_key": "scf", "fields": []}).status_code == 422
    index = job.property_index()
    original = index.fields
    def replace_during_read(*args):
        response = original(*args)
        job.finish(result("replacement"))
        return response
    monkeypatch.setattr(index, "fields", replace_during_read)
    assert client.post(url, json=body).status_code == 409
    assert client.post(url, json={**body, "revision": 2}).status_code == 200
    job.finish(WorkbenchResult(path=job.path, status="failed", error="failed revision"))
    assert client.post(url, json={**body, "revision": 3}).status_code == 409


def test_nonobject_fields_and_json_member_names():
    values = {"plugin": {"z": -0.0, "2": [{"value": 1e-310}], "1": None, "__proto__": {"native": True}},
              "array": [{"a": 1}], "scalar": 1}
    index = PropertyViewIndex(parsed_property_payload(values), 7, {})
    assert index.fields("plugin", ["__proto__", "1", "z", "2"])["field_names"] == ["1", "2", "z", "__proto__"]
    assert index.fields("plugin", ["2"])["fields"]["2"] is values["plugin"]["2"]
    for key in ["array", "scalar"]:
        with pytest.raises(ValueError, match="object"):
            index.fields(key, [])


def test_pages_reconstruct_records_with_complete_columns_and_source_indices(api):
    client, _ = api
    url = "/api/jobs/a/properties"
    catalog = client.get(url, params={"view": "catalog"}).json()
    mixed = catalog["tables"][1]
    assert mixed == {
        "id": "extension:extension.a.b:1", "propertyKey": "extension", "path": "extension.a.b",
        "segments": ["a.b"], "columns": ["atom", "value", "extra"],
        "row_count": 3, "all_rows_are_objects": False,
    }
    rows, positions = [], []
    for offset in range(4):
        response = client.get(url, params={"table": mixed["id"], "revision": 1, "offset": offset, "limit": 1})
        assert response.status_code == 200
        page = response.json()
        assert page["table"] == mixed
        assert page["total_rows"] == 3
        rows.extend(page["rows"])
        positions.extend(page["source_rows"])
    assert rows == [{"atom": 0, "value": 0.0}, {}, {"atom": 4, "extra": [1, 2]}]
    assert positions == [1, 3, 4]
    table_id = catalog["tables"][0]["id"]
    response = client.get(url, params={"view": "table", "table": table_id, "revision": 1})
    assert response.status_code == 200
    page = response.json()
    assert page["source_rows"] == [0, 1]
    assert math.copysign(1.0, page["rows"][0]["energy"]) == -1
    assert page["rows"][0]["text"] == "1.234567890123456789"
    assert page["rows"][1]["energy"] == 1e-310
    assert page["rows"][1]["missing"] is None
    assert client.get(url, params={"table": table_id, "revision": 1, "offset": 999}).json()["rows"] == []


def test_traversal_matches_json_numeric_keys_aliases_tuples_and_array_boundaries():
    shared = [{"10": "ten", "2": "two", "x": 1, "01": 1}, {"3": 0, "2": 1}]
    duplicate = {1: [{"old": True}], "1": [{"new": True}], None: [{"null": True}]}
    value = {"10": shared, "2": shared, "other": duplicate,
             "tuple": ({"record": 1},), "array": [[{"not_a_table": True}]], "empty": [{}]}
    # A cycle should terminate; an alias at a second path remains a second table.
    value["cycle"] = value
    index = PropertyViewIndex(parsed_property_payload({"plugin": value}), 7, {})
    tables = index.catalog["tables"]
    assert [table["path"] for table in tables] == [
        "plugin.2", "plugin.10", "plugin.other.1", "plugin.other.null", "plugin.tuple"]
    assert tables[0]["columns"] == ["2", "10", "x", "01", "3"]
    assert index.table(tables[2]["id"])["rows"] == [{"new": True}]
    assert index.table(tables[3]["id"])["rows"] == [{"null": True}]
    assert index.table(tables[4]["id"])["rows"] == [{"record": 1}]
    with pytest.raises(ValueError):
        index.table(tables[0]["id"], offset=-1)
    with pytest.raises(ValueError):
        index.table(tables[0]["id"], limit=10001)


def test_named_plugin_blocks_append_tables_with_native_paths_and_complete_pages():
    rows = [None, {"from_root": 0, "to_root": 1, "energy_eV": 3.0, "oscillator_strength": 0.0}, {}]
    block = {"key": "method-a", "title": "Native UV, CD data", "absorption": rows,
             "extra": {"cd": [{"rotatory_strength_1e40_cgs": -0.3, "energy_eV": 3.0}]}}
    # Unknown producers participate through shape, including dotted keys and
    # a non-record preceding the named block. Old flat table IDs stay intact.
    payload = parsed_property_payload({"future_plugin": {"bundles.v1": [False, block], "flat": [{"n": 1}]}})
    index = PropertyViewIndex(payload, 9, {})
    tables = index.catalog["tables"]
    assert [table["path"] for table in tables] == ["future_plugin.bundles.v1", "future_plugin.flat",
        "future_plugin.bundles.v1.1.absorption", "future_plugin.bundles.v1.1.extra.cd"]
    assert tables[1]["id"] == "future_plugin:future_plugin.flat:1"
    assert tables[2]["segments"] == ["bundles.v1", "1", "absorption"]
    assert tables[2]["block"] == {"key": "method-a", "title": "Native UV, CD data", "segments": ["bundles.v1", "1"]}
    page = index.table(tables[2]["id"], 0, 1)
    assert page["rows"] == [rows[1]] and page["source_rows"] == [1]
    assert page["rows"][0] is rows[1]
    assert index.table(tables[2]["id"], 1, 1)["rows"] == [{}]
    assert index.table(tables[3]["id"])["rows"][0]["rotatory_strength_1e40_cgs"] == -0.3


def test_named_block_cycles_terminate_and_ordinary_atomic_rows_do_not_expand():
    named = {"key": "a", "title": "Spectrum", "rows": [{"energy_eV": 1, "intensity": 1}]}
    named["cycle"] = named
    value = {"blocks": [named], "atomic": [{"atom": 0, "orbitals": [{"charge": 1}]}]}
    named["parent"] = value
    tables = PropertyViewIndex(parsed_property_payload({"plugin": value}), 1, {}).catalog["tables"]
    assert [table["path"] for table in tables] == ["plugin.blocks", "plugin.atomic", "plugin.blocks.0.rows"]


@pytest.mark.parametrize(("params", "status"), [
    ({"view": "unknown"}, 400),
    ({"view": ""}, 400),
    ({"view": "full", "keys": "scf"}, 400),
    ({"view": "catalog", "table": "missing"}, 400),
    ({"view": "catalog", "offset": 1}, 400),
    ({"view": "scope"}, 400),
    ({"keys": "scf"}, 400),
    ({"view": "table", "revision": 1}, 400),
    ({"table": "missing"}, 400),
    ({"table": "missing", "revision": 1}, 404),
    ({"keys": "molecular_orbitals", "revision": 1}, 400),
    ({"keys": "missing", "revision": 1}, 400),
    ({"revision": 1}, 400),
    ({"view": "catalog", "revision": -1}, 422),
    ({"table": "missing", "revision": 1, "offset": -1}, 422),
    ({"table": "missing", "revision": 1, "limit": 0}, 422),
    ({"table": "missing", "revision": 1, "limit": 10001}, 422),
])
def test_protocol_rejects_ambiguous_hidden_and_invalid_requests(api, params, status):
    client, _ = api
    assert client.get("/api/jobs/a/properties", params=params).status_code == status


def test_revision_replacement_and_failed_result_cannot_leak_old_data(api):
    client, job = api
    url = "/api/jobs/a/properties"
    catalog = client.get(url, params={"view": "catalog"}).json()
    assert client.get(url, params={"view": "scope", "revision": 1}).status_code == 200
    job.finish(result("b"))
    for params in ({"view": "scope"}, {"view": "catalog"}, {"table": catalog["tables"][0]["id"]}):
        assert client.get(url, params={**params, "revision": 1}).status_code == 409
    current = client.get(url, params={"view": "catalog"}).json()
    assert current["revision"] == 2
    assert current["job"]["summary"]["file_name"] == "b.out"
    assert client.get(url, params={"keys": "job_snapshot", "revision": 2}).json()["properties"] == {"job_snapshot": {"label": "b"}}
    job.finish(WorkbenchResult(path=job.path, status="failed", error="failed revision"))
    failed = client.get(url, params={"view": "catalog"}).json()
    assert failed["revision"] == 3 and failed["job"]["status"] == "failed"
    assert failed["property_keys"] == failed["tables"] == []
    assert client.get(url, params={"view": "scope", "revision": 3}).status_code == 409
    assert client.get(url).json() == {"properties": {}, "property_keys": []}
    assert client.get(url, params={"view": "catalog"}, headers={"X-Workbench-View": "full"}).status_code == 400


def test_unfinished_catalog_reflects_progress_and_unknown_job_is_404(api):
    client, job = api
    pending = server.StoredJob("pending", "batch", job.path)
    client.app.state.workbench_store._jobs[pending.id] = pending
    url = "/api/jobs/pending/properties"
    first = client.get(url, params={"view": "catalog"}).json()
    assert first["revision"] == 0 and first["job"]["status"] == "queued"
    pending.start()
    second = client.get(url, params={"view": "catalog"}).json()
    assert second["job"]["status"] == "running"
    assert client.get("/api/jobs/unknown/properties", params={"view": "catalog"}).status_code == 404


def test_concurrent_catalog_requests_share_one_build(monkeypatch):
    job = server.StoredJob("a", "batch", Path("a.out"))
    job.finish(result())
    original = server.PropertyViewIndex
    calls = []
    barrier = threading.Barrier(8)
    entered, release = threading.Event(), threading.Event()
    def build(*args):
        calls.append(args[1])
        entered.set()
        assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(server, "PropertyViewIndex", build)
    def read():
        barrier.wait(5)
        return job.property_index()
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending = [pool.submit(read) for _ in range(8)]
        assert entered.wait(5)
        assert calls == [1]
        release.set()
        indices = [future.result(5) for future in pending]
    assert calls == [1]
    assert all(index is indices[0] for index in indices)


@pytest.mark.parametrize("same_object", [False, True])
def test_replacement_during_build_discards_stale_catalog_and_keeps_progress_free(monkeypatch, same_object):
    job = server.StoredJob("a", "batch", Path("a.out"))
    item = result()
    job.finish(item)
    original = server.PropertyViewIndex
    entered, release = threading.Event(), threading.Event()
    calls = []
    def build(*args):
        calls.append(args[1])
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(server, "PropertyViewIndex", build)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(job.property_index)
        assert entered.wait(5)
        pool.submit(job.report_progress, "testing", "Progress is writable").result(1)
        pool.submit(job.finish, item if same_object else result("b")).result(1)
        release.set()
        index = pending.result(5)
    assert calls == [1, 2]
    assert index.revision == index.catalog["job"]["result_revision"] == 2
    assert index.catalog["job"]["summary"]["file_name"] == ("a.out" if same_object else "b.out")
    assert job.property_index() is index


def test_failed_catalog_build_can_retry_and_snapshots_remain_unmodified(monkeypatch):
    job = server.StoredJob("a", "batch", Path("a.out"))
    item = result()
    job.finish(item)
    before = json.dumps(item.data)
    original = server.PropertyViewIndex
    def fail(*args):
        raise RuntimeError("transient build failure")
    monkeypatch.setattr(server, "PropertyViewIndex", fail)
    with pytest.raises(RuntimeError, match="transient"):
        job.property_index()
    assert job._property_index is None
    monkeypatch.setattr(server, "PropertyViewIndex", original)
    index = job.property_index()
    assert index.scope()["properties"]["scf"] is item.data["scf"]
    assert json.dumps(item.data) == before


def test_stale_requests_do_not_start_an_unused_catalog_build(api, monkeypatch):
    client, job = api
    job.finish(result("b"))
    def forbidden(*args):
        raise AssertionError("Known stale revisions must not build a catalog")
    monkeypatch.setattr(server, "PropertyViewIndex", forbidden)
    assert client.get("/api/jobs/a/properties", params={"keys": "scf", "revision": 1}).status_code == 409


def test_scoped_http_request_rechecks_revision_after_a_replaced_inflight_build(api, monkeypatch):
    client, job = api
    original = server.PropertyViewIndex
    entered, release = threading.Event(), threading.Event()
    def build(*args):
        if args[1] == 1:
            entered.set()
            assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(server, "PropertyViewIndex", build)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(client.get, "/api/jobs/a/properties", params={"keys": "scf", "revision": 1})
        assert entered.wait(5)
        job.finish(result("b"))
        release.set()
        response = pending.result(5)
    assert response.status_code == 409
    assert "properties" not in response.json()
    assert job.property_index().revision == 2


def test_supporting_routes_optionally_check_the_same_result_revision(api):
    client, job = api
    for endpoint in ("provenance", "snapshots"):
        ordinary = client.get(f"/api/jobs/a/{endpoint}")
        scoped = client.get(f"/api/jobs/a/{endpoint}", params={"revision": 1})
        assert ordinary.status_code == scoped.status_code == 200
        assert ordinary.json() == scoped.json()
    job.finish(result("b"))
    for endpoint in ("provenance", "snapshots"):
        assert client.get(f"/api/jobs/a/{endpoint}", params={"revision": 1}).status_code == 409
        assert client.get(f"/api/jobs/a/{endpoint}", params={"revision": 2}).status_code == 200


def test_supporting_revision_check_rejects_replacement_during_preparation(api, monkeypatch):
    client, job = api
    original = server.build_provenance_text
    entered, release = threading.Event(), threading.Event()
    def build(data):
        if data["source_file"] == "a":
            entered.set()
            assert release.wait(5)
        return original(data)
    monkeypatch.setattr(server, "build_provenance_text", build)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(client.get, "/api/jobs/a/provenance", params={"revision": 1})
        assert entered.wait(5)
        job.finish(result("b"))
        release.set()
        assert pending.result(5).status_code == 409
