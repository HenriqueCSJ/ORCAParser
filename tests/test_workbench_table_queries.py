"""Global queries retain complete records and one publication across pages."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

from fastapi.testclient import TestClient
import pytest

from orca_workbench import server, table_queries
from orca_workbench.property_views import PropertyViewIndex, parsed_property_payload
from orca_workbench.service import WorkbenchResult, WorkbenchSummary


def publication(rows):
    return WorkbenchResult(path=Path("table.out"), status="parsed",
        summary=WorkbenchSummary(source_file="table.out", file_name="table.out"),
        data={"plugin": {"records": rows}})


@pytest.fixture
def api():
    app = server.create_app()
    job = server.StoredJob("tables", "batch", Path("table.out"))
    rows = [None, *[{"id": i, "label": f"root-{i}", "value": i % 7,
                    "nested": {"late": "beyond first page" if i == 2500 else "ordinary", "zero": -0.0}}
                   for i in range(5005)], False]
    rows[2]["absent_elsewhere"] = "hidden-column-evidence"
    job.finish(publication(rows)); app.state.workbench_store._jobs[job.id] = job
    with TestClient(app) as client:
        catalog = client.get("/api/jobs/tables/properties?view=catalog").json()
        yield client, job, catalog["tables"][0], rows
    app.state.workbench_store._executor.shutdown(wait=True)


def request(client, descriptor, **kwargs):
    return client.get("/api/jobs/tables/properties", params={"view": "table-query", "revision": 1,
        "table": descriptor["id"], **kwargs})


def test_catalog_negotiates_queries_without_changing_legacy_pages(api):
    client, job, descriptor, rows = api
    catalog = job.property_index().catalog
    assert catalog["table_queries"] == {"schema": table_queries.QUERY_SCHEMA, "max_page_size": 10000}
    old = client.get("/api/jobs/tables/properties", params={"table": descriptor["id"], "revision": 1, "limit": 3}).json()
    new = request(client, descriptor, limit=3).json()
    assert new["schema"] == "orca-workbench/property-table-query.v1"
    assert new["rows"] == old["rows"] == rows[1:4]
    assert new["source_rows"] == old["source_rows"] == [1, 2, 3]
    assert new["matched_rows"] == new["total_rows"] == 5005
    assert new["query"] == {"schema": table_queries.QUERY_SCHEMA, "text": "", "sort": None, "descending": False}


def test_search_is_global_including_hidden_columns_nested_records_and_late_rows(api):
    client, _, descriptor, rows = api
    before = json.dumps(rows)
    found = request(client, descriptor, q="  BEYOND FIRST PAGE ", limit=1).json()
    assert found["matched_rows"] == 1 and found["total_rows"] == 5005
    assert found["source_rows"] == [2501] and found["rows"] == [rows[2501]]
    assert found["query"]["text"] == "beyond first page"
    assert request(client, descriptor, q="hidden-column-evidence").json()["source_rows"] == [2]
    assert request(client, descriptor, q="missing-value").json()["rows"] == []
    assert request(client, descriptor, q="beyond first page", offset=99).json()["rows"] == []
    assert json.dumps(rows) == before


def test_sort_and_filtered_export_reconstruct_globally_with_stable_ties(api):
    client, _, descriptor, rows = api
    received, positions = [], []
    for offset in range(0, 5005, 2000):
        page = request(client, descriptor, sort="value", descending=True, offset=offset, limit=2000).json()
        received.extend(page["rows"]); positions.extend(page["source_rows"])
    expected = sorted(range(1, 5006), key=lambda index: -rows[index]["value"])
    assert positions == expected and len(set(positions)) == 5005
    assert received == [rows[index] for index in expected]
    filtered = request(client, descriptor, q="root-50", sort="label", descending=True).json()
    expected = [index for index in range(5005, 0, -1) if "root-50" in rows[index]["label"]]
    assert filtered["source_rows"] == expected
    assert filtered["rows"] == [rows[index] for index in expected]


@pytest.mark.parametrize("params,status", [
    ({"sort": "missing"}, 400), ({"descending": True}, 400), ({"q": "x" * 1001}, 422),
    ({"view": "table", "q": "x"}, 400), ({"view": "catalog", "sort": "value"}, 400),
    ({"view": "table-query", "revision": 0}, 409), ({"table": "missing"}, 404),
])
def test_invalid_and_stale_queries_cannot_return_a_different_view(api, params, status):
    client, _, descriptor, _ = api
    assert request(client, descriptor, **params).status_code == status


def test_portable_sort_numbers_labels_booleans_missing_and_source_order():
    rows = [{"id": i, "value": value} for i, value in enumerate([None, "root-10", 0, -2, "root-02", "ROOT-2", False, "root-1", None])]
    index = PropertyViewIndex(parsed_property_payload({"extension": rows}), 3, {})
    table = index.catalog["tables"][0]["id"]
    assert index.query_table(table, sort="value")["source_rows"] == [3, 2, 6, 7, 4, 5, 1, 0, 8]
    assert index.query_table(table, sort="value", descending=True)["source_rows"] == [1, 4, 5, 7, 6, 2, 3, 0, 8]


def test_query_cache_deduplicates_concurrent_builds_and_can_retry(monkeypatch):
    rows = [{"id": i, "label": "query"} for i in range(100)]
    index = PropertyViewIndex(parsed_property_payload({"extension": rows}), 1, {})
    table = index.catalog["tables"][0]["id"]
    original = table_queries.search_text
    entered, release = threading.Event(), threading.Event()
    calls = []
    def slow(value):
        calls.append(value)
        if len(calls) == 1:
            entered.set(); assert release.wait(5)
        return original(value)
    monkeypatch.setattr(table_queries, "search_text", slow)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(index.query_table, table, 0, 10, "query")
        assert entered.wait(5)
        second = pool.submit(index.query_table, table, 10, 10, " QUERY ")
        release.set(); a, b = first.result(5), second.result(5)
    assert len(calls) == 200  # One scan, two columns per record; no second build.
    assert a["source_rows"] == list(range(10)) and b["source_rows"] == list(range(10, 20))
    def failed(value):
        raise RuntimeError("retryable query error")
    monkeypatch.setattr(table_queries, "search_text", failed)
    with pytest.raises(RuntimeError, match="retryable"):
        index.query_table(table, query="new")
    monkeypatch.setattr(table_queries, "search_text", original)
    assert index.query_table(table, query="new")["matched_rows"] == 0


def test_query_cache_is_bounded_and_does_not_keep_large_result_indexes():
    index = PropertyViewIndex(parsed_property_payload({"extension": [{"value": i} for i in range(10)]}), 1, {})
    index._queries.max_queries, index._queries.max_positions = 2, 5
    table = index.catalog["tables"][0]["id"]
    for term in ("0", "1", "2"):
        index.query_table(table, query=term)
    assert len(index._queries._cache) == 2 and index._queries._positions == 2
    index.query_table(table, sort="value")
    assert len(index._queries._cache) == 2 and index._queries._positions == 2


def test_cached_pages_remain_available_while_another_query_is_building(monkeypatch):
    index = PropertyViewIndex(parsed_property_payload({"extension": [{"id": 0, "label": "cached"}, {"id": 1, "label": "slow"}]}), 1, {})
    table = index.catalog["tables"][0]["id"]
    expected = index.query_table(table, query="cached")
    entered, release = threading.Event(), threading.Event()
    original = table_queries.search_text
    def slow(value):
        entered.set(); assert release.wait(5)
        return original(value)
    monkeypatch.setattr(table_queries, "search_text", slow)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(index.query_table, table, 0, 50, "slow")
        assert entered.wait(5)
        try:
            assert pool.submit(index.query_table, table, 0, 200, "cached").result(1) == expected
        finally:
            release.set()
        assert pending.result(5)["source_rows"] == [1]


def test_result_replacement_during_query_returns_409_and_progress_is_independent(api, monkeypatch):
    client, job, descriptor, _ = api
    index = job.property_index(); original = index.query_table
    entered, release = threading.Event(), threading.Event()
    def slow(*args):
        entered.set(); assert release.wait(5)
        return original(*args)
    monkeypatch.setattr(index, "query_table", slow)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(request, client, descriptor, q="root")
        assert entered.wait(5)
        pool.submit(job.report_progress, "test", "query in progress").result(1)
        pool.submit(job.finish, publication([{"id": "replacement"}])).result(1)
        release.set(); response = pending.result(5)
    assert response.status_code == 409 and "rows" not in response.json()
    assert job.property_index().revision == 2
