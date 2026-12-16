"""Sequential real-input API controls of idle retention and zero-reparse reopen.

Timing excludes later complete-data checks and view requests. Memory sampling is
an explicitly separate mode. Each version/trial runs in a new Python process.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter, sleep


def worker(args):
    sys.path.insert(0, str(args.source_root.resolve()))
    from fastapi.testclient import TestClient
    import psutil
    from orca_workbench import server
    from orca_workbench.process_runner import verify_worker_exit
    try:
        from orca_workbench.stored_results import result_scope
    except ModuleNotFoundError:
        result_scope = nullcontext
    assert Path(server.__file__).resolve().is_relative_to(args.source_root.resolve())
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected = json.loads(args.expected_report.read_text(encoding="utf-8"))["complete_data_digests"]
    paths = [Path(row["path"]) for row in cases]
    stamps = [(path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    options = {}
    if "result_memory_bytes" in inspect.signature(server.create_app).parameters:
        options.update(result_memory_bytes=args.result_memory_mib * 1024**2,
                       result_archive_root=args.out.parent / (args.out.stem + "-archive"))
    app = server.create_app(**options)
    store = app.state.workbench_store
    process = psutil.Process()
    probe = None
    if args.measurement == "memory":
        from benchmark_workbench_processes import MemoryProbe
        probe = MemoryProbe(store._result_cache)
    payload = {"paths": [str(path) for path in paths], "export_options": {
        "write_json": False, "write_csv": False, "write_markdown": False,
        "write_hdf5": False, "compare_markdown": False}}
    def storage():
        repository = getattr(store, "_results", None)
        return repository.info() if repository is not None else None
    def open_batch(client):
        started = perf_counter()
        response = client.post("/api/batches", json=payload)
        assert response.status_code == 200, response.text
        state = response.json()
        deadline = started + 300
        while state["status"] != "finished":
            assert perf_counter() < deadline, "Batch did not finish within the control timeout"
            sleep(0.1)
            response = client.get(f"/api/batches/{state['id']}")
            assert response.status_code == 200, response.text
            state = response.json()
        assert all(job["status"] == "parsed" for job in state["jobs"]), state
        return store.get_batch(state["id"]), perf_counter() - started
    report = {"status": "running", "source_root": str(args.source_root), "measurement": args.measurement}
    try:
        with TestClient(app) as client:
            if probe:
                probe.start()
            first, cold = open_batch(client)
            memory = probe.stop() if probe else None
            gc.collect()
            idle_rss = process.memory_info().rss
            idle_storage = storage()
            rows = []
            by_path = {str(Path(case["path"])): case for case in cases}
            for job in first.jobs:
                case = by_path[str(job.path)]
                with result_scope():
                    data = job.result.data
                    digest = hashlib.sha256(json.dumps(data, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()
                    assert digest == expected[case["case"]], f"Complete data changed: {case['case']}"
                    assert not any(key.endswith("_parse_error") for key in data)
                    del data
                rows.append({"case": case["case"], "digest": digest})
            second, warm = open_batch(client)
            assert store._result_cache.info()["builds"] == len(paths)
            for a, b in zip(first.jobs, second.jobs):
                with result_scope():
                    assert a.id != b.id and a.result.data is b.result.data
            after_warm_storage = storage()
            checks = []
            for job in first.jobs:
                response = client.get(f"/api/jobs/{job.id}/properties?view=catalog")
                assert response.status_code == 200, response.text
                catalog = response.json()
                assert catalog["revision"] == 1
                table = catalog["tables"][0]
                page = client.get(f"/api/jobs/{job.id}/properties", params={
                    "view": "table", "table": table["id"], "revision": 1, "limit": 2})
                assert page.status_code == 200, page.text
                assert client.get(f"/api/jobs/{job.id}/provenance?revision=1").status_code == 200
                assert client.get(f"/api/jobs/{job.id}/snapshots?revision=1").status_code == 200
                checks.append({"tables": len(catalog["tables"]), "page_rows": len(page.json()["rows"])})
            repository = getattr(store, "_results", None)
            before_poll = storage()
            for job in first.jobs:
                assert client.get(f"/api/jobs/{job.id}").status_code == 200
            assert before_poll == storage(), "Metadata polling changed storage ownership"
            gc.collect()
            after_views_rss = process.memory_info().rss
            final_storage = storage()
            runner = store._batch_runner._processes
            history = runner.history() if runner else []
            if runner:
                assert runner.info()["started"] == runner.info()["completed"] == len(paths)
                assert runner.info()["active"] == 0
                assert all(item["exitcode"] == 0 and verify_worker_exit(item) for item in history)
            if repository is not None:
                info = final_storage["archive"]
                assert not info["active_leases"] and not final_storage["fallbacks"] and not final_storage["unmanaged_results"]
                assert info["estimated_resident_bytes"] <= args.result_memory_mib * 1024**2
                assert info["writes"] == len(paths)
            report.update(status="passed", cold_seconds=cold, warm_seconds=warm,
                idle_rss_bytes=idle_rss, after_views_rss_bytes=after_views_rss, memory=memory,
                idle_storage=idle_storage, after_warm_storage=after_warm_storage, final_storage=final_storage,
                cases=rows, view_checks=checks, cache=store._result_cache.info(),
                runner=runner.info() if runner else None)
        assert stamps == [(path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        if probe is not None:
            probe.stop_event.set()
            probe.thread.join(5)
        store.close()
        store._executor.shutdown(wait=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source-root", "manifest", "expected-report", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--baseline-root", type=Path)
    cli.add_argument("--result-memory-mib", type=int, default=64)
    cli.add_argument("--measurement", choices=("speed", "memory"), default="speed")
    cli.add_argument("--trials", type=int, default=3)
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.source_root.resolve()):
        cli.error("Use a new report path outside the checkout.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.worker:
        return worker(args)
    if args.baseline_root is None or args.trials < 1 or args.result_memory_mib < 0:
        cli.error("Specify a baseline root, positive trials and nonnegative residency budget.")
    groups = args.out.parent / (args.out.stem + "-groups")
    groups.mkdir(exist_ok=False)
    modes = [("before", args.baseline_root), ("after", args.source_root)]
    report = {"status": "running", "groups": [], "measurement": args.measurement,
        "result_memory_mib": args.result_memory_mib,
        "method": "Fresh clients; alternating roots; real source parsing; 100ms ASGI metadata polling; no exports/calculations",
        "limits": ["No TCP or browser; host load/OS caches uncontrolled",
            "Idle RSS measured after batch and explicit GC, before complete-data checks; not whole-application peak",
            "Separate memory mode samples process tree with observer overhead; do not use its times as speed controls",
            "64MiB control deliberately forces eviction; production default is 256MiB estimated values",
            "Active requests, exports, workers, prepared fields and allocator memory can exceed the idle value budget",
            "Session-only source/config identity; no restart/session recovery claim"]}
    try:
        for trial in range(args.trials):
            for mode, root in modes[trial % 2:] + modes[:trial % 2]:
                target = groups / f"trial-{trial + 1}-{mode}.json"
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker",
                    "--source-root", str(root), "--manifest", str(args.manifest),
                    "--expected-report", str(args.expected_report), "--out", str(target),
                    "--result-memory-mib", str(args.result_memory_mib), "--measurement", args.measurement], check=True)
                group = json.loads(target.read_text(encoding="utf-8"))
                group.update(mode=mode, trial=trial + 1)
                report["groups"].append(group)
                args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["summaries"] = [{"mode": mode, **{
            "median_" + key: statistics.median(row[key] for row in report["groups"] if row["mode"] == mode)
            for key in ("cold_seconds", "warm_seconds", "idle_rss_bytes", "after_views_rss_bytes")}}
            for mode, _ in modes]
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
