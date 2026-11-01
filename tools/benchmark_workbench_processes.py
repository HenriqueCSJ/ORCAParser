"""Fresh-client, sequential controls of inline versus isolated file parsing.

Each trial/mode is a fresh client process. ORCA sources are read-only, all
complete-data checks follow timing, and no electronic-structure jobs are run.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
from time import perf_counter

import psutil


class MemoryProbe:
    def __init__(self, cache):
        self.parent = psutil.Process()
        self.cache = cache
        self.stop_event = threading.Event()
        self.samples = []
        self.errors = []

    def sample(self):
        try:
            parent_rss = self.parent.memory_info().rss
            children_rss = 0
            for child in self.parent.children(recursive=True):
                try:
                    children_rss += child.memory_info().rss
                except psutil.NoSuchProcess:
                    pass
            entered = perf_counter()
            self.cache.info()
            self.samples.append({"at": entered, "parent_rss_bytes": parent_rss,
                "tree_rss_bytes": parent_rss + children_rss, "children_rss_bytes": children_rss,
                "available_bytes": psutil.virtual_memory().available,
                "metadata_probe_seconds": perf_counter() - entered})
        except Exception as exc:
            self.errors.append(str(exc))

    def run(self):
        while not self.stop_event.wait(0.025):
            self.sample()

    def start(self):
        self.sample()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(5)
        self.sample()
        assert not self.thread.is_alive() and not self.errors, self.errors
        baseline = self.samples[0]["tree_rss_bytes"]
        return {"baseline_tree_rss_bytes": baseline,
            "peak_tree_rss_bytes": max(item["tree_rss_bytes"] for item in self.samples),
            "peak_increment_tree_rss_bytes": max(item["tree_rss_bytes"] for item in self.samples) - baseline,
            "peak_parent_rss_bytes": max(item["parent_rss_bytes"] for item in self.samples),
            "peak_children_rss_bytes": max(item["children_rss_bytes"] for item in self.samples),
            "minimum_available_bytes": min(item["available_bytes"] for item in self.samples),
            "sample_count": len(self.samples), "samples": self.samples}


def group(args):
    sys.path.insert(0, str(args.source_root.resolve()))
    from orca_workbench import service
    from orca_workbench.result_cache import ResultCache
    from orca_workbench.process_runner import ProcessLimits, ProcessRunner
    assert Path(service.__file__).resolve().is_relative_to(args.source_root.resolve())
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected = json.loads(args.expected_report.read_text(encoding="utf-8"))["complete_data_digests"]
    paths = [Path(row["path"]) for row in cases]
    original = [(path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
    limits = ProcessLimits(max_workers=1 if args.single_mode == "process1" else 2,
        memory_budget_bytes=args.budget_mib * 1024**2, system_reserve_bytes=args.reserve_mib * 1024**2)
    runner = None if args.single_mode == "inline" else ProcessRunner(limits, temporary_root=args.out.parent / (args.out.stem + "-workers"))
    cache = ResultCache()
    parent = psutil.Process()
    cpu_before = parent.cpu_times()
    probe = MemoryProbe(cache) if args.measurement == "memory" else None
    results = []
    rows = []
    if probe:
        probe.start()
    entered = perf_counter()
    try:
        def open_one(index):
            events = []
            start = perf_counter()
            result = service.parse_orca_file(paths[index], result_cache=cache, process_runner=runner,
                progress_callback=lambda stage, message: events.append({"stage": stage, "seconds": perf_counter() - start}))
            return result, {"case": cases[index]["case"], "seconds": perf_counter() - start,
                            "finished_seconds": perf_counter() - entered, "events": events}
        if args.single_mode == "inline":
            measured = [open_one(index) for index in range(len(paths))]
        else:
            with ThreadPoolExecutor(max_workers=limits.max_workers) as pool:
                measured = list(pool.map(open_one, range(len(paths))))
        cold_seconds = perf_counter() - entered
        memory = probe.stop() if probe else None
        cpu_after = parent.cpu_times()
        for index, (result, row) in enumerate(measured):
            assert result.status == "parsed", result.error
            assert not any(key.endswith("_parse_error") for key in result.data)
            digest = hashlib.sha256(json.dumps(result.data, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()
            assert digest == expected[cases[index]["case"]], f"Complete data changed: {row['case']}"
            row["complete_data_digest"] = digest
            results.append(result)
            rows.append(row)
        assert cache.info()["builds"] == len(paths)
        warm = []
        for index, path in enumerate(paths):
            start = perf_counter()
            result = service.parse_orca_file(path, result_cache=cache, process_runner=runner)
            elapsed = perf_counter() - start
            assert result.status == "parsed" and result.data is results[index].data
            warm.append({"case": cases[index]["case"], "seconds": elapsed})
        assert cache.info()["builds"] == len(paths)
        history = runner.history() if runner else []
        if runner:
            assert runner.info()["started"] == runner.info()["completed"] == len(paths)
            assert runner.info()["active"] == 0
            for item in history:
                assert item["exitcode"] == 0
                try:
                    worker = psutil.Process(item["pid"])
                    if item["created_at"] is None or worker.create_time() == item["created_at"]:
                        worker.wait(timeout=1)
                except psutil.NoSuchProcess:
                    pass
        assert original == [(path.stat().st_size, path.stat().st_mtime_ns) for path in paths]
        report = {"status": "passed", "mode": args.single_mode, "measurement": args.measurement, "pid": os.getpid(),
            "cold_seconds": cold_seconds, "parent_cpu_seconds": cpu_after.user + cpu_after.system - cpu_before.user - cpu_before.system,
            "memory": memory, "cases": rows, "reopens": warm, "cache": cache.info(),
            "runner": runner.info() if runner else None, "worker_history": history}
    finally:
        if probe:
            probe.stop_event.set()
            probe.thread.join(5)
        if runner:
            runner.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"mode": args.single_mode, "cold_seconds": round(cold_seconds, 3),
                     "peak_tree_mib": round(memory["peak_tree_rss_bytes"] / 1024**2, 1) if memory else None}), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, required=True)
    cli.add_argument("--expected-report", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--trials", type=int, default=3)
    cli.add_argument("--budget-mib", type=int, default=4096)
    cli.add_argument("--reserve-mib", type=int, default=1024)
    cli.add_argument("--measurement", choices=("speed", "memory"), default="speed")
    cli.add_argument("--single-mode", choices=("inline", "process1", "process2"))
    args = cli.parse_args()
    if args.out.resolve().is_relative_to(args.source_root.resolve()) or args.out.exists():
        cli.error("Use a new report path outside the checkout.")
    if args.single_mode:
        group(args)
        return
    if args.trials < 1:
        cli.error("Use at least one trial.")
    report = {"schema_version": 1, "status": "running", "python": sys.version.split()[0],
        "logical_cpus": os.cpu_count(), "physical_memory_bytes": psutil.virtual_memory().total,
        "budget_mib": args.budget_mib, "reserve_mib": args.reserve_mib, "measurement": args.measurement,
        "method": "Fresh client per mode/trial; sequential rotated controls; full data checks after timing; no exports/calculations",
        "limits": ["OS caches/host load uncontrolled", "RSS sum can double-count shared pages; 25ms samples can miss short peaks",
                   "Worker kernel peak RSS also reported where available", "Service/process tree only; no browser/network/HTTP encoding",
                   "Worker RSS allowance is sampled, not an OS memory limit; retained parent jobs remain outside that allowance"],
        "groups": []}
    modes = ["inline", "process1", "process2"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    directory = args.out.parent / (args.out.stem + "-groups")
    directory.mkdir(exist_ok=False)
    try:
        for trial in range(1, args.trials + 1):
            offset = (trial - 1) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                target = directory / f"trial-{trial}-{mode}.json"
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--source-root", str(args.source_root),
                    "--manifest", str(args.manifest), "--expected-report", str(args.expected_report), "--out", str(target),
                    "--single-mode", mode, "--budget-mib", str(args.budget_mib), "--reserve-mib", str(args.reserve_mib),
                    "--measurement", args.measurement], check=True)
                row = json.loads(target.read_text(encoding="utf-8"))
                row["trial"] = trial
                report["groups"].append(row)
                args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["summaries"] = [{"mode": mode,
            "median_cold_seconds": statistics.median(row["cold_seconds"] for row in report["groups"] if row["mode"] == mode),
            "peak_tree_rss_bytes": max(row["memory"]["peak_tree_rss_bytes"] for row in report["groups"] if row["mode"] == mode) if args.measurement == "memory" else None}
            for mode in modes]
        report["status"] = "passed"
    except BaseException as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
