"""Shared web/Tk dispatch; parallelize eligible files, preserve ordered results."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import threading

from . import service
from .process_runner import MIB, ProcessLimits, ProcessRunner


class BatchRunner:
    def __init__(self, limits=None, *, minimum_source_bytes=3 * MIB, temporary_root=None):
        self.limits = limits or ProcessLimits()
        self.minimum_source_bytes = minimum_source_bytes
        self.temporary_root = temporary_root
        self._lock = threading.RLock()
        self._closed = False
        self._processes = None

    def info(self):
        with self._lock:
            return {"closed": self._closed, "processes": self._processes.info() if self._processes else None}

    def run(self, paths, planned_options, *, sections, plugin_options, result_cache,
            parse_function=service.parse_orca_file, on_start=None, on_progress=None, on_result=None,
            prepare_result=None):
        if len(paths) != len(planned_options):
            raise ValueError("Every file requires its own predetermined export options.")
        options = dict(plugin_options or {})
        requested = tuple(sections) if sections is not None and not isinstance(sections, str) else sections
        plan = None
        parallel = False
        if parse_function is service.parse_orca_file and result_cache is not None and self.limits.max_workers > 1:
            plan = service.prepare_parse_request(Path("."), requested, options)
            if plan.context is not None:
                options = plan.context.options
                heavy = set()
                for path in paths:
                    try:
                        if Path(path).stat().st_size >= self.minimum_source_bytes:
                            heavy.add(Path(path).resolve())
                    except OSError:
                        pass  # The ordinary per-job service reports source errors.
                parallel = len(heavy) >= 2 and ProcessRunner.supports(plan.parser_type, plan.plugins, plan.families, options)
        with self._lock:
            if self._closed:
                raise RuntimeError("File processing is closed.")
            if parallel and self._processes is None:
                self._processes = ProcessRunner(self.limits, temporary_root=self.temporary_root)
            processes = self._processes if parallel else None
        results = [None] * len(paths)

        def run_one(index):
            path = paths[index]
            try:
                with self._lock:
                    if self._closed:
                        raise RuntimeError("File processing was cancelled during shutdown.")
                if on_start is not None:
                    on_start(index)
                keywords = dict(sections=requested, plugin_options=options, export_options=planned_options[index],
                                result_cache=result_cache)
                if on_progress is not None:
                    keywords["progress_callback"] = lambda stage, message: on_progress(index, stage, message)
                if parallel:
                    keywords.update(process_runner=processes, _expected_plan=plan)
                result = parse_function(path, **keywords)
                if prepare_result is not None:
                    result = prepare_result(result)
            except Exception as exc:
                result = service.WorkbenchResult(path=path, status="failed", error=str(exc))
            with self._lock:
                if self._closed:
                    result = service.WorkbenchResult(path=path, status="failed", error="File processing was cancelled during shutdown.")
                results[index] = result
                if on_result is not None:
                    on_result(index, result)

        if not parallel:
            for index in range(len(paths)):
                run_one(index)
        else:
            # Keep only the active slots submitted, including after shutdown.
            # A large folder never creates an unbounded executor backlog.
            with ThreadPoolExecutor(max_workers=self.limits.max_workers, thread_name_prefix="orca-file-dispatch") as pool:
                next_index = 0
                pending = set()
                while next_index < len(paths) or pending:
                    while next_index < len(paths) and len(pending) < self.limits.max_workers:
                        pending.add(pool.submit(run_one, next_index))
                        next_index += 1
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result()
        return results

    def close(self):
        with self._lock:
            self._closed = True
            processes = self._processes
        if processes is not None:
            processes.close()
