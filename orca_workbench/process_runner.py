"""Opt-in, bounded per-file processes; canonical results stay in the parent.

Only internally generated transport files are unpickled. ORCA inputs are always
text, never pickle. Temporary payloads avoid an extra large in-memory IPC buffer.
RSS limits are sampled, not OS-enforced guarantees. No retry recalculates data.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import shutil
import tempfile
import threading
from time import monotonic, perf_counter, sleep

from orca_parser.source_inputs import SourceChangedError, SourceInputs, inputs_match
from .result_cache import CanonicalCalculation

MIB = 1024 ** 2


class ProcessRunError(RuntimeError):
    pass


class ProcessRunCancelled(ProcessRunError):
    pass


def verify_worker_exit(record, timeout_ms=1000):
    """Verify the owned process exited without relying on PID-list removal.

    psutil's Windows wait adds PID-list polling even after a successful native
    wait. A lingering kernel object can therefore cause a false liveness timeout.
    """
    import psutil
    if record.get("exitcode") is None:
        return False
    try:
        process = psutil.Process(record["pid"])
        if record.get("created_at") is not None and process.create_time() != record["created_at"]:
            return True  # The original PID has already been reused.
    except psutil.NoSuchProcess:
        return True
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel.CloseHandle.restype = wintypes.BOOL
        handle = kernel.OpenProcess(0x100000 | 0x1000, False, record["pid"])
        if not handle:
            error = ctypes.get_last_error()
            if error == 87:  # Invalid PID: its process object is already gone.
                return True
            raise ctypes.WinError(error)
        try:
            return kernel.WaitForSingleObject(handle, timeout_ms) == 0
        finally:
            kernel.CloseHandle(handle)
    try:
        process.wait(timeout=timeout_ms / 1000)
        return True
    except psutil.TimeoutExpired:
        return False


@dataclass(frozen=True)
class ProcessLimits:
    max_workers: int = 2
    memory_budget_bytes: int = 4 * 1024 ** 3
    system_reserve_bytes: int = 1024 ** 3
    sample_seconds: float = 0.05

    def __post_init__(self):
        if self.max_workers < 1 or self.memory_budget_bytes < 16 * MIB:
            raise ValueError("Use at least one worker and a 16 MiB worker memory budget.")
        if self.system_reserve_bytes < 0 or not 0.005 <= self.sample_seconds <= 1:
            raise ValueError("Invalid system reserve or sampling interval.")

    def reservation(self, source_bytes):
        # An admission estimate, not a claim about arbitrary plugin expansion.
        return min(self.memory_budget_bytes, 256 * MIB + 48 * source_bytes)


def _parse_worker(payload, connection, directory):
    """A process handles one extraction and exits, releasing its whole heap."""
    entered = perf_counter()
    source = None
    try:
        connection.send(("started", None))
        os.chdir(payload["working_directory"])
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[name] = "1"
        from threadpoolctl import threadpool_limits
        from orca_parser.job_family_registry import calculation_family_plan
        from .service import extract_calculation
        import psutil
        source = SourceInputs(payload["primary"], working_directory=Path(payload["working_directory"]))
        prepared = perf_counter()
        with threadpool_limits(limits=1), calculation_family_plan(payload["families"]):
            value = extract_calculation(Path(payload["path"]), source, payload["parser_type"],
                payload["plugins"], payload["options"], lambda stage, message: connection.send(("progress", (stage, message))))
        records = source.dependencies()
        source.release_buffers()
        if source.changed or not inputs_match(records):
            raise SourceChangedError("Output or companions changed during isolated extraction.")
        extracted = perf_counter()
        transport = dict(data=value.data, summary=value.summary, warnings=value.warnings,
                         provenance_text=value.provenance_text, inputs=records, reusable=source.cacheable)
        with (Path(directory) / "result.pickle").open("xb") as stream:
            pickle.dump(transport, stream, protocol=pickle.HIGHEST_PROTOCOL)
        worker = psutil.Process()
        info = worker.memory_info()
        cpu = worker.cpu_times()
        connection.send(("ready", {"preparation_seconds": prepared - entered,
            "extraction_seconds": extracted - prepared, "spool_write_seconds": perf_counter() - extracted,
            "worker_peak_rss_bytes": getattr(info, "peak_wset", info.rss),
            "worker_cpu_seconds": cpu.user + cpu.system}))
    except BaseException as exc:
        try:
            connection.send(("error", (type(exc).__name__, str(exc))))
        except (OSError, EOFError):
            pass
    finally:
        if source is not None:
            source.release_buffers()
        connection.close()


class ProcessRunner:
    """Coordinate isolated cache-miss builders across parent request threads.

    The interfaces are unchanged until this service's real-output controls pass.
    Closing cancels all this runner's builds; there is no per-job cancellation
    of shared extraction. Unserializable plans use the existing inline path.
    """
    def __init__(self, limits=None, *, temporary_root=None, _worker_target=None):
        import psutil
        self._psutil = psutil
        self.limits = limits or ProcessLimits()
        self._condition = threading.Condition(threading.RLock())
        self._active = {}
        self._closed = False
        self._history = deque(maxlen=128)
        self._counts = {"started": 0, "completed": 0, "failed": 0, "peak_active": 0, "peak_worker_rss_bytes": 0}
        self._context = mp.get_context("spawn")
        self._worker_target = _worker_target or _parse_worker
        root = Path(temporary_root) if temporary_root is not None else Path(tempfile.gettempdir()) / "orca-workbench-processes"
        root.mkdir(parents=True, exist_ok=True)
        self._root = root.resolve()

    @staticmethod
    def supports(parser_type, plugins, families, options):
        classes = (parser_type, *(plugin.module_class for plugin in plugins))
        if any(cls.__module__ == "__main__" or "<locals>" in cls.__qualname__ for cls in classes):
            return False
        try:
            pickle.dumps((parser_type, plugins, families, options), protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PickleError, TypeError, AttributeError, RecursionError):
            return False
        return True

    def info(self):
        with self._condition:
            return {**self._counts, "active": len(self._active), "closed": self._closed,
                    "reserved_bytes": sum(row["reservation"] for row in self._active.values())}

    def history(self):
        with self._condition:
            return [dict(row) for row in self._history]

    def _admit(self, reservation):
        token = object()
        with self._condition:
            while True:
                if self._closed:
                    raise ProcessRunCancelled("Parser processing has been closed.")
                reserved = sum(row["reservation"] for row in self._active.values())
                free = self._psutil.virtual_memory().available - self.limits.system_reserve_bytes
                if (len(self._active) < self.limits.max_workers
                        and reserved + reservation <= self.limits.memory_budget_bytes
                        and reservation <= free):
                    self._active[token] = {"reservation": reservation, "process": None, "rss": 0}
                    self._counts["peak_active"] = max(self._counts["peak_active"], len(self._active))
                    return token
                if not self._active:
                    raise ProcessRunError("Insufficient available memory for this parser request; release open results or increase the memory budget.")
                self._condition.wait(self.limits.sample_seconds)

    def _sample(self, token, process):
        try:
            rss = self._psutil.Process(process.pid).memory_info().rss
        except self._psutil.NoSuchProcess:
            return
        with self._condition:
            row = self._active[token]
            row["rss"] = rss
            self._counts["peak_worker_rss_bytes"] = max(self._counts["peak_worker_rss_bytes"], rss)
            total = sum(item["rss"] for item in self._active.values())
            excessive = rss > row["reservation"] or total > self.limits.memory_budget_bytes
        if excessive or self._psutil.virtual_memory().available < self.limits.system_reserve_bytes:
            raise ProcessRunError("Parser worker exceeded its monitored memory allowance.")

    def extract(self, path, inputs, parser_type, plugins, families, options, notify):
        started = perf_counter()
        reservation = self.limits.reservation(inputs.primary.size)
        token = self._admit(reservation)
        admitted = perf_counter()
        directory = receiver = sender = None
        process = None
        record = {"source_bytes": inputs.primary.size, "reservation_bytes": reservation, "status": "failed",
                  "queue_seconds": admitted - started}
        try:
            directory = Path(tempfile.mkdtemp(prefix="parse-", dir=self._root))
            receiver, sender = self._context.Pipe(duplex=False)
            payload = dict(path=str(path), primary=inputs.primary, working_directory=str(inputs.working_directory),
                           parser_type=parser_type, plugins=plugins, families=families, options=options)
            process = self._context.Process(target=self._worker_target, args=(payload, sender, str(directory)), daemon=True)
            with self._condition:
                if self._closed:
                    raise ProcessRunCancelled("Parser processing has been closed.")
                spawned = perf_counter()
                process.start()
                self._active[token]["process"] = process
                self._counts["started"] += 1
            sender.close()
            record["pid"] = process.pid
            try:
                record["created_at"] = self._psutil.Process(process.pid).create_time()
            except self._psutil.NoSuchProcess:
                record["created_at"] = None
            terminal = None
            eof = False
            while True:
                with self._condition:
                    if self._closed:
                        raise ProcessRunCancelled("Parser processing was cancelled during shutdown.")
                self._sample(token, process)
                received = False
                if not eof:
                    try:
                        if receiver.poll(self.limits.sample_seconds):
                            kind, value = receiver.recv()
                            received = True
                    except EOFError:
                        eof = True
                    except OSError as exc:
                        # Windows may report a closed anonymous pipe through
                        # PeekNamedPipe/ReadFile instead of Python EOFError.
                        if getattr(exc, "winerror", None) not in {109, 232, 233}:
                            raise
                        eof = True
                    if received:
                        if kind == "started":
                            record["startup_seconds"] = perf_counter() - spawned
                        elif kind == "progress":
                            notify(*value)
                        elif kind in {"ready", "error"}:
                            terminal = kind, value
                        else:
                            raise ProcessRunError("Unexpected parser worker response.")
                else:
                    sleep(self.limits.sample_seconds)
                if not process.is_alive() and (eof or not received):
                    break
            process.join()
            with self._condition:
                if self._closed:
                    raise ProcessRunCancelled("Parser processing was cancelled during shutdown.")
            if terminal is None or process.exitcode != 0:
                raise ProcessRunError(f"Parser worker exited before publication (exit code {process.exitcode}).")
            if terminal[0] == "error":
                error_type, message = terminal[1]
                error = SourceChangedError if error_type == "SourceChangedError" else ProcessRunError
                raise error(f"{error_type}: {message}")
            record.update(terminal[1])
            # The child is gone before the parent materializes its one owner.
            needed = min(reservation, record["worker_peak_rss_bytes"])
            if self._psutil.virtual_memory().available - self.limits.system_reserve_bytes < needed:
                raise ProcessRunError("Insufficient memory to receive the complete parser result.")
            loaded = perf_counter()
            with (directory / "result.pickle").open("rb") as stream:
                payload = pickle.load(stream)
            record["transfer_read_seconds"] = perf_counter() - loaded
            inputs.adopt_dependencies(payload["inputs"], cacheable=payload["reusable"])
            value = CanonicalCalculation(**payload)
            with self._condition:
                if self._closed:
                    raise ProcessRunCancelled("Parser processing was cancelled during shutdown.")
                record["status"] = "completed"
            return value
        finally:
            if process is not None:
                try:
                    if process.is_alive():
                        process.terminate()
                    if process.pid is not None:
                        process.join(2)
                        if process.is_alive():
                            process.kill()
                            process.join(2)
                        if process.is_alive():
                            raise ProcessRunError("Parser worker did not terminate during cleanup.")
                        record["exitcode"] = process.exitcode
                    process.close()
                except (ValueError, OSError, ProcessRunError) as exc:
                    # A failed stop must not look like released capacity. Stop
                    # further admission and preserve the generated payload.
                    with self._condition:
                        self._closed = True
                        self._condition.notify_all()
                    record.update(status="failed", cleanup_error=f"Worker {process.pid}: {exc}")
            if receiver is not None:
                receiver.close()
            if sender is not None:
                sender.close()
            try:
                if "cleanup_error" in record:
                    raise ProcessRunError(record["cleanup_error"])
                # Delete only this exclusive generated directory, never a source.
                if directory is not None and directory.resolve().parent != self._root:
                    raise ProcessRunError("Worker temporary directory moved; preserved for inspection.")
                for attempt in range(3):
                    try:
                        if directory is not None:
                            shutil.rmtree(directory)
                        break
                    except OSError:
                        if attempt == 2:
                            raise
                        sleep(0.05)
            except BaseException:
                record["status"] = "failed"
                raise
            finally:
                record["total_seconds"] = perf_counter() - started
                with self._condition:
                    self._counts[record["status"]] += 1
                    self._active.pop(token, None)
                    self._history.append(record)
                    self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            processes = [row["process"] for row in self._active.values() if row["process"] is not None]
            self._condition.notify_all()
        for process in processes:
            try:
                if process.is_alive():
                    process.terminate()
            except (ValueError, OSError):
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
