"""Adaptive ordered scheduling. Pilot tasks do useful work exactly once."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time
from pathlib import Path

MiB = 1 << 20


def available():
    """Estimate available physical memory in bytes, accounting for Linux cgroups when possible."""
    try:
        if os.name == "nt":
            import ctypes as ct

            buf = (ct.c_ulonglong * 8)()
            buf[0] = ct.sizeof(buf)
            if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(buf)):
                return buf[2]
        elif sys.platform.startswith("linux"):
            line = next(
                x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")
            )
            result = int(line.split()[1]) * 1024
            try:
                root = Path("/sys/fs/cgroup")
                limit = (root / "memory.max").read_text().strip()
                if limit.isdigit():
                    result = min(result, max(1, int(limit) - int((root / "memory.current").read_text())))
            except (OSError, ValueError):
                pass
            return result
        else:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, AttributeError, ValueError, StopIteration, IndexError):
        pass
    return 512 * MiB


def cpu_limit():
    """Return the number of CPUs available to the process, with a minimum of one."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (OSError, AttributeError):
        return max(1, getattr(os, "process_cpu_count", os.cpu_count)() or 1)


def file_cost(path):
    """Estimate per-job working memory in bytes from the size of an orbital file."""
    return 2 * Path(path).stat().st_size + 2 * MiB


def adaptive_map(fn, items, *, pending=None, cost=None, ram_mib=None, report=None):
    """Try up to 1/2/4/8 threads on successive windows, then stream at best rate.

    Estimates cover outstanding work, not objects retained by the caller or the
    group's shared setup. One oversized job may run alone. No tasks are replayed.
    """
    if pending is not None and (not isinstance(pending, int) or pending < 1):
        raise ValueError("pending must be positive")
    if ram_mib is not None and (not isinstance(ram_mib, int) or ram_mib < 1):
        raise ValueError("ram_mib must be positive")
    budget = min(max(1, available() // 3), ram_mib * MiB if ram_mib else 2048 * MiB)
    ceiling = min(8, cpu_limit(), pending or 16)
    cap = pending or 2 * ceiling
    if report is None:
        report = {}
    report.update(budget_bytes=budget, ceiling=ceiling, pilots=[], peak_estimated_bytes=0, oversized=0)
    it = iter(items)
    queue = deque()
    exhausted = False
    deferred = None
    used = 0

    def fill(limit, pool):
        nonlocal exhausted, deferred, used
        while len(queue) < limit and not exhausted:
            if deferred is None:
                try:
                    item = next(it)
                except StopIteration:
                    exhausted = True
                    return
                size = max(1, int(cost(item))) if cost is not None else 8 * MiB
            else:
                item, size = deferred
                deferred = None
            if queue and used + size > budget:
                deferred = item, size
                return
            if size > budget:
                report["oversized"] += 1
            queue.append((pool.submit(fn, item), size))
            used += size
            report["peak_estimated_bytes"] = max(report["peak_estimated_bytes"], used)

    def pop():
        nonlocal used
        job, size = queue.popleft()
        used -= size
        return job.result()

    best = 1
    rate = 0.0
    # Separate small pools keep the pilot at exactly the requested concurrency.
    for width in sorted({min(w, ceiling) for w in (1, 2, 4, 8)}):
        if exhausted:
            break
        with ThreadPoolExecutor(max_workers=width, thread_name_prefix="orca-pilot") as pool:
            t = time.perf_counter()
            fill(min(cap, width * 2), pool)
            count = len(queue)
            weight = used
            if not count:
                break
            try:
                results = [pop() for _ in range(count)]
            finally:
                for job, _ in queue:
                    job.cancel()
            elapsed = max(1.0e-9, time.perf_counter() - t)
        score = weight / elapsed
        effective = min(count, width)
        report["pilots"].append(dict(workers=effective, jobs=count, seconds=elapsed))
        if score > rate * 1.05:
            rate, best = score, effective
        report["workers"] = best
        yield from results
        del results
    if exhausted:
        return
    pool = ThreadPoolExecutor(max_workers=best, thread_name_prefix="orca-auto")
    try:
        while True:
            fill(min(cap, 2 * best), pool)
            if not queue:
                break
            yield pop()
    finally:
        for job, _ in queue:
            job.cancel()
        pool.shutdown(wait=True, cancel_futures=True)
