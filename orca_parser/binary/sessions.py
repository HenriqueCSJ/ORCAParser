"""Bounded, read-only sessions for interactive file access."""

from collections import OrderedDict
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, field
import json
import threading
import time


@dataclass
class _Slot:
    lock: threading.Lock = field(default_factory=threading.Lock)
    stack: ExitStack = field(default_factory=ExitStack)
    session: object = None
    results: OrderedDict = field(default_factory=OrderedDict)
    users: int = 0
    last_used: float = field(default_factory=time.monotonic)

    def clear(self):
        """Discard cached results and release the underlying session."""
        self.results.clear()
        self.session = None
        try:
            self.stack.close()
        except (OSError, ValueError):
            # The read already failed or this slot is being retired.
            pass

    def json_result(self, key, compute):
        """Bound both the number and size of retained responses. Never cache AO arrays."""
        if key in self.results:
            self.results.move_to_end(key)
            return json.loads(self.results[key])
        value = compute()
        packet = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
        if len(packet) <= 256 * 1024:
            self.results[key] = packet
            if len(self.results) > 24:
                self.results.popitem(last=False)
        return value


class SessionPool:
    """Share setup per source. Eviction and shutdown never close an in-use session."""

    def __init__(self, capacity, idle_seconds):
        if capacity < 1 or idle_seconds <= 0:
            raise ValueError("Session capacity and lifetime must be positive.")
        self.capacity = capacity
        self.idle_seconds = idle_seconds
        self._slots = OrderedDict()
        self._condition = threading.Condition()
        self._timer = None
        self._closed = False

    def _schedule(self):
        if not self._closed and self._timer is None and self._slots:
            self._timer = threading.Timer(self.idle_seconds, self._expire)
            self._timer.daemon = True
            self._timer.start()

    def _expire(self):
        with self._condition:
            self._timer = None
            cutoff = time.monotonic() - self.idle_seconds
            idle = [k for k, s in self._slots.items() if not s.users and s.last_used <= cutoff]
            retired = [self._slots.pop(k) for k in idle]
            self._schedule()
        for slot in retired:
            slot.clear()

    @contextmanager
    def acquire(self, key, opener, validate):
        """Lease a session by key and serialize access to its compact result cache.

        Wait if every slot is busy. ``opener()`` supplies a context manager on
        a miss. ``validate()`` checks the inputs before use and on successful
        exit. A failed checkout or request clears that slot.
        """
        retired = None
        with self._condition:
            while True:
                if self._closed:
                    raise RuntimeError("Closed binary reader.")
                if key in self._slots:
                    slot = self._slots[key]
                    break
                if len(self._slots) >= self.capacity:
                    idle = next((k for k, s in self._slots.items() if not s.users), None)
                    if idle is None:
                        self._condition.wait()
                        continue
                    retired = self._slots.pop(idle)
                slot = self._slots[key] = _Slot()
                break
            slot.users += 1
        try:
            if retired:
                retired.clear()
            with slot.lock:
                try:
                    validate()
                    if slot.session is None:
                        slot.session = slot.stack.enter_context(opener())
                    yield slot
                    validate()
                except BaseException:
                    slot.clear()
                    raise
        finally:
            with self._condition:
                slot.users -= 1
                slot.last_used = time.monotonic()
                self._slots.move_to_end(key)
                self._schedule()
                self._condition.notify_all()

    def close(self):
        """Reject new leases, wait for existing users and release all cached sessions."""
        with self._condition:
            self._closed = True
            if self._timer:
                self._timer.cancel()
            self._condition.notify_all()
            self._condition.wait_for(lambda: all(not slot.users for slot in self._slots.values()))
            slots = list(self._slots.values())
            self._slots.clear()
        for slot in slots:
            slot.clear()
