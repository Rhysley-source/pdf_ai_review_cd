"""
In-memory TTL cache for LLM results, keyed by a SHA-256 fingerprint of the input.

- Entries expire after `ttl_seconds` (checked on read, plus a sweep on write).
- `max_entries` caps memory; the oldest entries are evicted first.
- Per-key asyncio locks stop two simultaneous uploads of the same document from
  both calling the LLM — the second waits and receives the first one's result.
- Values are deep-copied in and out so callers can't mutate the cached copy.

Per-process only: with several workers each keeps its own cache. Use Redis
if the app is ever run with more than one worker.
"""
import asyncio
import copy
import hashlib
import time
from collections import OrderedDict
from typing import Any


def fingerprint(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode("utf-8", errors="replace"))
        h.update(b"\x00")                 # separator so ("ab","c") != ("a","bc")
    return h.hexdigest()


class TTLCache:
    def __init__(self, ttl_seconds: int, max_entries: int = 500):
        self.ttl         = ttl_seconds
        self.max_entries = max_entries
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._locks: dict[str, asyncio.Lock] = {}

    def get(self, key: str) -> Any | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() >= expires_at:
            self._data.pop(key, None)
            return None
        return copy.deepcopy(value)

    def set(self, key: str, value: Any) -> None:
        now = time.monotonic()
        self._data.pop(key, None)         # re-insert at the end so order == expiry order
        # Drop expired entries (oldest first) and stay under the size cap.
        while self._data:
            oldest_key, (expires_at, _) = next(iter(self._data.items()))
            if expires_at <= now or len(self._data) >= self.max_entries:
                self._data.popitem(last=False)
            else:
                break
        self._data[key] = (now + self.ttl, copy.deepcopy(value))

    def lock(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = self._locks[key] = asyncio.Lock()
        return lock

    def release_lock(self, key: str) -> None:
        lock = self._locks.get(key)
        if lock is not None and not lock.locked():
            self._locks.pop(key, None)
