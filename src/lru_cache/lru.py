"""An LRU (least-recently-used) cache with optional per-entry TTL.

Built on ``collections.OrderedDict``, whose ``move_to_end`` and
``popitem(last=False)`` are both O(1) - the same complexity a
hand-rolled doubly linked list would give, without the bug surface of
hand-rolling one.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable

__all__ = ["CacheError", "LRUCache"]

_MISSING = object()


class CacheError(ValueError):
    pass


@dataclass
class _Entry:
    value: Any
    expires_at: float | None


class LRUCache:
    def __init__(self, capacity: int, time_fn: Callable[[], float] = time.monotonic) -> None:
        if capacity <= 0:
            raise CacheError("capacity must be positive")
        self._capacity = capacity
        self._time_fn = time_fn
        self._data: OrderedDict[Any, _Entry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._data)

    def _is_expired(self, entry: _Entry) -> bool:
        return entry.expires_at is not None and self._time_fn() >= entry.expires_at

    def get(self, key: Any, default: Any = None) -> Any:
        entry = self._data.get(key, _MISSING)
        if entry is _MISSING or self._is_expired(entry):
            if entry is not _MISSING:
                # An expired entry is a miss, not a hit, and is purged
                # right away rather than left to linger until a
                # capacity-driven eviction happens to reach it - a
                # stale value must never be returned just because
                # nothing has forced it out of the dict yet.
                del self._data[key]
            self.misses += 1
            return default
        self.hits += 1
        self._data.move_to_end(key)
        return entry.value

    def __contains__(self, key: Any) -> bool:
        entry = self._data.get(key, _MISSING)
        if entry is _MISSING:
            return False
        if self._is_expired(entry):
            del self._data[key]
            return False
        return True

    def put(self, key: Any, value: Any, ttl: float | None = None) -> None:
        if ttl is not None and ttl <= 0:
            raise CacheError("ttl must be positive")
        expires_at = None if ttl is None else self._time_fn() + ttl
        if key in self._data:
            self._data[key] = _Entry(value, expires_at)
            self._data.move_to_end(key)
            return
        if len(self._data) >= self._capacity:
            # popitem(last=False) removes the *oldest* entry - the
            # front of the ordering, which move_to_end always keeps
            # as the least-recently-used end.
            self._data.popitem(last=False)
        self._data[key] = _Entry(value, expires_at)

    def delete(self, key: Any) -> bool:
        return self._data.pop(key, _MISSING) is not _MISSING

    def purge_expired(self) -> int:
        """Proactively remove every currently-expired entry, without
        waiting for a get() or a capacity eviction to reach them.
        Returns how many were removed."""
        expired_keys = [key for key, entry in self._data.items() if self._is_expired(entry)]
        for key in expired_keys:
            del self._data[key]
        return len(expired_keys)

    def clear(self) -> None:
        self._data.clear()

    def keys_by_recency(self) -> list[Any]:
        """Oldest (least recently used) first."""
        return list(self._data.keys())
