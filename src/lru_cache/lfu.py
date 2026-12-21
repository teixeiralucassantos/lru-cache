"""An LFU (least-frequently-used) cache with optional per-entry TTL,
using the classic O(1) algorithm: a frequency-to-keys index (each
bucket itself ordered by recency) plus a tracked minimum frequency, so
both lookup and eviction avoid scanning every entry to find the one
with the lowest count.

Ties within the same frequency are broken by recency - the least
recently used key among those sharing the minimum frequency is the one
evicted. Getting this tie-break backwards (or ignoring it and evicting
an arbitrary key at the minimum frequency) is the single most common
LFU-cache bug, so it's tested directly.
"""

from __future__ import annotations

import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from typing import Any, Callable

from .lru import CacheError

__all__ = ["LFUCache"]

_MISSING = object()


@dataclass
class _Entry:
    value: Any
    expires_at: float | None
    freq: int


class LFUCache:
    def __init__(self, capacity: int, time_fn: Callable[[], float] = time.monotonic) -> None:
        if capacity <= 0:
            raise CacheError("capacity must be positive")
        self._capacity = capacity
        self._time_fn = time_fn
        self._data: dict[Any, _Entry] = {}
        # freq -> keys with that frequency, ordered oldest-first.
        self._freq_keys: dict[int, OrderedDict[Any, None]] = defaultdict(OrderedDict)
        self._min_freq = 0
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._data)

    def _is_expired(self, entry: _Entry) -> bool:
        return entry.expires_at is not None and self._time_fn() >= entry.expires_at

    def _touch(self, key: Any, entry: _Entry) -> None:
        """Bump a key's frequency by one, moving it out of its old
        frequency bucket and into the next one - appended at the end
        of the new bucket, since it was just used and is now the most
        recently used key at that new frequency."""
        old_freq = entry.freq
        del self._freq_keys[old_freq][key]
        if not self._freq_keys[old_freq]:
            del self._freq_keys[old_freq]
            if self._min_freq == old_freq:
                # The bucket that was propping up min_freq just
                # emptied out - the new minimum can only be one
                # higher, never lower, since freq only ever increases.
                self._min_freq += 1
        entry.freq += 1
        self._freq_keys[entry.freq][key] = None

    def get(self, key: Any, default: Any = None) -> Any:
        entry = self._data.get(key, _MISSING)
        if entry is _MISSING or self._is_expired(entry):
            if entry is not _MISSING:
                self._evict_key(key, entry)
            self.misses += 1
            return default
        self.hits += 1
        self._touch(key, entry)
        return entry.value

    def __contains__(self, key: Any) -> bool:
        entry = self._data.get(key, _MISSING)
        if entry is _MISSING:
            return False
        if self._is_expired(entry):
            self._evict_key(key, entry)
            return False
        return True

    def _evict_key(self, key: Any, entry: _Entry) -> None:
        del self._data[key]
        del self._freq_keys[entry.freq][key]
        if not self._freq_keys[entry.freq]:
            del self._freq_keys[entry.freq]

    def put(self, key: Any, value: Any, ttl: float | None = None) -> None:
        if ttl is not None and ttl <= 0:
            raise CacheError("ttl must be positive")
        expires_at = None if ttl is None else self._time_fn() + ttl

        existing = self._data.get(key, _MISSING)
        if existing is not _MISSING:
            existing.value = value
            existing.expires_at = expires_at
            self._touch(key, existing)
            return

        if len(self._data) >= self._capacity:
            # Evict the least recently used key among the lowest
            # frequency bucket - never just "any" key at min_freq.
            victim_key, _ = next(iter(self._freq_keys[self._min_freq].items()))
            victim_entry = self._data[victim_key]
            self._evict_key(victim_key, victim_entry)

        entry = _Entry(value=value, expires_at=expires_at, freq=1)
        self._data[key] = entry
        self._freq_keys[1][key] = None
        self._min_freq = 1

    def delete(self, key: Any) -> bool:
        entry = self._data.get(key, _MISSING)
        if entry is _MISSING:
            return False
        self._evict_key(key, entry)
        return True

    def clear(self) -> None:
        self._data.clear()
        self._freq_keys.clear()
        self._min_freq = 0

    def frequency_of(self, key: Any) -> int | None:
        entry = self._data.get(key, _MISSING)
        return None if entry is _MISSING else entry.freq
