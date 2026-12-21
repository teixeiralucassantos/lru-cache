# lru-cache

Two in-memory cache eviction policies - LRU (least-recently-used) and
LFU (least-frequently-used) - both with optional per-entry TTL, built
from scratch.

## Decisions worth knowing

- **LRU is built on `collections.OrderedDict`**, not a hand-rolled
  doubly linked list. `move_to_end` and `popitem(last=False)` are both
  O(1), the same complexity a hand-rolled list gives, without the bug
  surface (null-pointer-style edge cases at the head/tail) of
  hand-rolling one - there's nothing this project would gain from
  reimplementing a data structure the standard library already gets
  right.
- **LFU uses the classic O(1) algorithm**: a frequency-to-keys index
  (each bucket itself an `OrderedDict`, so it's also ordered by
  recency) plus a tracked minimum frequency, instead of scanning every
  entry to find the lowest count on every eviction. The minimum only
  ever moves up, never down (frequencies only increase), so tracking
  it incrementally is sound.
- **LFU ties are broken by recency**: among several keys sharing the
  minimum frequency, the least recently used one is evicted, never an
  arbitrary one. This is the single most common LFU-cache bug (either
  skipped entirely or implemented backwards), so it has direct test
  coverage, plus a 300-operation fuzz test cross-checking every
  eviction decision against a slow reference that recomputes the
  victim from scratch each time.
- **An expired entry is treated as a miss and purged immediately** on
  the access that discovers it, in both caches - never returned just
  because nothing has forced it out yet. `purge_expired()` is offered
  separately for proactively sweeping expired entries without waiting
  for an access to stumble onto each one.
- **Both caches take an injectable `time_fn`** (defaulting to
  `time.monotonic`) instead of calling `time.monotonic()` directly, so
  tests can drive a fake clock forward by exact amounts rather than
  actually sleeping - every TTL test in the suite runs in milliseconds.

## Usage

```python
from lru_cache import LRUCache, LFUCache

cache = LRUCache(capacity=1000)
cache.put("session:42", {"user": "lucas"}, ttl=1800)  # expires in 30 minutes
cache.get("session:42")

popular = LFUCache(capacity=500)  # evicts by access frequency instead
```

## Tests

`pytest` (36 tests) plus an end-to-end demo: an LRU page cache under a
realistic access pattern, a TTL-based session cache advanced through a
fake clock, and an LFU "popular assets" cache where a frequently
re-requested item survives an eviction that less-popular items don't.

- `test_ties_broken_by_least_recently_used` and
  `test_min_frequency_advances_when_its_bucket_empties` are the direct
  regression coverage for the two trickiest parts of the O(1) LFU
  algorithm.
- `test_eviction_matches_a_slow_reference_implementation` fuzzes 300
  random get/put operations against a reference that always
  recomputes the true least-frequently-and-least-recently-used key
  from scratch, catching any drift between the incremental bucket
  bookkeeping and the actual definition of LFU.

## Known limitations

- Single-process, in-memory only - no persistence, no distribution
  across processes or machines.
- `time_fn` is read on every `put`/`get`/`__contains__` call; a cache
  under extremely high throughput would want a coarser, periodically
  refreshed clock rather than calling it on every single operation -
  not implemented here, since it would complicate testability for a
  performance gain this project's scope doesn't need.
- No maximum memory size (byte-based) limit - capacity is a count of
  entries, not their combined size.
