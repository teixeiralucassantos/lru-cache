import pytest

from lru_cache.lfu import LFUCache
from lru_cache.lru import CacheError


def make_clock():
    state = {"t": 0.0}

    def clock():
        return state["t"]

    def advance(seconds):
        state["t"] += seconds

    return clock, advance


class TestLFUBasics:
    def test_put_and_get(self):
        cache = LFUCache(3)
        cache.put("a", 1)
        assert cache.get("a") == 1

    def test_missing_key_returns_default(self):
        cache = LFUCache(3)
        assert cache.get("missing") is None

    def test_zero_or_negative_capacity_refused(self):
        with pytest.raises(CacheError):
            LFUCache(0)

    def test_new_key_starts_at_frequency_one(self):
        cache = LFUCache(3)
        cache.put("a", 1)
        assert cache.frequency_of("a") == 1

    def test_get_increments_frequency(self):
        cache = LFUCache(3)
        cache.put("a", 1)
        cache.get("a")
        cache.get("a")
        assert cache.frequency_of("a") == 3  # 1 (insert) + 2 gets

    def test_delete(self):
        cache = LFUCache(3)
        cache.put("a", 1)
        assert cache.delete("a") is True
        assert "a" not in cache
        assert cache.frequency_of("a") is None

    def test_updating_an_existing_key_bumps_frequency(self):
        cache = LFUCache(3)
        cache.put("a", 1)
        cache.put("a", 2)
        assert cache.get("a") == 2
        assert cache.frequency_of("a") == 3  # insert + update + get


class TestEvictionOrder:
    def test_evicts_the_least_frequently_used_key(self):
        cache = LFUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")  # a: freq 2, b: freq 1
        cache.put("c", 3)  # evicts b (lowest frequency)
        assert "a" in cache
        assert "b" not in cache
        assert "c" in cache

    def test_ties_broken_by_least_recently_used(self):
        """Two keys at the exact same minimum frequency - the one
        inserted (or touched) longer ago must be the one evicted, not
        an arbitrary one. Getting this tie-break wrong (or skipping it
        entirely) is the single most common LFU-cache bug."""
        cache = LFUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        # Both "a" and "b" are at frequency 1; "a" is older.
        cache.put("c", 3)
        assert "a" not in cache
        assert "b" in cache
        assert "c" in cache

    def test_touching_the_older_tied_key_protects_it(self):
        cache = LFUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")  # now a: freq 2, b: freq 1 (lone minimum)
        cache.put("c", 3)
        assert "a" in cache
        assert "b" not in cache

    def test_min_frequency_advances_when_its_bucket_empties(self):
        """After every frequency-1 key has been bumped to frequency 2
        (none left at 1), a fresh insertion correctly becomes the new
        sole minimum - the tracked minimum must follow the data, not
        get stuck at a stale value."""
        cache = LFUCache(3)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")
        cache.get("b")  # both now at frequency 2; nothing at 1
        cache.put("c", 3)  # c starts at freq 1, the new minimum
        cache.put("d", 4)  # capacity exceeded: evicts c (freq 1), not a or b
        assert "a" in cache
        assert "b" in cache
        assert "c" not in cache
        assert "d" in cache


class TestTTL:
    def test_entry_expires_after_ttl(self):
        clock, advance = make_clock()
        cache = LFUCache(3, time_fn=clock)
        cache.put("a", 1, ttl=10)
        advance(11)
        assert cache.get("a") is None

    def test_expired_entry_counts_as_a_miss(self):
        clock, advance = make_clock()
        cache = LFUCache(3, time_fn=clock)
        cache.put("a", 1, ttl=1)
        advance(2)
        cache.get("a")
        assert cache.misses == 1
        assert cache.hits == 0

    def test_contains_respects_expiry(self):
        clock, advance = make_clock()
        cache = LFUCache(3, time_fn=clock)
        cache.put("a", 1, ttl=1)
        advance(2)
        assert "a" not in cache

    def test_zero_or_negative_ttl_refused(self):
        cache = LFUCache(3)
        with pytest.raises(CacheError):
            cache.put("a", 1, ttl=0)

    def test_expiring_the_minimum_frequency_key_frees_capacity(self):
        clock, advance = make_clock()
        cache = LFUCache(1, time_fn=clock)
        cache.put("a", 1, ttl=1)
        advance(2)
        assert "a" not in cache  # access-driven expiry removes it from the index
        cache.put("b", 2)
        assert "b" in cache


class TestFuzzAgainstReference:
    def test_eviction_matches_a_slow_reference_implementation(self):
        """Cross-check against a brute-force reference that recomputes
        the victim from scratch on every eviction (min frequency, then
        oldest insertion-or-touch order among ties) instead of
        maintaining the frequency-bucket index incrementally - the
        only way to gain real confidence that the O(1) bucket
        bookkeeping never drifts out of sync with the straightforward
        definition of "least frequently, then least recently, used"."""
        import random

        rng = random.Random(99)
        capacity = 4
        cache = LFUCache(capacity)
        # reference: key -> [freq, last_touch_order]
        reference: dict[str, list[int]] = {}
        clock = [0]

        def touch_reference(key):
            clock[0] += 1
            reference[key][0] += 1
            reference[key][1] = clock[0]

        def insert_reference(key):
            clock[0] += 1
            if len(reference) >= capacity and key not in reference:
                victim = min(reference, key=lambda k: (reference[k][0], reference[k][1]))
                del reference[victim]
            reference[key] = [1, clock[0]]

        keys = ["a", "b", "c", "d", "e", "f"]
        for _ in range(300):
            key = rng.choice(keys)
            if key in cache:
                cache.get(key)
                touch_reference(key)
            else:
                cache.put(key, key)
                insert_reference(key)
            assert set(reference.keys()) == set(cache._data.keys())
