import pytest

from lru_cache.lru import CacheError, LRUCache


def make_clock():
    state = {"t": 0.0}

    def clock():
        return state["t"]

    def advance(seconds):
        state["t"] += seconds

    return clock, advance


class TestLRUBasics:
    def test_put_and_get(self):
        cache = LRUCache(3)
        cache.put("a", 1)
        assert cache.get("a") == 1

    def test_missing_key_returns_default(self):
        cache = LRUCache(3)
        assert cache.get("missing") is None
        assert cache.get("missing", "fallback") == "fallback"

    def test_zero_or_negative_capacity_refused(self):
        with pytest.raises(CacheError):
            LRUCache(0)
        with pytest.raises(CacheError):
            LRUCache(-1)

    def test_contains(self):
        cache = LRUCache(3)
        cache.put("a", 1)
        assert "a" in cache
        assert "b" not in cache

    def test_delete(self):
        cache = LRUCache(3)
        cache.put("a", 1)
        assert cache.delete("a") is True
        assert "a" not in cache
        assert cache.delete("a") is False

    def test_len(self):
        cache = LRUCache(3)
        cache.put("a", 1)
        cache.put("b", 2)
        assert len(cache) == 2

    def test_clear(self):
        cache = LRUCache(3)
        cache.put("a", 1)
        cache.clear()
        assert len(cache) == 0

    def test_updating_an_existing_key_does_not_change_size(self):
        cache = LRUCache(3)
        cache.put("a", 1)
        cache.put("a", 2)
        assert len(cache) == 1
        assert cache.get("a") == 2


class TestEvictionOrder:
    def test_evicts_the_least_recently_used_key(self):
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)  # evicts "a"
        assert "a" not in cache
        assert "b" in cache
        assert "c" in cache

    def test_get_refreshes_recency(self):
        """Touching a key via get() must count as a use - without
        this, a key accessed moments ago could still be the one
        evicted next, defeating the entire point of LRU."""
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")  # "a" is now more recently used than "b"
        cache.put("c", 3)  # must evict "b", not "a"
        assert "a" in cache
        assert "b" not in cache

    def test_put_on_existing_key_refreshes_recency_too(self):
        cache = LRUCache(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("a", 99)  # refreshes "a" without changing size
        cache.put("c", 3)  # must evict "b"
        assert "a" in cache
        assert "b" not in cache

    def test_keys_by_recency_oldest_first(self):
        cache = LRUCache(3)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.put("c", 3)
        assert cache.keys_by_recency() == ["a", "b", "c"]


class TestTTL:
    def test_entry_without_ttl_never_expires(self):
        clock, advance = make_clock()
        cache = LRUCache(3, time_fn=clock)
        cache.put("a", 1)
        advance(10_000)
        assert cache.get("a") == 1

    def test_entry_expires_after_ttl(self):
        clock, advance = make_clock()
        cache = LRUCache(3, time_fn=clock)
        cache.put("a", 1, ttl=10)
        advance(5)
        assert cache.get("a") == 1
        advance(6)
        assert cache.get("a") is None

    def test_expired_entry_counts_as_a_miss_not_a_hit(self):
        clock, advance = make_clock()
        cache = LRUCache(3, time_fn=clock)
        cache.put("a", 1, ttl=1)
        advance(2)
        cache.get("a")
        assert cache.misses == 1
        assert cache.hits == 0

    def test_contains_respects_expiry(self):
        clock, advance = make_clock()
        cache = LRUCache(3, time_fn=clock)
        cache.put("a", 1, ttl=1)
        advance(2)
        assert "a" not in cache

    def test_expired_entry_does_not_occupy_capacity(self):
        """A stale entry that has expired but hasn't been touched yet
        should not count against the cache's capacity once it's
        actually accessed or purged - confirmed here by purge_expired
        freeing room without an explicit delete."""
        clock, advance = make_clock()
        cache = LRUCache(1, time_fn=clock)
        cache.put("a", 1, ttl=1)
        advance(2)
        assert cache.purge_expired() == 1
        cache.put("b", 2)
        assert "b" in cache

    def test_zero_or_negative_ttl_refused(self):
        cache = LRUCache(3)
        with pytest.raises(CacheError):
            cache.put("a", 1, ttl=0)
        with pytest.raises(CacheError):
            cache.put("a", 1, ttl=-5)

    def test_purge_expired_leaves_live_entries_alone(self):
        clock, advance = make_clock()
        cache = LRUCache(3, time_fn=clock)
        cache.put("a", 1, ttl=100)
        cache.put("b", 2, ttl=1)
        advance(2)
        removed = cache.purge_expired()
        assert removed == 1
        assert "a" in cache
        assert "b" not in cache
