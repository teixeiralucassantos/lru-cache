"""LRU and LFU in-memory caches with optional per-entry TTL."""

from .lfu import LFUCache
from .lru import CacheError, LRUCache

__version__ = "0.1.0"

__all__ = ["CacheError", "LFUCache", "LRUCache"]
