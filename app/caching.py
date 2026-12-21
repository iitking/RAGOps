"""Thread-safe LRU + TTL response cache for RAGOps queries."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional

from app.config import get_settings


@dataclass
class _CacheEntry:
    value: Dict[str, Any]
    expires_at: float


class QueryCache:
    """Bounded LRU cache with per-entry TTL for RAG query responses."""

    def __init__(
        self,
        enabled: Optional[bool] = None,
        max_size: Optional[int] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.enabled = settings.enable_cache if enabled is None else enabled
        self.max_size = settings.cache_max_size if max_size is None else max_size
        self.ttl_seconds = settings.cache_ttl_seconds if ttl_seconds is None else ttl_seconds

        self._store: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @staticmethod
    def make_key(question: str, top_k: Optional[int] = None) -> str:
        """Build a normalized deterministic cache key from question and top_k."""
        normalized_q = " ".join(question.strip().lower().split())
        raw = f"{normalized_q}::top_k={top_k if top_k is not None else 'default'}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, question: str, top_k: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Retrieve a cached response dict if present and not expired."""
        if not self.enabled:
            return None

        key = self.make_key(question, top_k)
        now = time.monotonic()

        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None

            if now >= entry.expires_at:
                del self._store[key]
                self._misses += 1
                return None

            self._store.move_to_end(key)
            self._hits += 1
            return dict(entry.value)

    def set(self, question: str, top_k: Optional[int], value: Dict[str, Any]) -> None:
        """Store a response dict in the cache with TTL and LRU eviction."""
        if not self.enabled or self.max_size <= 0 or self.ttl_seconds <= 0:
            return

        key = self.make_key(question, top_k)
        expires_at = time.monotonic() + self.ttl_seconds

        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = _CacheEntry(value=dict(value), expires_at=expires_at)

            while len(self._store) > self.max_size:
                self._store.popitem(last=False)
                self._evictions += 1

    def clear(self) -> int:
        """Invalidate all cached entries and return count cleared."""
        with self._lock:
            count = len(self._store)
            self._store.clear()
            return count

    def get_stats(self) -> Dict[str, Any]:
        """Return cache operational statistics."""
        with self._lock:
            total = self._hits + self._misses
            hit_rate = round(self._hits / total, 4) if total > 0 else 0.0
            return {
                "enabled": self.enabled,
                "size": len(self._store),
                "max_size": self.max_size,
                "ttl_seconds": self.ttl_seconds,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "hit_rate": hit_rate,
            }


_cache_singleton: Optional[QueryCache] = None


def get_query_cache() -> QueryCache:
    """Return a singleton QueryCache instance."""
    global _cache_singleton
    if _cache_singleton is None:
        _cache_singleton = QueryCache()
    return _cache_singleton
