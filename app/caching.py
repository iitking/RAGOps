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

