"""Thread-safe sliding-window rate limiter for RAGOps API endpoints."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional

from app.config import get_settings


@dataclass
class RateLimitResult:
    """Result of a rate-limit check for a client."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: float = 0.0

    def to_headers(self) -> Dict[str, str]:
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
        }
        if not self.allowed:
            headers["Retry-After"] = str(max(1, int(self.retry_after_seconds + 0.999)))
        return headers


class RateLimiter:
    """Per-client sliding-window rate limiter."""

    def __init__(
        self,
        enabled: Optional[bool] = None,
        max_requests: Optional[int] = None,
        window_seconds: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self.enabled = settings.enable_rate_limiting if enabled is None else enabled
        self.max_requests = settings.rate_limit_requests if max_requests is None else max_requests
        self.window_seconds = settings.rate_limit_window_seconds if window_seconds is None else window_seconds

        self._clients: Dict[str, Deque[float]] = {}
        self._lock = threading.RLock()
        self._allowed_requests = 0
        self._blocked_requests = 0

    def check(self, client_id: str = "default") -> RateLimitResult:
        """Check whether client_id is within its rate limit and record the attempt if allowed."""
        if not self.enabled or self.max_requests <= 0 or self.window_seconds <= 0:
            return RateLimitResult(
                allowed=True,
                limit=self.max_requests,
                remaining=self.max_requests,
                retry_after_seconds=0.0,
            )

        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            timestamps = self._clients.setdefault(client_id, deque())
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= self.max_requests:
                retry_after = max(0.0, (timestamps[0] + self.window_seconds) - now)
                self._blocked_requests += 1
                return RateLimitResult(
                    allowed=False,
                    limit=self.max_requests,
                    remaining=0,
                    retry_after_seconds=round(retry_after, 2),
                )

            timestamps.append(now)
            self._allowed_requests += 1
            remaining = max(0, self.max_requests - len(timestamps))
            return RateLimitResult(
                allowed=True,
                limit=self.max_requests,
                remaining=remaining,
                retry_after_seconds=0.0,
            )

    def reset(self, client_id: Optional[str] = None) -> None:
        """Reset rate-limit state for one client or all clients."""
        with self._lock:
            if client_id is None:
                self._clients.clear()
            else:
                self._clients.pop(client_id, None)

    def get_stats(self) -> Dict[str, Any]:
        """Return rate limiter statistics."""
        with self._lock:
            return {
                "enabled": self.enabled,
                "max_requests": self.max_requests,
                "window_seconds": self.window_seconds,
                "active_clients": len(self._clients),
                "allowed_requests": self._allowed_requests,
                "blocked_requests": self._blocked_requests,
            }


_rate_limiter_singleton: Optional[RateLimiter] = None


def get_rate_limiter() -> RateLimiter:
    """Return a singleton RateLimiter instance."""
    global _rate_limiter_singleton
    if _rate_limiter_singleton is None:
        _rate_limiter_singleton = RateLimiter()
    return _rate_limiter_singleton
