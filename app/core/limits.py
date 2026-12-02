"""Rate limits (Phase 10.2): a sliding window per key, kept in memory.

Good for one API process, which is how Atlas runs today. With several processes each counts on
its own, so the real limit is the setting times the number of processes.
"""

import math
import time
from collections import deque

from fastapi import Request

from app.core import quota
from app.core.auth import ViewerAccess
from app.core.errors import TooManyRequests

MAX_KEYS = 10_000


class SlidingWindow:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def hit(self, key: str, limit: int, window_s: float = 60.0) -> int | None:
        """Count one request. Returns None if allowed, else the seconds until it would be."""
        if limit <= 0:
            return None
        now = self._clock()
        hits = self._hits.get(key)
        if hits is None:
            if len(self._hits) >= MAX_KEYS:  # forget the oldest key rather than grow
                self._hits.pop(next(iter(self._hits)))
            hits = self._hits[key] = deque()
        while hits and hits[0] <= now - window_s:
            hits.popleft()
        if len(hits) >= limit:
            return max(1, math.ceil(hits[0] + window_s - now))
        hits.append(now)
        return None


def check_rate(request: Request, key: str, limit: int, window_s: float = 60.0) -> None:
    wait = request.app.state.limiter.hit(key, limit, window_s)
    if wait is not None:
        raise TooManyRequests(
            f"Too many requests; try again in {wait} s", headers={"Retry-After": str(wait)}
        )


def limited(kind: str, access_type=ViewerAccess):
    """A route dependency: the workspace's rate limit and daily quota, then count the request.
    It depends on the access check, so a stranger can never use up another workspace's allowance.
    """

    async def dependency(access: access_type, request: Request) -> None:
        settings = request.app.state.settings
        workspace_id = access.workspace.id
        check_rate(request, f"ws:{workspace_id}", settings.rate_limit_per_minute)
        await quota.spend(request.app.state.sessionmaker, settings, workspace_id, kind)

    return dependency
