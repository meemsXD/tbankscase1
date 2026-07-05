"""Bulkhead: cap on concurrent in-flight ML calls.

why: with a "slow but alive" ML, requests otherwise pile up and exhaust the
worker pool/memory — degradation turns into a full outage. When the semaphore
is busy we do NOT queue: the caller goes to fallback immediately, which is
both faster for the user and safer for the service.
"""

from __future__ import annotations

import asyncio
from types import TracebackType


class BulkheadFullError(Exception):
    """All ML slots busy; caller must fall back immediately."""


class Bulkhead:
    def __init__(self, max_concurrency: int) -> None:
        self._sem = asyncio.Semaphore(max_concurrency)
        self._max = max_concurrency

    @property
    def available(self) -> int:
        return self._sem._value  # noqa: SLF001 — informational, for metrics only

    async def __aenter__(self) -> Bulkhead:
        # non-blocking acquire: never wait for a slot
        if self._sem.locked():
            raise BulkheadFullError("ML bulkhead full")
        await self._sem.acquire()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._sem.release()
