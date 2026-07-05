"""In-process fake ML transport with true streaming.

httpx.ASGITransport buffers the whole ASGI response, which breaks
soft-timeout scenarios; this transport plays the same PlannedStream profiles
(fake_ml/profiles.py) as an httpx AsyncByteStream with real delays, so
integration/chaos tests exercise the actual double-timeout code path.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable

import httpx

from fake_ml.profiles import PlannedStream, build_plan, parse_request

# profile may be a constant or per-surface, e.g. {"activities": "error"}
ProfileSpec = str | dict[str, str] | Callable[[str], str]


class _PlanStream(httpx.AsyncByteStream):
    def __init__(self, plan: PlannedStream) -> None:
        self._plan = plan

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for delay, chunk in self._plan.events:
            if delay > 0:
                await asyncio.sleep(delay)
            if chunk:
                yield chunk.encode()

    async def aclose(self) -> None:  # pragma: no cover - nothing to release
        return


class FakeMLTransport(httpx.AsyncBaseTransport):
    def __init__(self, profile: ProfileSpec = "healthy") -> None:
        self.profile = profile
        self.calls = 0
        self.calls_by_surface: dict[str, int] = {}

    def _resolve_profile(self, surface: str) -> str:
        if callable(self.profile):
            return self.profile(surface)
        if isinstance(self.profile, dict):
            return self.profile.get(surface, "healthy")
        return self.profile

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode() or "{}")
        surface, geo, limit = parse_request(body)
        profile = self._resolve_profile(surface)
        call_index = self.calls
        self.calls += 1
        self.calls_by_surface[surface] = self.calls_by_surface.get(surface, 0) + 1

        plan = build_plan(profile, surface, geo, limit, call_index=call_index)
        if plan.status != 200:
            return httpx.Response(plan.status, json={"error": "injected failure"})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_PlanStream(plan),
        )
