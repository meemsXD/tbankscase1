"""httpx client for the ML service (OpenAI-compatible streaming endpoint).

Implements the double timeout from §7.2:

- soft (default 2.2s): if the model has already streamed some items, we keep
  them (`partial=True`) and stop waiting — the tail is backfilled from the
  fallback cascade. why: the hard 3s cutoff alone would throw away useful,
  already-received work; the most relevant top usually arrives first.
- hard (3.0s): connection cut. Zero items by then -> MLTimeoutError.

The model streams NDJSON lines inside the chat-completion delta content:
    {"item_id": "...", "rank": 1, "retrieval_score": 0.83, "confidence": 0.9}
Complete lines are parsed incrementally, so a partial answer is usable.

Reading goes through a pump task + queue: awaiting the queue (not the stream
iterator) lets a timeout cancel the *wait* without killing the stream, so
"past soft with zero items — keep waiting until hard" actually works.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from app.ml.confidence import Calibrator, IdentityCalibrator, resolve_confidence
from app.ml.contracts import MLItem, MLResponse


class MLServiceError(Exception):
    """Connection error / 5xx / malformed stream — counts as a CB failure."""


class MLTimeoutError(MLServiceError):
    """Hard deadline hit with zero items received."""


_EOF = object()


class MLClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        soft_timeout_s: float,
        hard_timeout_s: float,
        calibrator: Calibrator | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._model = model
        self._soft = soft_timeout_s
        self._hard = hard_timeout_s
        self._calibrator = calibrator or IdentityCalibrator()
        self._clock = clock
        # connect timeout well below the hard deadline: a dead host must fail
        # fast, not eat the whole latency budget
        timeout = httpx.Timeout(connect=min(1.0, hard_timeout_s), read=None, write=5.0, pool=1.0)
        self._client = httpx.AsyncClient(base_url=base_url, timeout=timeout, transport=transport)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def recommend(self, surface: str, context: dict[str, Any], limit: int) -> MLResponse:
        started = self._clock()
        items: list[MLItem] = []
        truncated = False

        payload = {
            "model": self._model,
            "stream": True,
            "messages": self._build_messages(surface, context, limit),
        }

        try:
            async with self._client.stream("POST", "/chat/completions", json=payload) as response:
                if response.status_code >= 400:
                    raise MLServiceError(f"ML returned {response.status_code}")
                truncated = await self._consume_stream(
                    response, items, surface, limit, started
                )
        except MLServiceError:
            raise
        except httpx.HTTPError as exc:
            if not items:
                raise MLServiceError(f"ML transport error: {exc!r}") from exc
            truncated = True  # connection died mid-stream; keep what we got

        if not items:
            raise MLTimeoutError(f"{surface}: stream ended with no items")

        latency_ms = (self._clock() - started) * 1000
        confs = [it.confidence for it in items]
        return MLResponse(
            surface=surface,
            items=items,
            response_confidence=sum(confs) / len(confs),
            latency_ms=latency_ms,
            partial=truncated,
        )

    # ------------------------------------------------------------- internals

    async def _consume_stream(
        self,
        response: httpx.Response,
        items: list[MLItem],
        surface: str,
        limit: int,
        started: float,
    ) -> bool:
        """Drain the SSE stream under soft/hard deadlines. Returns `truncated`."""
        soft_deadline = started + self._soft
        hard_deadline = started + self._hard
        buffer = ""

        queue: asyncio.Queue[Any] = asyncio.Queue()

        async def _pump() -> None:
            try:
                async for raw_line in response.aiter_lines():
                    queue.put_nowait(raw_line)
            except httpx.HTTPError as exc:
                queue.put_nowait(exc)
            finally:
                queue.put_nowait(_EOF)

        pump = asyncio.create_task(_pump())
        try:
            while True:
                now = self._clock()
                if now >= hard_deadline:
                    return True
                # wait only until the *next* relevant deadline
                next_deadline = soft_deadline if now < soft_deadline else hard_deadline
                try:
                    got = await asyncio.wait_for(
                        queue.get(), timeout=max(0.001, next_deadline - now)
                    )
                except TimeoutError:
                    if items:
                        return True  # soft (or hard) timeout with partial content
                    if self._clock() >= hard_deadline:
                        raise MLTimeoutError(
                            f"{surface}: hard timeout {self._hard}s, no items"
                        ) from None
                    continue  # past soft with nothing yet — keep waiting to hard

                if got is _EOF:
                    return False
                if isinstance(got, Exception):
                    if items:
                        return True
                    raise MLServiceError(f"ML transport error: {got!r}") from got

                buffer = self._consume_sse_line(got, buffer, items, surface)
                if len(items) >= limit:
                    return False
        finally:
            pump.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pump

    def _consume_sse_line(self, raw: str, buffer: str, items: list[MLItem], surface: str) -> str:
        """Parse one SSE line, extract complete NDJSON item lines from deltas."""
        raw = raw.strip()
        if not raw.startswith("data:"):
            return buffer
        data = raw[len("data:") :].strip()
        if not data or data == "[DONE]":
            return buffer
        try:
            chunk = json.loads(data)
            delta = chunk["choices"][0].get("delta", {}).get("content") or ""
        except (json.JSONDecodeError, KeyError, IndexError):
            return buffer  # tolerate junk chunks; a malformed chunk != dead stream
        buffer += delta
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            item = self._parse_item(line, rank=len(items) + 1)
            if item is not None:
                items.append(item)
        return buffer

    def _parse_item(self, line: str, rank: int) -> MLItem | None:
        line = line.strip()
        if not line:
            return None
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(d, dict) or "item_id" not in d:
            return None
        confidence = resolve_confidence(
            retrieval_score=d.get("retrieval_score"),
            self_reported=d.get("confidence"),
            calibrator=self._calibrator,
        )
        return MLItem(
            item_id=str(d["item_id"]),
            rank=int(d.get("rank", rank)),
            confidence=confidence,
            reason=d.get("reason"),
        )

    def _build_messages(
        self, surface: str, context: dict[str, Any], limit: int
    ) -> list[dict[str, str]]:
        # The real RAG pipeline lives server-side; this prompt just carries the
        # request context. The model contract is: NDJSON lines, one item each.
        return [
            {
                "role": "system",
                "content": (
                    "You are a travel recommender. Respond ONLY with NDJSON lines: "
                    '{"item_id": str, "rank": int, "retrieval_score": float, '
                    '"confidence": float, "reason": str}. '
                    f"Return at most {limit} items for surface '{surface}'."
                ),
            },
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, default=str)},
        ]
