"""Shadow mode (§13.3) — the offline dataset for "how much worse is fallback".

Problem: fallback quality can't be measured online because it activates
exactly when ML is unavailable. Solution: while ML is HEALTHY, for a sample
of requests we also compute what fallback *would have returned* — outside the
user path, best-effort — and log the (ml, fallback) pair as JSONL.

The resulting dataset supports offline ranking metrics with ML as the silver
truth: nDCG@k, MAP, overlap@k, Kendall's τ, plus coverage/diversity/novelty
of the fallback output (recipes in README).

⚠️ This is logging of *live, already-served* results for evaluation — not
pre-computing/caching ML predictions, so the P.S. constraint is intact.
"""

from __future__ import annotations

import asyncio
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.domain import Candidate, RecQuery
from app.observability.logging import get_logger
from app.observability.metrics import SHADOW_PAIRS

logger = get_logger(__name__)


class ShadowLogger:
    def __init__(
        self,
        enabled: bool,
        sample_rate: float,
        log_path: str,
        rng: random.Random | None = None,
    ) -> None:
        self._enabled = enabled
        self._sample_rate = sample_rate
        self._path = Path(log_path)
        self._rng = rng or random.Random()
        self._lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[None]] = set()

    def should_sample(self) -> bool:
        return self._enabled and self._rng.random() < self._sample_rate

    def schedule_pair(
        self,
        query: RecQuery,
        ml_items: list[Candidate],
        fallback_factory: Any,  # async callable () -> list[Candidate]
    ) -> None:
        """Fire-and-forget: never blocks or fails the user path."""
        task = asyncio.create_task(self._compute_and_log(query, ml_items, fallback_factory))
        # keep a strong ref until done, otherwise GC may cancel the task
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _compute_and_log(
        self,
        query: RecQuery,
        ml_items: list[Candidate],
        fallback_factory: Any,
    ) -> None:
        try:
            fallback_items: list[Candidate] = await fallback_factory()
            record = {
                "ts": datetime.now(UTC).isoformat(),
                "surface": query.surface,
                "user_id": query.user_id,
                "geo": query.geo,
                "trip_type": query.trip_type,
                "season": query.season,
                "limit": query.limit,
                "ml": [self._slim(c) for c in ml_items],
                "fallback": [self._slim(c) for c in fallback_items],
            }
            async with self._lock:
                # append is cheap; a real deployment would ship this to Kafka/S3
                with self._path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            SHADOW_PAIRS.labels(surface=query.surface).inc()
        except Exception:
            # best-effort by design, but never silent: we want to see breakage
            logger.exception("shadow_pair_failed", surface=query.surface)

    async def drain(self) -> None:
        """Await in-flight shadow tasks (used in tests and shutdown)."""
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    @staticmethod
    def _slim(c: Candidate) -> dict[str, Any]:
        return {
            "item_id": c.item_id,
            "score": c.score,
            "source": c.source,
            "confidence": c.confidence,
        }
