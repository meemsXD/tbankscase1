"""Recommendation orchestrator: per-surface cascade with resilience (§3, §7).

Each surface (`hotels`, `activities`, `routes`) goes through the pipeline
INDEPENDENTLY — its own circuit breaker, its own triggers. If ML fails only
for `activities`, the other surfaces keep serving ML content (§3.2): partial
degradation maximizes the ML share of the response.
"""

from __future__ import annotations

import time
from typing import Any

from app.api.schemas import RecommendedItem, SurfaceResult
from app.config import Settings
from app.data.repositories import CatalogRepository
from app.domain import Candidate, RecQuery
from app.fallback.cascade import FallbackCascade
from app.ml.client import MLClient, MLServiceError, MLTimeoutError
from app.ml.confidence import gate_items, is_low_confidence_response
from app.ml.contracts import MLItem
from app.observability.logging import get_logger
from app.observability.metrics import (
    ML_CONFIDENCE,
    REC_DEGRADATION,
    REC_LATENCY,
    REC_REQUESTS,
    record_cb_state,
)
from app.observability.shadow import ShadowLogger
from app.orchestrator.blender import blend
from app.resilience.bulkhead import Bulkhead, BulkheadFullError
from app.resilience.circuit_breaker import CircuitBreaker, CircuitOpenError
from app.resilience.state_store import CircuitStateStore

logger = get_logger(__name__)


class RecommendationOrchestrator:
    def __init__(
        self,
        settings: Settings,
        ml_client: MLClient,
        cascade: FallbackCascade,
        catalog: CatalogRepository,
        shadow: ShadowLogger,
        cb_store: CircuitStateStore,
    ) -> None:
        self._settings = settings
        self._ml = ml_client
        self._cascade = cascade
        self._catalog = catalog
        self._shadow = shadow
        # per-surface breakers: hotels dying must not open the circuit for routes
        self._breakers: dict[str, CircuitBreaker] = {}
        self._cb_store = cb_store
        self._bulkhead = Bulkhead(settings.ml_max_concurrency)

    def breaker(self, surface: str) -> CircuitBreaker:
        if surface not in self._breakers:
            s = self._settings
            self._breakers[surface] = CircuitBreaker(
                key=surface,
                store=self._cb_store,
                window_size=s.cb_window_size,
                error_rate_threshold=s.cb_error_rate_threshold,
                min_calls=s.cb_min_calls,
                cooldown_s=s.cb_cooldown_s,
                half_open_probes=s.cb_half_open_probes,
                backoff_factor=s.cb_backoff_factor,
                cooldown_cap_s=s.cb_cooldown_cap_s,
                probe_jitter_s=s.cb_probe_jitter_s,
                on_state_change=record_cb_state,
            )
        return self._breakers[surface]

    # ------------------------------------------------------------------ API

    async def serve_surface(self, query: RecQuery) -> SurfaceResult:
        started = time.monotonic()
        ml_candidates, low_conf, triggers = await self._try_ml(query)

        if len(ml_candidates) < query.limit:
            fallback_pool = await self._cascade.recommend(
                query,
                need=query.limit - len(ml_candidates),
                exclude_ids=frozenset(c.item_id for c in ml_candidates),
            )
        else:
            fallback_pool = []

        items, mode = blend(
            ml_candidates,
            fallback_pool,
            query.limit,
            mmr_lambda=self._settings.mmr_lambda,
            strategy=self._settings.blend_strategy,
        )
        degraded = mode != "ml" or low_conf

        # shadow pair: only when ML fully served the surface (it is "healthy"),
        # computed off the user path — see observability/shadow.py
        if mode == "ml" and self._shadow.should_sample():
            self._shadow.schedule_pair(
                query,
                items,
                lambda: self._cascade.recommend(query, need=query.limit),
            )

        elapsed = time.monotonic() - started
        REC_REQUESTS.labels(surface=query.surface, mode=mode).inc()
        REC_LATENCY.labels(surface=query.surface, mode=mode).observe(elapsed)
        for trigger in triggers:
            REC_DEGRADATION.labels(surface=query.surface, trigger=trigger).inc()

        logger.info(
            "surface_served",
            surface=query.surface,
            mode=mode,
            degraded=degraded,
            triggers=list(triggers),
            n_items=len(items),
            latency_ms=round(elapsed * 1000, 1),
            cb_state=self.breaker(query.surface).state.value,
        )

        return SurfaceResult(
            surface=query.surface,
            items=[self._to_api_item(c) for c in items],
            mode=mode,  # validated by pydantic Literal
            degraded=degraded,
            section_title=self._section_title(mode, items),
        )

    # ------------------------------------------------------------- ML branch

    async def _try_ml(
        self, query: RecQuery
    ) -> tuple[list[Candidate], bool, list[str]]:
        """Call ML behind CB + bulkhead + double timeout; gate by confidence.

        Returns (gated ML candidates in ML order, low_confidence_flag, triggers).
        """
        surface = query.surface
        breaker = self.breaker(surface)
        triggers: list[str] = []

        try:
            breaker.try_acquire()
        except CircuitOpenError:
            triggers.append("circuit_open")
            return [], False, triggers

        try:
            async with self._bulkhead:
                response = await self._ml.recommend(
                    surface, self._ml_context(query), query.limit
                )
        except BulkheadFullError:
            # not recorded in the CB: ML wasn't even called, we just refuse to
            # queue — saturation is not evidence that the service is broken
            breaker.release()
            triggers.append("bulkhead_full")
            return [], False, triggers
        except MLTimeoutError:
            breaker.on_failure()
            triggers.append("timeout_hard")
            return [], False, triggers
        except MLServiceError:
            breaker.on_failure()
            triggers.append("ml_failure")
            return [], False, triggers

        breaker.on_success()
        if response.partial:
            triggers.append("timeout_soft")  # partial ML kept, tail backfilled

        for it in response.items:
            ML_CONFIDENCE.observe(it.confidence)

        kept, dropped = gate_items(response.items, self._settings.conf_threshold)
        low_conf = is_low_confidence_response(
            kept,
            query.limit,
            min_ml_items_ratio=self._settings.min_ml_items_ratio,
            conf_threshold=self._settings.conf_threshold,
        )
        if dropped or low_conf:
            triggers.append("low_confidence")

        candidates = await self._resolve_ml_items(kept, query)
        return candidates, low_conf, triggers

    async def _resolve_ml_items(self, items: list[MLItem], query: RecQuery) -> list[Candidate]:
        """Validate ML ids against the catalog (hallucination guard) and enrich."""
        out: list[Candidate] = []
        for ml_item in sorted(items, key=lambda i: i.rank):
            item = await self._catalog.get(ml_item.item_id)
            if item is None or not item.available or item.surface != query.surface:
                logger.warning(
                    "ml_item_rejected", item_id=ml_item.item_id, surface=query.surface
                )
                continue
            out.append(
                Candidate(
                    item_id=item.item_id,
                    surface=item.surface,
                    title=item.title,
                    score=round(ml_item.confidence, 4),
                    source="ml",
                    reason=ml_item.reason or "Подобрано для вас",
                    tags=item.tags,
                    region=item.region,
                    price_tier=item.price_tier,
                    category=item.category,
                    confidence=ml_item.confidence,
                )
            )
        return out

    def _ml_context(self, query: RecQuery) -> dict[str, Any]:
        # the RAG side (retrieval over catalog/history) lives in the ML service;
        # we pass the request context only
        return {
            "user_id": query.user_id,
            "trip_id": query.trip_id,
            "geo": query.geo,
            "trip_type": query.trip_type,
            "season": query.season,
            "group_members": list(query.group_member_ids),
            "limit": query.limit,
        }

    # ------------------------------------------------------------- assembly

    def _section_title(self, mode: str, items: list[Candidate]) -> str | None:
        """honest_relabel (§11): pure popularity/static must not be sold as
        personal, but no scary degradation banners either."""
        if not self._settings.honest_relabel:
            return None
        personalized = mode != "fallback" or any(c.source == "personal" for c in items)
        return "Для вас" if personalized else "Популярно у путешественников"

    @staticmethod
    def _to_api_item(c: Candidate) -> RecommendedItem:
        return RecommendedItem(
            item_id=c.item_id,
            surface=c.surface,
            title=c.title,
            score=c.score,
            source=c.source,
            reason=c.reason,
            meta={"confidence": c.confidence} if c.confidence is not None else {},
        )
