"""Tier 1 — personal heuristic: content-based + item-item CF.

Fast (single-digit ms), deterministic, explainable, built entirely on
internal data. Keeps *personalization* alive in fallback instead of dumping
everyone to a popularity chart.

score(item, member) =
      w_c  · content_sim(item, profile_vector)      # cosine over tags
    + w_cf · cf_signal(item, history)               # item-item lift (view)
    + w_p  · popularity_prior(item, segment)        # Tier-2 view as a prior
    + w_r  · recency_boost(item)                    # content freshness
    - cancel_penalty(item, member)                  # explicit negative signal
    subject to business filters (availability, budget)

All signals are read from pre-computed views — the online path does no heavy
math, keeping the fallback latency budget (§11, p95 < 300ms).

Group trips (§9) score each member individually against the same candidate
pool, then combine per-item scores across members via `group_strategy`:
"least_misery" (min — nobody is badly served) or "average" (mean — optimizes
the group's total satisfaction). Combination is an intersection over member
score sets, so an item only survives if every present member has *some*
positive affinity for it — a group with no shared ground correctly falls
through to Tier 2 rather than forcing a compromise nobody wants.
"""

from __future__ import annotations

from datetime import UTC, datetime

from app.config import Settings
from app.data.repositories import CatalogItem, CatalogRepository, ProfileRepository
from app.data.scoring import cosine, exp_decay_weight, normalize_scores
from app.data.views import CooccurrenceViews, PopularityViews, ProfileViews, UserSignal
from app.domain import Candidate, RecQuery
from app.fallback.group import average_scores, group_budget_tier, least_misery
from app.observability.logging import get_logger

logger = get_logger(__name__)


class PersonalRecommender:
    def __init__(
        self,
        catalog: CatalogRepository,
        profiles: ProfileRepository,
        profile_views: ProfileViews,
        cooccurrence_views: CooccurrenceViews,
        popularity_views: PopularityViews,
        settings: Settings,
    ) -> None:
        self._catalog = catalog
        self._profiles = profiles
        self._profile_views = profile_views
        self._cooc = cooccurrence_views
        self._popularity = popularity_views
        self._settings = settings

    async def recommend(self, query: RecQuery, k: int) -> list[Candidate]:
        if query.is_group:
            return await self._recommend_group(query, k)
        return await self._recommend_single(query, k)

    async def _recommend_single(self, query: RecQuery, k: int) -> list[Candidate]:
        if query.user_id is None:
            return []  # no history and no onboarding prefs -> skip to Tier 2
        signal = self._profile_views.signal(query.user_id)
        if signal is None or not signal.vector:
            return []

        profile = await self._profiles.get(query.user_id)
        budget_tier = profile.budget_tier if profile else None

        candidates = await self._catalog.by_surface(query.surface, query.geo)
        # business filters: availability handled by repo; budget cap here.
        # why +1: a slightly-above-budget item is a valid stretch option,
        # two tiers above is not.
        if budget_tier is not None:
            candidates = [it for it in candidates if it.price_tier <= budget_tier + 1]
        # novelty: don't re-recommend what the user already booked
        candidates = [it for it in candidates if it.item_id not in signal.seen_items]
        if not candidates:
            return []

        pop_prior = dict(
            self._popularity.top(query.surface, query.geo, query.season, query.trip_type)
        )
        scored, cf_reason = self._score_for_signal(candidates, signal, pop_prior)

        final = normalize_scores({item_id: v for item_id, v in scored.items() if v > 0})
        ranked = sorted(final.items(), key=lambda kv: kv[1], reverse=True)[:k]

        by_id = {it.item_id: it for it in candidates}
        return [
            self._to_candidate(by_id[item_id], score, signal, cf_reason.get(item_id))
            for item_id, score in ranked
        ]

    async def _recommend_group(self, query: RecQuery, k: int) -> list[Candidate]:
        member_signals = [
            (uid, self._profile_views.signal(uid)) for uid in query.group_member_ids
        ]
        present = [(uid, sig) for uid, sig in member_signals if sig is not None and sig.vector]
        if not present:
            return []  # nobody in the group has any signal -> Tier 2

        profiles = [await self._profiles.get(uid) for uid in query.group_member_ids]
        budget_tier = group_budget_tier(profiles)

        candidates = await self._catalog.by_surface(query.surface, query.geo)
        if budget_tier is not None:
            candidates = [it for it in candidates if it.price_tier <= budget_tier + 1]
        # novelty: skip anything any member has already booked
        seen_union: frozenset[str] = frozenset().union(*(sig.seen_items for _, sig in present))
        candidates = [it for it in candidates if it.item_id not in seen_union]
        if not candidates:
            return []

        pop_prior = dict(
            self._popularity.top(query.surface, query.geo, query.season, query.trip_type)
        )

        per_member: list[tuple[str, dict[str, float]]] = []
        for uid, sig in present:
            raw, _cf_reason = self._score_for_signal(candidates, sig, pop_prior)
            normalized = normalize_scores({item_id: v for item_id, v in raw.items() if v > 0})
            if normalized:
                per_member.append((uid, normalized))
        if not per_member:
            return []

        member_scores = [scores for _uid, scores in per_member]
        if self._settings.group_strategy == "average":
            initiator_id = query.group_member_ids[0] if query.group_member_ids else None
            weights = [
                self._settings.group_initiator_weight if uid == initiator_id else 1.0
                for uid, _scores in per_member
            ]
            combined = average_scores(member_scores, weights=weights)
        else:
            combined = least_misery(member_scores)
        if not combined:
            return []  # no common ground across members -> Tier 2, not a forced compromise

        final = normalize_scores(combined)
        ranked = sorted(final.items(), key=lambda kv: kv[1], reverse=True)[:k]

        by_id = {it.item_id: it for it in candidates}
        return [self._to_group_candidate(by_id[item_id], score) for item_id, score in ranked]

    # ------------------------------------------------------------- internals

    def _score_for_signal(
        self,
        candidates: list[CatalogItem],
        signal: UserSignal,
        pop_prior: dict[str, float],
    ) -> tuple[dict[str, float], dict[str, str]]:
        """Raw weighted score per candidate for one signal (user or group member)."""
        now = datetime.now(UTC)
        content_raw: dict[str, float] = {}
        cf_raw: dict[str, float] = {}
        recency_raw: dict[str, float] = {}
        cf_reason: dict[str, str] = {}

        for it in candidates:
            item_vec = {t: 1.0 for t in it.tags}
            content_raw[it.item_id] = cosine(item_vec, signal.vector)
            cf_raw[it.item_id], cf_reason_src = self._cf_signal(it.item_id, signal)
            if cf_reason_src:
                cf_reason[it.item_id] = cf_reason_src
            age_days = max(0.0, (now - it.created_at).total_seconds() / 86400)
            recency_raw[it.item_id] = exp_decay_weight(
                age_days, self._settings.recency_halflife_days
            )

        # heterogeneous signals -> one scale before the weighted sum
        content_n = normalize_scores(content_raw)
        cf_n = normalize_scores(cf_raw)
        pop_n = normalize_scores({it.item_id: pop_prior.get(it.item_id, 0.0) for it in candidates})
        recency_n = normalize_scores(recency_raw)

        s = self._settings
        scored: dict[str, float] = {}
        for it in candidates:
            score = (
                s.w_content * content_n.get(it.item_id, 0.0)
                + s.w_cf * cf_n.get(it.item_id, 0.0)
                + s.w_popularity * pop_n.get(it.item_id, 0.0)
                + s.w_recency * recency_n.get(it.item_id, 0.0)
            )
            if it.item_id in signal.cancelled_items or it.item_id in signal.low_rated_items:
                score -= s.cancel_penalty
            scored[it.item_id] = score
        return scored, cf_reason

    def _cf_signal(self, item_id: str, signal: UserSignal) -> tuple[float, str | None]:
        """'Those who booked X also booked Y' from the pre-computed view."""
        best = 0.0
        best_src: str | None = None
        total = 0.0
        for booked in signal.seen_items:
            for related_id, weight in self._cooc.related(booked):
                if related_id == item_id:
                    total += weight
                    if weight > best:
                        best, best_src = weight, booked
        return total, best_src

    def _to_candidate(
        self,
        item: CatalogItem,
        score: float,
        signal: UserSignal,
        cf_source: str | None,
    ) -> Candidate:
        reason: str | None
        if cf_source is not None:
            reason = f"Потому что вы бронировали {cf_source}"
        else:
            top_tag = max(item.tags, key=lambda t: signal.vector.get(t, 0.0), default=None)
            reason = f"Вам интересно: {top_tag}" if top_tag else None
        return Candidate(
            item_id=item.item_id,
            surface=item.surface,
            title=item.title,
            score=round(score, 4),
            source="personal",
            reason=reason,
            tags=item.tags,
            region=item.region,
            price_tier=item.price_tier,
            category=item.category,
        )

    @staticmethod
    def _to_group_candidate(item: CatalogItem, score: float) -> Candidate:
        return Candidate(
            item_id=item.item_id,
            surface=item.surface,
            title=item.title,
            score=round(score, 4),
            source="personal",
            reason="Подходит интересам вашей группы",
            tags=item.tags,
            region=item.region,
            price_tier=item.price_tier,
            category=item.category,
        )
