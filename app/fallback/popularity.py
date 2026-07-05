"""Tier 2 — segmented popularity.

Ranking by smoothed popularity (Wilson/Bayes, computed by the worker) in the
`geo × season × trip_type` cut, with hierarchical segment fallback down to the
global top. Serves cold start and users whose Tier 1 came up empty.
"""

from __future__ import annotations

from app.data.repositories import CatalogRepository, ProfileRepository
from app.data.views import PopularityViews
from app.domain import Candidate, RecQuery
from app.fallback.group import group_budget_tier


class PopularityRecommender:
    def __init__(
        self,
        catalog: CatalogRepository,
        profiles: ProfileRepository,
        views: PopularityViews,
    ) -> None:
        self._catalog = catalog
        self._profiles = profiles
        self._views = views

    async def recommend(self, query: RecQuery, k: int) -> list[Candidate]:
        rows = self._views.top(query.surface, query.geo, query.season, query.trip_type)
        if not rows:
            return []

        budget_tier = await self._budget_tier(query)
        out: list[Candidate] = []
        for item_id, score in rows:
            item = await self._catalog.get(item_id)
            if item is None or not item.available:
                continue
            if query.geo is not None and item.region != query.geo:
                continue  # global-top fallback may contain other regions
            if budget_tier is not None and item.price_tier > budget_tier + 1:
                continue
            out.append(
                Candidate(
                    item_id=item.item_id,
                    surface=item.surface,
                    title=item.title,
                    score=round(min(1.0, score), 4),
                    source="popularity",
                    reason=self._reason(query),
                    tags=item.tags,
                    region=item.region,
                    price_tier=item.price_tier,
                    category=item.category,
                )
            )
            if len(out) >= k:
                break
        return out

    async def _budget_tier(self, query: RecQuery) -> int | None:
        if query.is_group:
            profiles = [await self._profiles.get(uid) for uid in query.group_member_ids]
            return group_budget_tier(profiles)
        if query.user_id is None:
            return None
        profile = await self._profiles.get(query.user_id)
        return profile.budget_tier if profile else None

    @staticmethod
    def _reason(query: RecQuery) -> str:
        if query.geo:
            return f"Популярно у путешественников в {query.geo}"
        return "Популярно у путешественников"
