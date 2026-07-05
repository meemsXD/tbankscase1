"""Fallback cascade orchestration: Tier 1 → Tier 2 → Tier 3 (§5).

Each next tier fires only if the previous ones could not fill the required
number of slots. The final list is never empty: Tier 3 is data-independent.
"""

from __future__ import annotations

from app.domain import Candidate, RecQuery
from app.fallback.personal import PersonalRecommender
from app.fallback.popularity import PopularityRecommender
from app.fallback.static_default import StaticDefaultRecommender
from app.observability.logging import get_logger
from app.observability.metrics import FALLBACK_TIER_USED

logger = get_logger(__name__)

Recommender = PersonalRecommender | PopularityRecommender | StaticDefaultRecommender


class FallbackCascade:
    def __init__(
        self,
        personal: PersonalRecommender,
        popularity: PopularityRecommender,
        static_default: StaticDefaultRecommender,
    ) -> None:
        self._tiers: list[tuple[str, Recommender]] = [
            ("personal", personal),
            ("popularity", popularity),
            ("static", static_default),
        ]

    async def recommend(
        self, query: RecQuery, need: int, exclude_ids: frozenset[str] = frozenset()
    ) -> list[Candidate]:
        """Fill up to `need` slots, skipping `exclude_ids` (already-placed ML items)."""
        out: list[Candidate] = []
        taken: set[str] = set(exclude_ids)

        for tier_name, recommender in self._tiers:
            if len(out) >= need:
                break
            # over-fetch so dedup against ML/previous tiers doesn't starve us
            fetched = await recommender.recommend(query, k=need + len(taken))
            added = 0
            for cand in fetched:
                if cand.item_id in taken:
                    continue
                out.append(cand)
                taken.add(cand.item_id)
                added += 1
                if len(out) >= need:
                    break
            if added:
                FALLBACK_TIER_USED.labels(tier=tier_name).inc()
                logger.debug(
                    "fallback_tier_used",
                    tier=tier_name,
                    surface=query.surface,
                    added=added,
                    need=need,
                )
        return out[:need]
