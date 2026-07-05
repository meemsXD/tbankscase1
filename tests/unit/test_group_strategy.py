"""group_strategy actually changes group ranking (§9).

Three items, two group members with opposite tastes and one "common ground"
item both mildly like:
  - h1: exactly member1's favorite, member2's least favorite
  - h2: exactly member2's favorite, member1's least favorite
  - h3: moderate for both — nobody's favorite, nobody's reject

"least_misery" must pick h3 (acceptable to everyone). "average" with the
initiator weighted higher must pick h1 (the initiator's favorite), proving
both `group_strategy` and `group_initiator_weight` are wired end-to-end and
not silently ignored.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.config import Settings
from app.data.repositories import (
    CatalogItem,
    InMemoryCatalogRepository,
    InMemoryProfileRepository,
)
from app.data.views import (
    CooccurrenceViews,
    PopularityViews,
    ProfileViews,
    UserSignal,
    ViewStore,
)
from app.domain import RecQuery
from app.fallback.group import average_scores, group_budget_tier, least_misery
from app.fallback.personal import PersonalRecommender

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def make_catalog() -> InMemoryCatalogRepository:
    items = [
        CatalogItem(
            item_id="h1", surface="hotels", title="H1", tags=("beach", "luxury"),
            region="PAR", price_tier=2, category="hotel", created_at=NOW,
        ),
        CatalogItem(
            item_id="h2", surface="hotels", title="H2", tags=("budget", "hiking"),
            region="PAR", price_tier=2, category="hotel", created_at=NOW,
        ),
        CatalogItem(
            item_id="h3", surface="hotels", title="H3", tags=("beach", "hiking"),
            region="PAR", price_tier=2, category="hotel", created_at=NOW,
        ),
    ]
    return InMemoryCatalogRepository(items)


def make_recommender(settings: Settings) -> PersonalRecommender:
    view_store = ViewStore()
    profile_views = ProfileViews(view_store)
    profile_views.put(
        {
            "m1": UserSignal(
                vector={"beach": 1.0, "luxury": 1.0},
                seen_items=frozenset(), cancelled_items=frozenset(), low_rated_items=frozenset(),
            ),
            "m2": UserSignal(
                vector={"budget": 1.0, "hiking": 1.0},
                seen_items=frozenset(), cancelled_items=frozenset(), low_rated_items=frozenset(),
            ),
        }
    )
    return PersonalRecommender(
        catalog=make_catalog(),
        profiles=InMemoryProfileRepository({}),
        profile_views=profile_views,
        cooccurrence_views=CooccurrenceViews(view_store),
        popularity_views=PopularityViews(view_store),
        settings=settings,
    )


GROUP_QUERY = RecQuery(
    surface="hotels", limit=3, geo="PAR", group_member_ids=("m1", "m2")
)


class TestLeastMiseryVsAverage:
    async def test_least_misery_picks_common_ground(self):
        settings = Settings(group_strategy="least_misery")
        rec = make_recommender(settings)
        ranked = await rec.recommend(GROUP_QUERY, k=3)
        assert ranked[0].item_id == "h3"

    async def test_average_with_initiator_weight_picks_initiators_favorite(self):
        settings = Settings(group_strategy="average", group_initiator_weight=2.0)
        rec = make_recommender(settings)
        ranked = await rec.recommend(GROUP_QUERY, k=3)
        assert ranked[0].item_id == "h1"  # m1 is the initiator (first in group_member_ids)

    async def test_unweighted_average_ties_the_two_favorites(self):
        settings = Settings(group_strategy="average", group_initiator_weight=1.0)
        rec = make_recommender(settings)
        ranked = await rec.recommend(GROUP_QUERY, k=3)
        top_two_scores = {ranked[0].score, ranked[1].score}
        assert len(top_two_scores) == 1  # h1 and h2 tie without initiator weighting
        assert {ranked[0].item_id, ranked[1].item_id} == {"h1", "h2"}


class TestCombinators:
    def test_least_misery_is_the_min(self):
        out = least_misery([{"a": 0.9, "b": 0.1}, {"a": 0.1, "b": 0.9}])
        assert out == {"a": 0.1, "b": 0.1}

    def test_average_is_unweighted_mean_by_default(self):
        out = average_scores([{"a": 1.0}, {"a": 0.0}])
        assert out["a"] == pytest.approx(0.5)

    def test_average_respects_weights(self):
        out = average_scores([{"a": 1.0}, {"a": 0.0}], weights=[2.0, 1.0])
        assert out["a"] == pytest.approx(2 / 3)

    def test_average_rejects_mismatched_weights(self):
        with pytest.raises(ValueError, match="align"):
            average_scores([{"a": 1.0}, {"a": 0.0}], weights=[1.0])

    def test_intersection_only(self):
        # item only present for one member -> dropped, not treated as 0
        out_lm = least_misery([{"a": 1.0, "b": 1.0}, {"a": 0.5}])
        assert out_lm == {"a": 0.5}
        out_avg = average_scores([{"a": 1.0, "b": 1.0}, {"a": 0.5}])
        assert out_avg == {"a": 0.75}


def test_group_budget_tier_is_the_minimum():
    from app.data.repositories import UserProfile

    profiles = [
        UserProfile(user_id="m1", budget_tier=4),
        UserProfile(user_id="m2", budget_tier=1),
        None,
    ]
    assert group_budget_tier(profiles) == 1
