"""Deterministic demo dataset for the local run and integration tests.

Not production code — production plugs PostgreSQL repositories instead.
Seeded RNG keeps tests reproducible.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

from app.config import SURFACES, Surface
from app.data.repositories import (
    CatalogItem,
    Event,
    InMemoryCatalogRepository,
    InMemoryEventRepository,
    InMemoryProfileRepository,
    UserProfile,
)

REGIONS = ("PAR", "ROM", "TOK")

TAGS: dict[Surface, tuple[str, ...]] = {
    "hotels": ("luxury", "budget", "family", "boutique", "spa", "central", "quiet", "business"),
    "activities": (
        "museum", "food", "hiking", "nightlife", "family", "art", "history", "adventure",
    ),
    "routes": ("walking", "scenic", "history", "food", "day-trip", "family", "adventure"),
}

CATEGORIES: dict[Surface, tuple[str, ...]] = {
    "hotels": ("hotel", "aparthotel", "hostel", "resort"),
    "activities": ("tour", "attraction", "experience", "outdoor"),
    "routes": ("city-walk", "roadtrip", "multi-day"),
}

_COUNTS: dict[Surface, int] = {"hotels": 14, "activities": 16, "routes": 8}


def build_catalog(now: datetime | None = None) -> list[CatalogItem]:
    now = now or datetime.now(UTC)
    rng = random.Random(42)
    items: list[CatalogItem] = []
    for surface in SURFACES:
        for region in REGIONS:
            for i in range(_COUNTS[surface]):
                tags = tuple(rng.sample(TAGS[surface], k=3))
                items.append(
                    CatalogItem(
                        item_id=f"{surface[:3]}-{region}-{i:02d}",
                        surface=surface,
                        title=f"{region} {surface[:-1]} #{i}",
                        tags=tags,
                        region=region,
                        price_tier=rng.randint(1, 4),
                        category=rng.choice(CATEGORIES[surface]),
                        available=True,
                        created_at=now - timedelta(days=rng.randint(1, 400)),
                    )
                )
    return items


def build_profiles() -> dict[str, UserProfile]:
    return {
        "alice": UserProfile(
            user_id="alice",
            budget_tier=4,
            trip_types=("leisure",),
            interest_tags=("art", "museum", "luxury", "spa", "food"),
            preferred_regions=("PAR",),
        ),
        "bob": UserProfile(
            user_id="bob",
            budget_tier=1,
            trip_types=("adventure",),
            interest_tags=("hiking", "adventure", "budget", "scenic"),
            preferred_regions=("TOK",),
        ),
        "carol": UserProfile(
            user_id="carol",
            budget_tier=2,
            trip_types=("family",),
            interest_tags=("family",),
            preferred_regions=("ROM",),
        ),
        # dave: cold start — profile exists, но ни истории, ни interest_tags
        "dave": UserProfile(user_id="dave", budget_tier=2),
    }


def build_events(catalog: list[CatalogItem], now: datetime | None = None) -> list[Event]:
    now = now or datetime.now(UTC)
    rng = random.Random(7)
    by_surface: dict[Surface, list[CatalogItem]] = {s: [] for s in SURFACES}
    for it in catalog:
        by_surface[it.surface].append(it)

    events: list[Event] = []

    def add(
        user: str, item: CatalogItem, kind: str, days_ago: float, rating: float | None = None
    ) -> None:
        events.append(
            Event(
                user_id=user,
                item_id=item.item_id,
                event_type=kind,  # type: ignore[arg-type]
                ts=now - timedelta(days=days_ago),
                rating=rating,
            )
        )

    # Named users: histories aligned with their interests + explicit negatives
    profile_tags = {
        "alice": {"art", "museum", "luxury", "spa", "food"},
        "bob": {"hiking", "adventure", "budget", "scenic"},
        "carol": {"family",},
    }
    for user, wanted in profile_tags.items():
        for surface in SURFACES:
            matching = [it for it in by_surface[surface] if wanted & set(it.tags)]
            rng.shuffle(matching)
            for j, item in enumerate(matching[:5]):
                add(user, item, "view", days_ago=rng.uniform(1, 60))
                if j < 3:
                    add(user, item, "booking", days_ago=rng.uniform(1, 60))
            # negative signal: one cancellation + one low rating each surface
            if len(matching) > 5:
                add(user, matching[5], "booking", days_ago=rng.uniform(5, 90))
                add(user, matching[5], "cancellation", days_ago=rng.uniform(1, 5))
            if len(matching) > 6:
                add(user, matching[6], "rating", days_ago=rng.uniform(1, 30), rating=1.0)

    # Anonymous crowd -> powers segmented popularity (Tier 2)
    for anon_i in range(60):
        user = f"anon-{anon_i:03d}"
        region = rng.choice(REGIONS)
        trip_type = rng.choice(("leisure", "business", "family", "adventure"))
        for surface in SURFACES:
            local = [it for it in by_surface[surface] if it.region == region]
            # popularity is skewed: earlier catalog items get more traffic
            weights = [1.0 / (idx + 1) for idx in range(len(local))]
            for _ in range(rng.randint(2, 5)):
                item = rng.choices(local, weights=weights, k=1)[0]
                add(user, item, "view", days_ago=rng.uniform(1, 120))
                if rng.random() < 0.5:
                    add(user, item, "booking", days_ago=rng.uniform(1, 120))
                if rng.random() < 0.08:
                    add(user, item, "cancellation", days_ago=rng.uniform(1, 60))
        # remember the anon's segment via profile-less convention: encode into
        # events only; trip_type segmentation for rollups uses this mapping
        _ANON_SEGMENTS[user] = (region, trip_type)

    return events


# worker uses this to attribute anonymous events to a (geo, trip_type) segment;
# in production this comes from the trip context attached to each event row
_ANON_SEGMENTS: dict[str, tuple[str, str]] = {}


def anon_segment(user_id: str) -> tuple[str, str] | None:
    return _ANON_SEGMENTS.get(user_id)


def build_repositories() -> tuple[
    InMemoryProfileRepository, InMemoryEventRepository, InMemoryCatalogRepository
]:
    catalog = build_catalog()
    events = build_events(catalog)
    return (
        InMemoryProfileRepository(build_profiles()),
        InMemoryEventRepository(events),
        InMemoryCatalogRepository(catalog),
    )
