"""Scheduled per-user profile vectors.

Aggregates the interest vector from event history with exponential time decay
(fresh interests weigh more) and *subtracts* negative signal (cancellations,
low ratings). Explicit onboarding interest_tags bootstrap a pseudo-profile for
cold-start users (§10).

In production this also runs on-write per affected user; here the periodic
recompute is enough.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime

from app.config import Settings
from app.data.repositories import (
    CatalogRepository,
    Event,
    EventRepository,
    ProfileRepository,
)
from app.data.views import ProfileViews, UserSignal

# relative strength of each event type as an interest signal
EVENT_WEIGHTS = {"view": 0.3, "save": 0.6, "booking": 1.0}
NEGATIVE_WEIGHT = 1.2  # cancellation / low rating subtracts tag interest
LOW_RATING_MAX = 2.0
ONBOARDING_TAG_WEIGHT = 0.5  # explicit prefs matter, but real behavior more


async def compute_profiles(
    events_repo: EventRepository,
    catalog_repo: CatalogRepository,
    profiles_repo: ProfileRepository,
    views: ProfileViews,
    settings: Settings,
    known_user_ids: list[str] | None = None,
) -> None:
    now = datetime.now(UTC)
    events = await events_repo.all_events()

    by_user: dict[str, list[Event]] = defaultdict(list)
    for ev in events:
        by_user[ev.user_id].append(ev)

    user_ids = set(by_user) | set(known_user_ids or [])
    result: dict[str, UserSignal] = {}

    for user_id in user_ids:
        vector: dict[str, float] = defaultdict(float)
        seen: set[str] = set()
        cancelled: set[str] = set()
        low_rated: set[str] = set()

        for ev in by_user.get(user_id, []):
            item = await catalog_repo.get(ev.item_id)
            if item is None:
                continue
            age_days = max(0.0, (now - ev.ts).total_seconds() / 86400)
            decay = 0.5 ** (age_days / settings.recency_halflife_days)

            if ev.event_type in EVENT_WEIGHTS:
                w = EVENT_WEIGHTS[ev.event_type] * decay
                for tag in item.tags:
                    vector[tag] += w
                if ev.event_type == "booking":
                    seen.add(item.item_id)
            elif ev.event_type == "cancellation":
                cancelled.add(item.item_id)
                for tag in item.tags:
                    vector[tag] -= NEGATIVE_WEIGHT * decay
            elif ev.event_type == "rating" and ev.rating is not None:
                if ev.rating <= LOW_RATING_MAX:
                    low_rated.add(item.item_id)
                    for tag in item.tags:
                        vector[tag] -= NEGATIVE_WEIGHT * decay
                elif ev.rating >= 4.0:
                    for tag in item.tags:
                        vector[tag] += 0.8 * decay

        # cold-start bootstrap: explicit onboarding preferences as pseudo-profile
        profile = await profiles_repo.get(user_id)
        if profile is not None:
            for tag in profile.interest_tags:
                vector[tag] += ONBOARDING_TAG_WEIGHT

        positive_vector = {tag: w for tag, w in vector.items() if w > 0}
        if not positive_vector and not cancelled and not low_rated:
            continue  # nothing useful — Tier 1 will be skipped for this user

        result[user_id] = UserSignal(
            vector=positive_vector,
            seen_items=frozenset(seen),
            cancelled_items=frozenset(cancelled),
            low_rated_items=frozenset(low_rated),
        )

    views.put(result)
