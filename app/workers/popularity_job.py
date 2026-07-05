"""Scheduled rollup: smoothed popularity per `surface × geo × season × trip_type`.

Non-ML descriptive aggregate over internal events — pre-computing it is
explicitly allowed by the case (the P.S. ban covers ML *predictions* only).
Runs off the online path; serving reads the last successful rollup.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime

from app.config import SURFACES, Settings
from app.data.repositories import CatalogRepository, EventRepository, ProfileRepository
from app.data.scoring import bayesian_average, exp_decay_weight, wilson_lower_bound
from app.data.seed import anon_segment
from app.data.views import PopularityViews, SegmentKey
from app.domain import season_of

TOP_N = 50


async def compute_popularity(
    events_repo: EventRepository,
    catalog_repo: CatalogRepository,
    profiles_repo: ProfileRepository,
    views: PopularityViews,
    settings: Settings,
) -> None:
    now = datetime.now(UTC)
    events = await events_repo.all_events()

    # (surface, segment, item) -> [positive_weight, total_weight]
    stats: dict[tuple[str, SegmentKey, str], list[float]] = defaultdict(lambda: [0.0, 0.0])

    for ev in events:
        item = await catalog_repo.get(ev.item_id)
        if item is None:
            continue
        age_days = max(0.0, (now - ev.ts).total_seconds() / 86400)
        w = exp_decay_weight(age_days, settings.recency_halflife_days)

        geo = item.region
        season = season_of(ev.ts.date())
        trip_type = await _trip_type_of(ev.user_id, profiles_repo)

        # every hierarchy level is materialized so online lookup is one read
        keys: tuple[SegmentKey, ...] = (
            (geo, season, trip_type),
            (geo, season, None),
            (geo, None, None),
            (None, None, None),
        )
        for key in keys:
            cell = stats[(item.surface, key, item.item_id)]
            if ev.event_type in ("view", "booking", "save"):
                cell[1] += w
            if ev.event_type in ("booking", "save"):
                cell[0] += w
            elif ev.event_type == "cancellation":
                cell[0] -= w  # cancellations pull the success rate down

    smooth = wilson_lower_bound if settings.popularity_smoothing == "wilson" else bayesian_average

    result: dict[str, dict[SegmentKey, list[tuple[str, float]]]] = {s: {} for s in SURFACES}
    grouped: dict[tuple[str, SegmentKey], list[tuple[str, float]]] = defaultdict(list)
    for (surface, key, item_id), (pos, total) in stats.items():
        score = smooth(max(0.0, pos), max(0.0, total))
        grouped[(surface, key)].append((item_id, score))
    for (surface, key), rows in grouped.items():
        rows.sort(key=lambda r: r[1], reverse=True)
        result[surface][key] = rows[:TOP_N]

    views.put(result)


async def _trip_type_of(user_id: str, profiles_repo: ProfileRepository) -> str | None:
    """Trip-type attribution: anon segment (from trip context) or profile."""
    seg = anon_segment(user_id)
    if seg is not None:
        return seg[1]
    profile = await profiles_repo.get(user_id)
    if profile and profile.trip_types:
        return profile.trip_types[0]
    return None
