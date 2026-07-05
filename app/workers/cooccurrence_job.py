"""Scheduled item-item co-occurrence ("those who booked X also booked Y").

Non-ML aggregate (lift over co-booking counts) — pre-computation allowed.
Feeds the cf_signal of Tier-1 personal heuristic.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

from app.data.repositories import CatalogRepository, EventRepository
from app.data.scoring import lift, normalize_scores
from app.data.views import CooccurrenceViews

TOP_K = 20
MIN_CO_COUNT = 2  # a single co-booking is noise, not a signal


async def compute_cooccurrence(
    events_repo: EventRepository,
    catalog_repo: CatalogRepository,
    views: CooccurrenceViews,
) -> None:
    events = await events_repo.all_events()

    booked_by_user: dict[str, set[str]] = defaultdict(set)
    for ev in events:
        if ev.event_type == "booking":
            booked_by_user[ev.user_id].add(ev.item_id)

    total_users = len(booked_by_user)
    item_count: dict[str, int] = defaultdict(int)
    co_count: dict[tuple[str, str], int] = defaultdict(int)

    for items in booked_by_user.values():
        for item_id in items:
            item_count[item_id] += 1
        # co-occurrence only within one surface: cross-surface pairs are
        # handled by content similarity, not CF
        by_surface: dict[str, list[str]] = defaultdict(list)
        for item_id in items:
            it = await catalog_repo.get(item_id)
            if it is not None:
                by_surface[it.surface].append(item_id)
        for group in by_surface.values():
            for a, b in combinations(sorted(group), 2):
                co_count[(a, b)] += 1

    related: dict[str, dict[str, float]] = defaultdict(dict)
    for (a, b), co in co_count.items():
        if co < MIN_CO_COUNT:
            continue
        weight = lift(co, item_count[a], item_count[b], total_users)
        related[a][b] = weight
        related[b][a] = weight

    result: dict[str, list[tuple[str, float]]] = {}
    for item_id, neighbors in related.items():
        norm = normalize_scores(neighbors)
        top = sorted(norm.items(), key=lambda kv: kv[1], reverse=True)[:TOP_K]
        result[item_id] = top

    views.put(result)
