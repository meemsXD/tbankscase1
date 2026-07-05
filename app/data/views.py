"""Access to pre-computed non-ML materialized views (§8).

⚠️ Case constraint (P.S.): ML predictions are NEVER pre-computed or cached —
interests go stale fast. Everything stored here is *descriptive statistics
over internal data* (booking rollups, item-item co-occurrence, profile
vectors), which the spec explicitly allows and which powers Tiers 1/2.

Views are written by scheduled workers; the online path only READS them.
A dead worker does not affect serving — the last successful view is used and
its age is exported as a health metric (stale popularity is a warning, not a
blocker: segment popularity drifts far slower than personal ML predictions).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.data.scoring import Vector

# Segment key: (geo, season, trip_type); None acts as a wildcard level.
SegmentKey = tuple[str | None, str | None, str | None]


@dataclass(frozen=True)
class UserSignal:
    """Everything Tier-1 needs about a user, precomputed off the online path."""

    vector: Vector  # aggregated interest vector (time-decayed, cancel-subtracted)
    seen_items: frozenset[str]  # to avoid recommending what user already booked
    cancelled_items: frozenset[str]  # explicit negative signal
    low_rated_items: frozenset[str]  # rating <= 2 counts as negative too


class ViewStore:
    """In-memory materialized view storage with age tracking.

    Swappable backend (PG matview / Redis / ClickHouse for rollups) belongs
    behind this same surface; in-memory is enough for the local demo and tests.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._data: dict[str, Any] = {}
        self._computed_at: dict[str, float] = {}
        self._clock = clock

    def put(self, view: str, data: Any) -> None:
        self._data[view] = data
        self._computed_at[view] = self._clock()

    def get(self, view: str) -> Any | None:
        return self._data.get(view)

    def age_seconds(self, view: str) -> float | None:
        ts = self._computed_at.get(view)
        return None if ts is None else self._clock() - ts

    def ages(self) -> dict[str, float]:
        now = self._clock()
        return {name: now - ts for name, ts in self._computed_at.items()}


POPULARITY_VIEW = "popularity_rollups"
COOCCURRENCE_VIEW = "item_item_cooccurrence"
PROFILE_VIEW = "profile_vectors"


class PopularityViews:
    """Smoothed popularity per `surface × geo × season × trip_type`."""

    def __init__(self, store: ViewStore) -> None:
        self._store = store

    def put(self, data: dict[str, dict[SegmentKey, list[tuple[str, float]]]]) -> None:
        self._store.put(POPULARITY_VIEW, data)

    def top(
        self, surface: str, geo: str | None, season: str | None, trip_type: str | None
    ) -> list[tuple[str, float]]:
        """Hierarchical segment fallback:
        (geo, season, trip_type) -> (geo, season) -> (geo,) -> global top.
        """
        data: dict[str, dict[SegmentKey, list[tuple[str, float]]]] | None
        data = self._store.get(POPULARITY_VIEW)
        if not data or surface not in data:
            return []
        segments = data[surface]
        for key in (
            (geo, season, trip_type),
            (geo, season, None),
            (geo, None, None),
            (None, None, None),
        ):
            rows = segments.get(key)
            if rows:
                return list(rows)
        return []


class CooccurrenceViews:
    """Top-K co-booked items with lift/PMI weight: item -> [(item, weight)]."""

    def __init__(self, store: ViewStore) -> None:
        self._store = store

    def put(self, data: dict[str, list[tuple[str, float]]]) -> None:
        self._store.put(COOCCURRENCE_VIEW, data)

    def related(self, item_id: str) -> list[tuple[str, float]]:
        data: dict[str, list[tuple[str, float]]] | None = self._store.get(COOCCURRENCE_VIEW)
        if not data:
            return []
        return data.get(item_id, [])


class ProfileViews:
    """Precomputed per-user interest vectors and negative-signal sets."""

    def __init__(self, store: ViewStore) -> None:
        self._store = store

    def put(self, data: dict[str, UserSignal]) -> None:
        self._store.put(PROFILE_VIEW, data)

    def signal(self, user_id: str) -> UserSignal | None:
        data: dict[str, UserSignal] | None = self._store.get(PROFILE_VIEW)
        if not data:
            return None
        return data.get(user_id)
