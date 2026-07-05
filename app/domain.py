"""Shared domain objects.

Small deliberate addition to the spec layout: the per-surface query object is
consumed by ml/, fallback/ and orchestrator/ alike; keeping it here avoids
upward imports (fallback -> orchestrator).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from app.config import Surface


def season_of(d: date) -> str:
    return {
        12: "winter", 1: "winter", 2: "winter",
        3: "spring", 4: "spring", 5: "spring",
        6: "summer", 7: "summer", 8: "summer",
        9: "autumn", 10: "autumn", 11: "autumn",
    }[d.month]  # fmt: skip


@dataclass(frozen=True)
class Candidate:
    """A scored recommendation candidate, uniform across ML and fallback tiers.

    Carries catalog attributes so the blender's MMR pass can measure
    similarity without extra lookups on the online path.
    """

    item_id: str
    surface: Surface
    title: str
    score: float  # [0..1]
    source: str  # "ml" | "personal" | "popularity" | "static"
    reason: str | None = None
    tags: tuple[str, ...] = ()
    region: str | None = None
    price_tier: int | None = None
    category: str | None = None
    confidence: float | None = None  # only for ML-sourced candidates


@dataclass(frozen=True)
class RecQuery:
    """One surface's worth of a recommendations request."""

    surface: Surface
    limit: int
    user_id: str | None = None
    trip_id: str | None = None
    geo: str | None = None
    trip_type: str | None = None
    season: str | None = None
    group_member_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_group(self) -> bool:
        return len(self.group_member_ids) > 1
