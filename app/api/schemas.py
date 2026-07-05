"""Public API contract (§4.1 of the spec)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

Source = Literal["ml", "personal", "popularity", "static"]
Mode = Literal["ml", "blended", "fallback"]


class RecommendedItem(BaseModel):
    item_id: str
    surface: Literal["hotels", "activities", "routes"]
    title: str
    score: float  # final ranking score [0..1]
    source: Source
    reason: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class SurfaceResult(BaseModel):
    surface: str
    items: list[RecommendedItem]
    mode: Mode  # what actually served this surface
    degraded: bool
    # honest_relabel: soft section title so pure popularity is not sold as personal
    section_title: str | None = None


class RecommendationsResponse(BaseModel):
    trip_id: str | None
    surfaces: list[SurfaceResult]
    served_at: datetime
    # user-facing payload stays seamless; per-surface mode goes to X-Rec-Mode header
