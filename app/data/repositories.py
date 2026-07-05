"""Internal data sources: profile, event history, catalog.

Interfaces (Protocols) + in-memory implementations for the local run and
tests. Production swaps in PostgreSQL-backed implementations behind the same
Protocols; the fallback contour must not care.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal, Protocol

from app.config import Surface

EventType = Literal["view", "booking", "cancellation", "rating", "save"]


@dataclass(frozen=True)
class CatalogItem:
    item_id: str
    surface: Surface
    title: str
    tags: tuple[str, ...]
    region: str
    price_tier: int  # 1 (budget) .. 4 (luxury)
    category: str
    available: bool = True
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True)
class UserProfile:
    user_id: str
    budget_tier: int | None = None
    trip_types: tuple[str, ...] = ()
    interest_tags: tuple[str, ...] = ()  # explicit onboarding preferences
    preferred_regions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Event:
    user_id: str
    item_id: str
    event_type: EventType
    ts: datetime
    rating: float | None = None  # only for event_type == "rating", scale 0..5


# ---------------------------------------------------------------- protocols


class ProfileRepository(Protocol):
    async def get(self, user_id: str) -> UserProfile | None: ...


class EventRepository(Protocol):
    async def for_user(self, user_id: str) -> list[Event]: ...

    async def all_events(self) -> list[Event]: ...


class CatalogRepository(Protocol):
    async def get(self, item_id: str) -> CatalogItem | None: ...

    async def by_surface(self, surface: Surface, geo: str | None = None) -> list[CatalogItem]: ...


# ---------------------------------------------------------------- in-memory


class InMemoryProfileRepository:
    def __init__(self, profiles: dict[str, UserProfile] | None = None) -> None:
        self._profiles = profiles or {}

    async def get(self, user_id: str) -> UserProfile | None:
        return self._profiles.get(user_id)


class InMemoryEventRepository:
    def __init__(self, events: list[Event] | None = None) -> None:
        self._events = events or []
        self._by_user: dict[str, list[Event]] = {}
        for ev in self._events:
            self._by_user.setdefault(ev.user_id, []).append(ev)

    async def for_user(self, user_id: str) -> list[Event]:
        return sorted(self._by_user.get(user_id, []), key=lambda e: e.ts)

    async def all_events(self) -> list[Event]:
        return list(self._events)


class InMemoryCatalogRepository:
    def __init__(self, items: list[CatalogItem] | None = None) -> None:
        self._items = {it.item_id: it for it in (items or [])}

    async def get(self, item_id: str) -> CatalogItem | None:
        return self._items.get(item_id)

    async def by_surface(self, surface: Surface, geo: str | None = None) -> list[CatalogItem]:
        out = [it for it in self._items.values() if it.surface == surface and it.available]
        if geo is not None:
            out = [it for it in out if it.region == geo]
        return out
