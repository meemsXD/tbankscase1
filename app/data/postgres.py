"""PostgreSQL-backed repositories — the production alternative to the
in-memory demo store, behind the same Protocols (data/repositories.py).

Schema is created idempotently at startup (`init_schema`) rather than via a
migration tool: proportionate to this case's scope, which explicitly puts
production deploy/migration tooling out of scope (§2 Out of scope). A real
production rollout should replace this with Alembic (or similar) migrations
instead of `CREATE TABLE IF NOT EXISTS`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import asyncpg

from app.config import Surface
from app.data.repositories import CatalogItem, Event, EventType, UserProfile

if TYPE_CHECKING:
    Record = dict[str, Any]
else:
    Record = asyncpg.Record

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS catalog_items (
    item_id     TEXT PRIMARY KEY,
    surface     TEXT NOT NULL,
    title       TEXT NOT NULL,
    tags        TEXT[] NOT NULL DEFAULT '{}',
    region      TEXT NOT NULL,
    price_tier  INTEGER NOT NULL,
    category    TEXT NOT NULL,
    available   BOOLEAN NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_catalog_items_surface_region ON catalog_items (surface, region);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id            TEXT PRIMARY KEY,
    budget_tier        INTEGER,
    trip_types         TEXT[] NOT NULL DEFAULT '{}',
    interest_tags      TEXT[] NOT NULL DEFAULT '{}',
    preferred_regions  TEXT[] NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS events (
    id          BIGSERIAL PRIMARY KEY,
    user_id     TEXT NOT NULL,
    item_id     TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    ts          TIMESTAMPTZ NOT NULL,
    rating      DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS ix_events_user_ts ON events (user_id, ts);
"""


async def create_pool(dsn: str, *, min_size: int = 1, max_size: int = 10) -> asyncpg.Pool:
    return await asyncpg.create_pool(dsn=dsn, min_size=min_size, max_size=max_size)


async def init_schema(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        await conn.execute(SCHEMA_SQL)


def _row_to_catalog_item(row: Record) -> CatalogItem:
    return CatalogItem(
        item_id=row["item_id"],
        surface=cast(Surface, row["surface"]),
        title=row["title"],
        tags=tuple(row["tags"]),
        region=row["region"],
        price_tier=row["price_tier"],
        category=row["category"],
        available=row["available"],
        created_at=row["created_at"],
    )


def _row_to_event(row: Record) -> Event:
    return Event(
        user_id=row["user_id"],
        item_id=row["item_id"],
        event_type=cast(EventType, row["event_type"]),
        ts=row["ts"],
        rating=row["rating"],
    )


class PostgresCatalogRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def get(self, item_id: str) -> CatalogItem | None:
        row = await self._pool.fetchrow(
            "SELECT * FROM catalog_items WHERE item_id = $1", item_id
        )
        return _row_to_catalog_item(row) if row else None

    async def by_surface(self, surface: Surface, geo: str | None = None) -> list[CatalogItem]:
        if geo is not None:
            rows = await self._pool.fetch(
                "SELECT * FROM catalog_items WHERE surface = $1 AND available AND region = $2",
                surface,
                geo,
            )
        else:
            rows = await self._pool.fetch(
                "SELECT * FROM catalog_items WHERE surface = $1 AND available", surface
            )
        return [_row_to_catalog_item(r) for r in rows]


class PostgresProfileRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def get(self, user_id: str) -> UserProfile | None:
        row = await self._pool.fetchrow(
            "SELECT * FROM user_profiles WHERE user_id = $1", user_id
        )
        if row is None:
            return None
        return UserProfile(
            user_id=row["user_id"],
            budget_tier=row["budget_tier"],
            trip_types=tuple(row["trip_types"]),
            interest_tags=tuple(row["interest_tags"]),
            preferred_regions=tuple(row["preferred_regions"]),
        )


class PostgresEventRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def for_user(self, user_id: str) -> list[Event]:
        rows = await self._pool.fetch(
            "SELECT * FROM events WHERE user_id = $1 ORDER BY ts", user_id
        )
        return [_row_to_event(r) for r in rows]

    async def all_events(self) -> list[Event]:
        rows = await self._pool.fetch("SELECT * FROM events")
        return [_row_to_event(r) for r in rows]
