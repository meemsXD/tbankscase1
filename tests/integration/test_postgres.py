"""PostgreSQL-backed repositories: real round-trip against a live database.

Skips (does not fail) if no Postgres is reachable — keeps `pytest tests/` a
green, no-dependencies command for local dev, while still exercising the
production backend for real whenever a DB is available (docker-compose,
CI service container, or `RECS_TEST_POSTGRES_DSN` pointed at one).
"""

from __future__ import annotations

import asyncio
import os

import asyncpg
import pytest

from app.data.postgres import (
    PostgresCatalogRepository,
    PostgresEventRepository,
    PostgresProfileRepository,
    create_pool,
    init_schema,
)
from app.data.repositories import Event, UserProfile
from app.data.seed import build_catalog, build_events, build_profiles

DSN = os.environ.get("RECS_TEST_POSTGRES_DSN", "postgresql://recs:recs@localhost:5432/recs")


@pytest.fixture
async def pg_pool() -> asyncpg.Pool:
    try:
        pool = await asyncio.wait_for(create_pool(DSN, min_size=1, max_size=2), timeout=2.0)
    except (OSError, TimeoutError, asyncpg.PostgresError) as exc:
        pytest.skip(f"Postgres not reachable at {DSN}: {exc!r}")
    await init_schema(pool)
    await pool.execute("TRUNCATE catalog_items, user_profiles, events")
    yield pool
    await pool.close()


class TestSchemaAndRoundTrip:
    async def test_init_schema_is_idempotent(self, pg_pool: asyncpg.Pool):
        await init_schema(pg_pool)  # second call must not raise
        await init_schema(pg_pool)

    async def test_catalog_round_trip(self, pg_pool: asyncpg.Pool):
        items = build_catalog()
        await pg_pool.executemany(
            "INSERT INTO catalog_items "
            "(item_id, surface, title, tags, region, price_tier, category, available, created_at) "
            "VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)",
            [
                (
                    it.item_id, it.surface, it.title, list(it.tags), it.region,
                    it.price_tier, it.category, it.available, it.created_at,
                )
                for it in items
            ],
        )
        repo = PostgresCatalogRepository(pg_pool)

        one = items[0]
        fetched = await repo.get(one.item_id)
        assert fetched is not None
        assert fetched.item_id == one.item_id
        assert fetched.tags == one.tags
        assert fetched.surface == one.surface

        assert await repo.get("does-not-exist") is None

        hotels = [it for it in items if it.surface == "hotels"]
        by_surface = await repo.by_surface("hotels")
        assert len(by_surface) == len(hotels)

        region = hotels[0].region
        by_surface_geo = await repo.by_surface("hotels", geo=region)
        assert all(it.region == region for it in by_surface_geo)
        assert 0 < len(by_surface_geo) < len(by_surface)

    async def test_profile_round_trip(self, pg_pool: asyncpg.Pool):
        await pg_pool.execute(
            "INSERT INTO user_profiles "
            "(user_id, budget_tier, trip_types, interest_tags, preferred_regions) "
            "VALUES ($1,$2,$3,$4,$5)",
            "alice", 4, ["leisure"], ["art", "museum"], ["PAR"],
        )
        repo = PostgresProfileRepository(pg_pool)

        fetched = await repo.get("alice")
        assert fetched == UserProfile(
            user_id="alice",
            budget_tier=4,
            trip_types=("leisure",),
            interest_tags=("art", "museum"),
            preferred_regions=("PAR",),
        )
        assert await repo.get("nobody") is None

    async def test_events_round_trip(self, pg_pool: asyncpg.Pool):
        catalog = build_catalog()
        events = build_events(catalog)[:50]
        await pg_pool.executemany(
            "INSERT INTO events (user_id, item_id, event_type, ts, rating) "
            "VALUES ($1,$2,$3,$4,$5)",
            [(e.user_id, e.item_id, e.event_type, e.ts, e.rating) for e in events],
        )
        repo = PostgresEventRepository(pg_pool)

        all_events = await repo.all_events()
        assert len(all_events) == len(events)
        assert all(isinstance(e, Event) for e in all_events)

        one_user = events[0].user_id
        expected = sorted(
            (e for e in events if e.user_id == one_user), key=lambda e: e.ts
        )
        got = await repo.for_user(one_user)
        assert [e.item_id for e in got] == [e.item_id for e in expected]

        assert await repo.for_user("nobody") == []


class TestSeedScript:
    async def test_seed_script_populates_expected_counts(
        self, pg_pool: asyncpg.Pool, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("RECS_POSTGRES_DSN", DSN)
        from scripts import seed_postgres

        await seed_postgres.main()

        catalog_repo = PostgresCatalogRepository(pg_pool)
        profile_repo = PostgresProfileRepository(pg_pool)
        event_repo = PostgresEventRepository(pg_pool)

        expected_catalog = build_catalog()
        expected_profiles = build_profiles()

        got_hotels = await catalog_repo.by_surface("hotels")
        expected_hotels = [it for it in expected_catalog if it.surface == "hotels"]
        assert len(got_hotels) == len(expected_hotels)

        for user_id in expected_profiles:
            assert await profile_repo.get(user_id) is not None

        all_events = await event_repo.all_events()
        assert len(all_events) == len(build_events(expected_catalog))
