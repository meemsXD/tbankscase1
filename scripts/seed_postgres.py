"""One-off seed for the PostgreSQL backend.

Reuses the exact same demo-dataset builders as the in-memory default
(app/data/seed.py), so the Postgres-backed and in-memory demos serve
identical catalog/profiles/events.

    RECS_POSTGRES_DSN=postgresql://recs:recs@localhost:5432/recs \\
        python scripts/seed_postgres.py

    # inside docker compose:
    docker compose exec app python scripts/seed_postgres.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# standalone script, no package install: make `app` importable regardless of
# invocation cwd (plain `python scripts/seed_postgres.py` puts scripts/, not
# the repo root, on sys.path)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import asyncpg

from app.data.postgres import init_schema
from app.data.seed import build_catalog, build_events, build_profiles

DEFAULT_DSN = "postgresql://recs:recs@localhost:5432/recs"


async def main() -> None:
    dsn = os.environ.get("RECS_POSTGRES_DSN", DEFAULT_DSN)
    pool = await asyncpg.create_pool(dsn=dsn)
    try:
        await init_schema(pool)

        catalog = build_catalog()
        profiles = build_profiles()
        events = build_events(catalog)

        async with pool.acquire() as conn, conn.transaction():
            await conn.execute("TRUNCATE catalog_items, user_profiles, events")
            await conn.executemany(
                "INSERT INTO catalog_items "
                "(item_id, surface, title, tags, region, price_tier, category, "
                " available, created_at) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)",
                [
                    (
                        it.item_id, it.surface, it.title, list(it.tags), it.region,
                        it.price_tier, it.category, it.available, it.created_at,
                    )
                    for it in catalog
                ],
            )
            await conn.executemany(
                "INSERT INTO user_profiles "
                "(user_id, budget_tier, trip_types, interest_tags, preferred_regions) "
                "VALUES ($1,$2,$3,$4,$5)",
                [
                    (
                        p.user_id, p.budget_tier, list(p.trip_types),
                        list(p.interest_tags), list(p.preferred_regions),
                    )
                    for p in profiles.values()
                ],
            )
            await conn.executemany(
                "INSERT INTO events (user_id, item_id, event_type, ts, rating) "
                "VALUES ($1,$2,$3,$4,$5)",
                [(e.user_id, e.item_id, e.event_type, e.ts, e.rating) for e in events],
            )

        print(f"seeded {len(catalog)} catalog items, {len(profiles)} profiles, "
              f"{len(events)} events into {dsn}")
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
