"""Chaos polygon (§14): the three case triggers + recovery, in one module.

    pytest tests/chaos -q

Scenarios: ML down (T1), ML slow — hard & soft timeout (T2), low-confidence
flood (T3), flapping ML (anti-flapping hysteresis), bulkhead overflow,
empty materialized views, fallback latency budget.

Timeouts in test settings are scaled down (soft=0.12s, hard=0.25s,
cooldown=0.2s) so the whole polygon runs in seconds.
"""

import asyncio
import time

import pytest

from app.data.repositories import (
    InMemoryCatalogRepository,
    InMemoryEventRepository,
    InMemoryProfileRepository,
)
from app.data.seed import build_catalog, build_profiles
from app.resilience.state_store import CircuitState

BASE = "/v1/recommendations"
HOTELS = f"{BASE}?user_id=alice&geo=PAR&surfaces=hotels"


def hotel_surface(response) -> dict:
    return next(s for s in response.json()["surfaces"] if s["surface"] == "hotels")


async def trip_breaker(client, n: int = 4) -> None:
    for _ in range(n):
        await client.get(HOTELS)


class TestT1MLDown:
    async def test_outage_trips_breaker_and_serves_fallback(self, app_client):
        async with app_client("error") as (client, fake, app):
            await trip_breaker(client)
            breaker = app.state.orchestrator.breaker("hotels")
            assert breaker.state is CircuitState.OPEN

            calls_before = fake.calls
            r = await client.get(HOTELS)  # breaker open: ML must be skipped
            assert fake.calls == calls_before, "OPEN circuit still called ML"
            surface = hotel_surface(r)
            assert surface["mode"] == "fallback"
            assert len(surface["items"]) > 0

    async def test_recovery_via_half_open_probes(self, app_client):
        async with app_client("error") as (client, fake, app):
            await trip_breaker(client)
            breaker = app.state.orchestrator.breaker("hotels")
            assert breaker.state is CircuitState.OPEN

            fake.profile = "healthy"  # ML is back
            await asyncio.sleep(0.25)  # cooldown 0.2s elapses -> HALF_OPEN

            # smooth recovery: 3 successful probes close the circuit
            for _ in range(3):
                r = await client.get(HOTELS)
                assert hotel_surface(r)["mode"] == "ml"  # probe served from ML
            assert breaker.state is CircuitState.CLOSED

            r = await client.get(HOTELS)
            assert hotel_surface(r)["mode"] == "ml"


class TestAntiFlapping:
    async def test_flapping_ml_never_recloses_circuit(self, app_client):
        """Alternating ok/error: hysteresis must keep the circuit open-ish
        (OPEN or HALF_OPEN probing) — serving stays stable on fallback,
        no request-to-request oscillation of the whole surface."""
        async with app_client("flapping") as (client, _, app):
            breaker = app.state.orchestrator.breaker("hotels")
            for _ in range(6):  # 50% errors -> trips
                await client.get(HOTELS)
            assert breaker.state is not CircuitState.CLOSED
            for _ in range(8):
                await asyncio.sleep(0.25)
                await client.get(HOTELS)
                assert breaker.state is not CircuitState.CLOSED

    async def test_probe_failures_grow_cooldown(self, app_client):
        async with app_client("error") as (client, _, app):
            await trip_breaker(client)
            breaker = app.state.orchestrator.breaker("hotels")

            await asyncio.sleep(0.25)  # past base cooldown 0.2 -> HALF_OPEN
            await client.get(HOTELS)  # probe fails -> reopen, cooldown x2
            assert breaker.state is CircuitState.OPEN

            await asyncio.sleep(0.25)  # 0.25 < 0.4: hysteresis holds it OPEN
            assert breaker.state is CircuitState.OPEN
            await asyncio.sleep(0.20)  # now past 0.4
            assert breaker.state is CircuitState.HALF_OPEN


class TestT2SlowML:
    async def test_hard_timeout_full_fallback(self, app_client):
        async with app_client("dead_slow") as (client, _, _):
            started = time.monotonic()
            r = await client.get(HOTELS)
            elapsed = time.monotonic() - started
            surface = hotel_surface(r)
            assert surface["mode"] == "fallback"
            assert len(surface["items"]) > 0
            assert 0.24 <= elapsed < 0.8, f"hard cutoff missed: {elapsed:.3f}s"

    async def test_soft_timeout_partial_ml_plus_backfill(self, app_client):
        async with app_client("slow_partial") as (client, _, _):
            started = time.monotonic()
            r = await client.get(f"{HOTELS}&limit_hotels=8")
            elapsed = time.monotonic() - started
            surface = hotel_surface(r)
            assert surface["mode"] == "blended"
            assert len(surface["items"]) == 8  # partial ML did not shrink the page
            # the 3 streamed ML items are kept and pinned on top
            assert [i["source"] for i in surface["items"][:3]] == ["ml"] * 3
            assert all(i["source"] != "ml" for i in surface["items"][3:])
            assert elapsed < 0.24, f"soft timeout did not cut the wait: {elapsed:.3f}s"


class TestT3LowConfidence:
    async def test_low_conf_flood_goes_fallback(self, app_client):
        async with app_client("low_conf") as (client, _, _):
            r = await client.get(HOTELS)
            surface = hotel_surface(r)
            assert surface["mode"] == "fallback"
            assert surface["degraded"] is True
            assert len(surface["items"]) > 0
            metrics = (await client.get("/metrics")).text
            assert 'trigger="low_confidence"' in metrics

    async def test_mixed_conf_blends_instead_of_dropping_all(self, app_client):
        async with app_client("mixed_conf") as (client, _, _):
            r = await client.get(f"{HOTELS}&limit_hotels=8")
            surface = hotel_surface(r)
            assert surface["mode"] == "blended"
            confident_ml = [i for i in surface["items"] if i["source"] == "ml"]
            assert 0 < len(confident_ml) < 8
            assert all(i["meta"]["confidence"] >= 0.55 for i in confident_ml)


class TestBulkhead:
    async def test_saturated_ml_sheds_to_fallback_instantly(self, app_client, make_settings):
        settings = make_settings(ml_max_concurrency=1)
        async with app_client("dead_slow", settings=settings) as (client, _, _):
            started = time.monotonic()
            responses = await asyncio.gather(*(client.get(HOTELS) for _ in range(3)))
            elapsed = time.monotonic() - started
            for r in responses:
                surface = hotel_surface(r)
                assert surface["mode"] == "fallback"
                assert len(surface["items"]) > 0
            # one call waits out the hard timeout; the shed ones are instant,
            # so the batch finishes in ~one hard timeout, not three
            assert elapsed < 0.6, f"bulkhead queued instead of shedding: {elapsed:.3f}s"
            metrics = (await client.get("/metrics")).text
            assert 'trigger="bulkhead_full"' in metrics


class TestEmptyViews:
    async def test_no_events_at_all_static_tier_serves(self, app_client, make_settings):
        repos = (
            InMemoryProfileRepository(build_profiles()),
            InMemoryEventRepository([]),  # workers have nothing to roll up
            InMemoryCatalogRepository(build_catalog()),
        )
        async with app_client("error", settings=make_settings(), repositories=repos) as (
            client,
            _,
            _,
        ):
            r = await client.get(HOTELS)
            surface = hotel_surface(r)
            assert len(surface["items"]) > 0
            assert all(i["source"] == "static" for i in surface["items"])


@pytest.mark.bench
class TestLatencyBudget:
    async def test_fallback_p95_under_300ms(self, app_client):
        """§11: the fallback online path only reads views + light scoring."""
        async with app_client("error") as (client, _, app):
            await trip_breaker(client)  # force pure-fallback serving
            assert app.state.orchestrator.breaker("hotels").state is CircuitState.OPEN

            timings = []
            for _ in range(40):
                started = time.monotonic()
                r = await client.get(f"{BASE}?user_id=alice&geo=PAR")  # all 3 surfaces
                timings.append(time.monotonic() - started)
                assert all(len(s["items"]) > 0 for s in r.json()["surfaces"])

            timings.sort()
            p95 = timings[int(len(timings) * 0.95) - 1]
            assert p95 < 0.3, f"fallback p95 budget blown: {p95 * 1000:.1f}ms"
