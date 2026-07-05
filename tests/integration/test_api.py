"""Full path through GET /v1/recommendations with an in-process fake ML."""

import json
from pathlib import Path

from app.data.repositories import (
    InMemoryCatalogRepository,
    InMemoryEventRepository,
    InMemoryProfileRepository,
)

BASE = "/v1/recommendations"
Q_ALICE = f"{BASE}?user_id=alice&geo=PAR&trip_type=leisure"


def modes_of(response) -> dict[str, str]:
    return dict(part.split("=") for part in response.headers["X-Rec-Mode"].split(";"))


class TestHealthyML:
    async def test_all_surfaces_served_by_ml(self, app_client):
        async with app_client("healthy") as (client, _, _):
            r = await client.get(Q_ALICE)
            assert r.status_code == 200
            assert modes_of(r) == {"hotels": "ml", "activities": "ml", "routes": "ml"}
            body = r.json()
            for surface in body["surfaces"]:
                assert surface["mode"] == "ml"
                assert surface["degraded"] is False
                assert all(item["source"] == "ml" for item in surface["items"])

    async def test_card_counts_match_limits(self, app_client):
        async with app_client("healthy") as (client, _, _):
            r = await client.get(f"{Q_ALICE}&limit_hotels=6&limit_activities=10&limit_routes=4")
            counts = {s["surface"]: len(s["items"]) for s in r.json()["surfaces"]}
            assert counts == {"hotels": 6, "activities": 10, "routes": 4}


class TestFallback:
    async def test_ml_down_serves_personalized_fallback(self, app_client):
        async with app_client("error") as (client, _, _):
            r = await client.get(Q_ALICE)
            assert r.status_code == 200
            for surface in r.json()["surfaces"]:
                assert surface["mode"] == "fallback"
                assert surface["degraded"] is True
                assert len(surface["items"]) > 0
                # Tier 1 keeps personalization for a user with history
                assert any(i["source"] == "personal" for i in surface["items"])

    async def test_fallback_counts_equal_ml_counts(self, app_client):
        """Seamless UX (§11): nothing visually collapses in fallback."""
        params = "&limit_hotels=6&limit_activities=10&limit_routes=4"
        async with app_client("healthy") as (client, _, _):
            ml_counts = {
                s["surface"]: len(s["items"])
                for s in (await client.get(Q_ALICE + params)).json()["surfaces"]
            }
        async with app_client("error") as (client, _, _):
            fb_counts = {
                s["surface"]: len(s["items"])
                for s in (await client.get(Q_ALICE + params)).json()["surfaces"]
            }
        assert ml_counts == fb_counts

    async def test_no_duplicates_in_any_mode(self, app_client):
        for profile in ("healthy", "mixed_conf", "error"):
            async with app_client(profile) as (client, _, _):
                r = await client.get(Q_ALICE)
                for surface in r.json()["surfaces"]:
                    ids = [i["item_id"] for i in surface["items"]]
                    assert len(ids) == len(set(ids)), f"dups in {profile}/{surface['surface']}"

    async def test_honest_relabel_for_anonymous_fallback(self, app_client):
        async with app_client("error") as (client, _, _):
            r = await client.get(f"{BASE}?geo=PAR")  # anonymous: no user_id
            for surface in r.json()["surfaces"]:
                assert surface["section_title"] == "Популярно у путешественников"


class TestPartialDegradation:
    async def test_per_surface_independence(self, app_client):
        """ML broken for activities only -> hotels/routes stay on ML (§3.2)."""
        profile = {"hotels": "healthy", "activities": "error", "routes": "healthy"}
        async with app_client(profile) as (client, _, _):
            r = await client.get(Q_ALICE)
            modes = modes_of(r)
            assert modes["hotels"] == "ml"
            assert modes["activities"] == "fallback"
            assert modes["routes"] == "ml"

    async def test_blended_mode_on_mixed_confidence(self, app_client):
        async with app_client("mixed_conf") as (client, _, _):
            r = await client.get(Q_ALICE)
            body = r.json()
            hotels = next(s for s in body["surfaces"] if s["surface"] == "hotels")
            assert hotels["mode"] == "blended"
            sources = {i["source"] for i in hotels["items"]}
            assert "ml" in sources and sources != {"ml"}
            # ML items pinned on top in ML order
            assert hotels["items"][0]["source"] == "ml"


class TestColdStartAndGroups:
    async def test_cold_start_user_gets_popularity(self, app_client):
        async with app_client("error") as (client, _, _):
            r = await client.get(f"{BASE}?user_id=dave&geo=ROM")  # dave has no history
            for surface in r.json()["surfaces"]:
                assert len(surface["items"]) > 0
                assert all(i["source"] in ("popularity", "static") for i in surface["items"])

    async def test_group_trip_fallback(self, app_client):
        async with app_client("error") as (client, _, _):
            r = await client.get(f"{BASE}?user_id=alice&geo=PAR&group_members=alice,bob,dave")
            for surface in r.json()["surfaces"]:
                assert len(surface["items"]) > 0
                personal = [i for i in surface["items"] if i["source"] == "personal"]
                for item in personal:
                    assert item["reason"] == "Подходит интересам вашей группы"


class TestShadowMode:
    async def test_pairs_logged_when_ml_healthy(self, app_client, make_settings):
        settings = make_settings()
        async with app_client("healthy", settings=settings) as (client, _, app):
            await client.get(Q_ALICE)
            await app.state.shadow.drain()
        lines = Path(settings.shadow_log_path).read_text().strip().splitlines()
        assert len(lines) == 3  # one pair per surface
        record = json.loads(lines[0])
        assert record["ml"] and record["fallback"]
        assert {i["source"] for i in record["ml"]} == {"ml"}
        assert all(i["source"] != "ml" for i in record["fallback"])

    async def test_no_pairs_when_ml_down(self, app_client, make_settings):
        settings = make_settings()
        async with app_client("error", settings=settings) as (client, _, app):
            await client.get(Q_ALICE)
            await app.state.shadow.drain()
        assert not Path(settings.shadow_log_path).exists()


class TestOps:
    async def test_health_and_ready(self, app_client):
        async with app_client("healthy") as (client, _, _):
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/ready")).status_code == 200

    async def test_metrics_exposed(self, app_client):
        async with app_client("error") as (client, _, _):
            await client.get(Q_ALICE)
            text = (await client.get("/metrics")).text
            assert "rec_requests_total" in text
            assert "rec_degradation_total" in text
            assert "materialized_view_age_seconds" in text


class TestEmptyDataStillNonEmpty:
    async def test_static_tier_guarantees_answer(self, app_client, make_settings):
        """Zero events, unknown user, no views content -> Tier 3 static."""
        repos = (
            InMemoryProfileRepository({}),
            InMemoryEventRepository([]),
            InMemoryCatalogRepository([]),
        )
        async with app_client("error", settings=make_settings(), repositories=repos) as (
            client,
            _,
            _,
        ):
            r = await client.get(f"{BASE}?user_id=nobody&geo=XXX")
            assert r.status_code == 200
            for surface in r.json()["surfaces"]:
                assert len(surface["items"]) > 0
                assert all(i["source"] == "static" for i in surface["items"])
