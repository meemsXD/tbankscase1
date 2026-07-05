"""GET /v1/recommendations — public endpoint (§4.1)."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, date, datetime

import structlog
from fastapi import APIRouter, Query, Request, Response

from app.api.schemas import RecommendationsResponse, SurfaceResult
from app.config import SURFACES, Settings, Surface
from app.domain import RecQuery, season_of
from app.orchestrator.orchestrator import RecommendationOrchestrator

router = APIRouter()


@router.get("/v1/recommendations", response_model=RecommendationsResponse)
async def get_recommendations(
    request: Request,
    response: Response,
    user_id: str | None = None,
    trip_id: str | None = None,
    surfaces: str = Query("hotels,activities,routes"),
    geo: str | None = None,
    trip_type: str | None = None,
    trip_date: date | None = Query(None, description="trip start date -> season context"),
    group_members: str | None = Query(None, description="CSV of user_id for group trips"),
    limit_hotels: int | None = Query(None, gt=0, le=50),
    limit_activities: int | None = Query(None, gt=0, le=50),
    limit_routes: int | None = Query(None, gt=0, le=50),
) -> RecommendationsResponse:
    settings: Settings = request.app.state.settings
    orchestrator: RecommendationOrchestrator = request.app.state.orchestrator

    correlation_id = request.headers.get("X-Request-Id", str(uuid.uuid4()))
    structlog.contextvars.bind_contextvars(correlation_id=correlation_id, user_id=user_id)

    requested = [s.strip() for s in surfaces.split(",") if s.strip()]
    valid: list[Surface] = [s for s in SURFACES if s in requested]

    group_ids: tuple[str, ...] = ()
    if group_members:
        group_ids = tuple(m.strip() for m in group_members.split(",") if m.strip())
    elif user_id:
        group_ids = (user_id,)

    limits = {
        "hotels": limit_hotels or settings.limit_hotels,
        "activities": limit_activities or settings.limit_activities,
        "routes": limit_routes or settings.limit_routes,
    }
    season = season_of(trip_date) if trip_date else season_of(datetime.now(UTC).date())

    queries = [
        RecQuery(
            surface=s,
            limit=limits[s],
            user_id=user_id,
            trip_id=trip_id,
            geo=geo,
            trip_type=trip_type,
            season=season,
            group_member_ids=group_ids,
        )
        for s in valid
    ]
    # surfaces are independent (§3.2) — serve them concurrently
    results: list[SurfaceResult] = list(
        await asyncio.gather(*(orchestrator.serve_surface(q) for q in queries))
    )

    # ops-facing mode header; the JSON body stays seamless for the UI
    response.headers["X-Rec-Mode"] = ";".join(f"{r.surface}={r.mode}" for r in results)
    response.headers["X-Request-Id"] = correlation_id

    structlog.contextvars.unbind_contextvars("correlation_id", "user_id")
    return RecommendationsResponse(
        trip_id=trip_id,
        surfaces=results,
        served_at=datetime.now(UTC),
    )
