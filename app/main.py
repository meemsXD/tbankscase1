"""FastAPI app assembly: config validation (fail-fast), DI wiring, lifespan.

`create_app` accepts test doubles (ML transport, repositories) so integration
and chaos tests build the real app with an in-process fake ML service.

Repository construction is deferred into `lifespan` (not done eagerly in
`create_app`) because the "postgres" backend needs an awaited pool — and
`create_app` itself must stay a plain sync function (FastAPI's `lifespan`
context manager is the only place we can `await` during startup).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import asyncpg
import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.api.recommendations import router
from app.config import Settings, load_settings
from app.data.postgres import (
    PostgresCatalogRepository,
    PostgresEventRepository,
    PostgresProfileRepository,
    create_pool,
    init_schema,
)
from app.data.repositories import (
    CatalogRepository,
    EventRepository,
    ProfileRepository,
)
from app.data.seed import build_repositories
from app.data.views import (
    CooccurrenceViews,
    PopularityViews,
    ProfileViews,
    ViewStore,
)
from app.fallback.cascade import FallbackCascade
from app.fallback.personal import PersonalRecommender
from app.fallback.popularity import PopularityRecommender
from app.fallback.static_default import StaticDefaultRecommender
from app.ml.client import MLClient
from app.ml.confidence import Calibrator, IdentityCalibrator, PiecewiseLinearCalibrator
from app.observability.logging import configure_logging, get_logger
from app.observability.metrics import VIEW_AGE
from app.observability.shadow import ShadowLogger
from app.orchestrator.orchestrator import RecommendationOrchestrator
from app.resilience.state_store import (
    CircuitStateStore,
    InMemoryStateStore,
    RedisStateStore,
)
from app.workers.cooccurrence_job import compute_cooccurrence
from app.workers.popularity_job import compute_popularity
from app.workers.profile_job import compute_profiles

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    ml_transport: httpx.AsyncBaseTransport | None = None,
    repositories: tuple[ProfileRepository, EventRepository, CatalogRepository] | None = None,
    run_scheduler: bool = True,
) -> FastAPI:
    # fail-fast: invalid config kills the process at boot, not mid-traffic
    cfg = settings or load_settings()
    configure_logging(cfg.log_level, json_output=cfg.log_json)

    view_store = ViewStore()
    popularity_views = PopularityViews(view_store)
    cooccurrence_views = CooccurrenceViews(view_store)
    profile_views = ProfileViews(view_store)

    calibrator: Calibrator = (
        PiecewiseLinearCalibrator.from_json_file(cfg.ml_calibration_points_path)
        if cfg.ml_calibration_points_path
        else IdentityCalibrator()
    )
    ml_client = MLClient(
        base_url=cfg.ml_base_url,
        model=cfg.ml_model,
        soft_timeout_s=cfg.ml_soft_timeout_s,
        hard_timeout_s=cfg.ml_hard_timeout_s,
        calibrator=calibrator,
        transport=ml_transport,
    )

    shadow = ShadowLogger(
        enabled=cfg.shadow_mode_enabled,
        sample_rate=cfg.shadow_sample_rate,
        log_path=cfg.shadow_log_path,
    )

    cb_store: CircuitStateStore
    if cfg.cb_state_store == "redis":
        cb_store = RedisStateStore(cfg.redis_url)
    else:
        cb_store = InMemoryStateStore()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pg_pool: asyncpg.Pool | None = None
        if repositories is not None:
            profiles_repo, events_repo, catalog_repo = repositories
        elif cfg.repo_backend == "postgres":
            pg_pool = await create_pool(cfg.postgres_dsn)
            await init_schema(pg_pool)
            profiles_repo = PostgresProfileRepository(pg_pool)
            events_repo = PostgresEventRepository(pg_pool)
            catalog_repo = PostgresCatalogRepository(pg_pool)
        else:
            profiles_repo, events_repo, catalog_repo = build_repositories()

        cascade = FallbackCascade(
            personal=PersonalRecommender(
                catalog=catalog_repo,
                profiles=profiles_repo,
                profile_views=profile_views,
                cooccurrence_views=cooccurrence_views,
                popularity_views=popularity_views,
                settings=cfg,
            ),
            popularity=PopularityRecommender(
                catalog=catalog_repo, profiles=profiles_repo, views=popularity_views
            ),
            static_default=StaticDefaultRecommender(),
        )
        app.state.orchestrator = RecommendationOrchestrator(
            settings=cfg,
            ml_client=ml_client,
            cascade=cascade,
            catalog=catalog_repo,
            shadow=shadow,
            cb_store=cb_store,
        )

        async def refresh_popularity() -> None:
            await compute_popularity(
                events_repo, catalog_repo, profiles_repo, popularity_views, cfg
            )

        async def refresh_cooccurrence() -> None:
            await compute_cooccurrence(events_repo, catalog_repo, cooccurrence_views)

        async def refresh_profiles() -> None:
            await compute_profiles(events_repo, catalog_repo, profiles_repo, profile_views, cfg)

        # initial view build so fallback tiers are warm before first request;
        # scheduled refreshes keep them fresh off the online path (§8)
        await refresh_popularity()
        await refresh_cooccurrence()
        await refresh_profiles()

        scheduler: AsyncIOScheduler | None = None
        if run_scheduler:
            scheduler = AsyncIOScheduler()
            scheduler.add_job(
                refresh_popularity, "interval", seconds=cfg.popularity_refresh_seconds
            )
            scheduler.add_job(
                refresh_cooccurrence, "interval", seconds=cfg.cooccurrence_refresh_seconds
            )
            scheduler.add_job(refresh_profiles, "interval", seconds=cfg.profile_refresh_seconds)
            scheduler.start()
        logger.info(
            "startup_complete",
            ml_model=cfg.ml_model,
            ml_base_url=cfg.ml_base_url,
            repo_backend=cfg.repo_backend if repositories is None else "override",
        )
        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.shutdown(wait=False)
            await shadow.drain()
            await ml_client.aclose()
            if pg_pool is not None:
                await pg_pool.close()

    app = FastAPI(title="recs-fallback", lifespan=lifespan)
    app.state.settings = cfg
    app.state.view_store = view_store
    app.state.shadow = shadow
    app.include_router(router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Liveness: the process is up."""
        return {"status": "ok"}

    @app.get("/ready")
    async def ready() -> Response:
        """Readiness: fallback views are materialized (ML being down is fine —
        that's exactly what this service exists for)."""
        ages = view_store.ages()
        ok = len(ages) >= 3
        return Response(status_code=200 if ok else 503)

    @app.get("/metrics")
    async def metrics() -> Response:
        for view_name, age in view_store.ages().items():
            VIEW_AGE.labels(view=view_name).set(age)
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def app_factory() -> FastAPI:
    """uvicorn entrypoint: `uvicorn app.main:app_factory --factory`."""
    return create_app()
