from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest

from app.config import Settings
from app.main import create_app
from tests.fakes import FakeMLTransport, ProfileSpec


@pytest.fixture
def make_settings(tmp_path: Path) -> Callable[..., Settings]:
    """Test settings: short timeouts so chaos scenarios run in milliseconds."""

    def _make(**overrides: object) -> Settings:
        base: dict[str, object] = {
            "ml_soft_timeout_s": 0.12,
            "ml_hard_timeout_s": 0.25,
            "ml_max_concurrency": 8,
            "cb_window_size": 10,
            "cb_min_calls": 4,
            "cb_error_rate_threshold": 0.5,
            "cb_cooldown_s": 0.2,
            "cb_half_open_probes": 3,
            "cb_backoff_factor": 2.0,
            "cb_cooldown_cap_s": 2.0,
            "cb_probe_jitter_s": 0.0,  # deterministic tests
            "shadow_mode_enabled": True,
            "shadow_sample_rate": 1.0,
            "shadow_log_path": str(tmp_path / "shadow.jsonl"),
            "log_level": "WARNING",
        }
        base.update(overrides)
        return Settings(**base)  # type: ignore[arg-type]

    return _make


@pytest.fixture
def app_client(make_settings):
    """Factory: real app + in-process fake ML, lifespan included.

    Usage:
        async with app_client(profile="error") as (client, fake, app): ...
    """

    @asynccontextmanager
    async def _ctx(
        profile: ProfileSpec = "healthy",
        settings: Settings | None = None,
        repositories=None,
    ) -> AsyncIterator[tuple[httpx.AsyncClient, FakeMLTransport, object]]:
        cfg = settings or make_settings()
        fake = FakeMLTransport(profile)
        app = create_app(
            cfg, ml_transport=fake, repositories=repositories, run_scheduler=False
        )
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                yield client, fake, app

    return _ctx
