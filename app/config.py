"""Application settings.

Validated at startup (fail-fast in `main.lifespan`): an invalid config must
kill the process at boot, not surface as a runtime 500 mid-traffic.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Surface = Literal["hotels", "activities", "routes"]

SURFACES: tuple[Surface, ...] = ("hotels", "activities", "routes")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RECS_", extra="ignore")

    # --- ML client -----------------------------------------------------
    ml_base_url: str = "http://localhost:11434/v1"
    ml_model: str = "gpt-oss-20b"  # swappable -> "gemma-2-9b" for lower latency
    ml_soft_timeout_s: float = Field(2.2, gt=0)
    ml_hard_timeout_s: float = Field(3.0, gt=0)
    ml_max_concurrency: int = Field(32, gt=0)  # bulkhead size

    # --- Circuit breaker -----------------------------------------------
    cb_window_size: int = Field(50, gt=0)
    cb_error_rate_threshold: float = Field(0.5, gt=0, le=1)
    cb_min_calls: int = Field(10, gt=0)  # don't trip on tiny samples
    cb_cooldown_s: float = Field(30.0, gt=0)
    cb_half_open_probes: int = Field(3, gt=0)
    cb_backoff_factor: float = Field(2.0, ge=1)
    cb_cooldown_cap_s: float = Field(300.0, gt=0)
    cb_probe_jitter_s: float = Field(1.0, ge=0)  # de-synchronize probes across instances
    cb_state_store: Literal["in_memory", "redis"] = "in_memory"
    redis_url: str = "redis://localhost:6379/0"

    # --- Persistence -----------------------------------------------------
    # "postgres" is the production backend; schema is created idempotently
    # at startup (see app/data/postgres.py) rather than via a migration tool
    # — proportionate to this case's scope, which explicitly excludes deploy
    # tooling. A real rollout should replace this with Alembic migrations.
    repo_backend: Literal["in_memory", "postgres"] = "in_memory"
    postgres_dsn: str = "postgresql://recs:recs@localhost:5432/recs"

    # --- Confidence gate -----------------------------------------------
    conf_threshold: float = Field(0.55, ge=0, le=1)
    min_ml_items_ratio: float = Field(0.4, ge=0, le=1)
    # path to a JSON file of [raw, calibrated] knot pairs (PiecewiseLinearCalibrator);
    # None keeps the identity mapping — see app/ml/confidence.py DS note
    ml_calibration_points_path: str | None = None

    # --- Blending / diversity ------------------------------------------
    blend_strategy: Literal["ml_first", "interleave"] = "ml_first"
    mmr_lambda: float = Field(0.7, ge=0, le=1)

    # --- Fallback scoring weights (Tier 1) ------------------------------
    w_content: float = 1.0
    w_cf: float = 0.8
    w_popularity: float = 0.4
    w_recency: float = 0.3
    cancel_penalty: float = 1.5
    recency_halflife_days: float = Field(30.0, gt=0)

    # --- Popularity (Tier 2) --------------------------------------------
    popularity_smoothing: Literal["wilson", "bayes"] = "wilson"
    popularity_refresh_seconds: int = Field(3600, gt=0)  # hourly
    cooccurrence_refresh_seconds: int = Field(86400, gt=0)  # daily
    profile_refresh_seconds: int = Field(900, gt=0)

    # --- Group trips -----------------------------------------------------
    group_strategy: Literal["least_misery", "average"] = "least_misery"
    group_initiator_weight: float = Field(1.5, gt=0)

    # --- UX ---------------------------------------------------------------
    honest_relabel: bool = True

    # --- Limits (defaults) -------------------------------------------------
    limit_hotels: int = Field(8, gt=0)
    limit_activities: int = Field(12, gt=0)
    limit_routes: int = Field(5, gt=0)

    # --- Observability -------------------------------------------------------
    shadow_mode_enabled: bool = True
    shadow_sample_rate: float = Field(1.0, ge=0, le=1)
    shadow_log_path: str = "shadow_log.jsonl"
    log_level: str = "INFO"
    log_json: bool = False  # production containers should set this true

    @model_validator(mode="after")
    def _check_timeouts(self) -> Settings:
        # why: soft deadline must leave room before the hard cutoff, otherwise
        # "partial ML" mode is unreachable and every slow answer is thrown away.
        if self.ml_soft_timeout_s >= self.ml_hard_timeout_s:
            raise ValueError("ml_soft_timeout_s must be < ml_hard_timeout_s")
        if self.cb_cooldown_s > self.cb_cooldown_cap_s:
            raise ValueError("cb_cooldown_s must be <= cb_cooldown_cap_s")
        return self

    def default_limit(self, surface: str) -> int:
        return {
            "hotels": self.limit_hotels,
            "activities": self.limit_activities,
            "routes": self.limit_routes,
        }[surface]


def load_settings() -> Settings:
    """Single entrypoint so tests can construct isolated Settings instances."""
    return Settings()
