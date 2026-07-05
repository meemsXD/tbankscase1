"""Prometheus metrics (§13.2)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

from app.resilience.state_store import CircuitState

REC_REQUESTS = Counter(
    "rec_requests_total",
    "Recommendation surface servings",
    labelnames=("surface", "mode"),
)

REC_DEGRADATION = Counter(
    "rec_degradation_total",
    "Degradation events by trigger",
    labelnames=("surface", "trigger"),
    # trigger ∈ ml_failure | timeout_soft | timeout_hard | low_confidence
    #           | bulkhead_full | circuit_open
)

REC_LATENCY = Histogram(
    "rec_latency_seconds",
    "End-to-end latency of serving one surface",
    labelnames=("surface", "mode"),
    buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0),
)

CIRCUIT_BREAKER_STATE = Gauge(
    "circuit_breaker_state",
    "CB state per surface: 0=closed, 1=half_open, 2=open",
    labelnames=("surface",),
)

FALLBACK_TIER_USED = Counter(
    "fallback_tier_used_total",
    "Which fallback tier contributed items",
    labelnames=("tier",),
)

VIEW_AGE = Gauge(
    "materialized_view_age_seconds",
    "Age of the last successful materialized view refresh",
    labelnames=("view",),
)

ML_CONFIDENCE = Histogram(
    "ml_confidence",
    "Distribution of resolved per-item ML confidence (calibration monitoring)",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0),
)

SHADOW_PAIRS = Counter(
    "shadow_pairs_logged_total",
    "Shadow-mode (ml, fallback) pairs written for offline evaluation",
    labelnames=("surface",),
)

_STATE_TO_VALUE = {
    CircuitState.CLOSED: 0,
    CircuitState.HALF_OPEN: 1,
    CircuitState.OPEN: 2,
}


def record_cb_state(surface: str, state: CircuitState) -> None:
    CIRCUIT_BREAKER_STATE.labels(surface=surface).set(_STATE_TO_VALUE[state])
