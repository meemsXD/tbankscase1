"""Confidence source, calibration hook and gating (§7.3).

⚠️ DS note (also in README): raw *self-reported* LLM confidence is poorly
calibrated — a 20B model will happily write 0.9 on garbage. Therefore:

- Preferred confidence source is the RAG pipeline signal (candidate
  retrieval score); self-reported confidence is only the backup.
- A calibration hook (isotonic/Platt fitted offline on historical CTR /
  conversion) maps the raw signal into something where `conf_threshold`
  means real quality, not abstract "sureness".

The degradation contour stays agnostic to the source: gating below works on
the resolved `confidence` field regardless of how it was produced.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Protocol

from app.ml.contracts import MLItem


class Calibrator(Protocol):
    def __call__(self, raw: float) -> float: ...


class IdentityCalibrator:
    """Default no-op. Replace with a fitted calibrator once offline data exists."""

    def __call__(self, raw: float) -> float:
        return raw


class PiecewiseLinearCalibrator:
    """Isotonic-style calibrator: monotone piecewise-linear map fitted offline.

    `points` are (raw, calibrated) knots sorted by raw, e.g. the output of an
    isotonic regression on historical (retrieval_score -> CTR) pairs.
    """

    def __init__(self, points: list[tuple[float, float]]) -> None:
        if len(points) < 2:
            raise ValueError("need at least 2 calibration points")
        if sorted(points) != points:
            raise ValueError("calibration points must be sorted by raw value")
        self._points = points

    @classmethod
    def from_json_file(cls, path: str | Path) -> PiecewiseLinearCalibrator:
        """Load knots from a JSON file: `[[raw, calibrated], ...]`, sorted by raw.

        Points come from an offline fit (isotonic/Platt regression on
        historical CTR/conversion vs. retrieval score) — see §7.3 DS note.
        """
        raw_points = json.loads(Path(path).read_text(encoding="utf-8"))
        points = [(float(x), float(y)) for x, y in raw_points]
        return cls(points)

    def __call__(self, raw: float) -> float:
        pts = self._points
        if raw <= pts[0][0]:
            return pts[0][1]
        if raw >= pts[-1][0]:
            return pts[-1][1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False):
            if x0 <= raw <= x1:
                t = (raw - x0) / (x1 - x0) if x1 > x0 else 0.0
                return y0 + t * (y1 - y0)
        return raw  # unreachable


def resolve_confidence(
    retrieval_score: float | None,
    self_reported: float | None,
    calibrator: Calibrator,
) -> float:
    """Retrieval score first, self-reported as backup, then calibrate."""
    raw = retrieval_score if retrieval_score is not None else self_reported
    if raw is None:
        return 0.0  # no signal at all -> let the gate drop it
    return max(0.0, min(1.0, calibrator(max(0.0, min(1.0, raw)))))


def gate_items(items: list[MLItem], threshold: float) -> tuple[list[MLItem], list[MLItem]]:
    """Per-item gate: items below threshold are dropped and backfilled later."""
    kept = [it for it in items if it.confidence >= threshold]
    dropped = [it for it in items if it.confidence < threshold]
    return kept, dropped


def is_low_confidence_response(
    kept: list[MLItem],
    limit: int,
    *,
    min_ml_items_ratio: float,
    conf_threshold: float,
) -> bool:
    """Aggregate rule on the answer (trigger T3 for metrics).

    Fires when after gating either too few items survived (< ratio*limit) or
    the median confidence of survivors is still below the threshold.
    """
    min_items = max(1, int(limit * min_ml_items_ratio))
    if len(kept) < min_items:
        return True
    median_conf = statistics.median(it.confidence for it in kept)
    return median_conf < conf_threshold
