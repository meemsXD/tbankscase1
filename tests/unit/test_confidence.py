import pytest

from app.ml.confidence import (
    IdentityCalibrator,
    PiecewiseLinearCalibrator,
    gate_items,
    is_low_confidence_response,
    resolve_confidence,
)
from app.ml.contracts import MLItem


def item(conf: float, i: int = 0) -> MLItem:
    return MLItem(item_id=f"x-{i}", rank=i + 1, confidence=conf)


class TestResolveConfidence:
    def test_retrieval_score_preferred(self):
        assert resolve_confidence(0.8, 0.2, IdentityCalibrator()) == 0.8

    def test_self_reported_is_backup(self):
        assert resolve_confidence(None, 0.3, IdentityCalibrator()) == 0.3

    def test_no_signal_means_zero(self):
        # no signal at all -> 0.0 so the gate drops it, not a free pass
        assert resolve_confidence(None, None, IdentityCalibrator()) == 0.0

    def test_clamped(self):
        assert resolve_confidence(1.7, None, IdentityCalibrator()) == 1.0


class TestPiecewiseCalibrator:
    def test_interpolates(self):
        cal = PiecewiseLinearCalibrator([(0.0, 0.0), (1.0, 0.5)])
        assert cal(0.5) == pytest.approx(0.25)

    def test_clamps_outside_knots(self):
        cal = PiecewiseLinearCalibrator([(0.2, 0.1), (0.8, 0.9)])
        assert cal(0.0) == 0.1
        assert cal(1.0) == 0.9

    def test_rejects_unsorted(self):
        with pytest.raises(ValueError):
            PiecewiseLinearCalibrator([(0.8, 0.9), (0.2, 0.1)])


class TestGate:
    def test_per_item_gate(self):
        items = [item(0.9, 0), item(0.4, 1), item(0.6, 2)]
        kept, dropped = gate_items(items, threshold=0.55)
        assert [i.item_id for i in kept] == ["x-0", "x-2"]
        assert [i.item_id for i in dropped] == ["x-1"]

    def test_aggregate_too_few_items(self):
        kept = [item(0.9, i) for i in range(2)]  # 2 of limit 8 < 40%
        assert is_low_confidence_response(
            kept, limit=8, min_ml_items_ratio=0.4, conf_threshold=0.55
        )

    def test_aggregate_low_median(self):
        # enough items, but the median hugs the floor -> still low-confidence
        kept = [item(0.56, i) for i in range(8)]
        assert not is_low_confidence_response(
            kept, limit=8, min_ml_items_ratio=0.4, conf_threshold=0.55
        )
        kept_low = [item(0.50, i) for i in range(8)]
        assert is_low_confidence_response(
            kept_low, limit=8, min_ml_items_ratio=0.4, conf_threshold=0.55
        )

    def test_aggregate_healthy(self):
        kept = [item(0.85, i) for i in range(8)]
        assert not is_low_confidence_response(
            kept, limit=8, min_ml_items_ratio=0.4, conf_threshold=0.55
        )
