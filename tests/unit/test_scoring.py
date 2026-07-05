import math

from app.data.scoring import (
    bayesian_average,
    cosine,
    exp_decay_weight,
    lift,
    normalize_scores,
    wilson_lower_bound,
)


class TestExpDecay:
    def test_now_is_full_weight(self):
        assert exp_decay_weight(0, 30) == 1.0

    def test_halflife(self):
        assert math.isclose(exp_decay_weight(30, 30), 0.5)

    def test_monotone_decreasing(self):
        w = [exp_decay_weight(d, 30) for d in (0, 10, 30, 90, 365)]
        assert w == sorted(w, reverse=True)


class TestWilson:
    def test_zero_total(self):
        assert wilson_lower_bound(0, 0) == 0.0

    def test_small_sample_ranked_below_large_sample_same_rate(self):
        # 2/2 must NOT outrank 90/100 — the whole point of smoothing
        assert wilson_lower_bound(2, 2) < wilson_lower_bound(90, 100)

    def test_bounds(self):
        for pos, total in [(0, 10), (5, 10), (10, 10), (999, 1000)]:
            assert 0.0 <= wilson_lower_bound(pos, total) <= 1.0

    def test_accepts_decayed_float_counts(self):
        assert 0.0 < wilson_lower_bound(3.7, 8.2) < 1.0


class TestBayes:
    def test_pulls_to_prior_on_small_sample(self):
        assert abs(bayesian_average(1, 1) - 0.5) < abs(1.0 - 0.5)

    def test_converges_to_rate_on_large_sample(self):
        assert math.isclose(bayesian_average(9000, 10000), 0.9, abs_tol=0.01)


class TestCosine:
    def test_identical(self):
        v = {"a": 1.0, "b": 2.0}
        assert math.isclose(cosine(v, v), 1.0)

    def test_orthogonal(self):
        assert cosine({"a": 1.0}, {"b": 1.0}) == 0.0

    def test_empty(self):
        assert cosine({}, {"a": 1.0}) == 0.0


class TestLift:
    def test_independent_items_have_lift_one(self):
        # p(a)=0.5, p(b)=0.5, p(ab)=0.25 -> lift 1
        assert math.isclose(lift(25, 50, 50, 100), 1.0)

    def test_associated_items_have_lift_above_one(self):
        assert lift(40, 50, 50, 100) > 1.0

    def test_degenerate_inputs(self):
        assert lift(0, 10, 10, 100) == 0.0
        assert lift(5, 0, 10, 100) == 0.0


class TestNormalize:
    def test_empty(self):
        assert normalize_scores({}) == {}

    def test_constant_maps_to_one(self):
        assert normalize_scores({"a": 3.0, "b": 3.0}) == {"a": 1.0, "b": 1.0}

    def test_range(self):
        out = normalize_scores({"a": 1.0, "b": 2.0, "c": 3.0})
        assert out["a"] == 0.0 and out["c"] == 1.0 and 0.0 < out["b"] < 1.0
