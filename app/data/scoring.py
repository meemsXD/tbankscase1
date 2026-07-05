"""Scoring primitives shared by fallback tiers and workers.

Pure functions, no I/O — everything here is unit-testable in isolation.
"""

from __future__ import annotations

import math

# ------------------------------------------------------------------ vectors

Vector = dict[str, float]


def cosine(a: Vector, b: Vector) -> float:
    """Cosine similarity over sparse tag vectors. Empty vector -> 0."""
    if not a or not b:
        return 0.0
    # iterate over the smaller dict
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    if dot == 0.0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return float(dot / (na * nb))


def exp_decay_weight(age_days: float, halflife_days: float) -> float:
    """Exponential time decay: weight 1.0 now, 0.5 at halflife."""
    if age_days <= 0:
        return 1.0
    return float(0.5 ** (age_days / halflife_days))


# --------------------------------------------------------------- popularity


def wilson_lower_bound(positive: float, total: float, z: float = 1.96) -> float:
    """Lower bound of the Wilson score interval for a Bernoulli proportion.

    Accepts float (time-decayed) pseudo-counts.

    why: raw counts/rates let items with tiny samples float to the top of the
    popularity ranking by chance; Wilson ranks fairly across sample sizes —
    standard recsys practice for "smoothed popularity".
    """
    if total <= 0:
        return 0.0
    positive = min(positive, total)
    phat = positive / total
    denom = 1 + z * z / total
    centre = phat + z * z / (2 * total)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total)
    return max(0.0, (centre - margin) / denom)


def bayesian_average(
    positive: float, total: float, prior_mean: float = 0.5, prior_weight: float = 10.0
) -> float:
    """Bayesian-smoothed rate: pulls small samples toward the prior mean."""
    if total < 0:
        return prior_mean
    return (positive + prior_mean * prior_weight) / (total + prior_weight)


# ------------------------------------------------------------ co-occurrence


def lift(co_count: int, count_a: int, count_b: int, total_users: int) -> float:
    """Lift of items A,B co-occurring in user histories vs independence."""
    if co_count <= 0 or count_a <= 0 or count_b <= 0 or total_users <= 0:
        return 0.0
    p_ab = co_count / total_users
    p_a = count_a / total_users
    p_b = count_b / total_users
    return p_ab / (p_a * p_b)


def pmi(co_count: int, count_a: int, count_b: int, total_users: int) -> float:
    """Pointwise mutual information; positive part is what CF uses."""
    lft = lift(co_count, count_a, count_b, total_users)
    return math.log(lft) if lft > 0 else float("-inf")


def normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    """Min-max normalize to [0..1]; constant input maps to 1.0.

    why: Tier-1 mixes heterogeneous signals (cosine, lift, popularity) —
    they must live on one scale before the weighted sum means anything.
    """
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi <= lo:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}
