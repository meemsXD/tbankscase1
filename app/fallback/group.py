"""Group trips: aggregation of member preferences (§9).

Tier 1 scores each present member individually against the same candidate
pool (`PersonalRecommender._score_for_signal`), then these two combinators
merge per-item scores across members:

- `least_misery`: item score = min over members — nobody is badly served;
  the group_strategy default, since one unhappy member sinks a group trip.
- `average_scores`: item score = (weighted) mean — optimizes total group
  satisfaction, at the risk of overruling one member's dislikes. Supports
  weighting the initiator higher (`group_initiator_weight` config).

Both intersect on item_id across members by construction (`set.intersection`
inside `zip`): an item only survives if every present member had *some*
positive affinity for it in Tier 1. A group with no shared ground correctly
produces no Tier-1 candidates and falls through to Tier 2, rather than
forcing a compromise nobody actually wants.
"""

from __future__ import annotations

from app.data.repositories import UserProfile


def group_budget_tier(profiles: list[UserProfile | None]) -> int | None:
    """Constraint intersection: the group's budget is its poorest member's."""
    tiers = [p.budget_tier for p in profiles if p is not None and p.budget_tier is not None]
    return min(tiers) if tiers else None


def least_misery(scores_per_member: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate per-member item scores: item score = min over members."""
    if not scores_per_member:
        return {}
    keys = set.intersection(*(set(s) for s in scores_per_member))
    return {k: min(s[k] for s in scores_per_member) for k in keys}


def average_scores(
    scores_per_member: list[dict[str, float]],
    weights: list[float] | None = None,
) -> dict[str, float]:
    """Weighted mean across members; equal weights when `weights` is omitted."""
    if not scores_per_member:
        return {}
    if weights is not None and len(weights) != len(scores_per_member):
        raise ValueError("weights must align 1:1 with scores_per_member")
    w = weights or [1.0] * len(scores_per_member)
    total_weight = sum(w)
    keys = set.intersection(*(set(s) for s in scores_per_member))
    return {
        k: sum(s[k] * wi for s, wi in zip(scores_per_member, w, strict=True)) / total_weight
        for k in keys
    }
