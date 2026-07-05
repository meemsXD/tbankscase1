"""Blending of ML + fallback and the diversity pass (§6).

Surface assembly:
1. Gated ML items, pinned in their ML order (top slots).
2. Cascade candidates Tier 1 → 2 → 3.
3. Dedup by item_id against already placed.
4. Fill remaining slots to `limit`.
5. MMR-like diversity pass on the fill: penalize closeness (category /
   region / price / tags) to what's already selected, so fallback does not
   produce 8 nearly identical hotels. λ from config.

why ML stays pinned: ML ranking is the best signal we have when it passed the
gate; MMR reshuffling it would trade relevance for cosmetics. Diversity is a
fallback-side problem (popularity is homogeneous), so MMR is applied there.

`blend_strategy` (config):
- "ml_first" (default): ML block on top, fallback fills the remainder — best
  perceived relevance, since the strongest signal leads.
- "interleave": ML and fallback candidates alternate position-by-position.
  Exists for A/B testing whether spreading fallback content through the page
  (instead of only at the bottom) changes engagement with degraded surfaces.
"""

from __future__ import annotations

from itertools import zip_longest
from typing import Literal

from app.domain import Candidate

BlendStrategy = Literal["ml_first", "interleave"]


def item_similarity(a: Candidate, b: Candidate) -> float:
    """Cheap attribute similarity in [0..1] for the MMR penalty."""
    sim = 0.0
    if a.category is not None and a.category == b.category:
        sim += 0.35
    if a.region is not None and a.region == b.region:
        sim += 0.25
    if a.price_tier is not None and b.price_tier is not None:
        sim += 0.2 * (1.0 - min(3, abs(a.price_tier - b.price_tier)) / 3.0)
    if a.tags and b.tags:
        sa, sb = set(a.tags), set(b.tags)
        sim += 0.2 * (len(sa & sb) / len(sa | sb))
    return min(1.0, sim)


def mmr_select(
    pool: list[Candidate],
    k: int,
    *,
    lambda_: float,
    pinned: list[Candidate] | None = None,
) -> list[Candidate]:
    """Greedy MMR: argmax λ·score − (1−λ)·max_sim(already selected)."""
    selected: list[Candidate] = list(pinned or [])
    chosen: list[Candidate] = []
    remaining = list(pool)
    while remaining and len(chosen) < k:
        best_idx = -1
        best_val = float("-inf")
        for i, cand in enumerate(remaining):
            max_sim = max((item_similarity(cand, s) for s in selected), default=0.0)
            val = lambda_ * cand.score - (1.0 - lambda_) * max_sim
            if val > best_val:
                best_val, best_idx = val, i
        picked = remaining.pop(best_idx)
        chosen.append(picked)
        selected.append(picked)
    return chosen


def _interleave(a: list[Candidate], b: list[Candidate], limit: int) -> list[Candidate]:
    """Alternate a[0], b[0], a[1], b[1], ... trimmed to `limit`."""
    out: list[Candidate] = []
    for x, y in zip_longest(a, b):
        if x is not None:
            out.append(x)
        if y is not None:
            out.append(y)
        if len(out) >= limit:
            break
    return out[:limit]


def blend(
    ml_items: list[Candidate],
    fallback_pool: list[Candidate],
    limit: int,
    *,
    mmr_lambda: float,
    strategy: BlendStrategy = "ml_first",
) -> tuple[list[Candidate], str]:
    """Returns (items, mode) where mode ∈ ml | blended | fallback."""
    pinned = ml_items[:limit]
    ml_ids = {c.item_id for c in pinned}
    pool = [c for c in fallback_pool if c.item_id not in ml_ids]

    if strategy == "interleave":
        # over-fetch the fallback side so there's enough to interleave with
        fill = mmr_select(pool, limit, lambda_=mmr_lambda, pinned=pinned)
        items = _interleave(pinned, fill, limit)
    else:
        need = limit - len(pinned)
        fill = mmr_select(pool, need, lambda_=mmr_lambda, pinned=pinned) if need > 0 else []
        items = pinned + fill

    fb_ids = {c.item_id for c in fill}
    used_ml = any(c.item_id in ml_ids for c in items)
    used_fb = any(c.item_id in fb_ids for c in items)
    if used_ml and not used_fb:
        mode = "ml"
    elif used_ml and used_fb:
        mode = "blended"
    else:
        mode = "fallback"
    return items, mode
