"""Offline evaluation of the shadow dataset (§13.3).

Treats ML output as the "silver truth" ranking and measures how close the
fallback would have been on the same requests:

    python scripts/eval_shadow.py shadow_log.jsonl --k 5

Metrics per surface: overlap@k, nDCG@k (ML ranks as relevance), plus
fallback source mix. Extend with MAP / Kendall's τ as the dataset grows.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def ndcg_at_k(ml_ids: list[str], fb_ids: list[str], k: int) -> float:
    """ML rank -> graded relevance (top item most relevant)."""
    rel = {item_id: len(ml_ids) - i for i, item_id in enumerate(ml_ids)}
    dcg = sum(
        rel.get(item_id, 0) / math.log2(pos + 2) for pos, item_id in enumerate(fb_ids[:k])
    )
    idcg = sum(
        rel[item_id] / math.log2(pos + 2) for pos, item_id in enumerate(ml_ids[:k])
    )
    return dcg / idcg if idcg > 0 else 0.0


def overlap_at_k(ml_ids: list[str], fb_ids: list[str], k: int) -> float:
    a, b = set(ml_ids[:k]), set(fb_ids[:k])
    return len(a & b) / k if k else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path, help="shadow_log.jsonl")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    ndcg: dict[str, list[float]] = defaultdict(list)
    overlap: dict[str, list[float]] = defaultdict(list)
    sources: Counter[str] = Counter()
    n = 0

    for line in args.log.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        ml_ids = [i["item_id"] for i in record["ml"]]
        fb_ids = [i["item_id"] for i in record["fallback"]]
        if not ml_ids or not fb_ids:
            continue
        surface = record["surface"]
        ndcg[surface].append(ndcg_at_k(ml_ids, fb_ids, args.k))
        overlap[surface].append(overlap_at_k(ml_ids, fb_ids, args.k))
        sources.update(i["source"] for i in record["fallback"])
        n += 1

    print(f"shadow pairs: {n}")
    for surface in sorted(ndcg):
        mean_ndcg = sum(ndcg[surface]) / len(ndcg[surface])
        mean_overlap = sum(overlap[surface]) / len(overlap[surface])
        print(
            f"  {surface:<12} nDCG@{args.k}={mean_ndcg:.3f}  "
            f"overlap@{args.k}={mean_overlap:.3f}  (n={len(ndcg[surface])})"
        )
    total = sum(sources.values()) or 1
    mix = ", ".join(f"{s}={c / total:.0%}" for s, c in sources.most_common())
    print(f"fallback source mix: {mix}")


if __name__ == "__main__":
    main()
