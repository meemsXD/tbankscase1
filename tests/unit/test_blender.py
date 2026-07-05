from app.domain import Candidate
from app.orchestrator.blender import blend, item_similarity, mmr_select


def cand(
    item_id: str,
    score: float,
    source: str = "personal",
    category: str = "hotel",
    region: str = "PAR",
    price: int = 2,
    tags: tuple[str, ...] = ("spa", "central"),
) -> Candidate:
    return Candidate(
        item_id=item_id,
        surface="hotels",
        title=item_id,
        score=score,
        source=source,
        tags=tags,
        region=region,
        price_tier=price,
        category=category,
    )


class TestSimilarity:
    def test_identical_attributes_high(self):
        assert item_similarity(cand("a", 0.9), cand("b", 0.8)) > 0.9

    def test_disjoint_attributes_low(self):
        a = cand("a", 0.9, category="hotel", region="PAR", price=1, tags=("spa",))
        b = cand("b", 0.8, category="hostel", region="TOK", price=4, tags=("hiking",))
        assert item_similarity(a, b) < 0.2


class TestMMR:
    def test_prefers_diverse_over_marginally_better_clone(self):
        picked_first = cand("top", 1.0, category="hotel", tags=("spa", "luxury"))
        clone = cand("clone", 0.95, category="hotel", tags=("spa", "luxury"))
        diverse = cand("div", 0.80, category="hostel", region="TOK", price=1, tags=("budget",))
        out = mmr_select([clone, diverse], k=1, lambda_=0.5, pinned=[picked_first])
        assert out[0].item_id == "div"

    def test_pure_relevance_when_lambda_one(self):
        pinned = [cand("top", 1.0)]
        clone = cand("clone", 0.95)
        diverse = cand("div", 0.80, category="hostel", region="TOK")
        out = mmr_select([clone, diverse], k=1, lambda_=1.0, pinned=pinned)
        assert out[0].item_id == "clone"


class TestBlend:
    def test_ml_pinned_in_ml_order(self):
        ml = [cand(f"ml-{i}", 0.9 - i * 0.1, source="ml") for i in range(3)]
        fb = [cand(f"fb-{i}", 0.99, category="hostel") for i in range(5)]
        items, mode = blend(ml, fb, limit=5, mmr_lambda=0.7)
        assert [c.item_id for c in items[:3]] == ["ml-0", "ml-1", "ml-2"]
        assert mode == "blended"

    def test_dedup_against_ml(self):
        ml = [cand("same", 0.9, source="ml")]
        fb = [cand("same", 0.99), cand("other", 0.5)]
        items, _ = blend(ml, fb, limit=2, mmr_lambda=0.7)
        ids = [c.item_id for c in items]
        assert ids == ["same", "other"]
        assert len(set(ids)) == len(ids)

    def test_full_ml_mode(self):
        ml = [cand(f"ml-{i}", 0.9, source="ml") for i in range(4)]
        items, mode = blend(ml, [], limit=4, mmr_lambda=0.7)
        assert mode == "ml" and len(items) == 4

    def test_full_fallback_mode(self):
        fb = [cand(f"fb-{i}", 0.9) for i in range(4)]
        items, mode = blend([], fb, limit=4, mmr_lambda=0.7)
        assert mode == "fallback" and len(items) == 4

    def test_limit_respected(self):
        ml = [cand(f"ml-{i}", 0.9, source="ml") for i in range(10)]
        fb = [cand(f"fb-{i}", 0.9) for i in range(10)]
        items, _ = blend(ml, fb, limit=6, mmr_lambda=0.7)
        assert len(items) == 6


class TestInterleaveStrategy:
    def test_alternates_ml_and_fallback(self):
        ml = [cand(f"ml-{i}", 0.9 - i * 0.1, source="ml") for i in range(3)]
        fb = [cand(f"fb-{i}", 0.9 - i * 0.1, category="hostel") for i in range(3)]
        items, mode = blend(ml, fb, limit=6, mmr_lambda=0.7, strategy="interleave")
        assert [c.source for c in items] == ["ml", "personal", "ml", "personal", "ml", "personal"]
        assert mode == "blended"

    def test_differs_from_ml_first_ordering(self):
        ml = [cand(f"ml-{i}", 0.9 - i * 0.1, source="ml") for i in range(3)]
        fb = [cand(f"fb-{i}", 0.9 - i * 0.1, category="hostel") for i in range(3)]
        ml_first_items, _ = blend(ml, fb, limit=6, mmr_lambda=0.7, strategy="ml_first")
        interleaved_items, _ = blend(ml, fb, limit=6, mmr_lambda=0.7, strategy="interleave")
        assert [c.item_id for c in ml_first_items] != [c.item_id for c in interleaved_items]
        assert set(c.item_id for c in ml_first_items) == set(c.item_id for c in interleaved_items)

    def test_trims_to_limit(self):
        ml = [cand(f"ml-{i}", 0.9, source="ml") for i in range(5)]
        fb = [cand(f"fb-{i}", 0.9, category="hostel") for i in range(5)]
        items, _ = blend(ml, fb, limit=4, mmr_lambda=0.7, strategy="interleave")
        assert len(items) == 4

    def test_pure_ml_stays_ml_mode_under_interleave(self):
        ml = [cand(f"ml-{i}", 0.9, source="ml") for i in range(4)]
        items, mode = blend(ml, [], limit=4, mmr_lambda=0.7, strategy="interleave")
        assert mode == "ml" and len(items) == 4
