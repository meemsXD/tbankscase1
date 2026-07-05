"""Tier 3 — static curated default.

Hardcoded/configurable list of "safe bet" options for popular destinations.
Guarantees a non-empty answer even with zero data (empty views, unknown user,
no geo context). Entries are self-contained — they do not depend on the
catalog or any store being alive.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Surface
from app.domain import Candidate, RecQuery

# Curated by content team; overridable via JSON file (see from_json_file).
_DEFAULTS: dict[Surface, list[dict[str, str]]] = {
    "hotels": [
        {"item_id": "static-hot-01", "title": "Hôtel du Louvre, Paris"},
        {"item_id": "static-hot-02", "title": "Hotel Artemide, Rome"},
        {"item_id": "static-hot-03", "title": "Park Hyatt, Tokyo"},
        {"item_id": "static-hot-04", "title": "citizenM Tower of London"},
        {"item_id": "static-hot-05", "title": "Hotel Arts, Barcelona"},
        {"item_id": "static-hot-06", "title": "The Standard, Bangkok"},
        {"item_id": "static-hot-07", "title": "25hours Hotel, Vienna"},
        {"item_id": "static-hot-08", "title": "Generator Hostel, Amsterdam"},
        {"item_id": "static-hot-09", "title": "Mama Shelter, Lisbon"},
        {"item_id": "static-hot-10", "title": "Ace Hotel, New York"},
        {"item_id": "static-hot-11", "title": "The Hoxton, Berlin"},
        {"item_id": "static-hot-12", "title": "W Hotel, Dubai"},
    ],
    "activities": [
        {"item_id": "static-act-01", "title": "Louvre Museum skip-the-line"},
        {"item_id": "static-act-02", "title": "Colosseum guided tour"},
        {"item_id": "static-act-03", "title": "Tsukiji food walk, Tokyo"},
        {"item_id": "static-act-04", "title": "Seine river cruise"},
        {"item_id": "static-act-05", "title": "Vatican Museums early access"},
        {"item_id": "static-act-06", "title": "teamLab Planets, Tokyo"},
        {"item_id": "static-act-07", "title": "Montmartre walking tour"},
        {"item_id": "static-act-08", "title": "Trastevere food tour"},
        {"item_id": "static-act-09", "title": "Shibuya night photography"},
        {"item_id": "static-act-10", "title": "Versailles day trip"},
        {"item_id": "static-act-11", "title": "Amalfi coast day trip"},
        {"item_id": "static-act-12", "title": "Mt. Fuji viewing tour"},
    ],
    "routes": [
        {"item_id": "static-rou-01", "title": "Paris classics in 3 days"},
        {"item_id": "static-rou-02", "title": "Rome ancient-to-baroque walk"},
        {"item_id": "static-rou-03", "title": "Tokyo old & new loop"},
        {"item_id": "static-rou-04", "title": "Golden Triangle: Paris–Rome–Barcelona"},
        {"item_id": "static-rou-05", "title": "Japan golden route, 7 days"},
        {"item_id": "static-rou-06", "title": "Italian lakes roadtrip"},
        {"item_id": "static-rou-07", "title": "Provence villages weekend"},
        {"item_id": "static-rou-08", "title": "Kyoto temples in 2 days"},
    ],
}


class StaticDefaultRecommender:
    def __init__(self, defaults: dict[Surface, list[dict[str, str]]] | None = None) -> None:
        self._defaults = defaults or _DEFAULTS

    @classmethod
    def from_json_file(cls, path: str | Path) -> StaticDefaultRecommender:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(defaults=raw)

    async def recommend(self, query: RecQuery, k: int) -> list[Candidate]:
        entries = self._defaults.get(query.surface, [])
        out: list[Candidate] = []
        for i, entry in enumerate(entries[:k]):
            out.append(
                Candidate(
                    item_id=entry["item_id"],
                    surface=query.surface,
                    title=entry["title"],
                    # descending scores keep curated order stable downstream
                    score=round(max(0.05, 1.0 - i * 0.05), 4),
                    source="static",
                    reason="Проверенный выбор наших экспертов",
                )
            )
        return out
