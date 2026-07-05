"""Behavior profiles of the fake ML service.

Shared by the standalone FastAPI app (docker-compose) and the in-process
httpx transport used in integration/chaos tests — one source of truth for
"how a broken ML behaves".

Profiles:
  healthy       — instant full answer, high retrieval scores
  low_conf      — full answer, retrieval scores below the 0.55 gate
  mixed_conf    — top half confident, bottom half below the gate
  slow_partial  — streams 3 items fast, then stalls (soft-timeout path)
  dead_slow     — stalls before the first item (hard-timeout path)
  error         — HTTP 500
  flapping      — alternates ok/error per request (anti-flapping demo)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

STALL_S = 600.0  # effectively forever; every consumer has a hard timeout

_SURFACE_RE = re.compile(r"surface '(\w+)'")
_LIMIT_RE = re.compile(r"at most (\d+) items")


@dataclass
class PlannedStream:
    status: int = 200
    # (sleep_before_seconds, sse_chunk_text); an empty chunk is just a delay
    events: list[tuple[float, str]] = field(default_factory=list)


def parse_request(body: dict[str, Any]) -> tuple[str, str, int]:
    """Recover surface/geo/limit from the prompt built by MLClient."""
    messages = body.get("messages", [])
    system = next((m["content"] for m in messages if m.get("role") == "system"), "")
    user = next((m["content"] for m in messages if m.get("role") == "user"), "{}")
    surface_m = _SURFACE_RE.search(system)
    limit_m = _LIMIT_RE.search(system)
    surface = surface_m.group(1) if surface_m else "hotels"
    limit = int(limit_m.group(1)) if limit_m else 8
    try:
        geo = json.loads(user).get("geo") or "PAR"
    except (json.JSONDecodeError, AttributeError):
        geo = "PAR"
    return surface, geo, limit


def _sse(content: str) -> str:
    payload = {"choices": [{"delta": {"content": content}}]}
    return f"data: {json.dumps(payload)}\n\n"


def _item_lines(surface: str, geo: str, n: int, conf: float, conf_step: float) -> list[str]:
    """NDJSON lines with ids matching the demo catalog convention."""
    lines = []
    for i in range(n):
        score = max(0.05, conf - i * conf_step)
        lines.append(
            json.dumps(
                {
                    "item_id": f"{surface[:3]}-{geo}-{i:02d}",
                    "rank": i + 1,
                    "retrieval_score": round(score, 3),
                    "confidence": round(min(1.0, score + 0.1), 3),
                    "reason": "ML: похоже на ваши прошлые поездки",
                }
            )
        )
    return lines


def build_plan(
    profile: str, surface: str, geo: str, limit: int, call_index: int = 0
) -> PlannedStream:
    if profile == "error":
        return PlannedStream(status=500)
    if profile == "flapping":
        if call_index % 2 == 1:
            return PlannedStream(status=500)
        profile = "healthy"

    if profile == "dead_slow":
        # stall before anything useful; hard timeout fires on the consumer side
        return PlannedStream(events=[(STALL_S, "")])

    if profile == "low_conf":
        lines = _item_lines(surface, geo, limit, conf=0.35, conf_step=0.02)
    elif profile == "mixed_conf":
        half = max(1, limit // 2)
        top = _item_lines(surface, geo, half, conf=0.9, conf_step=0.03)
        bottom = _item_lines(surface, geo, limit, conf=0.4, conf_step=0.02)[half:]
        lines = top + bottom
    else:  # healthy
        # gentle slope: even item #12 stays well above the 0.55 gate
        lines = _item_lines(surface, geo, limit, conf=0.92, conf_step=0.015)

    if profile == "slow_partial":
        events = [(0.0, _sse(line + "\n")) for line in lines[:3]]
        events.append((STALL_S, ""))  # never finishes; soft timeout takes the 3
        return PlannedStream(events=events)

    events = [(0.0, _sse(line + "\n")) for line in lines]
    events.append((0.0, "data: [DONE]\n\n"))
    return PlannedStream(events=events)
