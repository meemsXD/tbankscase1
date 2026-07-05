"""Persistence of circuit-breaker state.

Default is per-instance (InMemory): each instance probes ML on its own, with
jitter, so a fleet does not hammer a recovering model in one salvo. The Redis
implementation is a scaling option for shared state across instances.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Protocol


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitSnapshot:
    state: CircuitState = CircuitState.CLOSED
    opened_at: float = 0.0  # monotonic-ish timestamp of last OPEN entry
    cooldown_until: float = 0.0  # when OPEN may transition to HALF_OPEN
    consecutive_opens: int = 0  # drives exponential backoff

    def to_json(self) -> str:
        d = asdict(self)
        d["state"] = self.state.value
        return json.dumps(d)

    @classmethod
    def from_json(cls, raw: str) -> CircuitSnapshot:
        d = json.loads(raw)
        d["state"] = CircuitState(d["state"])
        return cls(**d)


class CircuitStateStore(Protocol):
    """Storage of the breaker snapshot, keyed per surface."""

    def load(self, key: str) -> CircuitSnapshot | None: ...

    def save(self, key: str, snapshot: CircuitSnapshot) -> None: ...


class InMemoryStateStore:
    def __init__(self) -> None:
        self._data: dict[str, CircuitSnapshot] = {}

    def load(self, key: str) -> CircuitSnapshot | None:
        return self._data.get(key)

    def save(self, key: str, snapshot: CircuitSnapshot) -> None:
        self._data[key] = snapshot


class RedisStateStore:
    """Shared snapshot across instances.

    why sync client: the breaker touches the store only on state transitions
    (rare), and the API stays synchronous so the state machine is trivially
    unit-testable. NOTE: this is last-writer-wins, not a distributed breaker —
    good enough to share "OPEN" quickly across a fleet; true coordination
    (atomic counters) is deliberately out of scope.
    """

    def __init__(self, url: str, prefix: str = "recs:cb:") -> None:
        import redis

        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._prefix = prefix

    def load(self, key: str) -> CircuitSnapshot | None:
        raw = self._client.get(self._prefix + key)
        return CircuitSnapshot.from_json(str(raw)) if raw else None

    def save(self, key: str, snapshot: CircuitSnapshot) -> None:
        self._client.set(self._prefix + key, snapshot.to_json())
