"""Circuit breaker with hysteresis and exponential backoff.

Own light implementation (~150 lines) instead of a heavy dependency;
`pybreaker` would work too, but it hides the half-open probe accounting we
need for anti-flapping, and an injectable clock makes transitions trivially
testable.

State machine (per surface):

    CLOSED --(error rate >= threshold in sliding window)--> OPEN
    OPEN --(cooldown elapsed, + jitter)--> HALF_OPEN
    HALF_OPEN --(N consecutive probe successes)--> CLOSED
    HALF_OPEN --(any probe failure)--> OPEN (cooldown * backoff, capped)

Anti-flapping (hysteresis): a flapping ML fails its probe in HALF_OPEN and is
pushed back to OPEN with a *longer* cooldown each time, so the serving mode
does not oscillate request-to-request.
"""

from __future__ import annotations

import random
import time
from collections import deque
from collections.abc import Callable

from app.resilience.state_store import CircuitSnapshot, CircuitState, CircuitStateStore


class CircuitOpenError(Exception):
    """ML is skipped instantly; caller must go to fallback."""


class CircuitBreaker:
    def __init__(
        self,
        key: str,
        store: CircuitStateStore,
        *,
        window_size: int = 50,
        error_rate_threshold: float = 0.5,
        min_calls: int = 10,
        cooldown_s: float = 30.0,
        half_open_probes: int = 3,
        backoff_factor: float = 2.0,
        cooldown_cap_s: float = 300.0,
        probe_jitter_s: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
        on_state_change: Callable[[str, CircuitState], None] | None = None,
    ) -> None:
        self._key = key
        self._store = store
        self._window: deque[bool] = deque(maxlen=window_size)  # True == error
        self._error_rate_threshold = error_rate_threshold
        self._min_calls = min_calls
        self._cooldown_s = cooldown_s
        self._half_open_probes = half_open_probes
        self._backoff_factor = backoff_factor
        self._cooldown_cap_s = cooldown_cap_s
        self._probe_jitter_s = probe_jitter_s
        self._clock = clock
        self._rng = rng or random.Random()
        self._on_state_change = on_state_change

        self._snap = store.load(key) or CircuitSnapshot()
        self._probes_in_flight = 0
        self._probe_successes = 0

    # ------------------------------------------------------------------ api

    @property
    def state(self) -> CircuitState:
        self._maybe_half_open()
        return self._snap.state

    def try_acquire(self) -> None:
        """Ask permission to call ML. Raises CircuitOpenError when skipped."""
        self._maybe_half_open()
        if self._snap.state is CircuitState.CLOSED:
            return
        if self._snap.state is CircuitState.HALF_OPEN:
            # limited number of concurrent probes; everything else -> fallback
            if self._probes_in_flight < self._half_open_probes:
                self._probes_in_flight += 1
                return
            raise CircuitOpenError(f"{self._key}: half-open, probe slots busy")
        raise CircuitOpenError(f"{self._key}: circuit open")

    def release(self) -> None:
        """Give back an acquired slot without recording an outcome.

        Used when the ML call was never made (e.g. bulkhead full) — neither
        success nor failure evidence, but a half-open probe slot must not leak.
        """
        if self._snap.state is CircuitState.HALF_OPEN:
            self._probes_in_flight = max(0, self._probes_in_flight - 1)

    def on_success(self) -> None:
        if self._snap.state is CircuitState.HALF_OPEN:
            self._probes_in_flight = max(0, self._probes_in_flight - 1)
            self._probe_successes += 1
            if self._probe_successes >= self._half_open_probes:
                # smooth recovery: only N consecutive successes close the circuit
                self._transition(CircuitState.CLOSED)
                self._snap.consecutive_opens = 0
                self._window.clear()
                self._save()
            return
        self._window.append(False)

    def on_failure(self) -> None:
        if self._snap.state is CircuitState.HALF_OPEN:
            self._probes_in_flight = max(0, self._probes_in_flight - 1)
            # hysteresis: any probe failure re-opens with a longer cooldown
            self._open()
            return
        self._window.append(True)
        if self._snap.state is CircuitState.CLOSED and self._should_trip():
            self._open()

    # ------------------------------------------------------------- internals

    def _should_trip(self) -> bool:
        n = len(self._window)
        if n < self._min_calls:
            return False
        errors = sum(self._window)
        return errors / n >= self._error_rate_threshold

    def _current_cooldown(self) -> float:
        # exponential backoff over consecutive OPEN entries, capped
        exponent = max(0, self._snap.consecutive_opens - 1)
        return min(self._cooldown_cap_s, self._cooldown_s * (self._backoff_factor**exponent))

    def _open(self) -> None:
        now = self._clock()
        # consecutive_opens is reset only by a successful close, so repeated
        # probe failures keep growing the cooldown (anti-flapping).
        self._snap.consecutive_opens += 1
        self._snap.opened_at = now
        # jitter de-synchronizes probe salvos from multiple instances
        jitter = self._rng.uniform(0, self._probe_jitter_s)
        self._snap.cooldown_until = now + self._current_cooldown() + jitter
        self._probes_in_flight = 0
        self._probe_successes = 0
        self._transition(CircuitState.OPEN)
        self._save()

    def _maybe_half_open(self) -> None:
        if (
            self._snap.state is CircuitState.OPEN
            and self._clock() >= self._snap.cooldown_until
        ):
            self._probes_in_flight = 0
            self._probe_successes = 0
            self._transition(CircuitState.HALF_OPEN)
            self._save()

    def _transition(self, new_state: CircuitState) -> None:
        if new_state is self._snap.state:
            return
        self._snap.state = new_state
        if self._on_state_change is not None:
            self._on_state_change(self._key, new_state)

    def _save(self) -> None:
        self._store.save(self._key, self._snap)
