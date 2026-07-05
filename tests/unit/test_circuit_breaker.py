import pytest

from app.resilience.circuit_breaker import CircuitBreaker, CircuitOpenError
from app.resilience.state_store import CircuitState, InMemoryStateStore


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_breaker(clock: FakeClock, **overrides) -> CircuitBreaker:
    params = dict(
        window_size=10,
        error_rate_threshold=0.5,
        min_calls=4,
        cooldown_s=30.0,
        half_open_probes=3,
        backoff_factor=2.0,
        cooldown_cap_s=300.0,
        probe_jitter_s=0.0,
        clock=clock,
    )
    params.update(overrides)
    return CircuitBreaker("hotels", InMemoryStateStore(), **params)


def trip(breaker: CircuitBreaker, failures: int = 4) -> None:
    for _ in range(failures):
        breaker.try_acquire()
        breaker.on_failure()


class TestClosedState:
    def test_successes_keep_closed(self):
        cb = make_breaker(FakeClock())
        for _ in range(20):
            cb.try_acquire()
            cb.on_success()
        assert cb.state is CircuitState.CLOSED

    def test_no_trip_below_min_calls(self):
        cb = make_breaker(FakeClock())
        for _ in range(3):  # min_calls=4
            cb.try_acquire()
            cb.on_failure()
        assert cb.state is CircuitState.CLOSED

    def test_trips_on_error_rate(self):
        cb = make_breaker(FakeClock())
        trip(cb)
        assert cb.state is CircuitState.OPEN

    def test_mixed_below_threshold_stays_closed(self):
        cb = make_breaker(FakeClock())
        for i in range(10):  # failures at 2,5,8: error rate never reaches 50%
            cb.try_acquire()
            cb.on_failure() if i in (2, 5, 8) else cb.on_success()
        assert cb.state is CircuitState.CLOSED


class TestOpenState:
    def test_open_rejects_instantly(self):
        cb = make_breaker(FakeClock())
        trip(cb)
        with pytest.raises(CircuitOpenError):
            cb.try_acquire()

    def test_half_open_after_cooldown(self):
        clock = FakeClock()
        cb = make_breaker(clock)
        trip(cb)
        clock.advance(30.1)
        assert cb.state is CircuitState.HALF_OPEN


class TestHalfOpen:
    def test_n_consecutive_successes_close(self):
        clock = FakeClock()
        cb = make_breaker(clock)
        trip(cb)
        clock.advance(30.1)
        for _ in range(3):
            cb.try_acquire()
            cb.on_success()
        assert cb.state is CircuitState.CLOSED

    def test_probe_failure_reopens_with_backoff(self):
        clock = FakeClock()
        cb = make_breaker(clock)
        trip(cb)  # open #1, cooldown 30
        clock.advance(30.1)
        cb.try_acquire()
        cb.on_failure()  # probe fails -> open #2, cooldown 60
        assert cb.state is CircuitState.OPEN
        clock.advance(30.1)
        assert cb.state is CircuitState.OPEN  # hysteresis: 30s is not enough now
        clock.advance(30.0)
        assert cb.state is CircuitState.HALF_OPEN

    def test_backoff_capped(self):
        clock = FakeClock()
        cb = make_breaker(clock, cooldown_s=100.0, cooldown_cap_s=150.0)
        trip(cb)
        for _ in range(5):  # keep failing probes; cooldown must cap at 150
            clock.advance(151.0)
            assert cb.state is CircuitState.HALF_OPEN
            cb.try_acquire()
            cb.on_failure()
        clock.advance(151.0)
        assert cb.state is CircuitState.HALF_OPEN

    def test_probe_slots_limited(self):
        clock = FakeClock()
        cb = make_breaker(clock)
        trip(cb)
        clock.advance(30.1)
        for _ in range(3):
            cb.try_acquire()  # occupy all probe slots without resolving
        with pytest.raises(CircuitOpenError):
            cb.try_acquire()

    def test_release_returns_probe_slot(self):
        clock = FakeClock()
        cb = make_breaker(clock, half_open_probes=1)
        trip(cb)
        clock.advance(30.1)
        cb.try_acquire()
        cb.release()  # e.g. bulkhead was full — no outcome recorded
        cb.try_acquire()  # slot is free again
        assert cb.state is CircuitState.HALF_OPEN

    def test_flapping_ml_does_not_oscillate_serving(self):
        """Anti-flapping: alternating ok/fail probes must keep the circuit
        OPEN/HALF_OPEN (fallback serving), never fully CLOSED."""
        clock = FakeClock()
        cb = make_breaker(clock)
        trip(cb)
        states = []
        cooldown = 30.1
        for _ in range(6):
            clock.advance(cooldown * 32)  # always past any backoff
            cb.try_acquire()
            cb.on_success()  # 1 success…
            cb.try_acquire()
            cb.on_failure()  # …then a failure (flap): reopen
            states.append(cb.state)
        assert all(s is CircuitState.OPEN for s in states)

    def test_full_recovery_resets_backoff(self):
        clock = FakeClock()
        cb = make_breaker(clock)
        trip(cb)
        clock.advance(30.1)
        for _ in range(3):
            cb.try_acquire()
            cb.on_success()
        assert cb.state is CircuitState.CLOSED
        trip(cb)  # new incident: cooldown must be base 30s again, not backed off
        clock.advance(30.1)
        assert cb.state is CircuitState.HALF_OPEN
