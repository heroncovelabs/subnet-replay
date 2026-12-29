import math
import time

import pytest

from subnet_replay.ledger_sim.clock_and_retry import (
    ManualClock,
    RetryPolicy,
    SystemClock,
    is_lease_expired,
    next_retry_delay_s,
)


def test_manual_clock_defaults_and_advances_monotonically():
    clock = ManualClock()
    assert clock.now() == 1_700_000_000.0
    assert clock.advance(1.5) == 1_700_000_001.5
    assert clock.advance(0) == 1_700_000_001.5
    assert clock.now() == 1_700_000_001.5


def test_manual_clock_custom_start():
    assert ManualClock(start_s=10.0).now() == 10.0


@pytest.mark.parametrize("bad", [-0.001, -1, math.nan, math.inf, -math.inf])
def test_manual_clock_rejects_bad_advance(bad):
    clock = ManualClock(start_s=100.0)
    with pytest.raises(ValueError):
        clock.advance(bad)
    assert clock.now() == 100.0


@pytest.mark.parametrize("bad", ["1", None, True])
def test_manual_clock_rejects_non_numeric_advance(bad):
    with pytest.raises(TypeError):
        ManualClock().advance(bad)


def test_system_clock_tracks_wall_time():
    before = time.time()
    now = SystemClock().now()
    assert before <= now <= time.time()


def test_retry_policy_defaults_and_frozen():
    policy = RetryPolicy()
    assert (policy.base_delay_s, policy.max_delay_s, policy.multiplier) == (5.0, 300.0, 2.0)
    assert (policy.max_attempts, policy.jitter_ratio) == (5, 0.0)
    with pytest.raises(AttributeError):
        policy.base_delay_s = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_delay_s": -1.0},
        {"base_delay_s": math.nan},
        {"max_delay_s": 1.0},
        {"max_delay_s": math.inf},
        {"multiplier": 0.5},
        {"max_attempts": 0},
        {"jitter_ratio": -0.1},
        {"jitter_ratio": 1.5},
    ],
)
def test_retry_policy_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)


def test_retry_policy_rejects_non_int_max_attempts():
    with pytest.raises(TypeError):
        RetryPolicy(max_attempts=2.0)  # type: ignore[arg-type]


def test_delay_grows_exponentially_and_caps():
    policy = RetryPolicy(base_delay_s=5.0, max_delay_s=60.0, multiplier=2.0, max_attempts=6)
    delays = [next_retry_delay_s(n, policy) for n in range(1, 7)]
    assert delays == [5.0, 10.0, 20.0, 40.0, 60.0, 60.0]


@pytest.mark.parametrize("bad", [0, -1, 6])
def test_delay_rejects_attempt_out_of_range(bad):
    with pytest.raises(ValueError):
        next_retry_delay_s(bad, RetryPolicy())


@pytest.mark.parametrize("bad", [1.0, True, "1"])
def test_delay_rejects_non_int_attempt(bad):
    with pytest.raises(TypeError):
        next_retry_delay_s(bad, RetryPolicy())


def test_jitter_is_deterministic_and_bounded():
    policy = RetryPolicy(base_delay_s=10.0, max_delay_s=1000.0, jitter_ratio=0.25)
    for attempt in range(1, 6):
        nominal = 10.0 * 2 ** (attempt - 1)
        for seed in ("", "job-a", "job-b"):
            delay = next_retry_delay_s(attempt, policy, seed=seed)
            assert delay == next_retry_delay_s(attempt, policy, seed=seed)
            assert nominal * 0.75 <= delay <= nominal * 1.25


def test_jitter_varies_with_seed():
    policy = RetryPolicy(jitter_ratio=0.5)
    delays = {next_retry_delay_s(2, policy, seed=f"s{i}") for i in range(10)}
    assert len(delays) > 1


def test_jitter_never_exceeds_cap():
    policy = RetryPolicy(base_delay_s=5.0, max_delay_s=20.0, jitter_ratio=1.0)
    for i in range(50):
        assert 0.0 <= next_retry_delay_s(5, policy, seed=str(i)) <= 20.0


def test_lease_expiry_invariant():
    assert is_lease_expired(None, 1e12) is False
    assert is_lease_expired(100.0, 99.999) is False
    assert is_lease_expired(100.0, 100.0) is True
    assert is_lease_expired(100.0, 100.001) is True
