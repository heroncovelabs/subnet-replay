import math

import pytest

from subnet_replay.ledger_sim.clock_and_retry import (
    ManualClock,
    RetryPolicy,
    SystemClock,
    is_lease_expired,
    next_retry_delay_s,
)


def test_manual_clock_default_start():
    assert ManualClock().now() == 1_700_000_000.0


def test_manual_clock_advances_monotonically():
    clock = ManualClock(start_s=100.0)
    assert clock.advance(1.5) == 101.5
    assert clock.now() == 101.5
    assert clock.advance(0) == 101.5
    assert clock.advance(10) == 111.5
    assert clock.now() == 111.5


@pytest.mark.parametrize("bad", [-0.001, -1, -math.inf, math.nan, math.inf])
def test_manual_clock_rejects_negative_or_non_finite_advance(bad):
    clock = ManualClock(start_s=100.0)
    with pytest.raises(ValueError):
        clock.advance(bad)
    assert clock.now() == 100.0


@pytest.mark.parametrize("bad", ["1", None, True])
def test_manual_clock_rejects_non_numeric_advance(bad):
    with pytest.raises(TypeError):
        ManualClock().advance(bad)


def test_manual_clock_rejects_non_finite_start():
    with pytest.raises(ValueError):
        ManualClock(start_s=math.nan)


def test_system_clock_tracks_wall_time():
    import time

    before = time.time()
    now = SystemClock().now()
    after = time.time()
    assert before <= now <= after


def test_retry_policy_defaults_and_frozen():
    policy = RetryPolicy()
    assert (policy.base_delay_s, policy.max_delay_s, policy.multiplier) == (5.0, 300.0, 2.0)
    assert (policy.max_attempts, policy.jitter_ratio) == (5, 0.0)
    with pytest.raises(AttributeError):
        policy.base_delay_s = 1.0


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


@pytest.mark.parametrize("kwargs", [{"max_attempts": 2.0}, {"max_attempts": True}])
def test_retry_policy_rejects_non_int_attempts(kwargs):
    with pytest.raises(TypeError):
        RetryPolicy(**kwargs)


def test_delay_grows_exponentially():
    policy = RetryPolicy(base_delay_s=5.0, multiplier=2.0, max_delay_s=1000.0)
    delays = [next_retry_delay_s(n, policy) for n in range(1, 6)]
    assert delays == [5.0, 10.0, 20.0, 40.0, 80.0]


def test_delay_caps_at_max():
    policy = RetryPolicy(base_delay_s=5.0, max_delay_s=30.0, max_attempts=10)
    delays = [next_retry_delay_s(n, policy) for n in range(1, 11)]
    assert delays == [5.0, 10.0, 20.0] + [30.0] * 7


def test_delay_cap_handles_huge_attempt_counts():
    policy = RetryPolicy(max_attempts=100_000)
    assert next_retry_delay_s(100_000, policy) == 300.0


@pytest.mark.parametrize("attempt", [0, -1, 6])
def test_delay_rejects_attempt_out_of_range(attempt):
    with pytest.raises(ValueError):
        next_retry_delay_s(attempt, RetryPolicy())


@pytest.mark.parametrize("attempt", [1.0, True, "1"])
def test_delay_rejects_non_int_attempt(attempt):
    with pytest.raises(TypeError):
        next_retry_delay_s(attempt, RetryPolicy())


@pytest.mark.parametrize("seed", [None, 7, b"lease"])
def test_delay_rejects_non_str_seed(seed):
    with pytest.raises(TypeError):
        next_retry_delay_s(1, RetryPolicy(), seed=seed)


def test_no_jitter_ignores_seed():
    policy = RetryPolicy()
    assert next_retry_delay_s(3, policy, seed="a") == next_retry_delay_s(3, policy, seed="b")


def test_jitter_is_deterministic_per_seed():
    policy = RetryPolicy(jitter_ratio=0.5)
    first = next_retry_delay_s(2, policy, seed="lease-7")
    assert first == next_retry_delay_s(2, policy, seed="lease-7")
    others = {next_retry_delay_s(2, policy, seed=f"lease-{i}") for i in range(20)}
    assert len(others) > 1


def test_jitter_is_bounded():
    policy = RetryPolicy(base_delay_s=10.0, max_delay_s=1000.0, jitter_ratio=0.25)
    for attempt in range(1, 6):
        nominal = 10.0 * 2 ** (attempt - 1)
        for i in range(200):
            delay = next_retry_delay_s(attempt, policy, seed=f"s{i}")
            assert nominal * 0.75 <= delay <= nominal * 1.25


def test_jitter_never_exceeds_max_delay():
    policy = RetryPolicy(base_delay_s=5.0, max_delay_s=20.0, jitter_ratio=1.0)
    for i in range(200):
        delay = next_retry_delay_s(5, policy, seed=str(i))
        assert 0.0 <= delay <= 20.0


def test_lease_without_expiry_never_expires():
    assert is_lease_expired(None, 1e18) is False


def test_lease_expiry_boundary():
    assert is_lease_expired(100.0, 99.999) is False
    assert is_lease_expired(100.0, 100.0) is True
    assert is_lease_expired(100.0, 100.001) is True


def test_lease_expiry_with_manual_clock():
    clock = ManualClock(start_s=0.0)
    expires_at = clock.now() + 30.0
    assert not is_lease_expired(expires_at, clock.now())
    clock.advance(30.0)
    assert is_lease_expired(expires_at, clock.now())
