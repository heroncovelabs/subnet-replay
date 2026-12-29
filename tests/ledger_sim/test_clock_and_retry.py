"""Unit tests for clocks, retry backoff policy, and lease expiration (P8-05)."""

from __future__ import annotations

import time
import pytest

from subnet_replay.ledger_sim.clock_and_retry import (
    ManualClock,
    RetryPolicy,
    SystemClock,
    is_lease_expired,
    next_retry_delay_s,
)


def test_manual_and_system_clock() -> None:
    clock = ManualClock()
    assert clock.now() == 1_700_000_000.0
    assert clock.advance(0) == 1_700_000_000.0
    assert clock.advance(12.5) == 1_700_000_012.5
    assert clock.now() == 1_700_000_012.5

    with pytest.raises(ValueError):
        clock.advance(-0.001)
    with pytest.raises(TypeError):
        clock.advance(True)  # type: ignore[arg-type]

    sys_clock = SystemClock()
    t0 = time.time()
    ts = sys_clock.now()
    t1 = time.time()
    assert t0 <= ts <= t1


def test_retry_policy_backoff_and_deterministic_jitter() -> None:
    policy = RetryPolicy(
        base_delay_s=5.0,
        max_delay_s=30.0,
        multiplier=2.0,
        max_attempts=5,
        jitter_ratio=0.0,
    )
    assert next_retry_delay_s(1, policy) == 5.0
    assert next_retry_delay_s(2, policy) == 10.0
    assert next_retry_delay_s(3, policy) == 20.0
    assert next_retry_delay_s(4, policy) == 30.0
    assert next_retry_delay_s(5, policy) == 30.0

    with pytest.raises(ValueError):
        next_retry_delay_s(0, policy)

    jitter_policy = RetryPolicy(
        base_delay_s=10.0,
        max_delay_s=100.0,
        multiplier=2.0,
        max_attempts=5,
        jitter_ratio=0.25,
    )
    d1 = next_retry_delay_s(2, jitter_policy, seed="evt-1")
    d2 = next_retry_delay_s(2, jitter_policy, seed="evt-1")
    d3 = next_retry_delay_s(2, jitter_policy, seed="evt-2")
    assert d1 == d2
    assert 15.0 <= d1 <= 25.0
    assert d1 != d3


def test_is_lease_expired() -> None:
    assert is_lease_expired(None, 1_700_000_000.0) is False
    assert is_lease_expired(1000.0, 999.999) is False
    assert is_lease_expired(1000.0, 1000.0) is True
    assert is_lease_expired(1000.0, 1000.001) is True
