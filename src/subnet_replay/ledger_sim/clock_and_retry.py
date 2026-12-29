"""Deterministic manual/system clocks, exponential backoff retry policy, and lease checks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time


class ManualClock:
    """Deterministic controllable clock for tests and offline replay."""

    def __init__(self, start_s: float = 1_700_000_000.0) -> None:
        if isinstance(start_s, bool) or not isinstance(start_s, (int, float)):
            raise TypeError("start_s must be numeric")
        if not math.isfinite(start_s):
            raise ValueError("start_s must be finite")
        self._now_s = float(start_s)

    def now(self) -> float:
        """Return the current simulated Unix timestamp in seconds."""
        return self._now_s

    def advance(self, seconds: float) -> float:
        """Advance the clock forward by a non-negative duration in seconds."""
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise TypeError("seconds must be numeric")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("seconds must be a finite non-negative number")
        self._now_s += float(seconds)
        return self._now_s


class SystemClock:
    """Wall-clock time source backed by time.time()."""

    def now(self) -> float:
        """Return the current system Unix timestamp in seconds."""
        return time.time()


@dataclass(frozen=True)
class RetryPolicy:
    """Configuration for bounded exponential backoff with optional deterministic jitter."""

    base_delay_s: float = 5.0
    max_delay_s: float = 300.0
    multiplier: float = 2.0
    max_attempts: int = 5
    jitter_ratio: float = 0.0

    def __post_init__(self) -> None:
        if self.base_delay_s < 0 or not math.isfinite(self.base_delay_s):
            raise ValueError("base_delay_s must be finite and non-negative")
        if self.max_delay_s < 0 or not math.isfinite(self.max_delay_s):
            raise ValueError("max_delay_s must be finite and non-negative")
        if self.multiplier < 1.0 or not math.isfinite(self.multiplier):
            raise ValueError("multiplier must be finite and >= 1.0")
        if isinstance(self.max_attempts, bool) or self.max_attempts < 1:
            raise ValueError("max_attempts must be an integer >= 1")
        if (
            not math.isfinite(self.jitter_ratio)
            or self.jitter_ratio < 0.0
            or self.jitter_ratio > 1.0
        ):
            raise ValueError("jitter_ratio must be within [0.0, 1.0]")


def next_retry_delay_s(
    attempt: int,
    policy: RetryPolicy,
    *,
    seed: str = "",
) -> float:
    """Compute the backoff delay in seconds for a 1-indexed retry attempt."""
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError("attempt must be an integer >= 1")

    raw = min(
        policy.max_delay_s,
        policy.base_delay_s * (policy.multiplier ** (attempt - 1)),
    )
    if policy.jitter_ratio == 0.0:
        return float(raw)

    digest = hashlib.sha256(f"{seed}:{attempt}".encode("utf-8")).digest()
    unit_int = int.from_bytes(digest[:8], "big")
    signed_unit = (unit_int / ((1 << 64) - 1)) * 2.0 - 1.0
    jittered = raw * (1.0 + signed_unit * policy.jitter_ratio)
    return float(min(policy.max_delay_s, max(0.0, jittered)))


def is_lease_expired(expires_at_s: float | None, now_s: float) -> bool:
    """Return True if a lease deadline is set and now_s has reached or passed it."""
    if expires_at_s is None:
        return False
    return float(now_s) >= float(expires_at_s)
