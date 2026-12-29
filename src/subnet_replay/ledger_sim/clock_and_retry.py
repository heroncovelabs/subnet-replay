"""Injectable clocks, exponential retry backoff, and lease expiry checks.

Pure standard library. ``ManualClock`` gives tests full control over time;
``SystemClock`` reads wall-clock time. Retry jitter is derived from SHA-256 of
the caller's seed so the same inputs always yield the same delay.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass

__all__ = [
    "ManualClock",
    "SystemClock",
    "RetryPolicy",
    "next_retry_delay_s",
    "is_lease_expired",
]


def _require_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


class ManualClock:
    """Deterministic clock that only moves when ``advance`` is called."""

    def __init__(self, start_s: float = 1_700_000_000.0) -> None:
        self._now_s = _require_finite("start_s", start_s)

    def now(self) -> float:
        return self._now_s

    def advance(self, seconds: float) -> float:
        """Move the clock forward by ``seconds`` and return the new time."""
        seconds = _require_finite("seconds", seconds)
        if seconds < 0:
            raise ValueError(f"cannot advance clock by a negative amount: {seconds!r}")
        self._now_s += seconds
        return self._now_s


class SystemClock:
    """Wall-clock time in seconds since the Unix epoch."""

    def now(self) -> float:
        return time.time()


@dataclass(frozen=True)
class RetryPolicy:
    base_delay_s: float = 5.0
    max_delay_s: float = 300.0
    multiplier: float = 2.0
    max_attempts: int = 5
    jitter_ratio: float = 0.0

    def __post_init__(self) -> None:
        base = _require_finite("base_delay_s", self.base_delay_s)
        cap = _require_finite("max_delay_s", self.max_delay_s)
        multiplier = _require_finite("multiplier", self.multiplier)
        jitter = _require_finite("jitter_ratio", self.jitter_ratio)
        if base < 0:
            raise ValueError(f"base_delay_s must be >= 0, got {base!r}")
        if cap < base:
            raise ValueError(f"max_delay_s must be >= base_delay_s, got {cap!r}")
        if multiplier < 1:
            raise ValueError(f"multiplier must be >= 1, got {multiplier!r}")
        if not 0 <= jitter <= 1:
            raise ValueError(f"jitter_ratio must be in [0, 1], got {jitter!r}")
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int):
            raise TypeError("max_attempts must be an int")
        if self.max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {self.max_attempts!r}")


def _unit_interval(seed: str, attempt: int) -> float:
    """Map ``(seed, attempt)`` to a deterministic value in ``[0, 1)``."""
    digest = hashlib.sha256(f"{seed}:{attempt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def next_retry_delay_s(attempt: int, policy: RetryPolicy, *, seed: str = "") -> float:
    """Delay before retry number ``attempt`` (1-based).

    The delay is ``base_delay_s * multiplier ** (attempt - 1)`` capped at
    ``max_delay_s``. With ``jitter_ratio > 0`` the capped delay is scaled by a
    factor in ``[1 - jitter_ratio, 1 + jitter_ratio)`` derived from SHA-256 of
    ``seed`` and ``attempt``, then clamped back to ``max_delay_s``.
    """
    if isinstance(attempt, bool) or not isinstance(attempt, int):
        raise TypeError("attempt must be an int")
    if not 1 <= attempt <= policy.max_attempts:
        raise ValueError(
            f"attempt must be in [1, {policy.max_attempts}], got {attempt!r}"
        )
    if not isinstance(seed, str):
        raise TypeError("seed must be a str")

    try:
        raw = policy.base_delay_s * policy.multiplier ** (attempt - 1)
    except OverflowError:
        raw = math.inf
    delay = min(raw, policy.max_delay_s)

    if policy.jitter_ratio > 0:
        factor = 1 + policy.jitter_ratio * (2 * _unit_interval(seed, attempt) - 1)
        delay = min(delay * factor, policy.max_delay_s)
    return float(delay)


def is_lease_expired(expires_at_s: float | None, now_s: float) -> bool:
    """True iff the lease has an expiry and ``now_s`` has reached it."""
    return expires_at_s is not None and now_s >= expires_at_s
