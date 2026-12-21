"""Rolling 24h and 7d Graded acceptance-rate calculator (pure stdlib).

Each event is a mapping (or :class:`GradedEvent`) with ``timestamp`` (finite,
non-negative Unix epoch seconds) and ``outcome``, one of ``accepted``,
``rejected``, ``inconclusive`` or ``no_delivery``. Outcomes are kept apart:

* ``accepted`` / ``rejected`` are decisive Graded verdicts.
* ``inconclusive`` means the Graded check could not decide.
* ``no_delivery`` means the public repo never received a delivery from the
  private repo side.

``acceptance_rate`` is accepted / (accepted + rejected), so inconclusive and
no-delivery outcomes never dilute it. ``delivery_rate`` is
(accepted + rejected + inconclusive) / total. A window covers
``(now - length, now]``; events later than ``now`` are ignored. Rates are
``None`` when their denominator is zero.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "OUTCOMES",
    "WINDOWS_S",
    "GradedEvent",
    "WindowStats",
    "compute_graded_acceptance_windows",
]

OUTCOMES = ("accepted", "rejected", "inconclusive", "no_delivery")
WINDOWS_S = {"24h": 86400, "7d": 604800}


@dataclass(frozen=True)
class GradedEvent:
    """One Graded outcome at a point in time."""

    timestamp: float
    outcome: str


@dataclass(frozen=True)
class WindowStats:
    """Outcome counts and rates for one rolling window."""

    name: str
    window_s: int
    accepted: int
    rejected: int
    inconclusive: int
    no_delivery: int

    @property
    def total(self) -> int:
        return self.accepted + self.rejected + self.inconclusive + self.no_delivery

    @property
    def decisive(self) -> int:
        return self.accepted + self.rejected

    @property
    def acceptance_rate(self) -> float | None:
        return self.accepted / self.decisive if self.decisive else None

    @property
    def delivery_rate(self) -> float | None:
        if not self.total:
            return None
        return (self.total - self.no_delivery) / self.total


def _check_time(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and non-negative, got {value!r}")
    return float(value)


def _parse(event: Any) -> GradedEvent:
    if isinstance(event, GradedEvent):
        ts, outcome = event.timestamp, event.outcome
    elif isinstance(event, Mapping):
        if "timestamp" not in event or "outcome" not in event:
            raise ValueError("event needs 'timestamp' and 'outcome'")
        ts, outcome = event["timestamp"], event["outcome"]
    else:
        raise ValueError(f"unsupported event: {event!r}")
    if not isinstance(outcome, str) or outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}, got {outcome!r}")
    return GradedEvent(_check_time(ts, "timestamp"), outcome)


def compute_graded_acceptance_windows(
    events: Iterable[Any], now: float
) -> dict[str, WindowStats]:
    """Return ``{"24h": ..., "7d": ...}`` stats relative to ``now``.

    Raises :class:`ValueError` for an invalid ``now`` or event and
    :class:`TypeError` when ``events`` is not an iterable collection.
    """
    now_s = _check_time(now, "now")
    if events is None or isinstance(events, (str, bytes, Mapping)):
        raise TypeError("events must be an iterable of events")
    parsed = [_parse(e) for e in events]
    result: dict[str, WindowStats] = {}
    for name, length in WINDOWS_S.items():
        counts = dict.fromkeys(OUTCOMES, 0)
        for ev in parsed:
            if now_s - length < ev.timestamp <= now_s:
                counts[ev.outcome] += 1
        result[name] = WindowStats(name=name, window_s=length, **counts)
    return result
