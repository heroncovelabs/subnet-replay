"""Rolling hourly Graded acceptance throughput and spend-rate tracker.

Pure Python stdlib.  Every Graded evaluation is recorded as a
:class:`GradedEvent` tagged with its tier (``"public repo"`` or
``"private repo"``), whether it was accepted, and the spend it incurred.

The rolling window is the half-open interval ``(now - 3600, now]`` in epoch
seconds.  :meth:`GradedThroughputTracker.snapshot` returns one
:class:`TierThroughput` per tier (always both tiers, in the order of
:data:`TIERS`).  Because the window is exactly one hour, the per-hour rates
equal the window totals.  Results depend only on the recorded events, never on
the order they were recorded.

Invalid input raises :class:`ValueError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

PUBLIC_REPO = "public repo"
PRIVATE_REPO = "private repo"
TIERS: tuple[str, ...] = (PUBLIC_REPO, PRIVATE_REPO)
WINDOW_SECONDS = 3600


@dataclass(frozen=True)
class GradedEvent:
    """One Graded evaluation outcome."""

    timestamp: float
    tier: str
    accepted: bool
    spend: float = 0.0


@dataclass(frozen=True)
class TierThroughput:
    """Rolling one-hour totals and rates for a single tier."""

    tier: str
    evaluated: int
    accepted: int
    accepted_per_hour: float
    spend_per_hour: float
    spend_per_accepted: float | None
    acceptance_rate: float | None


def _check_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return float(value)


def _validate(event: GradedEvent) -> GradedEvent:
    if not isinstance(event, GradedEvent):
        raise ValueError("event must be a GradedEvent")
    _check_number(event.timestamp, "timestamp")
    if event.tier not in TIERS:
        raise ValueError(f"tier must be one of {list(TIERS)}")
    if not isinstance(event.accepted, bool):
        raise ValueError("accepted must be a bool")
    _check_number(event.spend, "spend")
    return event


class GradedThroughputTracker:
    """Collects Graded events and reports rolling hourly throughput."""

    def __init__(self, events: Iterable[GradedEvent] = ()) -> None:
        self._events: list[GradedEvent] = []
        for event in events:
            self.record(event)

    def __len__(self) -> int:
        return len(self._events)

    def record(self, event: GradedEvent) -> None:
        """Validate and store one event."""
        self._events.append(_validate(event))

    def snapshot(self, now: float) -> tuple[TierThroughput, ...]:
        """Return per-tier rates over the hour ending at ``now`` (inclusive)."""
        end = _check_number(now, "now")
        start = end - WINDOW_SECONDS
        rows = []
        for tier in TIERS:
            in_window = [
                e for e in self._events if e.tier == tier and start < e.timestamp <= end
            ]
            accepted = sum(1 for e in in_window if e.accepted)
            spend = math.fsum(e.spend for e in in_window)
            rows.append(
                TierThroughput(
                    tier=tier,
                    evaluated=len(in_window),
                    accepted=accepted,
                    accepted_per_hour=float(accepted),
                    spend_per_hour=round(spend, 6),
                    spend_per_accepted=round(spend / accepted, 6) if accepted else None,
                    acceptance_rate=(
                        round(accepted / len(in_window), 6) if in_window else None
                    ),
                )
            )
        return tuple(rows)


def track_graded_throughput(
    events: Iterable[GradedEvent], now: float
) -> tuple[TierThroughput, ...]:
    """Convenience wrapper: build a tracker from ``events`` and snapshot it."""
    return GradedThroughputTracker(events).snapshot(now)
