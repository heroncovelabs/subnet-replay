"""Histogram of settlement lag built from event timestamps (pure Python standard library).

Each event is a mapping or an object exposing the same attributes:

``submitted_at``
    Unix epoch seconds at which the event was submitted (finite, non-negative
    ``int``/``float``; ``bool`` rejected).
``settled_at`` (optional)
    Unix epoch seconds at which the event settled, in the same form.  A
    missing or ``None`` value marks an event that never settled: it is counted
    in ``unsettled_count`` and contributes no lag.  It must not precede
    ``submitted_at``.

The settlement lag of an event is ``settled_at - submitted_at`` seconds.  A lag
falls in bucket ``floor(lag / bucketSeconds)``, covering the half-open range
``[index * bucketSeconds, (index + 1) * bucketSeconds)``.  Buckets are reported
contiguously from zero up to the highest occupied bucket, empty ones included.
Percentiles are nearest-rank (the value at 1-based rank ``ceil(p / 100 * n)`` of
the sorted lags), so every reported value is an observed lag and the histogram
depends only on the set of events, never on their order.

``buildSettlementLagHistogram(events, bucketSeconds)`` returns a
:class:`SettlementLagHistogram`; it raises :class:`TypeError` when ``events`` is
not an iterable of mappings or objects and :class:`ValueError` for a malformed
event or a non-positive ``bucketSeconds``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "LAG_PERCENTILES",
    "LagBucket",
    "SettlementLagHistogram",
    "buildSettlementLagHistogram",
]

#: Percentiles reported over the settled events' lags.
LAG_PERCENTILES = (50, 90, 99)

_MISSING = object()


@dataclass(frozen=True)
class LagBucket:
    """Count of lags in the half-open range ``[lower_s, upper_s)``."""

    lower_s: float
    upper_s: float
    count: int

    def to_dict(self) -> dict[str, Any]:
        """The bucket as a plain dict with a fixed key order."""
        return {"lower_s": self.lower_s, "upper_s": self.upper_s, "count": self.count}


@dataclass(frozen=True)
class SettlementLagHistogram:
    """Deterministic settlement-lag histogram of settled events.

    Lag statistics are in seconds and ``None`` when no event settled.
    """

    bucket_seconds: float
    buckets: tuple[LagBucket, ...]
    settled_count: int
    unsettled_count: int
    p50_s: float | None
    p90_s: float | None
    p99_s: float | None
    max_s: float | None

    @property
    def event_count(self) -> int:
        """Number of events analysed, settled or not."""
        return self.settled_count + self.unsettled_count

    def to_dict(self) -> dict[str, Any]:
        """The histogram as a plain dict with a fixed key order."""
        return {
            "bucket_seconds": self.bucket_seconds,
            "event_count": self.event_count,
            "settled_count": self.settled_count,
            "unsettled_count": self.unsettled_count,
            "buckets": [bucket.to_dict() for bucket in self.buckets],
            "p50_s": self.p50_s,
            "p90_s": self.p90_s,
            "p99_s": self.p99_s,
            "max_s": self.max_s,
        }


def buildSettlementLagHistogram(events: Iterable[Any], bucketSeconds: Any) -> SettlementLagHistogram:
    """Bucket settlement lags of ``events`` into ``bucketSeconds``-wide bins."""
    width = _bucket_width(bucketSeconds)
    if events is None or isinstance(events, (str, bytes, Mapping)):
        raise TypeError(
            f"events must be an iterable of mappings or objects, got {type(events).__name__}"
        )
    try:
        iterator = iter(events)
    except TypeError:
        raise TypeError(
            f"events must be an iterable of mappings or objects, got {type(events).__name__}"
        ) from None

    lags: list[float] = []
    unsettled = 0
    for index, event in enumerate(iterator):
        lag = _lag(event, index)
        if lag is None:
            unsettled += 1
        else:
            lags.append(lag)

    lags.sort()
    p50, p90, p99 = (_nearest_rank(lags, p) for p in LAG_PERCENTILES)
    return SettlementLagHistogram(
        bucket_seconds=width,
        buckets=_buckets(lags, width),
        settled_count=len(lags),
        unsettled_count=unsettled,
        p50_s=p50,
        p90_s=p90,
        p99_s=p99,
        max_s=lags[-1] if lags else None,
    )


def _bucket_width(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"bucketSeconds must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"bucketSeconds must be finite and positive, got {value!r}")
    return float(value)


def _buckets(ordered: list[float], width: float) -> tuple[LagBucket, ...]:
    if not ordered:
        return ()
    counts = [0] * (int(ordered[-1] // width) + 1)
    for lag in ordered:
        counts[int(lag // width)] += 1
    return tuple(
        LagBucket(lower_s=index * width, upper_s=(index + 1) * width, count=count)
        for index, count in enumerate(counts)
    )


def _nearest_rank(ordered: list[float], percentile: int) -> float | None:
    if not ordered:
        return None
    # Integer arithmetic gives the exact 1-based rank ceil(percentile / 100 * n).
    rank = -(-percentile * len(ordered) // 100)
    return ordered[rank - 1]


def _lag(event: Any, index: int) -> float | None:
    label = f"event {index}"
    submitted = _field(event, "submitted_at", label)
    if submitted is _MISSING:
        raise ValueError(f"{label}: missing required field 'submitted_at'")
    submitted_at = _epoch_seconds(submitted, "submitted_at", label)
    settled = _field(event, "settled_at", label)
    if settled is _MISSING or settled is None:
        return None
    settled_at = _epoch_seconds(settled, "settled_at", label)
    if settled_at < submitted_at:
        raise ValueError(f"{label}: settled_at precedes submitted_at")
    return float(settled_at - submitted_at)


def _field(event: Any, name: str, label: str) -> Any:
    if isinstance(event, Mapping):
        return event.get(name, _MISSING)
    if event is None or isinstance(event, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(event).__name__}")
    return getattr(event, name, _MISSING)


def _epoch_seconds(value: Any, name: str, label: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: {name} must be epoch seconds, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label}: {name} must be finite and non-negative, got {value!r}")
    return value
