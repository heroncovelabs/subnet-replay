"""Accepted-delivery throughput trendline per repo tier (pure stdlib).

Each input record is a mapping (or object) with:

``timestamp``
    Finite, non-negative epoch seconds (``int`` or ``float``, not ``bool``).
``tier``
    ``"public repo"`` or ``"private repo"``.
``accepted``
    Optional non-negative ``int`` count of Graded accepted deliveries
    (default ``1``).

Records are bucketed by hour or day (UTC epoch aligned) and counted per tier.
Empty buckets between the first and last bucket count as zero.  A *sustained
drop* is a run of at least ``min_run`` consecutive buckets whose throughput is
at most ``(1 - drop_fraction)`` times the mean of the ``baseline_window``
buckets preceding the run.  Only public fields are read; other keys are
ignored.  Output is deterministic.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "TIER_PUBLIC",
    "TIER_PRIVATE",
    "TIERS",
    "HOURLY",
    "DAILY",
    "BucketPoint",
    "SustainedDrop",
    "TierTrendline",
    "compute_throughput_trendline",
]

TIER_PUBLIC = "public repo"
TIER_PRIVATE = "private repo"
TIERS = (TIER_PUBLIC, TIER_PRIVATE)

HOURLY = "hourly"
DAILY = "daily"
_BUCKET_SECONDS = {HOURLY: 3600, DAILY: 86400}

_MISSING = object()


@dataclass(frozen=True)
class BucketPoint:
    """Accepted deliveries in one bucket."""

    bucket_start: int
    accepted: int


@dataclass(frozen=True)
class SustainedDrop:
    """A sustained drop run; ``start``/``end`` are bucket start times."""

    start: int
    end: int
    length: int
    baseline: float
    mean_accepted: float


@dataclass(frozen=True)
class TierTrendline:
    """Series, slope and sustained drops for one tier."""

    tier: str
    granularity: str
    points: tuple[BucketPoint, ...]
    slope: float | None
    drops: tuple[SustainedDrop, ...]


def compute_throughput_trendline(
    records: Iterable[Any],
    *,
    granularity: str = HOURLY,
    baseline_window: int = 3,
    drop_fraction: float = 0.5,
    min_run: int = 2,
) -> dict[str, TierTrendline]:
    """Return a :class:`TierTrendline` for each tier, keyed by tier name.

    ``slope`` is the least-squares slope in accepted deliveries per bucket
    (``None`` with fewer than two buckets).  Raises :class:`TypeError` or
    :class:`ValueError` for malformed records or parameters.
    """
    if granularity not in _BUCKET_SECONDS:
        raise ValueError(f"granularity must be one of {sorted(_BUCKET_SECONDS)}, got {granularity!r}")
    _int_param("baseline_window", baseline_window)
    _int_param("min_run", min_run)
    if isinstance(drop_fraction, bool) or not isinstance(drop_fraction, (int, float)):
        raise TypeError(f"drop_fraction must be a number, got {type(drop_fraction).__name__}")
    if not (math.isfinite(drop_fraction) and 0 < drop_fraction <= 1):
        raise ValueError(f"drop_fraction must be in (0, 1], got {drop_fraction!r}")
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"records must be an iterable of records, got {type(records).__name__}")
    try:
        items = list(records)
    except TypeError:
        raise TypeError(f"records must be an iterable of records, got {type(records).__name__}") from None

    size = _BUCKET_SECONDS[granularity]
    counts: dict[str, dict[int, int]] = {tier: {} for tier in TIERS}
    for index, item in enumerate(items):
        timestamp, tier, accepted = _record(item, index)
        bucket = int(timestamp // size) * size
        counts[tier][bucket] = counts[tier].get(bucket, 0) + accepted

    lo = min((min(c) for c in counts.values() if c), default=None)
    hi = max((max(c) for c in counts.values() if c), default=None)
    result: dict[str, TierTrendline] = {}
    for tier in TIERS:
        points: tuple[BucketPoint, ...] = ()
        if lo is not None and hi is not None:
            points = tuple(BucketPoint(b, counts[tier].get(b, 0)) for b in range(lo, hi + 1, size))
        values = [p.accepted for p in points]
        result[tier] = TierTrendline(
            tier=tier,
            granularity=granularity,
            points=points,
            slope=_slope(values),
            drops=tuple(_drops(points, size, baseline_window, drop_fraction, min_run)),
        )
    return result


def _int_param(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value!r}")


def _record(item: Any, index: int) -> tuple[float, str, int]:
    if isinstance(item, Mapping):
        getter = item.get
    else:
        getter = lambda name, default: getattr(item, name, default)  # noqa: E731
    where = f"record {index}"
    timestamp = getter("timestamp", _MISSING)
    tier = getter("tier", _MISSING)
    accepted = getter("accepted", 1)
    if timestamp is _MISSING or tier is _MISSING:
        raise ValueError(f"{where}: missing required field 'timestamp' or 'tier'")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise TypeError(f"{where}: timestamp must be a number, got {type(timestamp).__name__}")
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError(f"{where}: timestamp must be finite and non-negative, got {timestamp!r}")
    if tier not in TIERS:
        raise ValueError(f"{where}: tier must be one of {list(TIERS)}, got {tier!r}")
    if isinstance(accepted, bool) or not isinstance(accepted, int):
        raise TypeError(f"{where}: accepted must be an int, got {type(accepted).__name__}")
    if accepted < 0:
        raise ValueError(f"{where}: accepted must be non-negative, got {accepted!r}")
    return timestamp, tier, accepted


def _slope(values: list[int]) -> float | None:
    n = len(values)
    if n < 2:
        return None
    mean_x = (n - 1) / 2
    mean_y = sum(values) / n
    sxx = sum((x - mean_x) ** 2 for x in range(n))
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(values))
    return sxy / sxx


def _drops(
    points: tuple[BucketPoint, ...], size: int, window: int, fraction: float, min_run: int
) -> list[SustainedDrop]:
    values = [p.accepted for p in points]
    found: list[SustainedDrop] = []
    i = window
    while i < len(values):
        baseline = sum(values[i - window : i]) / window
        limit = baseline * (1 - fraction)
        if baseline > 0 and values[i] <= limit:
            j = i
            while j < len(values) and values[j] <= limit:
                j += 1
            if j - i >= min_run:
                run = values[i:j]
                found.append(
                    SustainedDrop(
                        start=points[i].bucket_start,
                        end=points[j - 1].bucket_start,
                        length=j - i,
                        baseline=baseline,
                        mean_accepted=sum(run) / len(run),
                    )
                )
            i = j
        else:
            i += 1
    return found
