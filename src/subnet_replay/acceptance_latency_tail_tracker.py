"""Tail acceptance latency per time bucket (pure Python standard library).

Each sample is a mapping or an object exposing the same attributes:

``timestamp``
    Unix epoch seconds at which the job was accepted (finite, non-negative
    ``int``/``float``; ``bool`` rejected).
``latency_ms``
    Finite, non-negative acceptance latency in milliseconds (``int``/``float``;
    ``bool`` rejected).

Any other sample keys are ignored and never reach the records or error
messages.

``options`` is a mapping with the keys:

``bucket_seconds`` (required)
    Finite, positive bucket width in seconds.
``origin`` (optional, default ``0``)
    Finite, non-negative epoch seconds the buckets are aligned to: bucket ``k``
    covers the half-open interval ``[origin + k * width, origin + (k + 1) * width)``.
    Samples earlier than ``origin`` are rejected.
``thresholds_ms`` (optional, default empty)
    Iterable of finite, non-negative latency thresholds in milliseconds.  For
    each threshold a record reports the fraction of its samples whose latency is
    strictly greater than the threshold.  Duplicates are collapsed and the
    thresholds are reported in ascending order.

Unknown option keys are rejected so a misspelt option cannot be ignored silently.

Percentiles are nearest-rank (the value at 1-based rank ``ceil(p / 100 * n)``
of the sorted latencies), so every reported value is an observed latency.
One record is emitted for every bucket from the earliest to the latest
populated bucket, in ascending order; buckets in between that hold no samples
report ``count == 0`` with every statistic ``None``.  The output depends only
on the multiset of samples, never on their order.

``trackAcceptanceLatencyTail(samples, options)`` raises :class:`TypeError` when
``samples`` or ``options`` has the wrong shape and :class:`ValueError` for a
malformed sample or option value.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["TAIL_PERCENTILES", "AcceptanceLatencyTailRecord", "trackAcceptanceLatencyTail"]

#: Percentiles reported for every populated bucket.
TAIL_PERCENTILES = (95, 99)

_MISSING = object()
_OPTION_KEYS = frozenset({"bucket_seconds", "origin", "thresholds_ms"})


@dataclass(frozen=True)
class AcceptanceLatencyTailRecord:
    """Tail acceptance latency of one half-open bucket ``[bucket_start, bucket_end)``.

    Latency statistics are in milliseconds and ``None`` for an empty bucket.
    ``exceedance_rates`` maps each threshold (ascending) to the fraction of the
    bucket's samples whose latency exceeds it, or ``None`` for an empty bucket.
    """

    bucket_start: float
    bucket_end: float
    count: int
    p95_ms: float | None
    p99_ms: float | None
    max_ms: float | None
    exceedance_rates: dict[float, float | None]

    @property
    def empty(self) -> bool:
        """``True`` when the bucket holds no samples."""
        return self.count == 0


def trackAcceptanceLatencyTail(
    samples: Iterable[Any], options: Mapping[str, Any]
) -> list[AcceptanceLatencyTailRecord]:
    """Return one :class:`AcceptanceLatencyTailRecord` per bucket, oldest first."""
    width, origin, thresholds = _parse_options(options)
    if samples is None or isinstance(samples, (str, bytes, Mapping)):
        raise TypeError(f"samples must be an iterable of mappings or objects, got {type(samples).__name__}")
    try:
        iterator = iter(samples)
    except TypeError:
        raise TypeError(
            f"samples must be an iterable of mappings or objects, got {type(samples).__name__}"
        ) from None

    buckets: dict[int, list[float]] = {}
    for index, sample in enumerate(iterator):
        label = f"sample {index}"
        timestamp = _number(_field(sample, "timestamp", label), f"{label}: timestamp")
        latency = _number(_field(sample, "latency_ms", label), f"{label}: latency_ms")
        if timestamp < origin:
            raise ValueError(f"{label}: timestamp precedes origin")
        buckets.setdefault(int((timestamp - origin) // width), []).append(latency)

    if not buckets:
        return []
    return [
        _record(origin + k * width, origin + (k + 1) * width, sorted(buckets.get(k, ())), thresholds)
        for k in range(min(buckets), max(buckets) + 1)
    ]


def _record(
    start: float, end: float, ordered: list[float], thresholds: tuple[float, ...]
) -> AcceptanceLatencyTailRecord:
    count = len(ordered)
    p95, p99 = (_nearest_rank(ordered, p) for p in TAIL_PERCENTILES)
    return AcceptanceLatencyTailRecord(
        bucket_start=start,
        bucket_end=end,
        count=count,
        p95_ms=p95,
        p99_ms=p99,
        max_ms=ordered[-1] if ordered else None,
        exceedance_rates={
            threshold: (sum(1 for latency in ordered if latency > threshold) / count if count else None)
            for threshold in thresholds
        },
    )


def _nearest_rank(ordered: list[float], percentile: int) -> float | None:
    if not ordered:
        return None
    # Integer arithmetic gives the exact 1-based rank ceil(percentile / 100 * n).
    rank = -(-percentile * len(ordered) // 100)
    return ordered[rank - 1]


def _parse_options(options: Any) -> tuple[float, float, tuple[float, ...]]:
    if not isinstance(options, Mapping):
        raise TypeError(f"options must be a mapping, got {type(options).__name__}")
    unknown = sorted(str(key) for key in options if key not in _OPTION_KEYS)
    if unknown:
        raise ValueError(f"options: unknown keys {unknown}")
    if "bucket_seconds" not in options:
        raise ValueError("options: missing required key 'bucket_seconds'")
    width = _number(options["bucket_seconds"], "options: bucket_seconds")
    if width == 0:
        raise ValueError("options: bucket_seconds must be > 0")
    origin = _number(options.get("origin", 0), "options: origin")
    raw_thresholds = options.get("thresholds_ms", ())
    if raw_thresholds is None or isinstance(raw_thresholds, (str, bytes, Mapping)) or not isinstance(
        raw_thresholds, Iterable
    ):
        raise TypeError(
            f"options: thresholds_ms must be an iterable of numbers, got {type(raw_thresholds).__name__}"
        )
    thresholds = sorted({_number(value, "options: thresholds_ms") for value in raw_thresholds})
    return width, origin, tuple(thresholds)


def _field(sample: Any, name: str, label: str) -> Any:
    if isinstance(sample, Mapping):
        value = sample.get(name, _MISSING)
    elif sample is None or isinstance(sample, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(sample).__name__}")
    else:
        value = getattr(sample, name, _MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    # Adding 0.0 folds -0.0 into 0.0 so signed zeros report identically.
    return float(value) + 0.0
