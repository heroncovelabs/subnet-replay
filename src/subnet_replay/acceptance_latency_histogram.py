"""Graded end-to-end latency histogram bucketizer (standard library only).

Each sample is a mapping or an object exposing the attributes
``queue_wait_ms``, ``execution_ms`` and ``grading_ms``: finite, non-negative
``int``/``float`` durations in milliseconds (``bool`` rejected).  Extra keys
are ignored.

``edges_ms`` is a strictly ascending sequence of finite, non-negative upper
bounds.  Bucket ``i`` covers ``[edges[i-1], edges[i])`` (lower bound 0 for the
first); a final overflow bucket covers ``[edges[-1], inf)``.

For every stage the result reports the count per bucket plus nearest-rank
p50/p95/p99 (an observed value, ``None`` when there are no samples).  The
output depends only on the multiset of samples.

``bucketizeAcceptanceLatency`` raises :class:`TypeError` for wrong shapes and
:class:`ValueError` for malformed values.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "STAGES",
    "PERCENTILES",
    "StageHistogram",
    "LatencyHistogramReport",
    "bucketizeAcceptanceLatency",
]

STAGES = ("queue_wait_ms", "execution_ms", "grading_ms")
PERCENTILES = (50, 95, 99)
_MISSING = object()


@dataclass(frozen=True)
class StageHistogram:
    stage: str
    count: int
    bucket_counts: tuple[int, ...]
    p50: float | None
    p95: float | None
    p99: float | None
    total_ms: float


@dataclass(frozen=True)
class LatencyHistogramReport:
    edges_ms: tuple[float, ...]
    count: int
    stages: tuple[StageHistogram, ...]


def _num(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{what} must be finite and non-negative")
    return value


def _get(sample: Any, key: str) -> Any:
    if isinstance(sample, Mapping):
        return sample.get(key, _MISSING)
    return getattr(sample, key, _MISSING)


def _edges(edges_ms: Any) -> tuple[float, ...]:
    if isinstance(edges_ms, (str, bytes, Mapping)) or not isinstance(edges_ms, Iterable):
        raise TypeError("edges_ms must be an iterable of numbers")
    edges = tuple(_num(e, "edge") for e in edges_ms)
    if not edges:
        raise ValueError("edges_ms must not be empty")
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError("edges_ms must be strictly ascending")
    return edges


def _bucket(edges: tuple[float, ...], value: float) -> int:
    lo, hi = 0, len(edges)
    while lo < hi:
        mid = (lo + hi) // 2
        if value < edges[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _rank(sorted_vals: list[float], p: int) -> float | None:
    if not sorted_vals:
        return None
    k = max(1, math.ceil(p * len(sorted_vals) / 100))
    return sorted_vals[k - 1]


def bucketizeAcceptanceLatency(samples: Iterable[Any], edges_ms: Iterable[float]) -> LatencyHistogramReport:
    """Bucketize queue wait, execution and grading durations separately."""
    if isinstance(samples, (str, bytes, Mapping)) or not isinstance(samples, Iterable):
        raise TypeError("samples must be an iterable")
    edges = _edges(edges_ms)
    values: dict[str, list[float]] = {s: [] for s in STAGES}
    n = 0
    for i, sample in enumerate(samples):
        row = []
        for stage in STAGES:
            raw = _get(sample, stage)
            if raw is _MISSING:
                raise ValueError(f"sample {i} is missing {stage}")
            row.append(_num(raw, f"sample {i} {stage}"))
        for stage, v in zip(STAGES, row):
            values[stage].append(v)
        n += 1
    out = []
    for stage in STAGES:
        vals = sorted(values[stage])
        counts = [0] * (len(edges) + 1)
        for v in vals:
            counts[_bucket(edges, v)] += 1
        p = [_rank(vals, q) for q in PERCENTILES]
        out.append(StageHistogram(stage, len(vals), tuple(counts), p[0], p[1], p[2], math.fsum(vals)))
    return LatencyHistogramReport(edges, n, tuple(out))
