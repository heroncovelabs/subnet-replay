"""Judge latency breakdown into per-phase buckets (pure stdlib).

Input samples
-------------
``samples`` is any iterable of mappings holding:

``phase``
    Name of the judge phase the sample was measured in; must be one of
    ``phases``.
``latency_ms``
    Finite, non-negative duration in milliseconds (``bool`` is rejected).

Other keys are ignored and never echoed in error messages.

Buckets
-------
``phases`` is a non-empty sequence of unique, non-empty phase names. One
:class:`PhaseLatency` is produced per phase, in the order given, so phases
without samples still appear (with ``count == 0`` and ``None`` statistics).
Percentiles are nearest-rank (the value at 1-based rank ``ceil(p / 100 * n)``
of the sorted latencies), so they are always observed values. Means use
:func:`math.fsum`, so identical samples in any order yield identical output.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["PERCENTILES", "LatencyBuckets", "PhaseLatency", "breakDownJudgeLatency"]

PERCENTILES = (50, 90, 95, 99)


@dataclass(frozen=True)
class PhaseLatency:
    phase: str
    count: int
    min_ms: float | None
    max_ms: float | None
    mean_ms: float | None
    p50_ms: float | None
    p90_ms: float | None
    p95_ms: float | None
    p99_ms: float | None


@dataclass(frozen=True)
class LatencyBuckets:
    sample_count: int
    buckets: tuple[PhaseLatency, ...]

    @property
    def phases(self) -> tuple[str, ...]:
        return tuple(bucket.phase for bucket in self.buckets)

    def bucket(self, phase: str) -> PhaseLatency:
        """Return the bucket for ``phase``; raises :class:`KeyError` if unknown."""
        for bucket in self.buckets:
            if bucket.phase == phase:
                return bucket
        raise KeyError(phase)


def _validate_phases(phases: Sequence[str]) -> tuple[str, ...]:
    if phases is None or isinstance(phases, (str, bytes, Mapping)):
        raise TypeError("phases must be a sequence of phase names")
    names = tuple(phases)
    if not names:
        raise ValueError("phases must not be empty")
    for name in names:
        if not isinstance(name, str) or not name:
            raise ValueError("phase names must be non-empty strings")
    if len(set(names)) != len(names):
        raise ValueError("phase names must be unique")
    return names


def _parse(sample: Any, index: int, known: set[str]) -> tuple[str, float]:
    if not isinstance(sample, Mapping):
        raise TypeError(f"sample {index}: must be a mapping, got {type(sample).__name__}")
    phase = sample.get("phase")
    if not isinstance(phase, str) or phase not in known:
        raise ValueError(f"sample {index}: phase must be one of the configured phases")
    if "latency_ms" not in sample:
        raise ValueError(f"sample {index}: missing required field 'latency_ms'")
    latency = sample["latency_ms"]
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise ValueError(f"sample {index}: latency_ms must be a number")
    if not math.isfinite(latency) or latency < 0:
        raise ValueError(f"sample {index}: latency_ms must be finite and non-negative")
    return phase, float(latency)


def _nearest_rank(ordered: list[float], percentile: int) -> float:
    return ordered[math.ceil(percentile / 100 * len(ordered)) - 1]


def _summarize(phase: str, latencies: list[float]) -> PhaseLatency:
    if not latencies:
        return PhaseLatency(phase, 0, None, None, None, None, None, None, None)
    ordered = sorted(latencies)
    p50, p90, p95, p99 = (_nearest_rank(ordered, percentile) for percentile in PERCENTILES)
    return PhaseLatency(
        phase=phase,
        count=len(ordered),
        min_ms=ordered[0],
        max_ms=ordered[-1],
        mean_ms=math.fsum(ordered) / len(ordered),
        p50_ms=p50,
        p90_ms=p90,
        p95_ms=p95,
        p99_ms=p99,
    )


def breakDownJudgeLatency(samples: Iterable[Any], phases: Sequence[str]) -> LatencyBuckets:
    """Group ``samples`` into one bucket per phase and summarize each.

    Raises :class:`TypeError` when ``samples`` is not an iterable of mappings
    or ``phases`` is not a sequence, and :class:`ValueError` for invalid
    phase names or a malformed sample.
    """
    names = _validate_phases(phases)
    if samples is None or isinstance(samples, (str, bytes, Mapping)):
        raise TypeError("samples must be an iterable of mappings")
    known = set(names)
    grouped: dict[str, list[float]] = {name: [] for name in names}
    count = 0
    for index, sample in enumerate(samples):
        phase, latency = _parse(sample, index, known)
        grouped[phase].append(latency)
        count += 1
    return LatencyBuckets(
        sample_count=count,
        buckets=tuple(_summarize(name, grouped[name]) for name in names),
    )
