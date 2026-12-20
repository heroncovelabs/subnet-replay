"""Tail statistics of job acceptance latency (pure Python standard library).

Each job record is a mapping or an object exposing the same attributes:

``submitted_at``
    Unix epoch seconds at which the job was submitted (finite, non-negative
    ``int``/``float``; ``bool`` rejected).
``accepted_at`` (optional)
    Unix epoch seconds at which the job was accepted, in the same form.  A
    missing or ``None`` value marks a job that was never accepted: it is
    counted in ``unaccepted_count`` and contributes no latency.  It must not
    precede ``submitted_at``.

The acceptance latency of a job is ``accepted_at - submitted_at`` seconds.
Percentiles are nearest-rank (the value at 1-based rank ``ceil(p / 100 * n)``
of the sorted latencies), so every reported value is an observed latency and
the report depends only on the set of records, never on their order.  Any
other record keys are ignored and never reach the report or error messages.

``analyzeAcceptanceLatencyTail(records)`` returns a :class:`TailLatencyReport`;
it raises :class:`TypeError` when ``records`` is not an iterable of mappings
or objects and :class:`ValueError` for a malformed record.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["TAIL_PERCENTILES", "TailLatencyReport", "analyzeAcceptanceLatencyTail"]

#: Percentiles reported over the accepted jobs' latencies.
TAIL_PERCENTILES = (50, 95, 99)

_MISSING = object()


@dataclass(frozen=True)
class TailLatencyReport:
    """Deterministic tail-latency summary of accepted jobs.

    Latency statistics are in seconds and ``None`` when no job was accepted.
    """

    accepted_count: int
    unaccepted_count: int
    p50_s: float | None
    p95_s: float | None
    p99_s: float | None
    max_s: float | None

    @property
    def job_count(self) -> int:
        """Number of job records analysed, accepted or not."""
        return self.accepted_count + self.unaccepted_count

    def to_dict(self) -> dict[str, Any]:
        """The report as a plain dict with a fixed key order."""
        return {
            "job_count": self.job_count,
            "accepted_count": self.accepted_count,
            "unaccepted_count": self.unaccepted_count,
            "p50_s": self.p50_s,
            "p95_s": self.p95_s,
            "p99_s": self.p99_s,
            "max_s": self.max_s,
        }


def analyzeAcceptanceLatencyTail(records: Iterable[Any]) -> TailLatencyReport:
    """Compute p50, p95, p99 and max acceptance latency over ``records``."""
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(
            f"records must be an iterable of mappings or objects, got {type(records).__name__}"
        )
    try:
        iterator = iter(records)
    except TypeError:
        raise TypeError(
            f"records must be an iterable of mappings or objects, got {type(records).__name__}"
        ) from None

    latencies: list[float] = []
    unaccepted = 0
    for index, record in enumerate(iterator):
        latency = _latency(record, index)
        if latency is None:
            unaccepted += 1
        else:
            latencies.append(latency)

    latencies.sort()
    p50, p95, p99 = (_nearest_rank(latencies, p) for p in TAIL_PERCENTILES)
    return TailLatencyReport(
        accepted_count=len(latencies),
        unaccepted_count=unaccepted,
        p50_s=p50,
        p95_s=p95,
        p99_s=p99,
        max_s=latencies[-1] if latencies else None,
    )


def _nearest_rank(ordered: list[float], percentile: int) -> float | None:
    if not ordered:
        return None
    # Integer arithmetic gives the exact 1-based rank ceil(percentile / 100 * n).
    rank = -(-percentile * len(ordered) // 100)
    return ordered[rank - 1]


def _latency(record: Any, index: int) -> float | None:
    label = f"record {index}"
    submitted = _field(record, "submitted_at", label)
    if submitted is _MISSING:
        raise ValueError(f"{label}: missing required field 'submitted_at'")
    submitted_at = _epoch_seconds(submitted, "submitted_at", label)
    accepted = _field(record, "accepted_at", label)
    if accepted is _MISSING or accepted is None:
        return None
    accepted_at = _epoch_seconds(accepted, "accepted_at", label)
    if accepted_at < submitted_at:
        raise ValueError(f"{label}: accepted_at precedes submitted_at")
    return float(accepted_at - submitted_at)


def _field(record: Any, name: str, label: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, _MISSING)
    if record is None or isinstance(record, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(record).__name__}")
    return getattr(record, name, _MISSING)


def _epoch_seconds(value: Any, name: str, label: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: {name} must be epoch seconds, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label}: {name} must be finite and non-negative, got {value!r}")
    return value
