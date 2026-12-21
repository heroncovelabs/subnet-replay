"""Build a task lifecycle latency waterfall (pure stdlib).

Each task is a mapping or object with a non-empty ``task_id`` string and
finite, non-negative ``int``/``float`` durations in seconds for the stages in
:data:`STAGES`: ``quote_s``, ``offer_window_s``, ``lease_s``, ``execution_s``,
``grading_s`` and ``disposition_s`` (the Graded outcome handling).

:func:`build_waterfall` lays the stages of one task end to end, giving each a
start offset, end offset and share of total time. :func:`aggregate_waterfalls`
totals stages across tasks. Results are deterministic.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "STAGES",
    "WaterfallSegment",
    "Waterfall",
    "build_waterfall",
    "aggregate_waterfalls",
]

STAGES = ("quote", "offer_window", "lease", "execution", "grading", "disposition")

_MISSING = object()


@dataclass(frozen=True)
class WaterfallSegment:
    """One stage placed on the timeline of a task."""

    stage: str
    start_s: float
    end_s: float
    duration_s: float
    share: float


@dataclass(frozen=True)
class Waterfall:
    """Ordered stage segments for one task."""

    task_id: str
    segments: tuple[WaterfallSegment, ...]
    total_s: float
    dominant_stage: str | None


def _get(item: Any, name: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, _MISSING)
    return getattr(item, name, _MISSING)


def _duration(item: Any, stage: str) -> float:
    field = f"{stage}_s"
    value = _get(item, field)
    if value is _MISSING:
        raise ValueError(f"missing field: {field}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return float(value)


def build_waterfall(task: Any) -> Waterfall:
    """Build the waterfall of one task; raise ``ValueError`` on invalid input."""
    task_id = _get(task, "task_id")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id must be a non-empty string")
    durations = [_duration(task, stage) for stage in STAGES]
    total = math.fsum(durations)
    segments = []
    start = 0.0
    for stage, dur in zip(STAGES, durations):
        end = start + dur
        share = dur / total if total > 0 else 0.0
        segments.append(WaterfallSegment(stage, start, end, dur, share))
        start = end
    dominant = None
    if total > 0:
        best = max(durations)
        dominant = STAGES[durations.index(best)]
    return Waterfall(task_id, tuple(segments), total, dominant)


def aggregate_waterfalls(tasks: Iterable[Any]) -> dict[str, Any]:
    """Total each stage across tasks; raise ``ValueError`` on invalid input."""
    waterfalls = [build_waterfall(t) for t in tasks]
    seen: set[str] = set()
    for w in waterfalls:
        if w.task_id in seen:
            raise ValueError(f"duplicate task_id: {w.task_id}")
        seen.add(w.task_id)
    totals = {
        stage: math.fsum(w.segments[i].duration_s for w in waterfalls)
        for i, stage in enumerate(STAGES)
    }
    total = math.fsum(totals.values())
    shares = {s: (v / total if total > 0 else 0.0) for s, v in totals.items()}
    dominant = None
    if total > 0:
        best = max(totals.values())
        dominant = next(s for s in STAGES if totals[s] == best)
    return {
        "task_count": len(waterfalls),
        "stage_totals_s": totals,
        "stage_shares": shares,
        "total_s": total,
        "dominant_stage": dominant,
    }
