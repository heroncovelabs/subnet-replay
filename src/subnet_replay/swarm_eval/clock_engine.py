"""Deterministic replay ordering with running high-watermark tracking.

Events arrive in input order. The running watermark is the highest
``timestamp_s`` seen so far (before the current event). An event is *late*
when ``timestamp_s < running_watermark - allowed_lateness_s``. ``max_skew_s``
is the largest ``max(0, running_watermark - timestamp_s)`` observed. The
canonical ``ordered_ids`` sort by ``(timestamp_s, event_id)``.

Events may be plain mappings or objects exposing ``event_id`` and
``timestamp_s`` attributes (``job_id`` is ignored if present).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping


@dataclass(frozen=True)
class ReplaySchedule:
    ordered_ids: tuple[str, ...]
    watermark_s: float
    late_event_ids: tuple[str, ...]
    max_skew_s: float


def _field(event: Any, name: str) -> Any:
    if isinstance(event, Mapping):
        if name not in event:
            raise ValueError(f"event is missing required field {name!r}")
        return event[name]
    if not hasattr(event, name):
        raise ValueError(f"event is missing required attribute {name!r}")
    return getattr(event, name)


def _extract(event: Any) -> tuple[str, float]:
    if not isinstance(event, Mapping) and not hasattr(event, "event_id") and not hasattr(event, "timestamp_s"):
        raise TypeError(f"unsupported event type: {type(event).__name__}")
    event_id = _field(event, "event_id")
    if not isinstance(event_id, str) or not event_id:
        raise ValueError("event_id must be a non-empty string")
    timestamp = _field(event, "timestamp_s")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise TypeError(f"timestamp_s must be numeric, got {type(timestamp).__name__}")
    timestamp = float(timestamp)
    if not math.isfinite(timestamp):
        raise ValueError("timestamp_s must be finite")
    return event_id, timestamp


def order_replay_events(
    events: Iterable[Any],
    *,
    allowed_lateness_s: float = 0.0,
) -> ReplaySchedule:
    """Order ``events`` canonically and report watermark, lateness and skew.

    ``watermark_s`` is the final running high-watermark (0.0 for no events).
    """
    if isinstance(allowed_lateness_s, bool) or not isinstance(allowed_lateness_s, (int, float)):
        raise TypeError("allowed_lateness_s must be a number")
    lateness = float(allowed_lateness_s)
    if not math.isfinite(lateness) or lateness < 0.0:
        raise ValueError("allowed_lateness_s must be a finite value >= 0")

    parsed: list[tuple[str, float]] = [_extract(event) for event in events]

    running = -math.inf
    max_skew = 0.0
    late_ids: list[str] = []
    for event_id, timestamp in parsed:
        if running != -math.inf:
            if timestamp < running - lateness:
                late_ids.append(event_id)
            max_skew = max(max_skew, running - timestamp)
        running = max(running, timestamp)

    ordered = sorted(parsed, key=lambda item: (item[1], item[0]))
    return ReplaySchedule(
        ordered_ids=tuple(event_id for event_id, _ in ordered),
        watermark_s=0.0 if running == -math.inf else running,
        late_event_ids=tuple(late_ids),
        max_skew_s=max_skew,
    )


__all__ = ["ReplaySchedule", "order_replay_events"]
