"""Event-time clock engine for swarm eval replays (ticket P7-02).

Events arrive in input (processing) order. While scanning them the engine
keeps a running high-watermark -- the largest ``timestamp_s`` seen so far --
and flags events that arrive more than ``allowed_lateness_s`` behind it.
The emitted replay order is canonical: sorted by ``(timestamp_s, event_id)``
so identical inputs always replay identically regardless of arrival order.

Events may be plain mappings or objects (e.g. dataclasses) exposing
``event_id`` and ``timestamp_s`` attributes.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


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
        raise ValueError(f"event of type {type(event).__name__} is missing required field {name!r}")
    return getattr(event, name)


def _event_id(event: Any) -> str:
    value = _field(event, "event_id")
    if not isinstance(value, str):
        raise TypeError(f"event_id must be a str, got {type(value).__name__}")
    return value


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be numeric, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def order_replay_events(events: Iterable[Any], *, allowed_lateness_s: float = 0.0) -> ReplaySchedule:
    """Build a deterministic replay schedule from events in arrival order.

    An event is late when ``timestamp_s < watermark - allowed_lateness_s``,
    where ``watermark`` is the highest timestamp among events that arrived
    before it. ``max_skew_s`` is the largest ``watermark - timestamp_s`` seen
    (never negative). An empty input yields a watermark of ``0.0``.
    """
    lateness = _finite_float(allowed_lateness_s, "allowed_lateness_s")
    if lateness < 0:
        raise ValueError(f"allowed_lateness_s must be >= 0, got {allowed_lateness_s!r}")

    keyed: list[tuple[float, str]] = []
    late_ids: list[str] = []
    watermark: float | None = None
    max_skew = 0.0
    for event in events:
        event_id = _event_id(event)
        timestamp = _finite_float(_field(event, "timestamp_s"), "timestamp_s")
        if watermark is None or timestamp > watermark:
            watermark = timestamp
        else:
            if timestamp < watermark - lateness:
                late_ids.append(event_id)
            max_skew = max(max_skew, watermark - timestamp)
        keyed.append((timestamp, event_id))

    keyed.sort()
    return ReplaySchedule(
        ordered_ids=tuple(event_id for _, event_id in keyed),
        watermark_s=0.0 if watermark is None else watermark,
        late_event_ids=tuple(late_ids),
        max_skew_s=max_skew,
    )
