"""Client disposition latency over the acceptance window (pure Python standard library).

A Graded delivery that is accepted enters ``window_open``: the client then has
``window_s`` seconds to settle it before it is auto-closed.  This module
measures how quickly clients settle deliveries and how often the window runs
out instead.  It ships in the public repo and reads only delivery timestamps;
no private repo data is involved.

Each delivery is a mapping or an object exposing the same attributes:

``delivery_id``
    Non-empty ``str``, unique across the input.
``window_opened_at``
    Unix epoch seconds at which the acceptance window opened (finite,
    non-negative ``int``/``float``; ``bool`` rejected).
``disposition``
    ``"settled"`` (the client settled it inside the window), ``"auto_closed"``
    (the window expired) or ``"window_open"`` (still awaiting the client).
``disposed_at``
    Epoch seconds of the disposition, in the same form as
    ``window_opened_at``.  Required for ``settled`` (within the window) and
    ``auto_closed`` (at or after the window end); must be missing or ``None``
    for ``window_open``.

The disposition latency of a settled delivery is ``disposed_at -
window_opened_at`` and its window utilization is that latency divided by
``window_s``.  Percentiles are nearest-rank (the value at 1-based rank
``ceil(p / 100 * n)`` of the sorted latencies), so the report depends only on
the set of deliveries, never on their order.

``analyze_window_utilization(deliveries, window_s)`` returns a
:class:`WindowUtilizationReport`; it raises :class:`TypeError` when
``deliveries`` is not an iterable of mappings or objects and
:class:`ValueError` for a malformed delivery or a non-positive ``window_s``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_WINDOW_S",
    "DISPOSITIONS",
    "LATENCY_PERCENTILES",
    "WindowUtilizationReport",
    "analyze_window_utilization",
    "render_markdown",
]

#: Default acceptance window length in seconds (24 hours).
DEFAULT_WINDOW_S = 86400

#: Recognised delivery dispositions.
DISPOSITIONS = ("settled", "auto_closed", "window_open")

#: Percentiles reported over settled latencies.
LATENCY_PERCENTILES = (50, 90, 99)

_MISSING = object()


@dataclass(frozen=True)
class WindowUtilizationReport:
    """Deterministic disposition summary of accepted deliveries.

    Latencies are in seconds; latency, utilization and rate fields are ``None``
    when there is nothing to measure.
    """

    window_s: float
    settled_count: int
    auto_closed_count: int
    open_count: int
    settle_rate: float | None
    p50_s: float | None
    p90_s: float | None
    p99_s: float | None
    max_s: float | None
    mean_utilization: float | None

    @property
    def delivery_count(self) -> int:
        """Number of deliveries analysed, whatever their disposition."""
        return self.settled_count + self.auto_closed_count + self.open_count

    def to_dict(self) -> dict[str, Any]:
        """The report as a plain dict with a fixed key order."""
        return {
            "window_s": self.window_s,
            "delivery_count": self.delivery_count,
            "settled_count": self.settled_count,
            "auto_closed_count": self.auto_closed_count,
            "open_count": self.open_count,
            "settle_rate": self.settle_rate,
            "p50_s": self.p50_s,
            "p90_s": self.p90_s,
            "p99_s": self.p99_s,
            "max_s": self.max_s,
            "mean_utilization": self.mean_utilization,
        }


def analyze_window_utilization(
    deliveries: Iterable[Any], window_s: Any = DEFAULT_WINDOW_S
) -> WindowUtilizationReport:
    """Summarise how quickly ``deliveries`` were settled versus auto-closed."""
    window = _window_length(window_s)
    if deliveries is None or isinstance(deliveries, (str, bytes, Mapping)):
        raise TypeError(
            f"deliveries must be an iterable of mappings or objects, got {type(deliveries).__name__}"
        )
    try:
        iterator = iter(deliveries)
    except TypeError:
        raise TypeError(
            f"deliveries must be an iterable of mappings or objects, got {type(deliveries).__name__}"
        ) from None

    seen: set[str] = set()
    latencies: list[float] = []
    auto_closed = 0
    still_open = 0
    for index, delivery in enumerate(iterator):
        delivery_id, disposition, latency = _parse(delivery, index, window)
        if delivery_id in seen:
            raise ValueError(f"delivery {index}: duplicate delivery_id {delivery_id!r}")
        seen.add(delivery_id)
        if disposition == "settled":
            latencies.append(latency)
        elif disposition == "auto_closed":
            auto_closed += 1
        else:
            still_open += 1

    latencies.sort()
    resolved = len(latencies) + auto_closed
    p50, p90, p99 = (_nearest_rank(latencies, p) for p in LATENCY_PERCENTILES)
    return WindowUtilizationReport(
        window_s=window,
        settled_count=len(latencies),
        auto_closed_count=auto_closed,
        open_count=still_open,
        settle_rate=len(latencies) / resolved if resolved else None,
        p50_s=p50,
        p90_s=p90,
        p99_s=p99,
        max_s=latencies[-1] if latencies else None,
        mean_utilization=math.fsum(latencies) / len(latencies) / window if latencies else None,
    )


def render_markdown(report: WindowUtilizationReport) -> str:
    """Render ``report`` as a short Markdown summary signed by the Ormas team."""

    def show(value: float | None, suffix: str = "") -> str:
        return "n/a" if value is None else f"{value:.2f}{suffix}"

    def percent(value: float | None) -> str:
        return "n/a" if value is None else f"{value * 100:.1f}%"

    lines = [
        "## Acceptance window utilization",
        "",
        f"- Window: {show(report.window_s, ' s')}",
        f"- Deliveries: {report.delivery_count} "
        f"(settled {report.settled_count}, auto-closed {report.auto_closed_count}, "
        f"open {report.open_count})",
        f"- Settle rate: {percent(report.settle_rate)}",
        f"- Settle latency p50 / p90 / p99 / max: {show(report.p50_s, ' s')} / "
        f"{show(report.p90_s, ' s')} / {show(report.p99_s, ' s')} / {show(report.max_s, ' s')}",
        f"- Mean window utilization: {percent(report.mean_utilization)}",
        "",
        "The Ormas team",
    ]
    return "\n".join(lines) + "\n"


def _window_length(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"window_s must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"window_s must be finite and positive, got {value!r}")
    return float(value)


def _nearest_rank(ordered: list[float], percentile: int) -> float | None:
    if not ordered:
        return None
    # Integer arithmetic gives the exact 1-based rank ceil(percentile / 100 * n).
    rank = -(-percentile * len(ordered) // 100)
    return ordered[rank - 1]


def _parse(delivery: Any, index: int, window: float) -> tuple[str, str, float]:
    label = f"delivery {index}"
    delivery_id = _field(delivery, "delivery_id", label)
    if not isinstance(delivery_id, str) or not delivery_id:
        raise ValueError(f"{label}: delivery_id must be a non-empty string")
    disposition = _field(delivery, "disposition", label)
    if disposition not in DISPOSITIONS:
        raise ValueError(f"{label}: disposition must be one of {DISPOSITIONS}, got {disposition!r}")
    opened = _field(delivery, "window_opened_at", label)
    if opened is _MISSING:
        raise ValueError(f"{label}: missing required field 'window_opened_at'")
    opened_at = _epoch_seconds(opened, "window_opened_at", label)
    disposed = _field(delivery, "disposed_at", label)

    if disposition == "window_open":
        if disposed is not _MISSING and disposed is not None:
            raise ValueError(f"{label}: window_open delivery must not have disposed_at")
        return delivery_id, disposition, 0.0
    if disposed is _MISSING or disposed is None:
        raise ValueError(f"{label}: {disposition} delivery requires disposed_at")
    latency = float(_epoch_seconds(disposed, "disposed_at", label) - opened_at)
    if latency < 0:
        raise ValueError(f"{label}: disposed_at precedes window_opened_at")
    if disposition == "settled" and latency > window:
        raise ValueError(f"{label}: settled after the acceptance window closed")
    if disposition == "auto_closed" and latency < window:
        raise ValueError(f"{label}: auto_closed before the acceptance window ended")
    return delivery_id, disposition, latency


def _field(delivery: Any, name: str, label: str) -> Any:
    if isinstance(delivery, Mapping):
        return delivery.get(name, _MISSING)
    if delivery is None or isinstance(delivery, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(delivery).__name__}")
    return getattr(delivery, name, _MISSING)


def _epoch_seconds(value: Any, name: str, label: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: {name} must be epoch seconds, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label}: {name} must be finite and non-negative, got {value!r}")
    return value
