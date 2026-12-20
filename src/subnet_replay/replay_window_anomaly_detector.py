"""Rolling-statistics anomaly detection over a replay window (pure stdlib).

``series`` is an ordered iterable of points.  Each point is either a plain
finite number (``int`` or ``float``; ``bool`` is rejected) or a mapping with a
``value`` key holding such a number and an optional ``id`` key naming the
point.  Points without an ``id`` are identified by their position.

Rolling baseline
----------------
Each point is compared with the ``window`` points that precede it.  The
baseline is the arithmetic mean of that trailing window and the spread is its
population standard deviation, both summed with :func:`math.fsum` so results
are deterministic and independent of accumulation order.  Points with fewer
than ``min_history`` predecessors only build the baseline and are never
reported.

Reasons
-------
``z_score_high`` / ``z_score_low``
    The spread is positive and ``(value - mean) / stddev`` is at or beyond
    ``+threshold`` / ``-threshold`` (the comparison is inclusive).
``flat_window_break``
    Every point in the trailing window is equal (zero spread) and the point
    differs from it, so no finite z-score exists.
``step_change``
    ``max_step`` is set and ``abs(value - previous value)`` exceeds it.

Options
-------
``options`` is ``None`` or a mapping with any of these keys (unknown keys are
rejected):

``window``       int ``>= 2``, default :data:`DEFAULT_WINDOW`.
``min_history``  int in ``[2, window]``, default :data:`DEFAULT_MIN_HISTORY`
                 (clamped to ``window`` when only ``window`` is given).
``threshold``    finite number ``> 0``, default :data:`DEFAULT_THRESHOLD`.
``max_step``     finite number ``>= 0`` or ``None`` (default, disabled).

Anomalies are returned in series order; identical inputs always produce
identical reports.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MIN_HISTORY",
    "DEFAULT_THRESHOLD",
    "DEFAULT_WINDOW",
    "FLAT_WINDOW_BREAK",
    "REASONS",
    "STEP_CHANGE",
    "Z_SCORE_HIGH",
    "Z_SCORE_LOW",
    "ReplayWindowAnomaly",
    "detectReplayWindowAnomalies",
]

#: Number of preceding points summarized by the rolling statistics.
DEFAULT_WINDOW = 5
#: Predecessors required before a point is evaluated.
DEFAULT_MIN_HISTORY = 3
#: Absolute z-score at or beyond which a point is anomalous.
DEFAULT_THRESHOLD = 3.0

Z_SCORE_HIGH = "z_score_high"
Z_SCORE_LOW = "z_score_low"
FLAT_WINDOW_BREAK = "flat_window_break"
STEP_CHANGE = "step_change"
REASONS = (Z_SCORE_HIGH, Z_SCORE_LOW, FLAT_WINDOW_BREAK, STEP_CHANGE)

_OPTION_KEYS = frozenset({"window", "min_history", "threshold", "max_step"})


@dataclass(frozen=True)
class ReplayWindowAnomaly:
    """One point that deviated from its trailing replay window.

    ``window_start`` and ``window_end`` are the inclusive positions of the
    trailing window the point was compared with; ``z_score`` is ``None`` when
    that window has zero spread.  ``reasons`` lists every triggered reason in
    :data:`REASONS` order.
    """

    index: int
    id: Any
    value: float
    window_start: int
    window_end: int
    mean: float
    stddev: float
    z_score: float | None
    reasons: tuple[str, ...]


def detectReplayWindowAnomalies(
    series: Iterable[Any], options: Mapping[str, Any] | None = None
) -> list[ReplayWindowAnomaly]:
    """Return the points of ``series`` that are anomalous against their trailing window.

    See the module docstring for the point format, options and reasons.
    Raises :class:`TypeError` for a non-iterable ``series``, a non-mapping
    ``options``, or values of the wrong type, and :class:`ValueError` for
    non-finite values, unknown option keys, or out-of-range options.
    """
    window, min_history, threshold, max_step = _options(options)
    points = _parse_series(series)

    history: deque[float] = deque(maxlen=window)
    anomalies: list[ReplayWindowAnomaly] = []
    for index, (point_id, value) in enumerate(points):
        if len(history) >= min_history:
            anomaly = _evaluate(index, point_id, value, history, threshold, max_step)
            if anomaly is not None:
                anomalies.append(anomaly)
        history.append(value)
    return anomalies


def _evaluate(
    index: int,
    point_id: Any,
    value: float,
    history: deque[float],
    threshold: float,
    max_step: float | None,
) -> ReplayWindowAnomaly | None:
    count = len(history)
    mean = math.fsum(history) / count
    stddev = math.sqrt(math.fsum((x - mean) ** 2 for x in history) / count)

    reasons: list[str] = []
    z_score: float | None = None
    if stddev > 0:
        z_score = (value - mean) / stddev
        if z_score >= threshold:
            reasons.append(Z_SCORE_HIGH)
        elif z_score <= -threshold:
            reasons.append(Z_SCORE_LOW)
    elif value != mean:
        reasons.append(FLAT_WINDOW_BREAK)
    if max_step is not None and abs(value - history[-1]) > max_step:
        reasons.append(STEP_CHANGE)

    if not reasons:
        return None
    return ReplayWindowAnomaly(
        index=index,
        id=point_id,
        value=value,
        window_start=index - count,
        window_end=index - 1,
        mean=mean,
        stddev=stddev,
        z_score=z_score,
        reasons=tuple(reasons),
    )


def _options(options: Any) -> tuple[int, int, float, float | None]:
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError(f"options must be a mapping or None, got {type(options).__name__}")
    unknown = sorted(str(key) for key in options if key not in _OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown options: {', '.join(unknown)}")

    window = _int_option("window", options.get("window", DEFAULT_WINDOW))
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    if "min_history" in options:
        min_history = _int_option("min_history", options["min_history"])
        if not 2 <= min_history <= window:
            raise ValueError(f"min_history must be in [2, {window}], got {min_history}")
    else:
        min_history = min(DEFAULT_MIN_HISTORY, window)

    threshold = _number("threshold", options.get("threshold", DEFAULT_THRESHOLD))
    if threshold <= 0:
        raise ValueError(f"threshold must be > 0, got {threshold!r}")

    max_step = options.get("max_step")
    if max_step is not None:
        max_step = _number("max_step", max_step)
        if max_step < 0:
            raise ValueError(f"max_step must be >= 0, got {max_step!r}")
    return window, min_history, threshold, max_step


def _int_option(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _parse_series(series: Any) -> list[tuple[Any, float]]:
    if series is None or isinstance(series, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"series must be an iterable of points, got {type(series).__name__}")
    try:
        items = list(series)
    except TypeError:
        raise TypeError(
            f"series must be an iterable of points, got {type(series).__name__}"
        ) from None

    points: list[tuple[Any, float]] = []
    for index, item in enumerate(items):
        if isinstance(item, Mapping):
            if "value" not in item:
                raise ValueError(f"point {index}: missing required key 'value'")
            points.append((item.get("id", index), _number(f"point {index} value", item["value"])))
        else:
            points.append((index, _number(f"point {index} value", item)))
    return points
