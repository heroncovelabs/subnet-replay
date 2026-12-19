"""Deterministic latency percentiles per anonymized phase across time windows (pure stdlib).

Latency samples are mappings or objects supplying:

``phase``
    Non-empty string naming the execution phase (for example ``"setup"`` or
    ``"verify"``).  Phase names identify execution stages rather than people
    or machines, so they are reported verbatim; every other field is ignored.
``timestamp``
    Unix epoch seconds (finite, non-negative ``int``/``float``, ``bool``
    rejected) or a :class:`~datetime.datetime`; naive datetimes are taken as
    UTC.
``latency_ms``
    Finite, non-negative latency in milliseconds (``int``/``float``, ``bool``
    rejected).

``windows`` is an iterable of window definitions.  Each definition is either
an explicit half-open ``(start, end)`` pair of epoch seconds (``start``
inclusive, ``end`` exclusive, ``end > start``) or a positive width in seconds
(``int``/``float`` or :class:`~datetime.timedelta`), which cuts the span from
the earliest to the latest sample timestamp into consecutive
``[start, start + width)`` buckets anchored at the earliest timestamp.  Width
and explicit definitions may not be mixed.

Percentiles are nearest-rank: for ``n`` samples the p-th percentile is the
observed value at 1-based rank ``ceil(p / 100 * n)`` of the sorted latencies,
so it is never interpolated and always equals one of the samples.  A window
holding no samples of a phase reports ``count == 0`` with every percentile
``None`` and every regression flag ``False``.

A regression flag compares a percentile with the same percentile of that
phase's most recent non-empty window: it is ``True`` when the current value is
strictly greater than the previous one, i.e. latency grew across windows.
Windows are processed in ascending start order and phases in ascending name
order, so identical inputs always yield identical output whatever order they
were given in.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

__all__ = [
    "PERCENTILES",
    "PhaseWindowStats",
    "LatencyTracker",
    "track_latency_percentiles",
]

PERCENTILES = (50, 90, 95, 99)

_MISSING = object()
_PERCENTILE_KEYS = tuple(f"p{percentile}" for percentile in PERCENTILES)


@dataclass(frozen=True)
class PhaseWindowStats:
    """Nearest-rank latency percentiles of one anonymized phase in one window.

    ``window_start`` and ``window_end`` bound the half-open window
    ``[window_start, window_end)`` in epoch seconds.  ``regression_flags``
    maps each of ``p50``, ``p90``, ``p95`` and ``p99`` to whether it rose
    versus the same percentile of the phase's previous non-empty window;
    ``regression`` is ``True`` when any flag is set.
    """

    phase: str
    window_start: float
    window_end: float
    count: int
    p50: float | None
    p90: float | None
    p95: float | None
    p99: float | None
    regression_flags: dict[str, bool]
    regression: bool

    @property
    def empty(self) -> bool:
        """``True`` when the window holds no samples of this phase."""
        return self.count == 0

    def percentiles(self) -> dict[str, float | None]:
        """Return the four percentile values keyed by name, in :data:`PERCENTILES` order."""
        return {key: getattr(self, key) for key in _PERCENTILE_KEYS}


class LatencyTracker:
    """Accumulate latency samples and summarize per-phase sliding percentiles.

    ``windows`` is validated when the tracker is created.  Samples are copied
    on :meth:`add`, so later mutation of caller objects has no effect.
    """

    def __init__(self, *, windows: Iterable[Any]) -> None:
        self._width, self._bounds = _normalize_windows(windows)
        self._samples: dict[str, list[tuple[float, float]]] = {}

    @property
    def windows(self) -> tuple[tuple[float, float], ...]:
        """Effective half-open ``(start, end)`` windows in ascending start order."""
        timestamps = [timestamp for entries in self._samples.values() for timestamp, _ in entries]
        return _resolve_windows(self._bounds, self._width, timestamps)

    def add(self, sample: Any) -> None:
        """Record one sample (a mapping or object with phase, timestamp, latency_ms)."""
        phase, timestamp, latency = _parse_sample(sample, self._phase_total())
        self._samples.setdefault(phase, []).append((timestamp, latency))

    def _phase_total(self) -> int:
        return sum(len(entries) for entries in self._samples.values())

    def phases(self) -> tuple[str, ...]:
        """Phase names seen so far, sorted."""
        return tuple(sorted(self._samples))

    def extend(self, samples: Iterable[Any]) -> "LatencyTracker":
        """Record each sample of ``samples``; returns this tracker for chaining."""
        if samples is None or isinstance(samples, (str, bytes, Mapping)):
            raise TypeError(f"samples must be an iterable of mappings or objects, got {type(samples).__name__}")
        for sample in samples:
            self.add(sample)
        return self

    def snapshot(self) -> list[PhaseWindowStats]:
        """Return one :class:`PhaseWindowStats` per window and phase, window-major."""
        return _summarize(self._samples, self.windows)


def track_latency_percentiles(samples: Iterable[Any], *, windows: Iterable[Any]) -> list[PhaseWindowStats]:
    """Compute per-phase latency percentiles for ``samples`` across ``windows``.

    ``samples`` may be mappings or objects.  Returns one
    :class:`PhaseWindowStats` per window and phase, ordered by ascending
    window start then ascending phase name.  ``windows`` is validated before
    ``samples`` is consumed.

    Raises :class:`TypeError` when ``samples`` is not an iterable of samples
    or a window definition has the wrong shape, and :class:`ValueError` for
    malformed samples or invalid window definitions.
    """
    width, bounds = _normalize_windows(windows)
    if samples is None or isinstance(samples, (str, bytes, Mapping)):
        raise TypeError(f"samples must be an iterable of mappings or objects, got {type(samples).__name__}")
    grouped: dict[str, list[tuple[float, float]]] = {}
    for index, sample in enumerate(samples):
        phase, timestamp, latency = _parse_sample(sample, index)
        grouped.setdefault(phase, []).append((timestamp, latency))
    timestamps = [timestamp for entries in grouped.values() for timestamp, _ in entries]
    return _summarize(grouped, _resolve_windows(bounds, width, timestamps))


def _normalize_windows(windows: Iterable[Any]) -> tuple[float | None, tuple[tuple[float, float], ...]]:
    """Return ``(width, bounds)``: exactly one of the two is set."""
    if windows is None or isinstance(windows, (str, bytes, Mapping)):
        raise TypeError(f"windows must be an iterable of window definitions, got {type(windows).__name__}")
    definitions = list(windows)
    if definitions and all(_is_width(definition) for definition in definitions):
        if len(definitions) != 1:
            raise ValueError(f"windows: expected a single width or (start, end) pairs, got {len(definitions)} widths")
        return (_width_seconds(definitions[0]), ())
    normalized: list[tuple[float, float]] = []
    for index, definition in enumerate(definitions):
        if _is_width(definition):
            raise ValueError("windows: a width cannot be combined with (start, end) pairs")
        normalized.append(_bounds_window(definition, index))
    return None, tuple(normalized)


def _is_width(definition: Any) -> bool:
    return isinstance(definition, (int, float, timedelta)) and not isinstance(definition, bool)


def _width_seconds(definition: Any) -> float:
    if isinstance(definition, timedelta):
        width = definition.total_seconds()
    elif isinstance(definition, (int, float)) and not isinstance(definition, bool):
        width = float(definition)
    else:
        raise TypeError(
            f"windows: expected (start, end) pairs or one width in seconds, got {type(definition).__name__}"
        )
    if not math.isfinite(width) or width <= 0:
        raise ValueError(f"windows: width must be finite and > 0, got {definition!r}")
    return width


def _bounds_window(definition: Any, index: int) -> tuple[float, float]:
    if not isinstance(definition, (tuple, list)) or len(definition) != 2:
        raise TypeError(
            f"window {index}: expected a (start, end) pair, got {type(definition).__name__}"
        )
    start = _time_point(definition[0], index, "start")
    end = _time_point(definition[1], index, "end")
    if end <= start:
        raise ValueError(f"window {index}: end must be > start, got {definition!r}")
    return (start, end)


def _time_point(value: Any, index: int, name: str) -> float:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        value = value.timestamp()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"window {index}: {name} must be a number or datetime, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"window {index}: {name} must be finite and >= 0, got {value!r}")
    return float(value)


def _resolve_windows(
    bounds: tuple[tuple[float, float], ...],
    width: float | None,
    timestamps: list[float],
) -> tuple[tuple[float, float], ...]:
    if width is None:
        return tuple(sorted(bounds))
    if not timestamps:
        return ()
    start = min(timestamps)
    stop = max(timestamps)
    count = int(math.floor((stop - start) / width)) + 1
    return tuple((start + i * width, start + (i + 1) * width) for i in range(max(count, 1)))


def _parse_sample(sample: Any, index: int) -> tuple[str, float, float]:
    phase = _field(sample, index, "phase")
    if not isinstance(phase, str) or not phase.strip():
        raise ValueError(f"sample {index}: phase must be a non-empty string")
    timestamp = _epoch_seconds(_field(sample, index, "timestamp"), index)
    latency = _field(sample, index, "latency_ms")
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise ValueError(f"sample {index}: latency_ms must be a number")
    if not math.isfinite(latency) or latency < 0:
        raise ValueError(f"sample {index}: latency_ms must be finite and non-negative, got {latency!r}")
    return phase, timestamp, float(latency)


def _epoch_seconds(value: Any, index: int) -> float:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        value = value.timestamp()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"sample {index}: timestamp must be epoch seconds or a datetime")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"sample {index}: timestamp must be finite and non-negative, got {value!r}")
    return float(value)


def _field(sample: Any, index: int, name: str) -> Any:
    if isinstance(sample, Mapping):
        value = sample.get(name, _MISSING)
    else:
        value = getattr(sample, name, _MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"sample {index}: missing required field {name!r}")
    return value


def _nearest_rank(ordered: list[float], percentile: int) -> float:
    # Integer ceiling division keeps the rank exact for any window length.
    rank = -(-percentile * len(ordered) // 100)
    return ordered[rank - 1]


def _summarize(
    grouped: Mapping[str, list[tuple[float, float]]],
    windows: tuple[tuple[float, float], ...],
) -> list[PhaseWindowStats]:
    stats: list[PhaseWindowStats] = []
    previous: dict[str, tuple[float, float, float, float]] = {}
    for start, end in windows:
        for phase in sorted(grouped):
            latencies = sorted(latency for timestamp, latency in grouped[phase] if start <= timestamp < end)
            if not latencies:
                stats.append(
                    PhaseWindowStats(
                        phase=phase,
                        window_start=start,
                        window_end=end,
                        count=0,
                        p50=None,
                        p90=None,
                        p95=None,
                        p99=None,
                        regression_flags={key: False for key in _PERCENTILE_KEYS},
                        regression=False,
                    )
                )
                continue

            values = tuple(_nearest_rank(latencies, percentile) for percentile in PERCENTILES)
            prior = previous.get(phase)
            if prior is None:
                flags = {key: False for key in _PERCENTILE_KEYS}
            else:
                flags = {
                    key: current > earlier for key, earlier, current in zip(_PERCENTILE_KEYS, prior, values)
                }
            previous[phase] = values
            stats.append(
                PhaseWindowStats(
                    phase=phase,
                    window_start=start,
                    window_end=end,
                    count=len(latencies),
                    p50=values[0],
                    p90=values[1],
                    p95=values[2],
                    p99=values[3],
                    regression_flags=flags,
                    regression=any(flags.values()),
                )
            )
    return stats
