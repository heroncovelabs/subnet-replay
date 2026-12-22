"""Deterministic per-miner uptime continuity analysis over heartbeats (stdlib only).

A heartbeat is a mapping or an object carrying:

* ``miner_id``: non-empty string;
* ``timestamp`` (or ``ts_ms``): finite number ``>= 0``. ``timestamp`` wins when
  both are present. Any time unit works if all values and options share it.

Options (all optional, same unit as the timestamps):

* ``expected_interval``: nominal time between heartbeats, ``> 0`` (default 60);
* ``tolerance``: allowed jitter, ``>= 0`` (default 0);
* ``continuity_threshold``: longest silence that keeps an uptime window open,
  ``>= expected_interval + tolerance`` (default: exactly that sum).

For consecutive heartbeats of one miner, a silence strictly longer than
``expected_interval + tolerance`` is a *gap*. A gap strictly longer than
``continuity_threshold`` is also a *continuity gap*: it ends the current uptime
window and the next heartbeat opens a new one. Shorter gaps are reported but
count as uptime. A window made of a single heartbeat has zero duration.

Only the span between a miner's first and last heartbeat is judged; the wall
clock is never read. Input order does not matter, repeated timestamps form no
gap, and reports are ordered by ``miner_id``. Arithmetic is done on the decimal
form of each number, so boundaries such as ``0.1`` steps compare exactly.
Raises :class:`TypeError` for non-mapping options and :class:`ValueError` for
malformed heartbeats or option values.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Iterable

__all__ = ["MinerUptimeReport", "UptimeGap", "UptimeWindow", "analyzeMinerUptime"]

_DEFAULT_INTERVAL = 60
_OPTION_KEYS = ("expected_interval", "tolerance", "continuity_threshold")


@dataclass(frozen=True)
class UptimeGap:
    """A silence longer than expected between two consecutive heartbeats.

    ``start`` and ``end`` are the surrounding heartbeat times.
    ``missed_heartbeats`` counts the nominal beats strictly inside the gap.
    ``breaks_continuity`` marks a continuity gap.
    """

    miner_id: str
    start: float
    end: float
    duration: float
    missed_heartbeats: int
    breaks_continuity: bool


@dataclass(frozen=True)
class UptimeWindow:
    """A run of heartbeats uninterrupted by any continuity gap."""

    start: float
    end: float
    duration: float
    heartbeat_count: int


@dataclass(frozen=True)
class MinerUptimeReport:
    """Uptime summary for one miner.

    ``uptime`` is the total window duration, ``observed_span`` runs from the
    first to the last heartbeat, and ``uptime_ratio`` is their quotient (1.0
    when the span is zero). ``gaps`` includes every entry of
    ``continuity_gaps``.
    """

    miner_id: str
    heartbeat_count: int
    windows: tuple[UptimeWindow, ...]
    gaps: tuple[UptimeGap, ...]
    continuity_gaps: tuple[UptimeGap, ...]
    uptime: float
    observed_span: float
    uptime_ratio: float

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a plain mapping (friendly to JSON export)."""
        return asdict(self)


def analyzeMinerUptime(
    heartbeats: Iterable[Any],
    options: Mapping[str, Any] | None = None,
) -> list[MinerUptimeReport]:
    """Return one :class:`MinerUptimeReport` per miner, ordered by ``miner_id``."""
    interval, gap_limit, break_limit = _parse_options(options)

    series: dict[str, list[Fraction]] = {}
    for index, beat in enumerate(heartbeats):
        miner_id = _field(beat, "miner_id")
        if not isinstance(miner_id, str) or not miner_id:
            raise ValueError(f"heartbeat {index} needs a non-empty string 'miner_id'")
        raw = _field(beat, "timestamp")
        if raw is None:
            raw = _field(beat, "ts_ms")
        series.setdefault(miner_id, []).append(_number(raw, f"heartbeat {index} timestamp"))

    return [
        _analyze_series(miner_id, sorted(series[miner_id]), interval, gap_limit, break_limit)
        for miner_id in sorted(series)
    ]


def _analyze_series(
    miner_id: str,
    times: list[Fraction],
    interval: Fraction,
    gap_limit: Fraction,
    break_limit: Fraction,
) -> MinerUptimeReport:
    windows: list[UptimeWindow] = []
    gaps: list[UptimeGap] = []
    uptime = Fraction(0)
    first = 0  # index of the heartbeat that opened the current window

    def close_window(last: int) -> None:
        nonlocal uptime
        start, end = times[first], times[last]
        uptime += end - start
        windows.append(UptimeWindow(float(start), float(end), float(end - start), last - first + 1))

    for position in range(1, len(times)):
        previous, current = times[position - 1], times[position]
        delta = current - previous
        if delta <= gap_limit:
            continue
        breaks = delta > break_limit
        gaps.append(
            UptimeGap(
                miner_id=miner_id,
                start=float(previous),
                end=float(current),
                duration=float(delta),
                missed_heartbeats=math.ceil(delta / interval) - 1,
                breaks_continuity=breaks,
            )
        )
        if breaks:
            close_window(position - 1)
            first = position
    close_window(len(times) - 1)

    span = times[-1] - times[0]
    return MinerUptimeReport(
        miner_id=miner_id,
        heartbeat_count=len(times),
        windows=tuple(windows),
        gaps=tuple(gaps),
        continuity_gaps=tuple(gap for gap in gaps if gap.breaks_continuity),
        uptime=float(uptime),
        observed_span=float(span),
        uptime_ratio=float(uptime / span) if span else 1.0,
    )


def _parse_options(options: Mapping[str, Any] | None) -> tuple[Fraction, Fraction, Fraction]:
    """Return ``(expected_interval, gap_limit, continuity_limit)``."""
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError("options must be a mapping or None")
    unknown = sorted(str(key) for key in options if key not in _OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown option(s): {', '.join(unknown)}")

    interval = _number(options.get("expected_interval", _DEFAULT_INTERVAL), "expected_interval")
    if interval <= 0:
        raise ValueError("expected_interval must be positive")
    gap_limit = interval + _number(options.get("tolerance", 0), "tolerance")
    threshold = options.get("continuity_threshold")
    if threshold is None:
        return interval, gap_limit, gap_limit
    break_limit = _number(threshold, "continuity_threshold")
    if break_limit < gap_limit:
        raise ValueError("continuity_threshold must be >= expected_interval + tolerance")
    return interval, gap_limit, break_limit


def _field(beat: Any, key: str) -> Any:
    if isinstance(beat, Mapping):
        return beat.get(key)
    return getattr(beat, key, None)


def _number(value: Any, label: str) -> Fraction:
    """Validate a finite non-negative number and return its exact decimal value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite non-negative number")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite non-negative number")
    return Fraction(repr(number)) if isinstance(value, float) else Fraction(int(value))
