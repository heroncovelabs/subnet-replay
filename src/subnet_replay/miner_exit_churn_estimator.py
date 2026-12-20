"""Estimate miner exit churn from hotkey presence windows in a replay trace (pure stdlib).

Each event records that a miner hotkey was seen in the trace. ``events`` is
any iterable whose items are mappings or objects exposing:

``hotkey``
    Non-empty string identifying the miner.
``timestamp``
    Unix epoch seconds as a finite, non-negative ``int`` or ``float``
    (``bool`` rejected).

Any other fields are ignored and never appear in the report.

Presence windows
----------------
Time is cut into fixed windows of ``window_s`` seconds aligned to ``origin``:
window ``k`` covers ``[origin + k * window_s, origin + (k + 1) * window_s)``,
so an event exactly on a boundary belongs to the later window. A hotkey is
*present* in a window when at least one of its events falls inside it. The
report covers every window from the first to the last one holding an event,
including empty windows in between.

Churn
-----
For every window after the first, the hotkeys present in the previous window
are *at risk*; those absent from the current window have *exited* and those
present now but absent before have *entered*. Per window::

    exit_rate = exit_count / previous_present_count

which is ``None`` when the previous window was empty. The first window has no
predecessor: it reports no exits, every present hotkey as an entry and an
``exit_rate`` of ``None``. Across the trace::

    churn_rate            = total_exits / total_at_risk
    mean_window_exit_rate = mean of the defined per-window exit rates

both ``None`` when undefined. Rates are computed with exact fractions and
converted to ``float`` once, and window boundaries are derived exactly from
``origin`` and ``window_s``, so identical inputs always yield identical
reports whatever order the events were supplied in.

Options
-------
``options`` is ``None`` or a mapping with any of these keys (unknown keys are
rejected):

``window_s``  finite number ``> 0``, default :data:`DEFAULT_WINDOW_S`.
``origin``    finite number ``>= 0`` anchoring window boundaries, default ``0``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "DEFAULT_WINDOW_S",
    "ChurnWindow",
    "MinerExitChurnReport",
    "estimateMinerExitChurn",
]

#: Default presence window length in seconds.
DEFAULT_WINDOW_S = 3600.0

_OPTION_KEYS = frozenset({"window_s", "origin"})
_MISSING = object()


@dataclass(frozen=True)
class ChurnWindow:
    """Presence and churn of one window ``[start, end)``.

    ``exited`` and ``entered`` list hotkeys in sorted order.
    """

    index: int
    start: float
    end: float
    present_count: int
    retained_count: int
    exit_count: int
    entry_count: int
    exit_rate: float | None
    exited: tuple[str, ...]
    entered: tuple[str, ...]


@dataclass(frozen=True)
class MinerExitChurnReport:
    """Exit churn across the contiguous windows spanned by the trace."""

    window_s: float
    origin: float
    hotkey_count: int
    event_count: int
    windows: tuple[ChurnWindow, ...]
    total_exits: int
    total_at_risk: int
    churn_rate: float | None
    mean_window_exit_rate: float | None

    @property
    def window_count(self) -> int:
        return len(self.windows)


def estimateMinerExitChurn(
    events: Iterable[Any], options: Mapping[str, Any] | None = None
) -> MinerExitChurnReport:
    """Return the :class:`MinerExitChurnReport` for ``events``.

    See the module docstring for the event format, window boundaries and
    options. An empty ``events`` yields a report with no windows and ``None``
    rates. Raises :class:`TypeError` for a non-iterable ``events``, a
    non-mapping ``options`` or values of the wrong type, and
    :class:`ValueError` for missing fields, blank hotkeys, unknown option keys
    or out-of-range numbers.
    """
    window_s, origin = _options(options)
    observations = _parse_events(events)

    presence: dict[int, set[str]] = {}
    for hotkey, timestamp in observations:
        index = math.floor((timestamp - origin) / window_s)
        presence.setdefault(index, set()).add(hotkey)

    windows: list[ChurnWindow] = []
    if presence:
        previous: set[str] = set()
        for index in range(min(presence), max(presence) + 1):
            current = presence.get(index, set())
            windows.append(_window(index, origin, window_s, previous, current, first=not windows))
            previous = current

    transitions = windows[1:]
    total_exits = sum(window.exit_count for window in transitions)
    total_at_risk = sum(window.exit_count + window.retained_count for window in transitions)
    rates = [
        Fraction(window.exit_count, window.exit_count + window.retained_count)
        for window in transitions
        if window.exit_rate is not None
    ]
    return MinerExitChurnReport(
        window_s=float(window_s),
        origin=float(origin),
        hotkey_count=len({hotkey for hotkey, _ in observations}),
        event_count=len(observations),
        windows=tuple(windows),
        total_exits=total_exits,
        total_at_risk=total_at_risk,
        churn_rate=_rate(Fraction(total_exits), total_at_risk),
        mean_window_exit_rate=_rate(sum(rates, Fraction(0)), len(rates)),
    )


def _window(
    index: int, origin: Fraction, window_s: Fraction, previous: set[str], current: set[str], first: bool
) -> ChurnWindow:
    exited = previous - current
    entered = current - previous
    return ChurnWindow(
        index=index,
        start=float(origin + index * window_s),
        end=float(origin + (index + 1) * window_s),
        present_count=len(current),
        retained_count=len(previous & current),
        exit_count=len(exited),
        entry_count=len(entered),
        exit_rate=None if first else _rate(Fraction(len(exited)), len(previous)),
        exited=tuple(sorted(exited)),
        entered=tuple(sorted(entered)),
    )


def _rate(part: Fraction, whole: int) -> float | None:
    return float(part / whole) if whole else None


def _options(options: Mapping[str, Any] | None) -> tuple[Fraction, Fraction]:
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError(f"options must be a mapping or None, got {type(options).__name__}")
    unknown = sorted(str(key) for key in options if key not in _OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown option(s): {', '.join(unknown)}")
    window_s = _number(options.get("window_s", DEFAULT_WINDOW_S), "window_s")
    if window_s <= 0:
        raise ValueError("window_s must be a finite number > 0")
    origin = _number(options.get("origin", 0), "origin")
    if origin < 0:
        raise ValueError("origin must be a finite number >= 0")
    return window_s, origin


def _parse_events(events: Iterable[Any]) -> list[tuple[str, Fraction]]:
    if events is None or isinstance(events, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"events must be an iterable of mappings or objects, got {type(events).__name__}")
    try:
        items = list(events)
    except TypeError:
        raise TypeError(
            f"events must be an iterable of mappings or objects, got {type(events).__name__}"
        ) from None

    observations: list[tuple[str, Fraction]] = []
    for index, event in enumerate(items):
        hotkey = _field(event, "hotkey", index)
        if not isinstance(hotkey, str):
            raise TypeError(f"event {index}: hotkey must be a string, got {type(hotkey).__name__}")
        if not hotkey.strip():
            raise ValueError(f"event {index}: hotkey must be a non-empty string")
        timestamp = _number(_field(event, "timestamp", index), f"event {index}: timestamp")
        if timestamp < 0:
            raise ValueError(f"event {index}: timestamp must be a finite number >= 0")
        observations.append((hotkey, timestamp))
    return observations


def _field(event: Any, name: str, index: int) -> Any:
    value = event.get(name, _MISSING) if isinstance(event, Mapping) else getattr(event, name, _MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"event {index}: missing required field {name!r}")
    return value


def _number(value: Any, name: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return Fraction(value)
