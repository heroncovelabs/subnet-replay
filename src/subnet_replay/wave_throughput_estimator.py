"""Estimate replay wave throughput in accepted outcomes per hour (pure stdlib).

A *wave* is a batch of submissions that is enqueued and later settles.  Each
wave is described by a :class:`WaveWindow` (or a mapping / object carrying the
same fields):

``wave_id``
    Non-empty string naming the wave.  It is shown verbatim in rendered text
    (non-printable characters are replaced with ``?``).
``enqueued_at``
    Unix epoch seconds (finite, non-negative ``int``/``float``, ``bool``
    rejected) or a :class:`~datetime.datetime` (naive datetimes are taken as
    UTC) at which the wave entered the queue.
``settled_at``
    The instant (same forms as ``enqueued_at``) at which the wave finished
    settling, or ``None`` while the wave is still open.  A settle timestamp
    must not precede the enqueue timestamp.
``accepted_count``
    Non-bool integer ``>= 0``: submissions accepted by the wave.  A settled
    wave counts its accepted outcomes whenever its occupied span is non-empty;
    an open wave contributes nothing when ``as_of`` is ``None``.

``settled_at`` may be omitted from a mapping, which makes the wave open.
Mappings may spell the accepted count ``accepted`` instead of
``accepted_count``.

:func:`estimate_wave_throughput` computes throughput as *accepted outcomes per
hour* over the **window** ``[window_start, window_end)``, the span from the
earliest occupied start to the latest occupied end:

* A **settled wave** occupies ``[enqueued_at, settled_at)``.  A zero-length
  wave (``settled_at == enqueued_at``) occupies nothing and is never counted.
* An **open wave** has ``settled_at is None``.  When a finite ``as_of`` is
  given it is clipped to ``[enqueued_at, as_of)``; when ``as_of`` is ``None``
  the open wave is ignored.  An open wave enqueued at or after ``as_of``
  occupies nothing and is not counted, though it remains in ``rows``.
* Overlapping waves never add time yet each wave counts its accepted outcomes
  once: the window spans from the earliest occupied start to the latest
  occupied end, and overlapping spans are coalesced by measure, so a wave
  wholly inside a longer one still counts its own outcomes and leaves the
  window unchanged.

Throughput is ``counted accepted / window_hours`` with
``window_hours = window_seconds / 3600``, and ``0.0`` when no wave is
occupied.  ``busy_seconds`` is the length of the union of the occupied spans;
it never exceeds ``window_seconds`` and ``idle_seconds`` is the gap inside the
window that no wave occupied.  Timestamps and elapsed time are reduced to
exact rationals through :class:`~decimal.Decimal` (never through a float
difference of two epoch values), so boundaries between streams are stable and
identical inputs always yield
identical output whatever order the waves were given in.  Rows are reported
in ``(enqueued_at, wave_id)`` order.  A wave whose occupied span is empty
(zero-length, or an open wave with no time before ``as_of``) still occupies
nothing in the window and counts no accepted outcomes.

:func:`render_wave_throughput` renders an estimate as plain ASCII text ending
with a newline: one line per wave, totals, the measured window and the
estimate in accepted outcomes per hour.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from typing import Any

__all__ = [
    "SECONDS_PER_HOUR",
    "WaveThroughputEstimate",
    "WaveThroughputRow",
    "WaveWindow",
    "estimate_wave_throughput",
    "format_wave_window",
    "render_wave_throughput",
]

SECONDS_PER_HOUR = 3600
_MICROSECONDS = 1_000_000

# Operations never round in this context, whatever the magnitude of the
# operands or the caller's global decimal context.
_EXACT = decimal.Context(prec=decimal.MAX_PREC)

_MISSING = object()


class _Window:
    """Validated internal form of a :class:`WaveWindow` (not part of the API)."""

    __slots__ = ("wave_id", "start", "end", "accepted_count")

    def __init__(self, wave_id: str, start: Fraction, end: Fraction | None, accepted_count: int) -> None:
        self.wave_id = wave_id
        self.start = start
        self.end = end
        self.accepted_count = accepted_count

    @property
    def open(self) -> bool:
        return self.end is None

    def occupied_end(self, cut_off: Fraction | None) -> Fraction | None:
        """Exclusive end of the occupied interval, or ``None`` when none is occupied."""
        if self.end is None:
            if cut_off is None or cut_off <= self.start:
                return None
            return cut_off
        if self.end <= self.start:
            return None
        return self.end


@dataclass(frozen=True)
class WaveWindow:
    """One wave's enqueue and settle timestamps and its accepted count.

    Values are validated and normalised on construction: timestamps become
    finite non-negative epoch seconds (a ``datetime`` is converted; naive
    datetimes are taken as UTC) as ``int`` or ``float`` and ``settled_at`` is
    ``None`` for a wave that is still open.  Invalid values raise
    :class:`TypeError` (wrong type for a field) or :class:`ValueError`
    (well-typed but out of range).
    """

    wave_id: str
    enqueued_at: int | float
    settled_at: int | float | None
    accepted_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.wave_id, str) or not self.wave_id.strip():
            raise ValueError(f"wave_id must be a non-empty string, got {self.wave_id!r}")
        enqueued = _epoch_seconds(self.enqueued_at, "enqueued_at")
        settled = None if self.settled_at is None else _epoch_seconds(self.settled_at, "settled_at")
        if settled is not None and _exact(settled) < _exact(enqueued):
            raise ValueError(
                f"settled_at must be >= enqueued_at, got {self.settled_at!r} < {self.enqueued_at!r}"
            )
        accepted = _count(self.accepted_count, "accepted_count")
        object.__setattr__(self, "enqueued_at", enqueued)
        object.__setattr__(self, "settled_at", settled)
        object.__setattr__(self, "accepted_count", accepted)

    @property
    def open(self) -> bool:
        """``True`` while the wave has not settled (``settled_at is None``)."""
        return self.settled_at is None

    @property
    def duration_seconds(self) -> float:
        """Settle minus enqueue in seconds (``0.0`` while the wave is open)."""
        if self.settled_at is None:
            return 0.0
        return float(_exact(self.settled_at) - _exact(self.enqueued_at))


@dataclass(frozen=True)
class WaveThroughputRow:
    """How one wave contributed to a :class:`WaveThroughputEstimate`."""

    wave_id: str
    enqueued_at: float
    settled_at: float | None
    accepted_count: int
    open: bool
    included: bool
    accepted: int
    occupied_seconds: float

    @property
    def duration_seconds(self) -> float:
        """Settle minus enqueue in seconds (``0.0`` while the wave is open)."""
        if self.settled_at is None:
            return 0.0
        return float(_exact(self.settled_at) - _exact(self.enqueued_at))


@dataclass(frozen=True)
class WaveThroughputEstimate:
    """Wave throughput estimate; see the module docstring for the definitions."""

    as_of: float | None
    wave_count: int
    settled_wave_count: int
    open_wave_count: int
    included_wave_count: int
    accepted_total: int
    counted_accepted: int
    open_accepted: int
    window_start: float | None
    window_end: float | None
    window_seconds: float
    busy_seconds: float
    accepted_per_hour: float
    rows: tuple[WaveThroughputRow, ...]

    @property
    def window_hours(self) -> float:
        """Length of the measured window in hours."""
        return self.window_seconds / SECONDS_PER_HOUR

    @property
    def idle_seconds(self) -> float:
        """Time inside the measured window covered by no occupied wave."""
        idle = _exact(self.window_seconds) - _exact(self.busy_seconds)
        return max(0.0, float(idle))

    def __str__(self) -> str:
        return render_wave_throughput(self)


def estimate_wave_throughput(windows: Iterable[Any], *, as_of: Any) -> WaveThroughputEstimate:
    """Estimate accepted-per-hour throughput of ``windows`` as seen at ``as_of``.

    ``windows`` is an iterable of :class:`WaveWindow` instances, mappings, or
    objects supplying the same fields (``wave_id``, ``enqueued_at``,
    ``settled_at``, ``accepted_count``; mappings may use ``accepted`` instead
    of ``accepted_count``).

    ``as_of`` is required and keyword-only: ``None`` ignores every open wave,
    otherwise it is a timestamp (epoch seconds or ``datetime``, never ``bool``)
    at which open waves are clipped to ``[enqueued_at, as_of)``.  It must not
    precede any open wave's enqueue timestamp; settled waves keep their own
    window whatever ``as_of`` is.

    Raises :class:`TypeError` when ``windows`` is not an iterable of windows or
    a field has the wrong type, and :class:`ValueError` when a wave or
    ``as_of`` is invalid or a ``wave_id`` is duplicated.  The returned
    :class:`WaveThroughputEstimate` is independent of the order of ``windows``
    and always identical for identical inputs.
    """
    cut_off = None if as_of is None else _exact(_epoch_seconds(as_of, "as_of"))
    if windows is None or isinstance(windows, (str, bytes, Mapping)):
        raise TypeError(f"windows must be an iterable of windows, got {type(windows).__name__}")

    parsed: list[_Window] = []
    seen: set[str] = set()
    for index, window in enumerate(windows):
        item = _parse_window(window, index)
        if item.wave_id in seen:
            raise ValueError(f"windows[{index}]: duplicate wave_id {item.wave_id!r}")
        seen.add(item.wave_id)
        if cut_off is not None and item.open and item.start > cut_off:
            raise ValueError(
                f"windows[{index}]: enqueued_at {float(item.start)!r} is after as_of {float(cut_off)!r}"
            )
        parsed.append(item)

    parsed.sort(key=lambda item: (item.start, item.wave_id))

    spans: list[tuple[Fraction, Fraction, int]] = []
    rows: list[WaveThroughputRow] = []
    for item in parsed:
        included = not item.open or cut_off is not None
        end = item.occupied_end(cut_off)
        counted = item.accepted_count if end is not None and included else 0
        if end is not None:
            spans.append((item.start, end, counted))
        rows.append(
            WaveThroughputRow(
                wave_id=item.wave_id,
                enqueued_at=float(item.start),
                settled_at=None if item.end is None else float(item.end),
                accepted_count=item.accepted_count,
                open=item.open,
                included=included,
                accepted=counted,
                occupied_seconds=0.0 if end is None else float(end - item.start),
            )
        )

    busy, window_start, window_end, counted = _coalesce(spans)
    window = window_end - window_start
    window_seconds = float(window)
    rate = counted / (window_seconds / SECONDS_PER_HOUR) if window_seconds > 0 else 0.0
    return WaveThroughputEstimate(
        as_of=None if cut_off is None else float(cut_off),
        wave_count=len(rows),
        settled_wave_count=sum(1 for row in rows if not row.open),
        open_wave_count=sum(1 for row in rows if row.open),
        included_wave_count=sum(1 for row in rows if row.included),
        accepted_total=sum(row.accepted_count for row in rows),
        counted_accepted=counted,
        open_accepted=sum(row.accepted_count for row in rows if row.open),
        window_start=None if window <= 0 else float(window_start),
        window_end=None if window <= 0 else float(window_end),
        window_seconds=window_seconds,
        busy_seconds=float(busy),
        accepted_per_hour=rate,
        rows=tuple(rows),
    )


def format_wave_window(window: Any) -> str:
    """Return one plain-text line describing a single wave window (no newline).

    Accepts a :class:`WaveWindow` or a mapping/object with the same fields and
    renders its id, enqueue instant, settle instant in UTC (or ``open``) and
    its accepted count.
    """
    item = _parse_window(window, 0)
    enqueued = _utc_text(item.start)
    settled = "open" if item.end is None else _utc_text(item.end)
    return f"wave {_clean(item.wave_id)}: enqueued {enqueued}, settled {settled}, accepted {item.accepted_count}"


def render_wave_throughput(estimate: WaveThroughputEstimate) -> str:
    """Render ``estimate`` as plain terminal text ending with a newline.

    The text is ASCII apart from user-supplied wave ids, in which non-printable
    characters are replaced with ``?``.  Identical estimates always render
    byte-identical output.
    """
    if not isinstance(estimate, WaveThroughputEstimate):
        raise TypeError(f"estimate must be a WaveThroughputEstimate, got {type(estimate).__name__}")
    lines: list[str] = []
    if not estimate.rows:
        lines.append("Wave throughput: no waves")
    else:
        table = [
            [
                _clean(row.wave_id),
                _utc_text(_exact(row.enqueued_at)),
                "open" if row.open else _utc_text(_exact(row.settled_at)),
                str(row.accepted_count),
                "yes" if row.included else "no",
                str(row.accepted),
                f"{row.occupied_seconds:.3f}",
            ]
            for row in estimate.rows
        ]
        lines += _text_table(
            ["Wave", "Enqueued (UTC)", "Settled (UTC)", "Accepted", "Included", "Counted", "Occupied (s)"], table
        )

    lines.append("")
    lines.append(
        f"Waves: {estimate.wave_count} "
        f"({estimate.settled_wave_count} settled, {estimate.open_wave_count} open)"
    )
    if estimate.open_wave_count:
        if estimate.as_of is None:
            lines.append("Open waves: ignored (as_of is None)")
        else:
            lines.append(f"Open waves: clipped to as_of {_utc_text(_exact(estimate.as_of))}")
    lines.append(f"Accepted: {estimate.counted_accepted} of {estimate.accepted_total}")
    if estimate.window_start is None or estimate.window_end is None:
        lines.append("Window: none")
    else:
        lines.append(
            f"Window: {estimate.window_seconds:.3f}s "
            f"({_utc_text(_exact(estimate.window_start))} .. "
            f"{_utc_text(_exact(estimate.window_end))})"
        )
        lines.append(f"Busy: {estimate.busy_seconds:.3f}s")
    lines.append(f"Throughput: {estimate.accepted_per_hour:.2f} accepted/hour")
    return "\n".join(lines) + "\n"


def _parse_window(window: Any, index: int) -> _Window:
    if isinstance(window, WaveWindow):
        return _Window(
            window.wave_id,
            _exact(window.enqueued_at),
            None if window.settled_at is None else _exact(window.settled_at),
            window.accepted_count,
        )
    label = f"window {index}"
    wave_id = _field(window, label, "wave_id")
    enqueued = _field(window, label, "enqueued_at")
    settled = _field(window, label, "settled_at", allow_none=True, optional=True)
    accepted = _field(window, label, "accepted_count", "accepted")

    if not isinstance(wave_id, str) or not wave_id.strip():
        raise ValueError(f"{label}: wave_id must be a non-empty string")
    start = _exact(_epoch_seconds(enqueued, f"{label}: enqueued_at"))
    end = None if settled is None else _exact(_epoch_seconds(settled, f"{label}: settled_at"))
    if end is not None and end < start:
        raise ValueError(f"{label}: settled_at must be >= enqueued_at")
    accepted_count = _count(accepted, f"{label}: accepted_count")
    return _Window(wave_id, start, end, accepted_count)


def _field(
    window: Any,
    label: str,
    name: str,
    alias: str | None = None,
    *,
    allow_none: bool = False,
    optional: bool = False,
) -> Any:
    """Fetch ``name`` (falling back to ``alias``) from a mapping or object.

    The first of ``name`` and ``alias`` that is present wins, even when its
    value is ``None``.  ``None`` is rejected unless ``allow_none`` is set; a
    missing field is rejected unless ``optional`` is set (then ``None``).
    """
    value = _MISSING
    found = False
    for key in (name, alias):
        if key is None:
            continue
        if isinstance(window, Mapping):
            if key in window:
                value = window[key]
                found = True
                break
        elif hasattr(window, key):
            value = getattr(window, key)
            found = True
            break
    if not found:
        if optional:
            return None
        raise ValueError(f"{label}: missing required field {name!r}")
    if not allow_none and value is None:
        raise ValueError(f"{label}: {name} must not be None")
    return value


def _epoch_seconds(value: Any, name: str) -> int | float:
    """Validate a timestamp and return epoch seconds (int timestamps stay int)."""
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        value = moment.timestamp()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be epoch seconds or a datetime, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return value


def _count(value: Any, name: str) -> int:
    """Validate a non-negative, non-bool integer count."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return value


def _exact(seconds: int | float | Fraction) -> Fraction:
    """Exact epoch seconds, truncated to microsecond resolution."""
    if isinstance(seconds, Fraction):  # pragma: no cover - internal callers pass numbers
        return seconds
    text = repr(seconds) if isinstance(seconds, float) else str(seconds)
    scaled = _EXACT.scaleb(Decimal(text), 6)
    return Fraction(int(scaled.to_integral_value(rounding=decimal.ROUND_FLOOR)), _MICROSECONDS)


def _coalesce(spans: list[tuple[Fraction, Fraction, int]]) -> tuple[Fraction, Fraction, Fraction, int]:
    """Return ``(busy, window_start, window_end, counted)`` for occupied spans.

    ``busy`` is the length of the union of the half-open spans, the window is
    the span from the earliest start to the latest end, and ``counted`` is the
    sum of the accepted counts of the spans (each wave counts once, whatever
    the overlap).  When ``spans`` is empty every value is zero.
    """
    if not spans:
        return Fraction(0), Fraction(0), Fraction(0), 0
    ordered = sorted(spans, key=lambda span: (span[0], span[1]))
    busy = Fraction(0)
    run_start, run_end = ordered[0][0], ordered[0][1]
    for start, end, _ in ordered[1:]:
        if start > run_end:
            busy += run_end - run_start
            run_start, run_end = start, end
        elif end > run_end:
            run_end = end
        # else: the span is contained in the current run and adds no time.
    busy += run_end - run_start
    window_start = ordered[0][0]
    window_end = max(end for _, end, _ in ordered)
    counted = sum(count for _, _, count in ordered)
    return busy, window_start, window_end, counted


def _utc_text(seconds: Fraction) -> str:
    """Render exact epoch seconds as ``YYYY-MM-DDTHH:MM:SSZ`` without rounding."""
    whole = seconds.numerator // seconds.denominator
    moment = datetime.fromtimestamp(whole, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(text: str) -> str:
    """Replace non-printable characters (including escapes) with ``?``."""
    return "".join(ch if ch.isprintable() else "?" for ch in text)


def _text_table(header: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(row[col]) for row in [header, *rows]) for col in range(len(header))]

    def render(cells: list[str]) -> str:
        return "  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip()

    return [render(header), "  ".join("-" * width for width in widths)] + [render(row) for row in rows]
