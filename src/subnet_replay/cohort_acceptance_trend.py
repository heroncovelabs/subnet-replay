"""Rolling acceptance-rate trends across anonymized cohorts (pure stdlib).

Events may be mappings or objects supplying:

``cohort``
    A non-empty string identifying the (already anonymized) cohort.
``timestamp``
    Unix epoch seconds (finite, non-negative ``int``/``float``) or a
    :class:`~datetime.datetime`; naive datetimes are taken as UTC.
``accepted``
    A ``bool`` telling whether the submission was accepted.

:func:`compute_acceptance_trends` groups events per cohort into UTC ``day``
or ``hour`` buckets spanning the cohort's first to last event, with no gaps.
Each bucket's rate is the rolling acceptance rate over the trailing
``window`` buckets (``None`` when those buckets hold no events). A
regression is flagged when the rate falls by strictly more than
``REGRESSION_THRESHOLD_PP`` percentage points between two consecutive known
rates; drops are compared with exact fractions so boundaries are stable.

:func:`render_trend_markdown` renders the rows as a Markdown table with an
ASCII sparkline per cohort. Rows are ordered by cohort, so identical inputs
always yield identical output.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from typing import Any

__all__ = ["CohortTrendRow", "compute_acceptance_trends", "render_trend_markdown"]

REGRESSION_THRESHOLD_PP = 10
SPARK_LEVELS = ".:-=+*#@"
SPARK_MISSING = "_"

_BUCKET_SECONDS = {"day": 86400, "hour": 3600}
_MISSING = object()


@dataclass(frozen=True)
class CohortTrendRow:
    """Acceptance trend of one cohort; per-bucket tuples share one order."""

    cohort: str
    buckets: tuple[str, ...]
    totals: tuple[int, ...]
    accepted: tuple[int, ...]
    rates: tuple[float | None, ...]
    max_drop_pp: float
    max_drop_bucket: str | None
    regression: bool
    sparkline: str

    @property
    def total_events(self) -> int:
        return sum(self.totals)

    @property
    def total_accepted(self) -> int:
        return sum(self.accepted)


def compute_acceptance_trends(
    events: Iterable[Any], *, bucket: str = "day", window: int = 1
) -> list[CohortTrendRow]:
    """Compute one :class:`CohortTrendRow` per cohort, ordered by cohort.

    Raises :class:`ValueError` for an unknown ``bucket``, a ``window`` that is
    not an int >= 1, or missing/invalid event values, and :class:`TypeError`
    for a non-iterable ``events``.
    """
    if bucket not in _BUCKET_SECONDS:
        raise ValueError(f"bucket must be 'day' or 'hour', got {bucket!r}")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be an int >= 1, got {window!r}")
    if events is None or isinstance(events, (str, bytes, Mapping)):
        raise TypeError("events must be an iterable of events")

    size = _BUCKET_SECONDS[bucket]
    counts: dict[str, dict[int, list[int]]] = {}
    for index, event in enumerate(events):
        cohort, seconds, accepted = _extract_event(event, index)
        slot = counts.setdefault(cohort, {}).setdefault(seconds // size, [0, 0])
        slot[0] += 1
        slot[1] += int(accepted)

    return [_build_row(cohort, counts[cohort], size, window) for cohort in sorted(counts)]


def render_trend_markdown(rows: Iterable[CohortTrendRow]) -> str:
    """Render ``rows`` as a Markdown table ending with a newline."""
    lines = [
        "| Cohort | Buckets | Events | Accepted | First | Last | Max drop (pp) | Trend | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for row in rows:
        known = [rate for rate in row.rates if rate is not None]
        span = row.buckets[0] if len(row.buckets) == 1 else f"{row.buckets[0]}..{row.buckets[-1]}"
        status = f"REGRESSION @ {row.max_drop_bucket}" if row.regression else "ok"
        lines.append(
            f"| {_escape_cell(row.cohort)} | {span} | {row.total_events} | {row.total_accepted} "
            f"| {_percent(known[0] if known else None)} | {_percent(known[-1] if known else None)} "
            f"| {row.max_drop_pp:.1f} | `{row.sparkline}` | {status} |"
        )
    return "\n".join(lines) + "\n"


def _build_row(cohort: str, slots: dict[int, list[int]], size: int, window: int) -> CohortTrendRow:
    indices = range(min(slots), max(slots) + 1)
    totals = tuple(slots.get(i, [0, 0])[0] for i in indices)
    accepted = tuple(slots.get(i, [0, 0])[1] for i in indices)

    fractions: list[Fraction | None] = []
    for position in range(len(totals)):
        start = max(0, position - window + 1)
        total = sum(totals[start : position + 1])
        fractions.append(Fraction(sum(accepted[start : position + 1]), total) if total else None)

    labels = tuple(_bucket_label(i * size, size) for i in indices)
    max_drop = Fraction(0)
    max_drop_bucket = None
    previous = None
    for label, rate in zip(labels, fractions):
        if rate is None:
            continue
        if previous is not None and previous - rate > max_drop:
            max_drop = previous - rate
            max_drop_bucket = label
        previous = rate

    rates = tuple(None if rate is None else float(rate) for rate in fractions)
    return CohortTrendRow(
        cohort=cohort,
        buckets=labels,
        totals=totals,
        accepted=accepted,
        rates=rates,
        max_drop_pp=float(max_drop * 100),
        max_drop_bucket=max_drop_bucket,
        regression=max_drop * 100 > REGRESSION_THRESHOLD_PP,
        sparkline="".join(_spark_char(rate) for rate in rates),
    )


def _extract_event(event: Any, index: int) -> tuple[str, int, bool]:
    cohort = _field(event, index, "cohort")
    timestamp = _field(event, index, "timestamp")
    accepted = _field(event, index, "accepted")
    if not isinstance(cohort, str) or not cohort.strip():
        raise ValueError(f"event {index}: cohort must be a non-empty string")
    if not isinstance(accepted, bool):
        raise ValueError(f"event {index}: accepted must be a bool")
    return cohort, _epoch_seconds(timestamp, index), accepted


def _field(event: Any, index: int, name: str) -> Any:
    if isinstance(event, Mapping):
        value = event.get(name, _MISSING)
    else:
        value = getattr(event, name, _MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"event {index}: missing required field {name!r}")
    return value


def _epoch_seconds(timestamp: Any, index: int) -> int:
    if isinstance(timestamp, datetime):
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        timestamp = timestamp.timestamp()
    elif isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)):
        raise ValueError(f"event {index}: timestamp must be epoch seconds or a datetime")
    if not math.isfinite(timestamp) or timestamp < 0:
        raise ValueError(f"event {index}: timestamp must be finite and non-negative, got {timestamp!r}")
    return math.floor(timestamp)


def _bucket_label(seconds: int, size: int) -> str:
    moment = datetime.fromtimestamp(seconds, tz=timezone.utc)
    return moment.strftime("%Y-%m-%d") if size == _BUCKET_SECONDS["day"] else moment.strftime("%Y-%m-%dT%H:00Z")


def _spark_char(rate: float | None) -> str:
    if rate is None:
        return SPARK_MISSING
    return SPARK_LEVELS[min(int(rate * len(SPARK_LEVELS)), len(SPARK_LEVELS) - 1)]


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate * 100:.1f}%"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
