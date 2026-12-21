"""Break down inconclusive verdicts by root cause with trend alerts (pure stdlib).

A verdict record is a mapping or an object with these fields:

* ``verdict``: Graded verdict label (required, non-empty string; compared after
  stripping and lower-casing). Only ``inconclusive`` records are counted.
* ``cause``: one of ``artifact`` (the public repo or private repo artifact was
  missing or malformed), ``platform`` (infrastructure failure) or ``verifier``
  (the Graded verifier itself failed). Required for inconclusive records.
* ``window``: integer window index, ``>= 0`` (required, ordered oldest first).

:func:`summarizeInconclusiveCauses` returns a :class:`CauseBreakdown` with one
:class:`CauseCount` per cause (always all three, ordered by descending count
then cause name) and one :class:`TrendAlert` per cause whose share of
inconclusive verdicts in the latest window rose by at least ``min_share_rise``
over the previous window with data. Alerts are ordered by descending rise, then
cause name.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CAUSES",
    "CauseBreakdown",
    "CauseCount",
    "TrendAlert",
    "summarizeInconclusiveCauses",
    "render_markdown",
]

CAUSES = ("artifact", "platform", "verifier")
INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class CauseCount:
    """Inconclusive verdicts attributed to one cause."""

    cause: str
    count: int
    share: float

    def to_dict(self) -> dict[str, Any]:
        return {"cause": self.cause, "count": self.count, "share": self.share}


@dataclass(frozen=True)
class TrendAlert:
    """A cause whose share rose between the two most recent windows."""

    cause: str
    previous_window: int
    latest_window: int
    previous_share: float
    latest_share: float
    rise: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "cause": self.cause,
            "previous_window": self.previous_window,
            "latest_window": self.latest_window,
            "previous_share": self.previous_share,
            "latest_share": self.latest_share,
            "rise": self.rise,
        }


@dataclass(frozen=True)
class CauseBreakdown:
    """Cause counts plus trend alerts."""

    total: int
    causes: tuple[CauseCount, ...]
    alerts: tuple[TrendAlert, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "causes": [c.to_dict() for c in self.causes],
            "alerts": [a.to_dict() for a in self.alerts],
        }


def summarizeInconclusiveCauses(
    records: Iterable[Any], min_share_rise: float = 0.2
) -> CauseBreakdown:
    """Classify inconclusive verdicts by cause and flag rising causes.

    Raises :class:`TypeError` when ``records`` is not an iterable of records
    and :class:`ValueError` for a malformed record or threshold.
    """
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of verdict records")
    if (
        isinstance(min_share_rise, bool)
        or not isinstance(min_share_rise, (int, float))
        or not math.isfinite(min_share_rise)
        or not 0 < min_share_rise <= 1
    ):
        raise ValueError("min_share_rise must be a finite number in (0, 1]")

    totals = {cause: 0 for cause in CAUSES}
    windows: dict[int, dict[str, int]] = {}
    for index, record in enumerate(records):
        if record is None:
            raise TypeError(f"record {index} must be a mapping or an object, got None")
        verdict = _field(record, "verdict", index)
        if not isinstance(verdict, str) or not verdict.strip():
            raise ValueError(f"record {index} 'verdict' must be a non-empty string")
        window = _field(record, "window", index)
        if isinstance(window, bool) or not isinstance(window, int) or window < 0:
            raise ValueError(f"record {index} 'window' must be an integer >= 0")
        if verdict.strip().lower() != INCONCLUSIVE:
            continue
        cause = _field(record, "cause", index)
        if not isinstance(cause, str) or cause.strip().lower() not in CAUSES:
            raise ValueError(f"record {index} 'cause' must be one of {', '.join(CAUSES)}")
        cause = cause.strip().lower()
        totals[cause] += 1
        windows.setdefault(window, {c: 0 for c in CAUSES})[cause] += 1

    total = sum(totals.values())
    counts = [
        CauseCount(c, totals[c], totals[c] / total if total else 0.0) for c in CAUSES
    ]
    counts.sort(key=lambda item: (-item.count, item.cause))

    alerts: list[TrendAlert] = []
    ordered = sorted(windows)
    if len(ordered) >= 2:
        prev_w, last_w = ordered[-2], ordered[-1]
        prev_n = sum(windows[prev_w].values())
        last_n = sum(windows[last_w].values())
        for cause in CAUSES:
            prev_share = windows[prev_w][cause] / prev_n
            last_share = windows[last_w][cause] / last_n
            rise = last_share - prev_share
            if rise >= min_share_rise - 1e-12:
                alerts.append(
                    TrendAlert(cause, prev_w, last_w, prev_share, last_share, rise)
                )
        alerts.sort(key=lambda a: (-a.rise, a.cause))
    return CauseBreakdown(total, tuple(counts), tuple(alerts))


def render_markdown(breakdown: CauseBreakdown) -> str:
    """Render a deterministic markdown report."""
    lines = [
        "# Inconclusive cause breakdown",
        "",
        f"Total inconclusive Graded verdicts: {breakdown.total}",
        "",
        "| Cause | Count | Share |",
        "| --- | ---: | ---: |",
    ]
    for item in breakdown.causes:
        lines.append(f"| {item.cause} | {item.count} | {item.share:.1%} |")
    lines.append("")
    if breakdown.alerts:
        lines.append("## Trend alerts")
        for a in breakdown.alerts:
            lines.append(
                f"- {a.cause}: share rose {a.previous_share:.1%} -> {a.latest_share:.1%}"
                f" (window {a.previous_window} -> {a.latest_window})"
            )
    else:
        lines.append("No trend alerts.")
    lines.extend(["", "The Ormas team"])
    return "\n".join(lines) + "\n"


def _field(record: Any, key: str, index: int) -> Any:
    if isinstance(record, Mapping):
        if key in record:
            return record[key]
    elif hasattr(record, key):
        return getattr(record, key)
    raise ValueError(f"record {index} is missing '{key}'")
