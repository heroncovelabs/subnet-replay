"""Graded task size-class calibration validator (pure stdlib).

Graded tasks from the public repo and the private repo are binned into the
size classes ``S``, ``M`` and ``L``.  A calibration is sound when larger
classes take at least as long and settle at least as high as smaller ones.
This module checks that the empirical wall times and settled bands stay
monotonically ordered across the classes.

Observations
------------
``observations`` is an ordered iterable of mappings or objects exposing the
fields below (a mapping key is preferred, then an attribute of the same
name).  Other fields are ignored and inputs are never mutated.

``size_class`` (required)
    ``"S"``, ``"M"`` or ``"L"``; case-insensitive, surrounding whitespace is
    stripped.
``wall_time_s`` (required)
    Finite, strictly positive wall time in seconds.
``settled_low`` / ``settled_high`` (required)
    Finite, non-negative bounds of the settled band, ``low <= high``.

Ordering
--------
For every class with observations the bin reports the median wall time and
the median band bounds.  Each of the three metrics (:data:`METRICS`) must be
non-decreasing from ``S`` to ``M`` to ``L`` (strictly increasing with
``strict=True``).  Classes without observations are reported as missing and
skipped, so the remaining present classes are still compared in order.
``calibrated`` is ``True`` only when no class is missing and no ordering
violation was found.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from statistics import median
from typing import Any

__all__ = [
    "METRICS",
    "SIGNATURE",
    "SIZE_CLASSES",
    "CalibrationReport",
    "OrderingViolation",
    "SizeClassBin",
    "format_calibration_report",
    "validate_calibration_bins",
]

#: Size classes, smallest first.
SIZE_CLASSES = ("S", "M", "L")
#: Per-bin metrics that must stay ordered across size classes.
METRICS = ("wall_time_s", "settled_low", "settled_high")
#: Sign-off appended to rendered reports.
SIGNATURE = "The Ormas team"

_MISSING = object()


@dataclass(frozen=True)
class SizeClassBin:
    """Empirical summary of one size class."""

    size_class: str
    count: int
    wall_time_s: float
    settled_low: float
    settled_high: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "size_class": self.size_class,
            "count": self.count,
            "wall_time_s": self.wall_time_s,
            "settled_low": self.settled_low,
            "settled_high": self.settled_high,
        }


@dataclass(frozen=True)
class OrderingViolation:
    """A metric that fails to grow from a smaller to a larger size class."""

    metric: str
    smaller_class: str
    larger_class: str
    smaller_value: float
    larger_value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "smaller_class": self.smaller_class,
            "larger_class": self.larger_class,
            "smaller_value": self.smaller_value,
            "larger_value": self.larger_value,
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Result of :func:`validate_calibration_bins`."""

    bins: tuple[SizeClassBin, ...]
    missing_classes: tuple[str, ...]
    violations: tuple[OrderingViolation, ...]
    strict: bool

    @property
    def calibrated(self) -> bool:
        """True when every class is present and every metric is ordered."""
        return not self.missing_classes and not self.violations

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibrated": self.calibrated,
            "strict": self.strict,
            "bins": [item.to_dict() for item in self.bins],
            "missing_classes": list(self.missing_classes),
            "violations": [item.to_dict() for item in self.violations],
        }


def validate_calibration_bins(observations: Iterable[Any], *, strict: bool = False) -> CalibrationReport:
    """Bin Graded observations by size class and check monotonic ordering.

    Raises :class:`TypeError` when ``observations`` is not an ordered iterable
    of mappings or objects or a field has the wrong type, and
    :class:`ValueError` for an unknown size class, a missing field, a
    non-finite or out-of-range value, or an inverted settled band.
    """
    if not isinstance(strict, bool):
        raise TypeError(f"strict must be a bool, got {type(strict).__name__}")
    if observations is None or isinstance(observations, (str, bytes, bytearray, Mapping, set, frozenset)):
        raise TypeError(f"observations must be an ordered iterable, got {type(observations).__name__}")
    try:
        items = list(observations)
    except TypeError:
        raise TypeError(f"observations must be an ordered iterable, got {type(observations).__name__}") from None

    grouped: dict[str, list[tuple[float, float, float]]] = {name: [] for name in SIZE_CLASSES}
    for index, entry in enumerate(items):
        size_class, row = _parse(entry, index)
        grouped[size_class].append(row)

    bins = tuple(
        SizeClassBin(
            size_class=name,
            count=len(rows),
            wall_time_s=float(median(row[0] for row in rows)),
            settled_low=float(median(row[1] for row in rows)),
            settled_high=float(median(row[2] for row in rows)),
        )
        for name, rows in grouped.items()
        if rows
    )
    missing = tuple(name for name, rows in grouped.items() if not rows)
    return CalibrationReport(bins=bins, missing_classes=missing, violations=_violations(bins, strict), strict=strict)


def format_calibration_report(report: CalibrationReport) -> str:
    """Render ``report`` as a short plain-text summary signed by the team."""
    status = "calibrated" if report.calibrated else "NOT calibrated"
    lines = [f"Graded size-class calibration: {status}"]
    for item in report.bins:
        lines.append(
            f"- {item.size_class}: n={item.count} wall_time_s={item.wall_time_s:g} "
            f"settled_band=[{item.settled_low:g}, {item.settled_high:g}]"
        )
    if report.missing_classes:
        lines.append(f"Missing classes: {', '.join(report.missing_classes)}")
    for violation in report.violations:
        lines.append(
            f"Violation: {violation.metric} {violation.smaller_class}={violation.smaller_value:g} "
            f"vs {violation.larger_class}={violation.larger_value:g}"
        )
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)


def _violations(bins: tuple[SizeClassBin, ...], strict: bool) -> tuple[OrderingViolation, ...]:
    found: list[OrderingViolation] = []
    for metric in METRICS:
        for smaller, larger in zip(bins, bins[1:]):
            low = getattr(smaller, metric)
            high = getattr(larger, metric)
            if high < low or (strict and high == low):
                found.append(OrderingViolation(metric, smaller.size_class, larger.size_class, low, high))
    return tuple(found)


def _parse(entry: Any, index: int) -> tuple[str, tuple[float, float, float]]:
    where = f"observation {index}"
    if entry is None or isinstance(entry, (str, bytes, bytearray, bool, int, float)):
        raise TypeError(f"{where} must be a mapping or object, got {type(entry).__name__}")
    raw_class = _field(entry, "size_class", where)
    if not isinstance(raw_class, str):
        raise TypeError(f"{where}: size_class must be a string, got {type(raw_class).__name__}")
    size_class = raw_class.strip().upper()
    if size_class not in SIZE_CLASSES:
        raise ValueError(f"{where}: size_class must be one of {', '.join(SIZE_CLASSES)}, got {raw_class!r}")
    wall_time = _number(entry, "wall_time_s", where)
    if wall_time <= 0:
        raise ValueError(f"{where}: wall_time_s must be positive, got {wall_time!r}")
    low = _number(entry, "settled_low", where)
    high = _number(entry, "settled_high", where)
    if low < 0:
        raise ValueError(f"{where}: settled_low must be non-negative, got {low!r}")
    if low > high:
        raise ValueError(f"{where}: settled_low {low!r} exceeds settled_high {high!r}")
    return size_class, (wall_time, low, high)


def _field(entry: Any, name: str, where: str) -> Any:
    value = entry.get(name, _MISSING) if isinstance(entry, Mapping) else getattr(entry, name, _MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"{where}: missing required field {name!r}")
    return value


def _number(entry: Any, name: str, where: str) -> float:
    value = _field(entry, name, where)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{where}: {name} must be a number, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{where}: {name} must be finite, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{where}: {name} must be finite, got {value!r}")
    return number
