"""Reserve utilization curve builder for task-level reservations (pure stdlib).

Each input point describes one time window (a ``window_id``) in which tasks
reserved an upper-bound amount (the *reserved* exposure) and settled for the
amount actually consumed (the *settled* exposure). The curve reports, for
every window, how much of the reservation turned into settled spend and which
window peaked.

Fields
------
``window_id``
    Non-empty string uniquely identifying the window. Duplicate identifiers
    are rejected.
``reserved`` / ``settled``
    Finite, non-negative ``int``, ``float`` or ``Decimal``. Floats are
    converted through their shortest ``repr`` so ``0.1`` is exactly
    ``Decimal("0.1")``.

Utilization
-----------
For each window ``utilization = settled / reserved`` as an exact :class:`decimal.Decimal`
ratio rounded to :data:`DIVISION_PRECISION` significant digits. ``None`` when
``reserved`` is zero (a zero reserve must settle at zero; any non-zero
settlement is rejected). ``utilization_pct`` is ``utilization * 100``; ``None``
when ``utilization`` is ``None``. Over-settlement (``settled > reserved``) is
allowed and yields a utilization above one (above 100%).

The curve keeps windows in input order; ``peak`` is the window with the
highest utilization. Ties are broken by descending ``reserved`` then ascending
``window_id``; windows with no utilization (zero reserve) sort after all
windows that have one and are never chosen as ``peak`` when any non-None
ratio exists.

All arithmetic uses local decimal contexts, so results never depend on the
caller's global decimal context or rounding mode.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

__all__ = [
    "DIVISION_PRECISION",
    "ReserveUtilizationCurve",
    "UtilizationPoint",
    "reserveUtilizationCurve",
]

#: Significant digits kept when a ratio or percentage is divided.
DIVISION_PRECISION = 28

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_DIVIDE = decimal.Context(prec=DIVISION_PRECISION, rounding=ROUND_HALF_UP)
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)
_MISSING = object()


@dataclass(frozen=True)
class UtilizationPoint:
    """Reserve utilization of a single window."""

    window_id: str
    reserved: Decimal
    settled: Decimal
    utilization: Decimal | None
    utilization_pct: Decimal | None

    @property
    def is_over_utilized(self) -> bool:
        """Whether the window settled for more than it reserved."""
        return self.settled > self.reserved


@dataclass(frozen=True)
class ReserveUtilizationCurve:
    """Per-window utilization points and the peak window."""

    points: tuple[UtilizationPoint, ...]
    peak: UtilizationPoint | None
    point_count: int
    total_reserved: Decimal
    total_settled: Decimal
    overall_utilization: Decimal | None
    overall_utilization_pct: Decimal | None
    zero_reserve_count: int

    def by_window(self) -> dict[str, UtilizationPoint]:
        """Mapping of ``window_id`` to its point, in input order."""
        return {point.window_id: point for point in self.points}


def reserveUtilizationCurve(points: Iterable[Any]) -> ReserveUtilizationCurve:
    """Compute a deterministic reserve utilization curve.

    An empty ``points`` yields an empty curve with zero totals, ``None``
    ratios and ``peak`` set to ``None``.

    Raises :class:`TypeError` when ``points`` is not an iterable of mappings or
    objects, when a record is not a mapping or object, or when an amount is
    not a number. Raises :class:`ValueError` for missing fields, invalid or
    duplicate window identifiers, or negative, non-finite or zero-reserve
    non-zero settled amounts.
    """
    parsed = _parse(points)

    results: list[UtilizationPoint] = []
    total_reserved = _ZERO
    total_settled = _ZERO
    zero_reserve_count = 0

    for window_id, reserved, settled in parsed:
        total_reserved = _EXACT.add(total_reserved, reserved)
        total_settled = _EXACT.add(total_settled, settled)
        if reserved == 0:
            zero_reserve_count += 1
            utilization = None
            utilization_pct = None
        else:
            utilization = _divide(settled, reserved)
            utilization_pct = _percent_of(utilization)
        results.append(
            UtilizationPoint(
                window_id=window_id,
                reserved=reserved,
                settled=settled,
                utilization=utilization,
                utilization_pct=utilization_pct,
            )
        )

    overall = _divide(total_settled, total_reserved)
    peak = _peak(results)

    return ReserveUtilizationCurve(
        points=tuple(results),
        peak=peak,
        point_count=len(results),
        total_reserved=total_reserved,
        total_settled=total_settled,
        overall_utilization=overall,
        overall_utilization_pct=_percent_of(overall),
        zero_reserve_count=zero_reserve_count,
    )


def _peak(points: list[UtilizationPoint]) -> UtilizationPoint | None:
    """Highest utilization point; ties: larger reserved, then smaller id."""
    with_ratio = [p for p in points if p.utilization is not None]
    if not with_ratio:
        return None
    return min(
        with_ratio,
        key=lambda p: (-p.utilization, -p.reserved, p.window_id),
    )


def _percent_of(ratio: Decimal | None) -> Decimal | None:
    if ratio is None:
        return None
    return _DIVIDE.multiply(ratio, _HUNDRED)


def _divide(numerator: Decimal, denominator: Decimal) -> Decimal | None:
    if denominator == 0:
        return None
    return _DIVIDE.divide(numerator, denominator)


def _parse(points: Any) -> list[tuple[str, Decimal, Decimal]]:
    if points is None or isinstance(points, (str, bytes, Mapping)):
        raise TypeError(
            f"points must be an iterable of mappings or objects, got {type(points).__name__}"
        )
    try:
        items = list(points)
    except TypeError:
        raise TypeError(
            f"points must be an iterable of mappings or objects, got {type(points).__name__}"
        ) from None

    parsed: list[tuple[str, Decimal, Decimal]] = []
    seen: set[str] = set()
    for index, row in enumerate(items):
        _check_row(row, index)
        window_id = _identifier(row, index)
        if window_id in seen:
            raise ValueError(f"point {index}: duplicate window_id {window_id!r}")
        seen.add(window_id)
        reserved = _amount(row, "reserved", index)
        settled = _amount(row, "settled", index)
        if reserved == 0 and settled != 0:
            raise ValueError(
                f"point {index}: a zero reserved requires a zero settled, got {settled}"
            )
        parsed.append((window_id, reserved, settled))
    return parsed


def _check_row(row: Any, index: int) -> None:
    if isinstance(row, Mapping):
        return
    if (
        row is None
        or isinstance(row, (str, bytes, bytearray))
        or isinstance(row, (int, float, complex, Decimal, bool))
    ):
        raise TypeError(f"point {index} must be a mapping or object, got {type(row).__name__}")


def _field(row: Any, name: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(name, _MISSING)
    return getattr(row, name, _MISSING)


def _identifier(row: Any, index: int) -> str:
    value = _field(row, "window_id")
    if value is _MISSING:
        raise ValueError(f"point {index}: missing required field 'window_id'")
    if not isinstance(value, str):
        raise TypeError(f"point {index}: window_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"point {index}: window_id must be a non-empty string")
    return value


def _amount(row: Any, name: str, index: int) -> Decimal:
    value = _field(row, name)
    if value is _MISSING:
        raise ValueError(f"point {index}: missing required field {name!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"point {index}: {name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"point {index}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    try:
        amount = Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"point {index}: {name} must be a number, got {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"point {index}: {name} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"point {index}: {name} must be non-negative, got {value!r}")
    return _ZERO if amount == 0 else amount
