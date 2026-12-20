"""Reserve headroom efficiency scorer for task-level reservations (pure stdlib).

Every task reserves an upper-bound amount (the *reserve*) before it runs and
settles for the amount actually consumed (the *settled* amount). The scorer
compares the two per task:

``headroom``
    ``reserved - settled``: the part of the reservation that was never used.
    It is reported unclamped, so an over-settled task (``settled > reserved``)
    carries negative headroom and cancels waste elsewhere in the totals.
``efficiency_ratio``
    ``settled / reserved``: the fraction of the reservation that turned into
    settled spend. ``None`` when ``reserved`` is zero, because a ratio over an
    empty reservation is undefined (a zero reserve settles at zero; negative
    or positive settlement is rejected).
``waste_pct``
    ``100 - efficiency_ratio * 100``: the percentage of the reservation left
    unused. ``None`` when ``efficiency_ratio`` is ``None``.

Input records
-------------
``rows`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. Any other keys (for example private requester
metadata) are ignored and never reach the result.

``task_id``
    Non-empty string uniquely identifying the task. Duplicate identifiers are
    rejected.
``reserved_amount`` / ``settled_amount``
    Finite, non-negative ``int``, ``float`` or ``Decimal``. Floats are
    converted through their shortest ``repr`` so ``0.1`` is exactly
    ``Decimal("0.1")``.

Exact arithmetic
----------------
Headroom and totals are exact :class:`decimal.Decimal` values computed in a
local decimal context, so results never depend on the caller's global decimal
context or rounding mode. Ratios and percentages use a bounded local context
of :data:`DIVISION_PRECISION` significant digits.

Ranking
-------
:func:`scoreReserveHeadroomEfficiency` returns a :class:`HeadroomScore` whose
``scores`` tuple keeps the per-task :class:`TaskHeadroomScore` records in
input order and whose ``ranked`` tuple lists the same records ordered by
descending ``efficiency_ratio``. Tasks without a ratio (zero reserve) sort
after every task that has one. Ties are broken by descending ``reserved``,
then ascending ``task_id``, so the ranking is fully deterministic.

Totals cover every task, including zero-reserve tasks. ``total_waste_amount``
and ``total_waste_pct`` report the unused reservation (``total_reserved -
total_settled``); ``total_waste_amount`` is never clamped, so negative values
surface over-settlement.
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
    "HeadroomScore",
    "TaskHeadroomScore",
    "scoreReserveHeadroomEfficiency",
]

#: Significant digits kept when a ratio or percentage is divided.
DIVISION_PRECISION = 28

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_DIVIDE = decimal.Context(prec=DIVISION_PRECISION, rounding=ROUND_HALF_UP)
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)
_MISSING = object()


@dataclass(frozen=True)
class TaskHeadroomScore:
    """Reserve headroom efficiency of one task."""

    task_id: str
    reserved: Decimal
    settled: Decimal
    headroom: Decimal
    efficiency_ratio: Decimal | None
    waste_pct: Decimal | None
    waste_amount: Decimal

    @property
    def over_settled(self) -> bool:
        """Whether the task settled for more than it reserved."""
        return self.settled > self.reserved


@dataclass(frozen=True)
class HeadroomScore:
    """Per-task scores, cohort totals and the ranked task list."""

    scores: tuple[TaskHeadroomScore, ...]
    ranked: tuple[TaskHeadroomScore, ...]
    task_count: int
    total_reserved: Decimal
    total_settled: Decimal
    total_waste_amount: Decimal
    total_headroom: Decimal
    total_waste_pct: Decimal | None
    mean_efficiency_ratio: Decimal | None
    zero_reserve_count: int

    def by_task(self) -> dict[str, TaskHeadroomScore]:
        """Mapping of ``task_id`` to its score, in input order."""
        return {score.task_id: score for score in self.scores}


def scoreReserveHeadroomEfficiency(rows: Iterable[Any]) -> HeadroomScore:
    """Score reserve headroom efficiency for every task row.

    An empty ``rows`` yields an empty :class:`HeadroomScore` with zero
    totals and ``None`` ratios.

    Raises :class:`TypeError` when ``rows`` is not an iterable of mappings or
    objects, when a record is not a mapping or object, or when an amount is
    not a number. Raises :class:`ValueError` for missing fields, invalid or
    duplicate task identifiers, or negative, non-finite or zero-reserve
    non-zero settled amounts.
    """
    parsed = _parse(rows)

    task_scores: list[TaskHeadroomScore] = []
    total_reserved = _ZERO
    total_settled = _ZERO
    ratios: list[Decimal] = []
    zero_reserve_count = 0

    for task_id, reserved, settled in parsed:
        headroom = _EXACT.subtract(reserved, settled)
        total_reserved = _EXACT.add(total_reserved, reserved)
        total_settled = _EXACT.add(total_settled, settled)
        if reserved == 0:
            zero_reserve_count += 1
            ratio = None
            waste_pct = None
        else:
            ratio = _divide(settled, reserved)
            # 100 - ratio * 100 keeps a fully settled task at exactly zero
            # rather than a tiny representation artifact.
            waste_pct = _EXACT.subtract(
                _HUNDRED, _DIVIDE.multiply(ratio, _HUNDRED)
            )
            ratios.append(ratio)
        task_scores.append(
            TaskHeadroomScore(
                task_id=task_id,
                reserved=reserved,
                settled=settled,
                headroom=headroom,
                efficiency_ratio=ratio,
                waste_pct=waste_pct,
                waste_amount=headroom,
            )
        )

    total_waste = _EXACT.subtract(total_reserved, total_settled)
    total_waste_pct = _percent_of(_divide(total_waste, total_reserved))
    mean_ratio = _mean(ratios)
    ranked = tuple(_rank(task_scores))

    return HeadroomScore(
        scores=tuple(task_scores),
        ranked=ranked,
        task_count=len(task_scores),
        total_reserved=total_reserved,
        total_settled=total_settled,
        total_waste_amount=total_waste,
        total_headroom=total_waste,
        total_waste_pct=total_waste_pct,
        mean_efficiency_ratio=mean_ratio,
        zero_reserve_count=zero_reserve_count,
    )


def _rank(scores: list[TaskHeadroomScore]) -> list[TaskHeadroomScore]:
    """Order scores by descending ratio (None last), then reserved, then id."""
    with_ratio = [score for score in scores if score.efficiency_ratio is not None]
    without_ratio = [score for score in scores if score.efficiency_ratio is None]
    with_ratio.sort(
        key=lambda score: (
            -score.efficiency_ratio,
            -score.reserved,
            score.task_id,
        )
    )
    without_ratio.sort(key=lambda score: (-score.reserved, score.task_id))
    return with_ratio + without_ratio


def _parse(rows: Any) -> list[tuple[str, Decimal, Decimal]]:
    if rows is None or isinstance(rows, (str, bytes, Mapping)):
        raise TypeError(
            f"rows must be an iterable of mappings or objects, got {type(rows).__name__}"
        )
    try:
        items = list(rows)
    except TypeError:
        raise TypeError(
            f"rows must be an iterable of mappings or objects, got {type(rows).__name__}"
        ) from None

    parsed: list[tuple[str, Decimal, Decimal]] = []
    seen: set[str] = set()
    for index, row in enumerate(items):
        _check_row(row, index)
        task_id = _identifier(row, index)
        if task_id in seen:
            raise ValueError(f"row {index}: duplicate task_id {task_id!r}")
        seen.add(task_id)
        reserved = _amount(row, "reserved_amount", index)
        settled = _amount(row, "settled_amount", index)
        if reserved == 0 and settled != 0:
            raise ValueError(
                f"row {index}: a zero reserved_amount requires a zero settled_amount, got {settled}"
            )
        parsed.append((task_id, reserved, settled))
    return parsed


def _check_row(row: Any, index: int) -> None:
    if isinstance(row, Mapping):
        return
    if (
        row is None
        or isinstance(row, (str, bytes, bytearray))
        or isinstance(row, (int, float, complex, Decimal, bool))
    ):
        raise TypeError(f"row {index} must be a mapping or object, got {type(row).__name__}")


def _field(row: Any, name: str) -> Any:
    if isinstance(row, Mapping):
        return row.get(name, _MISSING)
    return getattr(row, name, _MISSING)


def _identifier(row: Any, index: int) -> str:
    value = _field(row, "task_id")
    if value is _MISSING:
        raise ValueError(f"row {index}: missing required field 'task_id'")
    if not isinstance(value, str):
        raise TypeError(f"row {index}: task_id must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"row {index}: task_id must be a non-empty string")
    return value


def _amount(row: Any, name: str, index: int) -> Decimal:
    value = _field(row, name)
    if value is _MISSING:
        raise ValueError(f"row {index}: missing required field {name!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"row {index}: {name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"row {index}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    try:
        amount = Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"row {index}: {name} must be a number, got {value!r}") from None
    if not amount.is_finite():
        raise ValueError(f"row {index}: {name} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"row {index}: {name} must be non-negative, got {value!r}")
    # Normalize signed zeros so a settled 0 and a reserve 0 compare equal.
    return _ZERO if amount == 0 else amount


def _divide(numerator: Decimal, denominator: Decimal) -> Decimal | None:
    if denominator == 0:
        return None
    return _DIVIDE.divide(numerator, denominator)


def _percent_of(ratio: Decimal | None) -> Decimal | None:
    if ratio is None:
        return None
    return _DIVIDE.multiply(ratio, _HUNDRED)


def _mean(ratios: list[Decimal]) -> Decimal | None:
    if not ratios:
        return None
    total = _ZERO
    for ratio in ratios:
        total = _EXACT.add(total, ratio)
    return _divide(total, Decimal(len(ratios)))
