"""Cost per accepted unit for anonymized cohorts over spend and outcome ledgers.

Pure Python standard library with exact :class:`decimal.Decimal` arithmetic.

A *ledger* is a mapping holding ``spend_ledger`` and ``outcome_ledger``
sequences of records.  Each record is a mapping as loaded from JSONL; only
the fields listed below are read, so any other keys (for example private
reserve or margin inputs) are ignored and never reach the result.

``spend_ledger`` entries supply ``cohort`` and ``cost_usd``:

``cohort``
    Non-empty string identifying the (already anonymized) cohort.
``cost_usd``
    Finite non-negative ``int``, ``float`` or ``Decimal``.  Floats are
    converted through their shortest ``repr`` so ``0.1`` is exactly
    ``Decimal("0.1")``.
``window``
    Non-empty string naming the reporting window; a non-bool integer is
    read as its string and a missing or ``None`` window counts as
    :data:`UNWINDOWED`.  Windows are ordered as strings.

``outcome_ledger`` entries supply ``cohort``, ``window`` and
``accepted_units``:

``accepted_units``
    Non-bool non-negative ``int`` number of accepted units.

Each ledger row contributes to exactly one (cohort, window) bucket; rows of
the same bucket are summed, and a bucket is *zero-accepted* when it has no
accepted units.  Cost per accepted unit is the bucket's total cost divided by
its accepted units, computed in a local decimal context with
:data:`DIVISION_PRECISION` significant digits, so results do not depend on the
caller's global decimal context.  Zero-accepted buckets report ``None`` for
their cost per accepted unit, keep their spend, and set ``zero_accepted``.

Cohorts are listed in first-seen input order and windows within a cohort in
sorted order.  For every bucket the *marginal* cost change is the difference
between its cost per accepted unit and that of the immediately preceding
window of the same cohort, or ``None`` when no such comparison is possible
(the first window, or either side lacks a cost per accepted unit because it
has zero accepted units).  :func:`analyze_cost_per_accepted_unit` returns the
flat list of :class:`CostPerAcceptedUnit` rows and
:func:`marginal_cost_changes` lists only the window transitions that have a
marginal change.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

__all__ = [
    "DIVISION_PRECISION",
    "UNWINDOWED",
    "CohortCostSummary",
    "CostPerAcceptedUnit",
    "analyze_cost_per_accepted_unit",
    "cohort_cost_summaries",
    "marginal_cost_changes",
]

DIVISION_PRECISION = 28
UNWINDOWED = "unwindowed"

_LEDGER_FIELDS = ("spend_ledger", "outcome_ledger")
_MISSING = object()

# Additions and subtractions never round in this context, whatever the
# magnitude of the operands or the caller's global context.
_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_ZERO = Decimal(0)


@dataclass(frozen=True)
class CostPerAcceptedUnit:
    """Spend, accepted units and cost per accepted unit for one cohort window."""

    cohort: str
    window: str
    total_cost: Decimal
    accepted_units: int
    cost_per_accepted_unit: Decimal | None
    previous_cost_per_accepted_unit: Decimal | None = None
    marginal_cost_change: Decimal | None = None

    @property
    def zero_accepted(self) -> bool:
        """True when the cohort window has no accepted units."""
        return self.accepted_units == 0


@dataclass(frozen=True)
class CohortCostSummary:
    """All windows of one cohort, ordered by window."""

    cohort: str
    windows: tuple[CostPerAcceptedUnit, ...]

    @property
    def total_cost(self) -> Decimal:
        """Exact spend of the cohort across its windows."""
        total = _ZERO
        for row in self.windows:
            total = _EXACT.add(total, row.total_cost)
        return total

    @property
    def accepted_units(self) -> int:
        return sum(row.accepted_units for row in self.windows)

    @property
    def zero_accepted_windows(self) -> tuple[str, ...]:
        """Windows of the cohort that have no accepted units."""
        return tuple(row.window for row in self.windows if row.zero_accepted)

    @property
    def max_marginal_cost_increase(self) -> Decimal | None:
        """Largest marginal cost change of the cohort, or ``None`` without any comparison."""
        changes = [row.marginal_cost_change for row in self.windows if row.marginal_cost_change is not None]
        return max(changes) if changes else None


def analyze_cost_per_accepted_unit(ledger: Mapping[str, Any]) -> list[CostPerAcceptedUnit]:
    """Return one :class:`CostPerAcceptedUnit` per cohort window in ``ledger``.

    Rows are ordered by cohort (first seen in ``spend_ledger`` then
    ``outcome_ledger``) and then by window (as a string).  Each row carries
    the window's total spend, accepted units, cost per accepted unit and the
    marginal cost change against the previous window of the same cohort.
    Raises :class:`TypeError` or :class:`ValueError` for a malformed ledger:
    a non-mapping ledger or record, wrongly typed values, or missing fields
    and invalid cohort, window, cost or accepted-unit values.
    """
    return [row for summary in cohort_cost_summaries(ledger) for row in summary.windows]


def cohort_cost_summaries(ledger: Mapping[str, Any]) -> list[CohortCostSummary]:
    """Return one :class:`CohortCostSummary` per cohort, in first-seen input order.

    Raises the same errors as :func:`analyze_cost_per_accepted_unit`.
    """
    return _summaries(ledger)


def marginal_cost_changes(ledger: Mapping[str, Any]) -> list[CostPerAcceptedUnit]:
    """Return the rows of :func:`analyze_cost_per_accepted_unit` that have a marginal cost change.

    Windows without a comparable predecessor (the first window of a cohort,
    or a window where either side has zero accepted units) are omitted.
    """
    return [row for row in analyze_cost_per_accepted_unit(ledger) if row.marginal_cost_change is not None]


def _summaries(ledger: Any) -> list[CohortCostSummary]:
    if not isinstance(ledger, Mapping):
        raise TypeError(f"ledger must be a mapping, got {type(ledger).__name__}")
    for name in _LEDGER_FIELDS:
        if name not in ledger:
            raise ValueError(f"ledger is missing {name!r}")

    cohort_order: list[str] = []
    costs: dict[str, dict[str, Decimal]] = {}
    units: dict[str, dict[str, int]] = {}
    windows: dict[str, set[str]] = {}

    for ledger_name, where in (("spend_ledger", "spend"), ("outcome_ledger", "outcome")):
        for index, record in _records(ledger[ledger_name], ledger_name):
            cohort, window = _key(record, index, where)
            if cohort not in windows:
                cohort_order.append(cohort)
                costs[cohort] = {}
                units[cohort] = {}
                windows[cohort] = set()
            windows[cohort].add(window)
            if ledger_name == "spend_ledger":
                cost = _cost(record, index, where)
                costs[cohort][window] = _EXACT.add(costs[cohort].get(window, _ZERO), cost)
            else:
                units[cohort][window] = units[cohort].get(window, 0) + _accepted_units(record, index, where)

    summaries = []
    for cohort in cohort_order:
        previous: Decimal | None = None
        rows: list[CostPerAcceptedUnit] = []
        for window in sorted(windows[cohort]):
            row, previous = _row(cohort, window, costs[cohort], units[cohort], previous)
            rows.append(row)
        summaries.append(CohortCostSummary(cohort=cohort, windows=tuple(rows)))
    return summaries


def _row(
    cohort: str,
    window: str,
    costs: Mapping[str, Decimal],
    units: Mapping[str, int],
    previous: Decimal | None,
) -> tuple[CostPerAcceptedUnit, Decimal | None]:
    total_cost = costs.get(window, _ZERO)
    accepted_units = units.get(window, 0)
    per_unit = _divide(total_cost, accepted_units)
    marginal = None if per_unit is None or previous is None else _EXACT.subtract(per_unit, previous)
    row = CostPerAcceptedUnit(
        cohort=cohort,
        window=window,
        total_cost=total_cost,
        accepted_units=accepted_units,
        cost_per_accepted_unit=per_unit,
        previous_cost_per_accepted_unit=previous,
        marginal_cost_change=marginal,
    )
    return row, per_unit


def _records(value: Any, name: str) -> Iterable[tuple[int, Any]]:
    if value is None or isinstance(value, (str, bytes, Mapping)):
        raise TypeError(f"ledger {name!r} must be an iterable of records, got {type(value).__name__}")
    try:
        return list(enumerate(value))
    except TypeError:
        raise TypeError(f"ledger {name!r} must be an iterable of records, got {type(value).__name__}") from None


def _required(record: Mapping[str, Any], name: str, index: int, where: str) -> Any:
    value = record.get(name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"{where} record {index} is missing {name!r}")
    return value


def _key(record: Any, index: int, where: str) -> tuple[str, str]:
    if not isinstance(record, Mapping):
        raise TypeError(f"{where} record {index} must be a mapping, got {type(record).__name__}")
    cohort = _required(record, "cohort", index, where)
    if not isinstance(cohort, str) or not cohort.strip():
        raise ValueError(f"{where} record {index}: cohort must be a non-empty string")
    window = record.get("window", _MISSING)
    if window is _MISSING or window is None:
        return cohort, UNWINDOWED
    if isinstance(window, bool) or not isinstance(window, (str, int)):
        raise TypeError(f"{where} record {index}: window must be a string, int or None, got {type(window).__name__}")
    if isinstance(window, str) and not window.strip():
        raise ValueError(f"{where} record {index}: window must not be empty")
    return cohort, str(window)


def _cost(record: Mapping[str, Any], index: int, where: str) -> Decimal:
    value = _required(record, "cost_usd", index, where)
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{where} record {index}: cost_usd must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} record {index}: cost_usd must be finite, got {value!r}")
        value = Decimal(repr(value))
    cost = Decimal(value)
    if not cost.is_finite():
        raise ValueError(f"{where} record {index}: cost_usd must be finite, got {value!r}")
    if cost < 0:
        raise ValueError(f"{where} record {index}: cost_usd must be non-negative, got {value!r}")
    return cost


def _accepted_units(record: Mapping[str, Any], index: int, where: str) -> int:
    value = _required(record, "accepted_units", index, where)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where} record {index}: accepted_units must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{where} record {index}: accepted_units must be non-negative, got {value!r}")
    return value


def _divide(total: Decimal, count: int) -> Decimal | None:
    if count == 0:
        return None
    with decimal.localcontext() as ctx:
        ctx.prec = DIVISION_PRECISION
        return total / Decimal(count)
