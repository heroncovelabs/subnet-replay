"""Cohort cost-per-accepted-outcome efficiency index (pure stdlib).

Compares a baseline runner version with an improved runner version, cohort by
cohort, using only published settled figures from the public repo.  Each
record is a mapping with:

``cohort``
    Non-empty string naming the cohort.
``runner_version``
    Non-empty string naming the runner version.
``status``
    Only ``"settled"`` records are used; anything else is excluded.
``published``
    Only records with ``published`` exactly ``True`` are used; anything else
    (including a missing key) is excluded.  Unpublished or private repo
    figures never enter the index.
``settled_cost_usd``
    Finite non-negative ``int``, ``float`` or ``Decimal`` (floats go through
    their shortest ``repr``).
``accepted_count``
    Non-negative non-bool integer of Graded accepted outcomes.

Records for other runner versions are ignored.  Per cohort, the cost per
accepted outcome is total settled cost divided by total accepted count
(``None`` when the count is zero).  The efficiency index is
``baseline_cost_per_accepted / improved_cost_per_accepted``: above 1 means the
improved version is cheaper per accepted outcome.  It is ``None`` when either
side lacks a cost per accepted outcome or the improved cost is zero.
Division uses a local decimal context with :data:`DIVISION_PRECISION`
digits, and cohorts are reported in sorted order, so output is deterministic.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Any

__all__ = ["cohort_cost_efficiency_index"]

DIVISION_PRECISION = 28
SETTLED = "settled"

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_ZERO = Decimal(0)


def cohort_cost_efficiency_index(
    records: Iterable[Mapping[str, Any]], baseline: str, improved: str
) -> dict[str, Any]:
    """Compare ``baseline`` and ``improved`` runner versions per cohort.

    Returns ``baseline_version``, ``improved_version``, ``used_record_count``,
    ``excluded_record_count``, ``per_cohort`` (cohort -> figures for both
    sides, ``cost_delta_per_accepted``, ``savings_ratio`` and
    ``efficiency_index``) and ``overall`` (same figures over all cohorts).
    Raises :class:`TypeError` or :class:`ValueError` for malformed input.
    """
    for label, value in (("baseline", baseline), ("improved", improved)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{label} must be a non-empty string")
    if baseline == improved:
        raise ValueError("baseline and improved must differ")

    sides = {baseline: "baseline", improved: "improved"}
    cohorts: dict[str, dict[str, list[Any]]] = {}
    used = excluded = 0
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        cohort = _name(record, "cohort", index)
        version = _name(record, "runner_version", index)
        side = sides.get(version)
        if side is None:
            continue
        if record.get("status") != SETTLED or record.get("published") is not True:
            excluded += 1
            continue
        cost = _cost(record, index)
        count = _count(record, index)
        entry = cohorts.setdefault(cohort, {"baseline": [_ZERO, 0], "improved": [_ZERO, 0]})
        slot = entry[side]
        slot[0] = _EXACT.add(slot[0], cost)
        slot[1] += count
        used += 1

    per_cohort = {name: _compare(cohorts[name]) for name in sorted(cohorts)}
    totals = {
        side: [
            _sum(c[side][0] for c in cohorts.values()),
            sum(c[side][1] for c in cohorts.values()),
        ]
        for side in ("baseline", "improved")
    }
    return {
        "baseline_version": baseline,
        "improved_version": improved,
        "used_record_count": used,
        "excluded_record_count": excluded,
        "per_cohort": per_cohort,
        "overall": _compare(totals),
    }


def _compare(sides: Mapping[str, list[Any]]) -> dict[str, Any]:
    base_cost, base_count = sides["baseline"]
    imp_cost, imp_count = sides["improved"]
    base_cpa = _divide(base_cost, Decimal(base_count))
    imp_cpa = _divide(imp_cost, Decimal(imp_count))
    delta = ratio = index = None
    if base_cpa is not None and imp_cpa is not None:
        delta = _EXACT.subtract(imp_cpa, base_cpa)
        ratio = _divide(_EXACT.subtract(base_cpa, imp_cpa), base_cpa)
        index = _divide(base_cpa, imp_cpa)
    return {
        "baseline_cost": base_cost,
        "baseline_accepted": base_count,
        "baseline_cost_per_accepted": base_cpa,
        "improved_cost": imp_cost,
        "improved_accepted": imp_count,
        "improved_cost_per_accepted": imp_cpa,
        "cost_delta_per_accepted": delta,
        "savings_ratio": ratio,
        "efficiency_index": index,
    }


def _divide(numerator: Decimal, divisor: Decimal) -> Decimal | None:
    if divisor == 0:
        return None
    return decimal.Context(prec=DIVISION_PRECISION).divide(numerator, divisor)


def _sum(values: Iterable[Decimal]) -> Decimal:
    total = _ZERO
    for value in values:
        total = _EXACT.add(total, value)
    return total


def _name(record: Mapping[str, Any], key: str, index: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"record {index}: {key} must be a non-empty string")
    return value


def _cost(record: Mapping[str, Any], index: int) -> Decimal:
    value = record.get("settled_cost_usd")
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"record {index}: settled_cost_usd must be a number")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"record {index}: settled_cost_usd must be finite")
        value = Decimal(repr(value))
    elif isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"record {index}: settled_cost_usd must be finite")
    if value < 0:
        raise ValueError(f"record {index}: settled_cost_usd must be non-negative")
    return Decimal(value)


def _count(record: Mapping[str, Any], index: int) -> int:
    value = record.get("accepted_count")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"record {index}: accepted_count must be a non-negative integer")
    return value
