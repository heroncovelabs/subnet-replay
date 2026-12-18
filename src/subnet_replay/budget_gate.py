"""CI replay spend budget gate with exact :class:`decimal.Decimal` accounting.

Stdlib only. Each record is a mapping or an object with a ``cost_usd``
attribute (such as :class:`~subnet_replay.trace.TraceRecord`). Costs and
limits may be given as ``int``, ``float``, ``str`` or ``Decimal`` and must be
finite and non-negative. Floats are converted through their shortest ``repr``
so ``0.1`` becomes ``Decimal("0.1")`` rather than its binary approximation.

A budget is exceeded only when spend is strictly greater than its limit, so
spending exactly the budget passes. All sums are exact and do not depend on
the caller's global decimal context.
"""
from __future__ import annotations

import decimal
from decimal import Decimal
from typing import Any, Iterable, Mapping

__all__ = ["check_replay_cost_budget"]

MAX_TOTAL_USD = "max_total_usd"
MAX_PER_CALL_USD = "max_per_call_usd"

# Additions and subtractions never round in this context, whatever the
# magnitude of the operands or the caller's global context.
_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_ZERO = Decimal(0)


def check_replay_cost_budget(
    records: Iterable[Any],
    *,
    max_total_usd: Any,
    max_per_call_usd: Any = None,
) -> dict[str, Any]:
    """Check the spend of ``records`` against CI replay budgets.

    Returns ``{"passed", "call_count", "total_cost", "max_total_usd",
    "max_per_call_usd", "headroom_usd", "violations"}``. ``headroom_usd`` is
    ``max_total_usd - total_cost`` and is negative when the total budget is
    exceeded. ``violations`` lists one entry per call costing more than
    ``max_per_call_usd`` (``{"check", "index", "limit", "actual"}``, in record
    order) followed by the total budget violation, if any (``{"check",
    "limit", "actual"}``). ``passed`` is true when there are no violations.
    Raises :class:`TypeError` or :class:`ValueError` for malformed records or
    limits.
    """
    total_limit = _to_decimal(max_total_usd, MAX_TOTAL_USD)
    per_call_limit = None if max_per_call_usd is None else _to_decimal(max_per_call_usd, MAX_PER_CALL_USD)

    violations: list[dict[str, Any]] = []
    call_count = 0
    total_cost = _ZERO
    for index, record in enumerate(records):
        cost = _to_decimal(_cost_field(record, index), f"record {index} cost_usd")
        call_count += 1
        total_cost = _EXACT.add(total_cost, cost)
        if per_call_limit is not None and cost > per_call_limit:
            violations.append({"check": MAX_PER_CALL_USD, "index": index, "limit": per_call_limit, "actual": cost})

    if total_cost > total_limit:
        violations.append({"check": MAX_TOTAL_USD, "limit": total_limit, "actual": total_cost})

    return {
        "passed": not violations,
        "call_count": call_count,
        "total_cost": total_cost,
        "max_total_usd": total_limit,
        "max_per_call_usd": per_call_limit,
        "headroom_usd": _EXACT.subtract(total_limit, total_cost),
        "violations": violations,
    }


def _cost_field(record: Any, index: int) -> Any:
    if isinstance(record, Mapping):
        if "cost_usd" not in record:
            raise ValueError(f"record {index} is missing 'cost_usd'")
        return record["cost_usd"]
    if not hasattr(record, "cost_usd"):
        raise ValueError(f"record {index} is missing 'cost_usd'")
    return record.cost_usd


def _to_decimal(value: Any, label: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise TypeError(f"{label} must be a number, got {value!r}")
    try:
        amount = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"{label} is not a valid number: {value!r}") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"{label} must be finite and non-negative, got {value!r}")
    return amount
