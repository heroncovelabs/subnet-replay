"""Exact cost accounting over trace records using :class:`decimal.Decimal`.

Stdlib only. Each record is a mapping or an object with matching attributes
(such as :class:`~subnet_replay.trace.TraceRecord`) providing:

``netuid`` (or ``subnet_uid``)
    Non-negative integer subnet id used for the per-netuid breakdown.
``status_code``
    Integer status; a call is successful when it is 2xx.
``cost_usd``
    Finite non-negative cost as an ``int``, ``float``, ``str`` or ``Decimal``.
    Floats are converted through their shortest ``repr`` so ``0.1`` becomes
    ``Decimal("0.1")`` rather than its binary approximation.

All sums are exact. Divisions (averages and percentages) are evaluated in a
local decimal context with :data:`DIVISION_PRECISION` significant digits, so
results do not depend on the caller's global decimal context.
"""
from __future__ import annotations

import decimal
from decimal import Decimal
from typing import Any, Iterable, Mapping

__all__ = ["compare_cost_runs", "summarize_trace_costs"]

DIVISION_PRECISION = 28

# Additions and subtractions never round in this context, whatever the
# magnitude of the operands or the caller's global context.
_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)


def summarize_trace_costs(records: Iterable[Any]) -> dict[str, Any]:
    """Return exact cost totals for ``records``.

    The result is ``{"call_count", "success_count", "total_cost",
    "avg_cost_per_success", "per_netuid"}``. ``avg_cost_per_success`` is the
    total cost of all calls divided by the number of successful calls, or
    ``None`` when there are no successful calls. ``per_netuid`` maps each
    netuid (in ascending order) to its own ``call_count``, ``success_count``,
    ``total_cost`` and ``avg_cost_per_success``. Raises :class:`TypeError` or
    :class:`ValueError` for malformed records.
    """
    per_netuid: dict[int, dict[str, Any]] = {}
    for index, record in enumerate(records):
        netuid = _netuid(record, index)
        cost = _cost(_field(record, "cost_usd", index), index)
        success = _is_success(_field(record, "status_code", index), index)
        bucket = per_netuid.setdefault(netuid, {"call_count": 0, "success_count": 0, "total_cost": _ZERO})
        bucket["call_count"] += 1
        bucket["success_count"] += int(success)
        bucket["total_cost"] = _EXACT.add(bucket["total_cost"], cost)

    breakdown = {}
    for netuid in sorted(per_netuid):
        bucket = per_netuid[netuid]
        bucket["avg_cost_per_success"] = _average(bucket["total_cost"], bucket["success_count"])
        breakdown[netuid] = bucket

    call_count = sum(b["call_count"] for b in breakdown.values())
    success_count = sum(b["success_count"] for b in breakdown.values())
    total_cost = _ZERO
    for bucket in breakdown.values():
        total_cost = _EXACT.add(total_cost, bucket["total_cost"])
    return {
        "call_count": call_count,
        "success_count": success_count,
        "total_cost": total_cost,
        "avg_cost_per_success": _average(total_cost, success_count),
        "per_netuid": breakdown,
    }


def compare_cost_runs(baseline_records: Iterable[Any], candidate_records: Iterable[Any]) -> dict[str, Any]:
    """Compare the costs of a baseline and a candidate run.

    Returns ``{"baseline", "candidate", "cost_delta", "cost_delta_pct",
    "per_netuid"}`` where ``baseline`` and ``candidate`` are
    :func:`summarize_trace_costs` results, ``cost_delta`` is candidate minus
    baseline total cost, and ``cost_delta_pct`` is that delta as a percentage
    of the baseline total. The percentage is ``Decimal(0)`` when both totals
    are zero and ``None`` when only the baseline total is zero. ``per_netuid``
    covers every netuid seen in either run (ascending) with
    ``baseline_cost``, ``candidate_cost``, ``cost_delta`` and
    ``cost_delta_pct`` computed the same way.
    """
    baseline = summarize_trace_costs(baseline_records)
    candidate = summarize_trace_costs(candidate_records)

    per_netuid = {}
    for netuid in sorted(baseline["per_netuid"].keys() | candidate["per_netuid"].keys()):
        base_cost = baseline["per_netuid"].get(netuid, {}).get("total_cost", _ZERO)
        cand_cost = candidate["per_netuid"].get(netuid, {}).get("total_cost", _ZERO)
        per_netuid[netuid] = {
            "baseline_cost": base_cost,
            "candidate_cost": cand_cost,
            "cost_delta": _EXACT.subtract(cand_cost, base_cost),
            "cost_delta_pct": _delta_pct(base_cost, cand_cost),
        }

    return {
        "baseline": baseline,
        "candidate": candidate,
        "cost_delta": _EXACT.subtract(candidate["total_cost"], baseline["total_cost"]),
        "cost_delta_pct": _delta_pct(baseline["total_cost"], candidate["total_cost"]),
        "per_netuid": per_netuid,
    }


def _field(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        if name not in record:
            raise ValueError(f"record {index} is missing {name!r}")
        return record[name]
    if not hasattr(record, name):
        raise ValueError(f"record {index} is missing {name!r}")
    return getattr(record, name)


def _netuid(record: Any, index: int) -> int:
    has_netuid = "netuid" in record if isinstance(record, Mapping) else hasattr(record, "netuid")
    value = _field(record, "netuid" if has_netuid else "subnet_uid", index)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"record {index} netuid must be a non-negative integer, got {value!r}")
    return value


def _is_success(value: Any, index: int) -> bool:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"record {index} status_code must be an integer, got {value!r}")
    return 200 <= value < 300


def _cost(value: Any, index: int) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise TypeError(f"record {index} cost_usd must be a number, got {value!r}")
    try:
        cost = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"record {index} cost_usd is not a valid number: {value!r}") from None
    if not cost.is_finite() or cost < 0:
        raise ValueError(f"record {index} cost_usd must be finite and non-negative, got {value!r}")
    return cost


def _average(total: Decimal, count: int) -> Decimal | None:
    if count == 0:
        return None
    with decimal.localcontext() as ctx:
        ctx.prec = DIVISION_PRECISION
        return total / count


def _delta_pct(baseline: Decimal, candidate: Decimal) -> Decimal | None:
    if baseline == 0:
        return _ZERO if candidate == 0 else None
    with decimal.localcontext() as ctx:
        ctx.prec = DIVISION_PRECISION
        return _EXACT.subtract(candidate, baseline) * _HUNDRED / baseline
