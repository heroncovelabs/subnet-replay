"""Cost per Accepted Outcome savings between two trace cohorts (pure stdlib).

A *cohort* is an iterable of trace mappings (as loaded from JSONL), one per
attempt.  Each trace has:

``cost_usd``
    Finite non-negative ``int``, ``float`` or ``Decimal``.  Floats are
    converted through their shortest ``repr`` so ``0.1`` is exactly
    ``Decimal("0.1")``.
``wall_time_ms``
    Finite non-negative ``int``, ``float`` or ``Decimal`` wall-clock time.
``accepted``
    Boolean verdict for this attempt.
``outcome_id``
    Optional non-empty string or non-bool integer.  Attempts sharing an id
    work towards the same outcome; every attempt after the first is a retry.
    A trace without ``outcome_id`` is an outcome of its own.

An outcome is accepted when any of its attempts is accepted.  Every attempt
counts towards cost and wall time, so rejected attempts and their retries make
accepted outcomes more expensive; the cost and wall time of rejected attempts
are additionally reported as *wasted*.  Only the observed ``cost_usd`` is
used: any other trace fields (for example internal reserve or margin inputs)
are ignored and never copied into the summary.

Sums are exact; divisions use a local decimal context with
:data:`DIVISION_PRECISION` significant digits, so results do not depend on the
caller's global decimal context.  Ratios are ``None`` when their denominator is
zero (no accepted outcome, or a zero baseline).
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

__all__ = ["CohortCost", "SavingsSummary", "compute_cost_savings"]

DIVISION_PRECISION = 28

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_DIVIDE = decimal.Context(prec=DIVISION_PRECISION)
_ZERO = Decimal(0)
_HUNDRED = Decimal(100)
_MISSING = object()


@dataclass(frozen=True)
class CohortCost:
    """Cost and wall-time totals for one trace cohort."""

    trace_count: int
    outcome_count: int
    accepted_count: int
    rejected_attempt_count: int
    retry_count: int
    total_cost: Decimal
    wasted_cost: Decimal
    total_wall_time_ms: Decimal
    wasted_wall_time_ms: Decimal
    cost_per_accepted_outcome: Decimal | None
    wall_time_per_accepted_outcome_ms: Decimal | None


@dataclass(frozen=True)
class SavingsSummary:
    """Candidate-versus-baseline comparison; positive savings favour the candidate."""

    baseline: CohortCost
    candidate: CohortCost
    savings_per_accepted_outcome: Decimal | None
    savings_pct: Decimal | None
    wall_time_saved_per_accepted_outcome_ms: Decimal | None
    wasted_cost_saved: Decimal
    wasted_wall_time_saved_ms: Decimal


def compute_cost_savings(
    baseline_traces: Iterable[Mapping[str, Any]],
    candidate_traces: Iterable[Mapping[str, Any]],
) -> SavingsSummary:
    """Compare Cost per Accepted Outcome of ``candidate_traces`` against ``baseline_traces``.

    Raises :class:`TypeError` or :class:`ValueError` for malformed traces.
    """
    baseline = _cohort_cost(baseline_traces, "baseline")
    candidate = _cohort_cost(candidate_traces, "candidate")
    savings = _difference(baseline.cost_per_accepted_outcome, candidate.cost_per_accepted_outcome)
    return SavingsSummary(
        baseline=baseline,
        candidate=candidate,
        savings_per_accepted_outcome=savings,
        savings_pct=_percent(savings, baseline.cost_per_accepted_outcome),
        wall_time_saved_per_accepted_outcome_ms=_difference(
            baseline.wall_time_per_accepted_outcome_ms,
            candidate.wall_time_per_accepted_outcome_ms,
        ),
        wasted_cost_saved=_EXACT.subtract(baseline.wasted_cost, candidate.wasted_cost),
        wasted_wall_time_saved_ms=_EXACT.subtract(
            baseline.wasted_wall_time_ms, candidate.wasted_wall_time_ms
        ),
    )


def _cohort_cost(traces: Iterable[Mapping[str, Any]], cohort: str) -> CohortCost:
    if isinstance(traces, (str, bytes, Mapping)):
        raise TypeError(f"{cohort} traces must be an iterable of mappings")
    accepted_by_outcome: dict[Any, bool] = {}
    trace_count = rejected = retries = 0
    total_cost = wasted_cost = total_wall = wasted_wall = _ZERO
    for index, trace in enumerate(traces):
        where = f"{cohort} trace {index}"
        if not isinstance(trace, Mapping):
            raise TypeError(f"{where} must be a mapping, got {type(trace).__name__}")
        cost = _amount(trace, "cost_usd", where)
        wall = _amount(trace, "wall_time_ms", where)
        accepted = _required(trace, "accepted", where)
        if not isinstance(accepted, bool):
            raise TypeError(f"{where}: accepted must be a bool, got {type(accepted).__name__}")

        key = _outcome_key(trace, index, where)
        if key in accepted_by_outcome:
            retries += 1
        accepted_by_outcome[key] = accepted_by_outcome.get(key, False) or accepted

        trace_count += 1
        total_cost = _EXACT.add(total_cost, cost)
        total_wall = _EXACT.add(total_wall, wall)
        if not accepted:
            rejected += 1
            wasted_cost = _EXACT.add(wasted_cost, cost)
            wasted_wall = _EXACT.add(wasted_wall, wall)

    accepted_count = sum(accepted_by_outcome.values())
    return CohortCost(
        trace_count=trace_count,
        outcome_count=len(accepted_by_outcome),
        accepted_count=accepted_count,
        rejected_attempt_count=rejected,
        retry_count=retries,
        total_cost=total_cost,
        wasted_cost=wasted_cost,
        total_wall_time_ms=total_wall,
        wasted_wall_time_ms=wasted_wall,
        cost_per_accepted_outcome=_divide(total_cost, Decimal(accepted_count)),
        wall_time_per_accepted_outcome_ms=_divide(total_wall, Decimal(accepted_count)),
    )


def _required(trace: Mapping[str, Any], name: str, where: str) -> Any:
    if name not in trace:
        raise ValueError(f"{where} is missing {name!r}")
    return trace[name]


def _amount(trace: Mapping[str, Any], name: str, where: str) -> Decimal:
    value = _required(trace, name, where)
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"{where}: {name} must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where}: {name} must be finite, got {value!r}")
        value = Decimal(repr(value))
    amount = Decimal(value)
    if not amount.is_finite():
        raise ValueError(f"{where}: {name} must be finite, got {value!r}")
    if amount < 0:
        raise ValueError(f"{where}: {name} must be non-negative, got {value!r}")
    return amount


def _outcome_key(trace: Mapping[str, Any], index: int, where: str) -> Any:
    value = trace.get("outcome_id", _MISSING)
    if value is _MISSING:
        return (_MISSING, index)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"{where}: outcome_id must be a str or int, got {type(value).__name__}")
    if isinstance(value, str) and not value:
        raise ValueError(f"{where}: outcome_id must not be empty")
    return value


def _divide(numerator: Decimal, denominator: Decimal) -> Decimal | None:
    if denominator == 0:
        return None
    return _DIVIDE.divide(numerator, denominator)


def _difference(baseline: Decimal | None, candidate: Decimal | None) -> Decimal | None:
    if baseline is None or candidate is None:
        return None
    return _EXACT.subtract(baseline, candidate)


def _percent(savings: Decimal | None, baseline: Decimal | None) -> Decimal | None:
    if savings is None or baseline is None:
        return None
    ratio = _divide(savings, baseline)
    return None if ratio is None else _DIVIDE.multiply(ratio, _HUNDRED)
