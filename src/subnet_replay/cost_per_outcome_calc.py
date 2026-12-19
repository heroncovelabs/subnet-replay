"""Cost per Accepted Outcome over recorded trace spans (pure stdlib).

Every span counts towards the cost, including failed attempts, retries and the
verification work needed to decide whether an outcome is accepted.  Each span
is a mapping (as loaded from JSONL) with:

``outcome_id``
    Non-empty string or non-bool integer naming the outcome the span works
    towards.  All attempts and verifications of one outcome share it.
``kind``
    ``"attempt"`` (the default when absent) or ``"verification"``.
``cost_usd``
    Finite non-negative ``int``, ``float`` or ``Decimal``.  Floats are
    converted through their shortest ``repr`` so ``0.1`` is exactly
    ``Decimal("0.1")``.
``status_code``
    Attempts only: integer status; an attempt fails unless it is 2xx.
``accepted``
    Verifications only: boolean verdict.

An outcome is *accepted* when its last verification span (in input order) has
``accepted: true``, *rejected* when that verdict is false, and *unverified*
when it has no verification span.  Every attempt after the first of an
outcome is a retry.  Cost per accepted outcome is the total cost of all spans
divided by the number of accepted outcomes, or ``None`` when nothing was
accepted.  Sums are exact; the division uses a local decimal context with
:data:`DIVISION_PRECISION` significant digits, so results do not depend on the
caller's global decimal context.  Outcomes are reported in first-seen order.
"""
from __future__ import annotations

import decimal
import math
from collections.abc import Iterable, Mapping
from decimal import Decimal
from typing import Any

from .jsonl_io import load_trace_jsonl

__all__ = ["cost_per_accepted_outcome", "cost_per_accepted_outcome_jsonl"]

DIVISION_PRECISION = 28

ATTEMPT = "attempt"
VERIFICATION = "verification"
KINDS = (ATTEMPT, VERIFICATION)

ACCEPTED = "accepted"
REJECTED = "rejected"
UNVERIFIED = "unverified"

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_ZERO = Decimal(0)


def cost_per_accepted_outcome(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Cost per Accepted Outcome for trace span ``records``.

    Returns a dict with the run totals ``outcome_count``, ``accepted_count``,
    ``rejected_count``, ``unverified_count``, ``attempt_count``,
    ``failed_attempt_count``, ``retry_count``, ``verification_count``,
    ``attempt_cost``, ``failed_attempt_cost``, ``verification_cost``,
    ``total_cost`` and ``cost_per_accepted_outcome``, plus ``per_outcome``
    mapping each outcome id to its own counts, costs and ``status``.
    Raises :class:`TypeError` or :class:`ValueError` for malformed spans.
    """
    outcomes: dict[Any, dict[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        outcome_id = _outcome_id(record, index)
        kind = record.get("kind", ATTEMPT)
        if kind not in KINDS:
            raise ValueError(f"record {index}: kind must be one of {KINDS}, got {kind!r}")
        cost = _cost(record, index)

        bucket = outcomes.setdefault(outcome_id, _new_bucket())
        bucket["total_cost"] = _EXACT.add(bucket["total_cost"], cost)
        if kind == ATTEMPT:
            bucket["attempt_count"] += 1
            bucket["attempt_cost"] = _EXACT.add(bucket["attempt_cost"], cost)
            if not _attempt_succeeded(record, index):
                bucket["failed_attempt_count"] += 1
                bucket["failed_attempt_cost"] = _EXACT.add(bucket["failed_attempt_cost"], cost)
        else:
            bucket["verification_count"] += 1
            bucket["verification_cost"] = _EXACT.add(bucket["verification_cost"], cost)
            bucket["status"] = ACCEPTED if _verdict(record, index) else REJECTED

    for bucket in outcomes.values():
        bucket["retry_count"] = max(bucket["attempt_count"] - 1, 0)

    statuses = [bucket["status"] for bucket in outcomes.values()]
    accepted_count = statuses.count(ACCEPTED)
    total_cost = _sum(outcomes, "total_cost")
    return {
        "outcome_count": len(outcomes),
        "accepted_count": accepted_count,
        "rejected_count": statuses.count(REJECTED),
        "unverified_count": statuses.count(UNVERIFIED),
        "attempt_count": sum(b["attempt_count"] for b in outcomes.values()),
        "failed_attempt_count": sum(b["failed_attempt_count"] for b in outcomes.values()),
        "retry_count": sum(b["retry_count"] for b in outcomes.values()),
        "verification_count": sum(b["verification_count"] for b in outcomes.values()),
        "attempt_cost": _sum(outcomes, "attempt_cost"),
        "failed_attempt_cost": _sum(outcomes, "failed_attempt_cost"),
        "verification_cost": _sum(outcomes, "verification_cost"),
        "total_cost": total_cost,
        "cost_per_accepted_outcome": _divide(total_cost, accepted_count),
        "per_outcome": outcomes,
    }


def cost_per_accepted_outcome_jsonl(path_or_lines: Any, *, strict: bool = True) -> dict[str, Any]:
    """Load spans with :func:`~subnet_replay.jsonl_io.load_trace_jsonl` and
    return :func:`cost_per_accepted_outcome` for them."""
    return cost_per_accepted_outcome(load_trace_jsonl(path_or_lines, strict=strict))


def _new_bucket() -> dict[str, Any]:
    return {
        "status": UNVERIFIED,
        "attempt_count": 0,
        "failed_attempt_count": 0,
        "retry_count": 0,
        "verification_count": 0,
        "attempt_cost": _ZERO,
        "failed_attempt_cost": _ZERO,
        "verification_cost": _ZERO,
        "total_cost": _ZERO,
    }


def _required(record: Mapping[str, Any], name: str, index: int) -> Any:
    if name not in record:
        raise ValueError(f"record {index} is missing {name!r}")
    return record[name]


def _outcome_id(record: Mapping[str, Any], index: int) -> Any:
    value = _required(record, "outcome_id", index)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"record {index}: outcome_id must be a str or int, got {type(value).__name__}")
    if isinstance(value, str) and not value:
        raise ValueError(f"record {index}: outcome_id must not be empty")
    return value


def _cost(record: Mapping[str, Any], index: int) -> Decimal:
    value = _required(record, "cost_usd", index)
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"record {index}: cost_usd must be a number, got {type(value).__name__}")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"record {index}: cost_usd must be finite, got {value!r}")
        value = Decimal(repr(value))
    cost = Decimal(value)
    if not cost.is_finite():
        raise ValueError(f"record {index}: cost_usd must be finite, got {value!r}")
    if cost < 0:
        raise ValueError(f"record {index}: cost_usd must be non-negative, got {value!r}")
    return cost


def _attempt_succeeded(record: Mapping[str, Any], index: int) -> bool:
    value = _required(record, "status_code", index)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"record {index}: status_code must be an int, got {type(value).__name__}")
    return 200 <= value < 300


def _verdict(record: Mapping[str, Any], index: int) -> bool:
    value = _required(record, "accepted", index)
    if not isinstance(value, bool):
        raise TypeError(f"record {index}: accepted must be a bool, got {type(value).__name__}")
    return value


def _sum(outcomes: Mapping[Any, Mapping[str, Any]], name: str) -> Decimal:
    total = _ZERO
    for bucket in outcomes.values():
        total = _EXACT.add(total, bucket[name])
    return total


def _divide(total: Decimal, count: int) -> Decimal | None:
    if count == 0:
        return None
    return decimal.Context(prec=DIVISION_PRECISION).divide(total, Decimal(count))
