"""Cost ledger summary for swarm evaluation job events (P7-04).

Stdlib only. Each event is a mapping or an object providing:

``status``
    ``str``. ``"accepted"`` counts as accepted; every other status (for example
    ``"failed"``, ``"no_delivery"``, ``"rejected"``, ``"error"``, ``"timeout"``,
    ``"cancelled"``) counts as failed.
``cost_usd``
    Finite, non-negative number (``int``, ``float`` or ``Decimal``) used only
    when ``cost_known`` is true. It is converted to exact integer microdollars
    with ``round(cost_usd * 1_000_000)``.
``cost_known``
    ``bool``. ``False`` means the cost of that job is unknown; its ``cost_usd``
    value is ignored.

Cost honesty rules: ``paid_micros`` is ``None`` when any accepted job has an
unknown cost, and ``failed_micros`` is ``None`` when any failed job has an
unknown cost. A legitimate ``$0.00`` with ``cost_known=True`` is kept as ``0``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Iterable, Mapping

__all__ = ["CostSummary", "summarize_costs"]

ACCEPTED_STATUS = "accepted"
MICROS_PER_USD = 1_000_000


@dataclass(frozen=True)
class CostSummary:
    """Aggregate cost figures for a set of job events."""

    total_jobs: int
    accepted_jobs: int
    failed_jobs: int
    known_cost_jobs: int
    unknown_cost_jobs: int
    paid_micros: int | None
    failed_micros: int | None
    all_in_cost_per_accepted_usd: float | None
    known_only_cost_per_accepted_usd: float | None


def summarize_costs(events: Iterable[Any]) -> CostSummary:
    """Summarize job ``events`` into a :class:`CostSummary`.

    Raises :class:`ValueError` for missing fields or invalid costs and
    :class:`TypeError` for fields of the wrong type.
    """
    total_jobs = 0
    accepted_jobs = 0
    known_cost_jobs = 0
    unknown_cost_jobs = 0
    accepted_unknown = 0
    failed_unknown = 0
    paid_micros = 0
    failed_micros = 0
    known_micros = 0

    for index, event in enumerate(events):
        status = _field(event, "status", index)
        if not isinstance(status, str):
            raise TypeError(f"event {index} status must be a string, got {status!r}")
        cost_known = _field(event, "cost_known", index)
        if not isinstance(cost_known, bool):
            raise TypeError(f"event {index} cost_known must be a bool, got {cost_known!r}")
        accepted = status == ACCEPTED_STATUS

        total_jobs += 1
        if accepted:
            accepted_jobs += 1

        if not cost_known:
            unknown_cost_jobs += 1
            if accepted:
                accepted_unknown += 1
            else:
                failed_unknown += 1
            continue

        micros = _micros(_field(event, "cost_usd", index), index)
        known_cost_jobs += 1
        known_micros += micros
        if accepted:
            paid_micros += micros
        else:
            failed_micros += micros

    failed_jobs = total_jobs - accepted_jobs
    paid_total = None if accepted_unknown else paid_micros
    failed_total = None if failed_unknown else failed_micros

    all_in = None
    if accepted_jobs > 0 and unknown_cost_jobs == 0:
        all_in = (paid_total + failed_total) / MICROS_PER_USD / accepted_jobs

    known_only = None
    if accepted_jobs > 0 and known_cost_jobs > 0:
        known_only = known_micros / MICROS_PER_USD / accepted_jobs

    return CostSummary(
        total_jobs=total_jobs,
        accepted_jobs=accepted_jobs,
        failed_jobs=failed_jobs,
        known_cost_jobs=known_cost_jobs,
        unknown_cost_jobs=unknown_cost_jobs,
        paid_micros=paid_total,
        failed_micros=failed_total,
        all_in_cost_per_accepted_usd=all_in,
        known_only_cost_per_accepted_usd=known_only,
    )


def _field(event: Any, name: str, index: int) -> Any:
    if isinstance(event, Mapping):
        if name not in event:
            raise ValueError(f"event {index} is missing {name!r}")
        return event[name]
    if not hasattr(event, name):
        raise ValueError(f"event {index} is missing {name!r}")
    return getattr(event, name)


def _micros(value: Any, index: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise TypeError(f"event {index} cost_usd must be a number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"event {index} cost_usd must be finite, got {value!r}")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError(f"event {index} cost_usd must be finite, got {value!r}")
    if value < 0:
        raise ValueError(f"event {index} cost_usd must be non-negative, got {value!r}")
    return round(value * MICROS_PER_USD)
