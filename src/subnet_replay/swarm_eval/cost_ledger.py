"""Honest cost accounting for swarm eval jobs in exact integer microdollars.

Stdlib only. Each event is a mapping or an object with matching attributes
providing:

``status``
    ``"accepted"`` or ``"failed"``.
``cost_known``
    ``bool``; ``False`` means the job's spend was not observed.
``cost_usd``
    Finite non-negative ``int`` or ``float``. Required when ``cost_known`` is
    ``True`` and ignored otherwise (it may be ``None``).

Costs are converted once with ``round(cost_usd * 1_000_000)`` and summed as
integers, so totals never drift. Cost Honesty: a subgroup total is ``None``
whenever any job in it has an unknown cost, rather than silently treating
the unknown spend as ``$0.00``. A known ``$0.00`` stays ``0``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

__all__ = ["CostSummary", "summarize_costs"]

MICROS_PER_USD = 1_000_000
ACCEPTED = "accepted"
FAILED = "failed"


@dataclass(frozen=True)
class CostSummary:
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
    """Summarize ``events`` into a :class:`CostSummary`.

    ``paid_micros`` and ``failed_micros`` are the exact spend on accepted and
    failed jobs, each ``None`` if any job in that subgroup has an unknown
    cost. ``all_in_cost_per_accepted_usd`` is the total spend per accepted job
    and is only reported with full cost coverage. ``known_only_cost_per_
    accepted_usd`` divides the known spend alone, so it is a lower bound when
    some costs are unknown. Both are ``None`` without accepted jobs. Raises
    :class:`TypeError` or :class:`ValueError` for malformed events.
    """
    counts = {ACCEPTED: 0, FAILED: 0}
    micros = {ACCEPTED: 0, FAILED: 0}
    unknown = {ACCEPTED: 0, FAILED: 0}
    for index, event in enumerate(events):
        status = _field(event, "status", index)
        if status not in counts:
            raise ValueError(f"event {index}: status must be {ACCEPTED!r} or {FAILED!r}, got {status!r}")
        cost_known = _field(event, "cost_known", index)
        if not isinstance(cost_known, bool):
            raise TypeError(f"event {index}: cost_known must be a bool, got {type(cost_known).__name__}")
        counts[status] += 1
        if cost_known:
            micros[status] += _to_micros(_field(event, "cost_usd", index), index)
        else:
            unknown[status] += 1

    accepted_jobs = counts[ACCEPTED]
    total_jobs = accepted_jobs + counts[FAILED]
    unknown_cost_jobs = unknown[ACCEPTED] + unknown[FAILED]
    known_cost_jobs = total_jobs - unknown_cost_jobs
    paid_micros = None if unknown[ACCEPTED] else micros[ACCEPTED]
    failed_micros = None if unknown[FAILED] else micros[FAILED]

    all_in = None
    if accepted_jobs > 0 and unknown_cost_jobs == 0:
        all_in = (paid_micros + failed_micros) / MICROS_PER_USD / accepted_jobs
    known_only = None
    if accepted_jobs > 0 and known_cost_jobs > 0:
        known_only = (micros[ACCEPTED] + micros[FAILED]) / MICROS_PER_USD / accepted_jobs

    return CostSummary(
        total_jobs=total_jobs,
        accepted_jobs=accepted_jobs,
        failed_jobs=counts[FAILED],
        known_cost_jobs=known_cost_jobs,
        unknown_cost_jobs=unknown_cost_jobs,
        paid_micros=paid_micros,
        failed_micros=failed_micros,
        all_in_cost_per_accepted_usd=all_in,
        known_only_cost_per_accepted_usd=known_only,
    )


def _field(event: Any, name: str, index: int) -> Any:
    if isinstance(event, Mapping):
        if name not in event:
            raise ValueError(f"event {index}: missing field {name!r}")
        return event[name]
    if not hasattr(event, name):
        raise ValueError(f"event {index}: missing field {name!r}")
    return getattr(event, name)


def _to_micros(cost_usd: Any, index: int) -> int:
    if isinstance(cost_usd, bool) or not isinstance(cost_usd, (int, float)):
        raise TypeError(f"event {index}: cost_usd must be a number, got {type(cost_usd).__name__}")
    if not math.isfinite(cost_usd) or cost_usd < 0:
        raise ValueError(f"event {index}: cost_usd must be finite and non-negative, got {cost_usd!r}")
    return round(cost_usd * MICROS_PER_USD)
