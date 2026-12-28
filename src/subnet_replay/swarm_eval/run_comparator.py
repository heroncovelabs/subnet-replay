"""Compare a candidate swarm eval run against a baseline run (ticket P7-05).

Stdlib only. :func:`compare_runs` reports three metrics:

``pass_rate_delta_pp``
    ``candidate_pass_rate - baseline_pass_rate`` in percentage points, where a
    run's pass rate is ``accepted_jobs / total_jobs`` (``0`` for a run with no
    jobs). The delta is computed with exact rational arithmetic.
``speedup_ratio``
    ``baseline.wall_clock_s / candidate.wall_clock_s``; ``None`` when the
    candidate wall clock is zero.
``cost_ratio``
    ``candidate_cost_per_accepted / baseline_cost_per_accepted``. It is only
    computed when both runs have fully known cost (``total_cost_usd`` is set
    and ``unknown_cost_jobs == 0``) and at least one accepted job; it is also
    ``None`` when the baseline cost per accepted job is zero. Unknown cost is
    never treated as ``$0.00``.

Regression flags are emitted in this fixed order:

``pass_rate_regression``
    The pass rate dropped by more than ``max_pass_drop_pp`` (inclusive limit).
``slower_wall_clock``
    ``speedup_ratio < 1``.
``higher_cost_per_accepted``
    Both costs per accepted job are known and the candidate's is higher.
``incomplete_cost_coverage``
    Either run has unknown cost, so cost could not be compared.

The verdict is ``reject`` on a pass-rate regression, ``hold`` on any other
flag, and ``promote`` when no flag is raised.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "HIGHER_COST_PER_ACCEPTED",
    "HOLD",
    "INCOMPLETE_COST_COVERAGE",
    "PASS_RATE_REGRESSION",
    "PROMOTE",
    "REJECT",
    "SLOWER_WALL_CLOCK",
    "ComparisonResult",
    "RunMetrics",
    "compare_runs",
]

PASS_RATE_REGRESSION = "pass_rate_regression"
SLOWER_WALL_CLOCK = "slower_wall_clock"
HIGHER_COST_PER_ACCEPTED = "higher_cost_per_accepted"
INCOMPLETE_COST_COVERAGE = "incomplete_cost_coverage"

PROMOTE = "promote"
HOLD = "hold"
REJECT = "reject"


@dataclass(frozen=True)
class RunMetrics:
    name: str
    total_jobs: int
    accepted_jobs: int
    wall_clock_s: float
    total_cost_usd: float | None
    unknown_cost_jobs: int = 0

    def __post_init__(self) -> None:
        for field in ("total_jobs", "accepted_jobs", "unknown_cost_jobs"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a non-negative int, got {value!r}")
        if self.accepted_jobs > self.total_jobs:
            raise ValueError("accepted_jobs must not exceed total_jobs")
        if self.unknown_cost_jobs > self.total_jobs:
            raise ValueError("unknown_cost_jobs must not exceed total_jobs")
        _check_non_negative("wall_clock_s", self.wall_clock_s)
        if self.total_cost_usd is not None:
            _check_non_negative("total_cost_usd", self.total_cost_usd)

    @property
    def has_known_cost(self) -> bool:
        return self.total_cost_usd is not None and self.unknown_cost_jobs == 0


@dataclass(frozen=True)
class ComparisonResult:
    baseline_name: str
    candidate_name: str
    pass_rate_delta_pp: float
    speedup_ratio: float | None
    cost_ratio: float | None
    regression_flags: tuple[str, ...]
    verdict: str


def compare_runs(
    baseline: RunMetrics,
    candidate: RunMetrics,
    *,
    max_pass_drop_pp: float = 2.0,
) -> ComparisonResult:
    """Compare ``candidate`` against ``baseline`` and decide a verdict."""
    _check_non_negative("max_pass_drop_pp", max_pass_drop_pp)

    delta_pp = _pass_rate_pp(candidate) - _pass_rate_pp(baseline)

    speedup_ratio = None
    if candidate.wall_clock_s > 0:
        speedup_ratio = baseline.wall_clock_s / candidate.wall_clock_s

    baseline_cpa = _cost_per_accepted(baseline)
    candidate_cpa = _cost_per_accepted(candidate)
    cost_ratio = None
    if baseline_cpa is not None and candidate_cpa is not None and baseline_cpa > 0:
        cost_ratio = float(candidate_cpa / baseline_cpa)

    flags = []
    if -delta_pp > Fraction(max_pass_drop_pp):
        flags.append(PASS_RATE_REGRESSION)
    if speedup_ratio is not None and speedup_ratio < 1:
        flags.append(SLOWER_WALL_CLOCK)
    if baseline_cpa is not None and candidate_cpa is not None and candidate_cpa > baseline_cpa:
        flags.append(HIGHER_COST_PER_ACCEPTED)
    if not (baseline.has_known_cost and candidate.has_known_cost):
        flags.append(INCOMPLETE_COST_COVERAGE)

    if PASS_RATE_REGRESSION in flags:
        verdict = REJECT
    elif flags:
        verdict = HOLD
    else:
        verdict = PROMOTE

    return ComparisonResult(
        baseline_name=baseline.name,
        candidate_name=candidate.name,
        pass_rate_delta_pp=float(delta_pp),
        speedup_ratio=speedup_ratio,
        cost_ratio=cost_ratio,
        regression_flags=tuple(flags),
        verdict=verdict,
    )


def _pass_rate_pp(run: RunMetrics) -> Fraction:
    if run.total_jobs == 0:
        return Fraction(0)
    return Fraction(100 * run.accepted_jobs, run.total_jobs)


def _cost_per_accepted(run: RunMetrics) -> Fraction | None:
    if not run.has_known_cost or run.accepted_jobs == 0:
        return None
    return Fraction(run.total_cost_usd) / run.accepted_jobs


def _check_non_negative(field: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and non-negative, got {value!r}")
