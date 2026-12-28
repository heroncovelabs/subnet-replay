"""Compare a candidate swarm eval run against a baseline run.

Stdlib only. Pass rates are compared exactly (as :class:`fractions.Fraction`),
so the pass-rate threshold is applied without floating point drift.

Flags, always emitted in this order when they apply:

``pass_rate_regression``
    candidate pass rate dropped below baseline by more than ``max_pass_drop_pp``
    percentage points (a drop exactly at the limit passes).
``slower_wall_clock``
    candidate ``wall_clock_s`` is greater than the baseline's.
``higher_cost_per_accepted``
    both runs have known cost, both accepted some jobs, and the candidate's
    cost per accepted job is greater than the baseline's.
``incomplete_cost_coverage``
    either run has unknown cost (``unknown_cost_jobs > 0`` or
    ``total_cost_usd is None``).

Verdict: ``reject`` when ``pass_rate_regression`` is set, ``hold`` when any
other flag is set, otherwise ``promote``.

``cost_ratio`` is only computed when both runs have known cost, both have
accepted jobs and the baseline cost per accepted job is non-zero; otherwise it
is ``None``. Unknown cost is never reported as ``$0.00``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

__all__ = ["RunMetrics", "ComparisonResult", "compare_runs"]


@dataclass(frozen=True)
class RunMetrics:
    name: str
    total_jobs: int
    accepted_jobs: int
    wall_clock_s: float
    total_cost_usd: float | None
    unknown_cost_jobs: int = 0

    def __post_init__(self) -> None:
        if self.total_jobs < 0:
            raise ValueError("total_jobs must be non-negative")
        if not 0 <= self.accepted_jobs <= self.total_jobs:
            raise ValueError("accepted_jobs must be between 0 and total_jobs")
        if not 0 <= self.unknown_cost_jobs <= self.total_jobs:
            raise ValueError("unknown_cost_jobs must be between 0 and total_jobs")
        if not math.isfinite(self.wall_clock_s) or self.wall_clock_s < 0:
            raise ValueError("wall_clock_s must be a finite non-negative number")
        if self.total_cost_usd is not None and (
            not math.isfinite(self.total_cost_usd) or self.total_cost_usd < 0
        ):
            raise ValueError("total_cost_usd must be a finite non-negative number or None")


@dataclass(frozen=True)
class ComparisonResult:
    baseline_name: str
    candidate_name: str
    pass_rate_delta_pp: float
    speedup_ratio: float | None
    cost_ratio: float | None
    regression_flags: tuple[str, ...]
    verdict: str


def _pass_rate(run: RunMetrics) -> Fraction:
    if run.total_jobs == 0:
        return Fraction(0)
    return Fraction(run.accepted_jobs, run.total_jobs)


def _has_known_cost(run: RunMetrics) -> bool:
    return run.unknown_cost_jobs == 0 and run.total_cost_usd is not None


def _cost_per_accepted(run: RunMetrics) -> float | None:
    """Cost per accepted job, or ``None`` when it cannot be known."""
    if not _has_known_cost(run) or run.accepted_jobs <= 0:
        return None
    return run.total_cost_usd / run.accepted_jobs


def compare_runs(
    baseline: RunMetrics,
    candidate: RunMetrics,
    *,
    max_pass_drop_pp: float = 2.0,
) -> ComparisonResult:
    """Compare ``candidate`` against ``baseline`` and return a verdict."""
    if max_pass_drop_pp < 0:
        raise ValueError("max_pass_drop_pp must be non-negative")

    delta = (_pass_rate(candidate) - _pass_rate(baseline)) * 100
    flags: list[str] = []

    if delta < -Fraction(max_pass_drop_pp):
        flags.append("pass_rate_regression")

    speedup_ratio: float | None = None
    if candidate.wall_clock_s > 0:
        speedup_ratio = baseline.wall_clock_s / candidate.wall_clock_s
    if candidate.wall_clock_s > baseline.wall_clock_s:
        flags.append("slower_wall_clock")

    cost_ratio: float | None = None
    base_cpa = _cost_per_accepted(baseline)
    cand_cpa = _cost_per_accepted(candidate)
    if base_cpa is not None and cand_cpa is not None:
        if base_cpa > 0:
            cost_ratio = cand_cpa / base_cpa
        if cand_cpa > base_cpa:
            flags.append("higher_cost_per_accepted")

    if not (_has_known_cost(baseline) and _has_known_cost(candidate)):
        flags.append("incomplete_cost_coverage")

    if "pass_rate_regression" in flags:
        verdict = "reject"
    elif flags:
        verdict = "hold"
    else:
        verdict = "promote"

    return ComparisonResult(
        baseline_name=baseline.name,
        candidate_name=candidate.name,
        pass_rate_delta_pp=float(delta),
        speedup_ratio=speedup_ratio,
        cost_ratio=cost_ratio,
        regression_flags=tuple(flags),
        verdict=verdict,
    )
