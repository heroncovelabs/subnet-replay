"""Rolling evaluation pass-rate drift guard (pure stdlib).

Evaluation runs are given in chronological order as :class:`EvalRun` values
(``passed`` out of ``total`` tasks). For every position where enough history
exists, the most recent ``current_window`` runs are pooled and compared with
the ``baseline_window`` runs immediately before them using a one-sided
two-proportion z-test.

A position is flagged as a regression only when both:

* the pooled z-score is at or below ``-z_critical`` for the chosen ``alpha``
  (the drop is statistically significant), and
* the upper confidence bound of ``current_rate - baseline_rate`` is at or
  below ``-min_drop`` (the drop is large enough to matter).

Requiring both keeps small, noisy dips on public repo or private repo
evaluation suites from raising false alarms. Identical inputs always yield
identical output.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

__all__ = ["DriftCheck", "DriftReport", "EvalRun", "detect_pass_rate_drift"]

_NORMAL = NormalDist()


@dataclass(frozen=True)
class EvalRun:
    """One evaluation run: ``passed`` out of ``total`` Graded tasks."""

    label: str
    passed: int
    total: int


@dataclass(frozen=True)
class DriftCheck:
    """Comparison of one current window against its preceding baseline window.

    ``lower_bound`` and ``upper_bound`` bound ``current_rate - baseline_rate``
    at the two-sided ``1 - 2 * alpha`` confidence level, matching the
    one-sided test.
    """

    label: str
    baseline_passed: int
    baseline_total: int
    current_passed: int
    current_total: int
    baseline_rate: float
    current_rate: float
    z_score: float
    p_value: float
    lower_bound: float
    upper_bound: float
    regression: bool

    @property
    def delta(self) -> float:
        return self.current_rate - self.baseline_rate


@dataclass(frozen=True)
class DriftReport:
    """All rolling checks plus the subset flagged as regressions."""

    alpha: float
    z_critical: float
    min_drop: float
    checks: tuple[DriftCheck, ...]

    @property
    def regressions(self) -> tuple[DriftCheck, ...]:
        return tuple(check for check in self.checks if check.regression)

    @property
    def has_regression(self) -> bool:
        return any(check.regression for check in self.checks)


def _require_count(value: object, name: str, index: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"run {index}: {name} must be an int, got {value!r}")
    return value


def _validate_runs(runs: Sequence[EvalRun]) -> None:
    if isinstance(runs, (str, bytes)) or not isinstance(runs, Sequence):
        raise TypeError("runs must be a sequence of EvalRun")
    for index, run in enumerate(runs):
        if not isinstance(run, EvalRun):
            raise TypeError(f"run {index}: must be an EvalRun, got {type(run).__name__}")
        if not isinstance(run.label, str) or not run.label.strip():
            raise ValueError(f"run {index}: label must be a non-empty string, got {run.label!r}")
        passed = _require_count(run.passed, "passed", index)
        total = _require_count(run.total, "total", index)
        if total <= 0:
            raise ValueError(f"run {index}: total must be positive, got {total}")
        if not 0 <= passed <= total:
            raise ValueError(f"run {index}: passed must be within [0, {total}], got {passed}")


def _require_window(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _require_fraction(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value) or not low <= value < high:
        raise ValueError(f"{name} must be within [{low}, {high}), got {value!r}")
    return float(value)


def _compare(
    label: str,
    baseline: Sequence[EvalRun],
    current: Sequence[EvalRun],
    z_critical: float,
    min_drop: float,
) -> DriftCheck:
    b_passed = sum(run.passed for run in baseline)
    b_total = sum(run.total for run in baseline)
    c_passed = sum(run.passed for run in current)
    c_total = sum(run.total for run in current)
    b_rate = b_passed / b_total
    c_rate = c_passed / c_total
    delta = c_rate - b_rate

    pooled = (b_passed + c_passed) / (b_total + c_total)
    pooled_se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / b_total + 1.0 / c_total))
    # A pooled rate of 0 or 1 means both windows have identical rates.
    z_score = delta / pooled_se if pooled_se > 0.0 else 0.0
    p_value = _NORMAL.cdf(z_score)

    spread_se = math.sqrt(b_rate * (1.0 - b_rate) / b_total + c_rate * (1.0 - c_rate) / c_total)
    lower_bound = delta - z_critical * spread_se
    upper_bound = delta + z_critical * spread_se

    regression = z_score <= -z_critical and upper_bound <= -min_drop
    return DriftCheck(
        label=label,
        baseline_passed=b_passed,
        baseline_total=b_total,
        current_passed=c_passed,
        current_total=c_total,
        baseline_rate=b_rate,
        current_rate=c_rate,
        z_score=z_score,
        p_value=p_value,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        regression=regression,
    )


def detect_pass_rate_drift(
    runs: Sequence[EvalRun],
    *,
    baseline_window: int = 5,
    current_window: int = 1,
    alpha: float = 0.01,
    min_drop: float = 0.0,
) -> DriftReport:
    """Run the rolling two-proportion z-test over chronological ``runs``.

    One :class:`DriftCheck` is produced for each run that closes a full
    ``baseline_window + current_window`` span, labelled with that run's label.
    Fewer runs than the span yield a report with no checks.

    ``alpha`` is the one-sided significance level in ``(0, 0.5)`` and
    ``min_drop`` the smallest pass-rate drop in ``[0, 1)`` worth flagging.

    Raises :class:`TypeError` for wrongly typed arguments and
    :class:`ValueError` for out-of-range values or malformed runs.
    """
    _validate_runs(runs)
    baseline_window = _require_window(baseline_window, "baseline_window")
    current_window = _require_window(current_window, "current_window")
    alpha = _require_fraction(alpha, "alpha", 0.0, 0.5)
    if alpha == 0.0:
        raise ValueError("alpha must be within (0.0, 0.5), got 0.0")
    min_drop = _require_fraction(min_drop, "min_drop", 0.0, 1.0)

    z_critical = _NORMAL.inv_cdf(1.0 - alpha)
    span = baseline_window + current_window
    checks = tuple(
        _compare(
            runs[end - 1].label,
            runs[end - span : end - current_window],
            runs[end - current_window : end],
            z_critical,
            min_drop,
        )
        for end in range(span, len(runs) + 1)
    )
    return DriftReport(alpha=alpha, z_critical=z_critical, min_drop=min_drop, checks=checks)
