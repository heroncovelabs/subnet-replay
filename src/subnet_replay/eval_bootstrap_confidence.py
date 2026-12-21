"""Seeded bootstrap confidence intervals for pass-rate deltas (pure stdlib).

Two evaluation cohorts are compared: a *baseline* cohort (labelled
``"public repo"`` by default) and a *candidate* cohort (labelled
``"private repo"`` by default).  Each cohort is a non-empty iterable of
``bool`` Graded outcomes, ``True`` meaning the task passed.  Integers, strings
and other truthy values are rejected so a malformed outcome cannot be counted
silently.

The observed delta is ``candidate_pass_rate - baseline_pass_rate``.  The
confidence interval is a percentile bootstrap: each of ``resamples`` rounds
draws every cohort with replacement at its own size, and the interval bounds
are the ``(1 - confidence) / 2`` and ``(1 + confidence) / 2`` quantiles of the
resampled deltas, linearly interpolated between order statistics.  All random
draws come from a private :class:`random.Random` seeded with ``seed``, so the
same inputs always produce the same interval and the global random state is
never touched.  Outcome order does not affect the result.

:func:`bootstrap_pass_rate_delta` returns a :class:`BootstrapDeltaResult`; it
raises :class:`TypeError` for a wrongly typed argument and :class:`ValueError`
for an out-of-range value.  :func:`format_bootstrap_summary` renders a result
as a short Markdown note signed by the Ormas team.
"""
from __future__ import annotations

import math
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "DEFAULT_CONFIDENCE",
    "DEFAULT_RESAMPLES",
    "DEFAULT_SEED",
    "BootstrapDeltaResult",
    "bootstrap_pass_rate_delta",
    "format_bootstrap_summary",
]

DEFAULT_RESAMPLES = 2000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_SEED = 0
SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class BootstrapDeltaResult:
    """Observed pass-rate delta with its seeded bootstrap confidence interval."""

    baseline_label: str
    candidate_label: str
    baseline_passed: int
    baseline_total: int
    candidate_passed: int
    candidate_total: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    delta: float
    ci_lower: float
    ci_upper: float
    confidence: float
    resamples: int
    seed: int

    @property
    def significant(self) -> bool:
        """``True`` when the interval excludes zero."""
        return self.ci_lower > 0.0 or self.ci_upper < 0.0

    @property
    def direction(self) -> str:
        """``"improved"``, ``"regressed"`` or ``"inconclusive"`` for the candidate."""
        if self.ci_lower > 0.0:
            return "improved"
        if self.ci_upper < 0.0:
            return "regressed"
        return "inconclusive"

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready mapping including the derived ``significant`` and ``direction``."""
        data = asdict(self)
        data["significant"] = self.significant
        data["direction"] = self.direction
        return data


def _validate_outcomes(name: str, outcomes: Any) -> list[bool]:
    if isinstance(outcomes, (str, bytes)) or not isinstance(outcomes, Iterable):
        raise TypeError(f"{name} must be an iterable of bool outcomes, got {type(outcomes).__name__}")
    values = list(outcomes)
    if not values:
        raise ValueError(f"{name} must contain at least one outcome")
    for index, value in enumerate(values):
        if not isinstance(value, bool):
            raise TypeError(f"{name}[{index}] must be a bool, got {type(value).__name__}")
    return values


def _validate_label(name: str, label: Any) -> str:
    if not isinstance(label, str):
        raise TypeError(f"{name} must be a str, got {type(label).__name__}")
    stripped = label.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string")
    return stripped


def _validate_int(name: str, value: Any, minimum: int | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _validate_confidence(confidence: Any) -> float:
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise TypeError(f"confidence must be a number, got {type(confidence).__name__}")
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence!r}")
    return float(confidence)


def _resampled_passes(rng: random.Random, passed: int, total: int) -> int:
    """Pass count of one with-replacement draw of ``total`` outcomes."""
    return sum(1 for _ in range(total) if rng.randrange(total) < passed)


def _quantile(sorted_values: list[float], q: float) -> float:
    """Linearly interpolated quantile of an ascending, non-empty list."""
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


def bootstrap_pass_rate_delta(
    baseline: Iterable[bool],
    candidate: Iterable[bool],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
    baseline_label: str = "public repo",
    candidate_label: str = "private repo",
) -> BootstrapDeltaResult:
    """Bootstrap a confidence interval for ``candidate`` minus ``baseline`` pass rate."""
    baseline_values = _validate_outcomes("baseline", baseline)
    candidate_values = _validate_outcomes("candidate", candidate)
    resamples = _validate_int("resamples", resamples, 1)
    seed = _validate_int("seed", seed, None)
    confidence = _validate_confidence(confidence)
    baseline_label = _validate_label("baseline_label", baseline_label)
    candidate_label = _validate_label("candidate_label", candidate_label)
    if baseline_label == candidate_label:
        raise ValueError(f"baseline_label and candidate_label must differ, both are {baseline_label!r}")

    baseline_total = len(baseline_values)
    candidate_total = len(candidate_values)
    baseline_passed = sum(baseline_values)
    candidate_passed = sum(candidate_values)
    baseline_rate = baseline_passed / baseline_total
    candidate_rate = candidate_passed / candidate_total

    rng = random.Random(seed)
    deltas = sorted(
        _resampled_passes(rng, candidate_passed, candidate_total) / candidate_total
        - _resampled_passes(rng, baseline_passed, baseline_total) / baseline_total
        for _ in range(resamples)
    )
    tail = (1.0 - confidence) / 2.0

    return BootstrapDeltaResult(
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        baseline_passed=baseline_passed,
        baseline_total=baseline_total,
        candidate_passed=candidate_passed,
        candidate_total=candidate_total,
        baseline_pass_rate=baseline_rate,
        candidate_pass_rate=candidate_rate,
        delta=candidate_rate - baseline_rate,
        ci_lower=_quantile(deltas, tail),
        ci_upper=_quantile(deltas, 1.0 - tail),
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )


def format_bootstrap_summary(result: BootstrapDeltaResult) -> str:
    """Render ``result`` as a Markdown note signed by the Ormas team."""
    if not isinstance(result, BootstrapDeltaResult):
        raise TypeError(f"result must be a BootstrapDeltaResult, got {type(result).__name__}")
    percent = f"{result.confidence * 100:g}"
    lines = [
        "## Graded pass-rate delta",
        "",
        f"- {result.baseline_label}: {result.baseline_passed}/{result.baseline_total} passed "
        f"({result.baseline_pass_rate:.2%})",
        f"- {result.candidate_label}: {result.candidate_passed}/{result.candidate_total} passed "
        f"({result.candidate_pass_rate:.2%})",
        f"- Delta: {result.delta:+.4f} ({percent}% CI {result.ci_lower:+.4f} to {result.ci_upper:+.4f}; "
        f"{result.resamples} resamples, seed {result.seed})",
        f"- Verdict: {result.direction}",
        "",
        f"-- {SIGNATURE}",
    ]
    return "\n".join(lines) + "\n"
