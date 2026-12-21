"""SN3 Teutonic multi-metric pass/fail gate.

Stdlib only and deterministic. A candidate run is described by a mapping of
metric name to finite score (higher is better) and a mapping of bucket name to
sample count. The gate applies three independent kinds of check, configured by
:class:`GateConfig`:

``weighted_score``
    The weight-normalised mean ``sum(w * score) / sum(w)`` over
    ``metric_weights`` must be ``>= weighted_score_floor``. Each metric listed
    in ``metric_floors`` must also be ``>=`` its own floor.
``zero_regression``
    Each metric in ``zero_regression_metrics`` must be ``>=`` its value in the
    baseline run; any decrease at all fails.
``bucket_min_count``
    Each bucket in ``bucket_min_counts`` must hold at least that many samples;
    a bucket absent from the counts holds zero.

Every floor is inclusive. The gate passes only when no check fails. Malformed
configuration or input raises :class:`TypeError` or :class:`ValueError`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "BUCKET_MIN_COUNT",
    "METRIC_FLOOR",
    "SIGNATURE",
    "WEIGHTED_SCORE",
    "ZERO_REGRESSION",
    "CheckResult",
    "GateConfig",
    "GateResult",
    "evaluate_metric_threshold_gate",
    "render_markdown",
]

WEIGHTED_SCORE = "weighted_score"
METRIC_FLOOR = "metric_floor"
ZERO_REGRESSION = "zero_regression"
BUCKET_MIN_COUNT = "bucket_min_count"

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class GateConfig:
    """Thresholds for the gate; at least one check must be configured."""

    metric_weights: Mapping[str, float] = field(default_factory=dict)
    weighted_score_floor: float = 0.0
    metric_floors: Mapping[str, float] = field(default_factory=dict)
    zero_regression_metrics: tuple[str, ...] = ()
    bucket_min_counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        weights = _name_mapping(self.metric_weights, "metric_weights")
        for name, weight in weights.items():
            if _finite(weight, f"metric_weights[{name!r}]") <= 0:
                raise ValueError(f"metric_weights[{name!r}] must be > 0, got {weight!r}")
        _finite(self.weighted_score_floor, "weighted_score_floor")
        for name, floor in _name_mapping(self.metric_floors, "metric_floors").items():
            _finite(floor, f"metric_floors[{name!r}]")

        if not isinstance(self.zero_regression_metrics, tuple):
            raise TypeError("zero_regression_metrics must be a tuple of metric names")
        for name in self.zero_regression_metrics:
            _check_name(name, "zero_regression_metrics")
        if len(set(self.zero_regression_metrics)) != len(self.zero_regression_metrics):
            raise ValueError("zero_regression_metrics must not contain duplicates")

        for name, count in _name_mapping(self.bucket_min_counts, "bucket_min_counts").items():
            _count(count, f"bucket_min_counts[{name!r}]")

        if not (weights or self.metric_floors or self.zero_regression_metrics or self.bucket_min_counts):
            raise ValueError("GateConfig must configure at least one check")


@dataclass(frozen=True)
class CheckResult:
    """One evaluated check; ``observed`` must be ``>= required`` to pass."""

    kind: str
    subject: str
    observed: float
    required: float
    passed: bool


@dataclass(frozen=True)
class GateResult:
    weighted_score: float | None
    checks: tuple[CheckResult, ...]
    passed: bool

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        return tuple(check for check in self.checks if not check.passed)


def evaluate_metric_threshold_gate(
    candidate_metrics: Mapping[str, float],
    config: GateConfig,
    *,
    baseline_metrics: Mapping[str, float] | None = None,
    bucket_counts: Mapping[str, int] | None = None,
) -> GateResult:
    """Evaluate ``candidate_metrics`` and ``bucket_counts`` against ``config``.

    ``checks`` lists the weighted score first, then metric floors, zero-regression
    checks and bucket minimums, each group sorted by name so the output is
    stable. ``weighted_score`` is ``None`` when no weights are configured.
    ``baseline_metrics`` is required when ``zero_regression_metrics`` is set.
    """
    if not isinstance(config, GateConfig):
        raise TypeError("config must be a GateConfig instance")
    candidate = _metrics(candidate_metrics, "candidate_metrics")
    counts = {} if bucket_counts is None else _bucket_counts(bucket_counts)

    checks: list[CheckResult] = []
    weighted_score: float | None = None
    if config.metric_weights:
        names = sorted(config.metric_weights)
        _require(candidate, names, "candidate_metrics")
        total_weight = math.fsum(float(config.metric_weights[name]) for name in names)
        weighted_score = math.fsum(float(config.metric_weights[name]) * candidate[name] for name in names) / total_weight
        checks.append(_check(WEIGHTED_SCORE, "weighted", weighted_score, config.weighted_score_floor))

    floor_names = sorted(config.metric_floors)
    _require(candidate, floor_names, "candidate_metrics")
    checks.extend(_check(METRIC_FLOOR, name, candidate[name], config.metric_floors[name]) for name in floor_names)

    if config.zero_regression_metrics:
        if baseline_metrics is None:
            raise ValueError("baseline_metrics is required when zero_regression_metrics is set")
        baseline = _metrics(baseline_metrics, "baseline_metrics")
        regression_names = sorted(config.zero_regression_metrics)
        _require(candidate, regression_names, "candidate_metrics")
        _require(baseline, regression_names, "baseline_metrics")
        checks.extend(_check(ZERO_REGRESSION, name, candidate[name], baseline[name]) for name in regression_names)

    checks.extend(
        _check(BUCKET_MIN_COUNT, name, counts.get(name, 0), config.bucket_min_counts[name])
        for name in sorted(config.bucket_min_counts)
    )

    return GateResult(
        weighted_score=weighted_score,
        checks=tuple(checks),
        passed=all(check.passed for check in checks),
    )


def render_markdown(result: GateResult) -> str:
    """Render ``result`` as a Markdown section for a public repo or private repo PR comment."""
    lines = [
        f"### SN3 Teutonic metric threshold gate: {'PASS' if result.passed else 'FAIL'}",
        "",
        "| Check | Subject | Observed | Required | Status |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for check in result.checks:
        lines.append(
            f"| {check.kind} | {check.subject} | {check.observed:g} | >= {check.required:g} "
            f"| {'pass' if check.passed else '**FAIL**'} |"
        )
    lines.extend(["", f"-- {SIGNATURE}"])
    return "\n".join(lines) + "\n"


def _check(kind: str, subject: str, observed: float, required: float) -> CheckResult:
    return CheckResult(kind=kind, subject=subject, observed=observed, required=required, passed=observed >= required)


def _check_name(name: object, where: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{where}: names must be non-empty strings, got {name!r}")
    return name


def _name_mapping(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a mapping")
    for name in value:
        _check_name(name, where)
    return value


def _finite(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{where} must be a finite number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number, got {value!r}")
    return float(value)


def _count(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where} must be a non-negative int, got {value!r}")
    if value < 0:
        raise ValueError(f"{where} must be a non-negative int, got {value!r}")
    return value


def _metrics(values: object, where: str) -> dict[str, float]:
    return {name: _finite(score, f"{where}[{name!r}]") for name, score in _name_mapping(values, where).items()}


def _bucket_counts(values: object) -> dict[str, int]:
    return {
        name: _count(count, f"bucket_counts[{name!r}]")
        for name, count in _name_mapping(values, "bucket_counts").items()
    }


def _require(metrics: Mapping[str, float], names: list[str], where: str) -> None:
    missing = [name for name in names if name not in metrics]
    if missing:
        raise ValueError(f"{where} is missing required metrics: {', '.join(missing)}")
