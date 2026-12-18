"""CI latency/cost/error-rate regression gate for baseline vs candidate traces.

Stdlib only. Each record is a mapping or an object (such as
:class:`~subnet_replay.trace.TraceRecord`) that supplies:

* ``latency_ms`` and ``cost_usd``: finite, non-negative numbers;
* optionally ``status_code`` and ``error``. A record is an error when its
  ``error`` value is truthy or its ``status_code`` is an int ``>= 400``.

Each run is reduced to three metrics, compared against explicit thresholds:

``p95_latency_ms``
    Nearest-rank p95 of ``latency_ms``. Its change is the relative increase in
    percent, limited by ``max_p95_latency_increase_pct``.
``mean_cost_usd``
    Mean ``cost_usd`` per record. Its change is the relative increase in
    percent, limited by ``max_mean_cost_increase_pct``.
``error_rate``
    Fraction of error records. Its change is the absolute increase in
    percentage points, limited by ``max_error_rate_increase_pp``.

A relative change from a zero baseline is ``0.0`` when the candidate is also
zero and ``math.inf`` otherwise. Limits are inclusive: a change exactly at its
limit passes, and improvements (negative changes) always pass.

Exit code policy: :data:`EXIT_PASS` when every metric passes,
:data:`EXIT_REGRESSION` when any metric regresses (unless ``warn_only``, which
reports the regression but exits :data:`EXIT_PASS`), and :data:`EXIT_USAGE`
from :func:`main` for unreadable or malformed input.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .jsonl_io import load_trace_jsonl

__all__ = [
    "EXIT_PASS",
    "EXIT_REGRESSION",
    "EXIT_USAGE",
    "GateResult",
    "GateThresholds",
    "MetricComparison",
    "evaluate_regression_gate",
    "main",
    "render_markdown",
]

EXIT_PASS = 0
EXIT_REGRESSION = 1
EXIT_USAGE = 2

P95_LATENCY_MS = "p95_latency_ms"
MEAN_COST_USD = "mean_cost_usd"
ERROR_RATE = "error_rate"

_LABELS = {
    P95_LATENCY_MS: "p95 latency (ms)",
    MEAN_COST_USD: "mean cost (USD)",
    ERROR_RATE: "error rate",
}

_ABSENT = object()


@dataclass(frozen=True)
class GateThresholds:
    """Maximum allowed regressions; every limit is a finite number ``>= 0``."""

    max_p95_latency_increase_pct: float
    max_mean_cost_increase_pct: float
    max_error_rate_increase_pp: float

    def __post_init__(self) -> None:
        for name in ("max_p95_latency_increase_pct", "max_mean_cost_increase_pct", "max_error_rate_increase_pp"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite number >= 0, got {value!r}")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    baseline: float
    candidate: float
    change: float
    limit: float
    passed: bool


@dataclass(frozen=True)
class GateResult:
    baseline_count: int
    candidate_count: int
    metrics: tuple[MetricComparison, ...]
    passed: bool
    exit_code: int


def evaluate_regression_gate(
    baseline_records: Iterable[Any],
    candidate_records: Iterable[Any],
    thresholds: GateThresholds,
    *,
    warn_only: bool = False,
) -> GateResult:
    """Compare ``candidate_records`` against ``baseline_records``.

    ``metrics`` holds one :class:`MetricComparison` per metric, in the order
    latency, cost, error rate. ``passed`` is true when no metric exceeds its
    limit; ``exit_code`` follows the module's exit code policy. Raises
    :class:`TypeError` or :class:`ValueError` for empty runs or malformed
    records.
    """
    if not isinstance(thresholds, GateThresholds):
        raise TypeError("thresholds must be a GateThresholds instance")
    baseline = _run_stats(baseline_records, "baseline")
    candidate = _run_stats(candidate_records, "candidate")

    metrics = (
        _compare(P95_LATENCY_MS, baseline, candidate, thresholds.max_p95_latency_increase_pct, _relative_pct),
        _compare(MEAN_COST_USD, baseline, candidate, thresholds.max_mean_cost_increase_pct, _relative_pct),
        _compare(ERROR_RATE, baseline, candidate, thresholds.max_error_rate_increase_pp, _absolute_pp),
    )
    passed = all(metric.passed for metric in metrics)
    return GateResult(
        baseline_count=baseline["count"],
        candidate_count=candidate["count"],
        metrics=metrics,
        passed=passed,
        exit_code=EXIT_PASS if passed or warn_only else EXIT_REGRESSION,
    )


def render_markdown(result: GateResult) -> str:
    """Render ``result`` as a Markdown section suitable for a PR comment."""
    lines = [
        f"### CI regression gate: {'PASS' if result.passed else 'FAIL'}",
        "",
        f"Baseline records: {result.baseline_count} | Candidate records: {result.candidate_count}",
        "",
        "| Metric | Baseline | Candidate | Change | Limit | Status |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for metric in result.metrics:
        suffix = " pp" if metric.metric == ERROR_RATE else "%"
        lines.append(
            f"| {_LABELS[metric.metric]} "
            f"| {_format_value(metric.metric, metric.baseline)} "
            f"| {_format_value(metric.metric, metric.candidate)} "
            f"| {_format_change(metric.change, suffix)} "
            f"| <= {_format_change(metric.limit, suffix)} "
            f"| {'pass' if metric.passed else '**FAIL**'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Gate two JSONL trace files, print the Markdown table and return the exit code."""
    parser = argparse.ArgumentParser(prog="ci-regression-gate", description=__doc__.splitlines()[0])
    parser.add_argument("baseline", help="baseline trace JSONL file")
    parser.add_argument("candidate", help="candidate trace JSONL file")
    parser.add_argument("--max-p95-latency-increase-pct", type=float, required=True)
    parser.add_argument("--max-mean-cost-increase-pct", type=float, required=True)
    parser.add_argument("--max-error-rate-increase-pp", type=float, required=True)
    parser.add_argument("--warn-only", action="store_true", help="report regressions but exit 0")
    args = parser.parse_args(argv)

    try:
        thresholds = GateThresholds(
            max_p95_latency_increase_pct=args.max_p95_latency_increase_pct,
            max_mean_cost_increase_pct=args.max_mean_cost_increase_pct,
            max_error_rate_increase_pp=args.max_error_rate_increase_pp,
        )
        result = evaluate_regression_gate(
            load_trace_jsonl(args.baseline),
            load_trace_jsonl(args.candidate),
            thresholds,
            warn_only=args.warn_only,
        )
    except (OSError, UnicodeDecodeError, TypeError, ValueError) as exc:
        print(f"ci-regression-gate: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    sys.stdout.write(render_markdown(result))
    return result.exit_code


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, _ABSENT)
    return getattr(record, name, _ABSENT)


def _number(record: Any, name: str, where: str) -> float:
    value = _field(record, name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: {name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{where}: {name} must be finite and non-negative")
    return float(value)


def _is_error(record: Any) -> bool:
    error = _field(record, "error")
    if error is not _ABSENT and error:
        return True
    status = _field(record, "status_code")
    return isinstance(status, int) and not isinstance(status, bool) and status >= 400


def _run_stats(records: Iterable[Any], label: str) -> dict[str, Any]:
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"{label} records must be an iterable of mappings or objects")
    latencies: list[float] = []
    costs: list[float] = []
    error_count = 0
    for index, record in enumerate(records):
        where = f"{label} record {index}"
        latencies.append(_number(record, "latency_ms", where))
        costs.append(_number(record, "cost_usd", where))
        error_count += _is_error(record)
    if not latencies:
        raise ValueError(f"{label} records must not be empty")
    latencies.sort()
    count = len(latencies)
    return {
        "count": count,
        P95_LATENCY_MS: latencies[math.ceil(0.95 * count) - 1],
        MEAN_COST_USD: math.fsum(costs) / count,
        ERROR_RATE: error_count / count,
    }


def _relative_pct(baseline: float, candidate: float) -> float:
    if baseline == 0:
        return 0.0 if candidate == 0 else math.inf
    return (candidate - baseline) / baseline * 100.0


def _absolute_pp(baseline: float, candidate: float) -> float:
    return (candidate - baseline) * 100.0


def _compare(metric: str, baseline: Mapping[str, Any], candidate: Mapping[str, Any], limit: float, change_fn) -> MetricComparison:
    change = change_fn(baseline[metric], candidate[metric])
    return MetricComparison(
        metric=metric,
        baseline=baseline[metric],
        candidate=candidate[metric],
        change=change,
        limit=float(limit),
        passed=change <= limit,
    )


def _format_value(metric: str, value: float) -> str:
    if metric == ERROR_RATE:
        return f"{value * 100:.2f}%"
    if metric == MEAN_COST_USD:
        return f"${value:.6f}"
    return f"{value:.2f}"


def _format_change(value: float, suffix: str) -> str:
    if math.isinf(value):
        return "+inf"
    return f"{value:+.2f}{suffix}"


if __name__ == "__main__":
    sys.exit(main())
