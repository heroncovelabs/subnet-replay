"""SLA compliance checker for recorded traces against absolute SLOs.

Stdlib only. Each record is a mapping or an object (such as
:class:`~subnet_replay.trace.TraceRecord`) that supplies:

* ``latency_ms`` and ``cost_usd``: finite, non-negative numbers;
* optionally ``status_code`` and ``error``. A record is an error when its
  ``error`` value is truthy or its ``status_code`` is an int ``>= 400``.

A trace set is reduced to three metrics, each checked against an optional
limit of :class:`SlaPolicy` (``None`` disables the check):

``p95_latency_ms``
    Nearest-rank p95 of ``latency_ms``, limited by ``max_p95_latency_ms``.
``error_rate``
    Fraction of error records in ``[0, 1]``, limited by ``max_error_rate``.
``unit_cost_usd``
    Mean ``cost_usd`` per record, limited by ``max_unit_cost_usd``.

Limits are inclusive: a metric exactly at its limit is compliant.

Exit code policy: :data:`EXIT_COMPLIANT` when every enabled check passes,
:data:`EXIT_VIOLATION` when any check fails, and :data:`EXIT_USAGE` from
:func:`main` for unreadable or malformed input.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

from .jsonl_io import load_trace_jsonl

__all__ = [
    "EXIT_COMPLIANT",
    "EXIT_USAGE",
    "EXIT_VIOLATION",
    "SlaCheck",
    "SlaPolicy",
    "SlaReport",
    "check_sla_compliance",
    "main",
]

EXIT_COMPLIANT = 0
EXIT_VIOLATION = 1
EXIT_USAGE = 2

P95_LATENCY_MS = "p95_latency_ms"
ERROR_RATE = "error_rate"
UNIT_COST_USD = "unit_cost_usd"

_ABSENT = object()


@dataclass(frozen=True)
class SlaPolicy:
    """SLO limits; each is ``None`` (unchecked) or a finite number ``>= 0``.

    ``max_error_rate`` must also be at most ``1``. At least one limit is required.
    """

    max_p95_latency_ms: float | None = None
    max_error_rate: float | None = None
    max_unit_cost_usd: float | None = None

    def __post_init__(self) -> None:
        limits = {
            "max_p95_latency_ms": self.max_p95_latency_ms,
            "max_error_rate": self.max_error_rate,
            "max_unit_cost_usd": self.max_unit_cost_usd,
        }
        if all(value is None for value in limits.values()):
            raise ValueError("at least one SLO limit must be set")
        for name, value in limits.items():
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite number >= 0, got {value!r}")
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0, got {value!r}")
        if self.max_error_rate is not None and self.max_error_rate > 1:
            raise ValueError(f"max_error_rate must be <= 1, got {self.max_error_rate!r}")


@dataclass(frozen=True)
class SlaCheck:
    metric: str
    actual: float
    limit: float
    passed: bool


@dataclass(frozen=True)
class SlaReport:
    count: int
    error_count: int
    p95_latency_ms: float
    error_rate: float
    unit_cost_usd: float
    checks: tuple[SlaCheck, ...]
    passed: bool
    exit_code: int

    def to_dict(self) -> dict[str, Any]:
        report = asdict(self)
        report["checks"] = [asdict(check) for check in self.checks]
        return report


def check_sla_compliance(records: Iterable[Any], policy: SlaPolicy) -> SlaReport:
    """Evaluate ``records`` against ``policy``.

    ``checks`` holds one :class:`SlaCheck` per enabled limit, in the order
    latency, error rate, unit cost. ``exit_code`` follows the module's exit
    code policy. Raises :class:`TypeError` or :class:`ValueError` for an empty
    record set, malformed records or an invalid policy.
    """
    if not isinstance(policy, SlaPolicy):
        raise TypeError("policy must be an SlaPolicy instance")

    latencies: list[float] = []
    costs: list[float] = []
    error_count = 0
    for index, record in enumerate(records):
        latencies.append(_number(record, "latency_ms", index))
        costs.append(_number(record, "cost_usd", index))
        if _is_error(record):
            error_count += 1
    count = len(latencies)
    if count == 0:
        raise ValueError("records must not be empty")

    metrics = {
        P95_LATENCY_MS: _p95(latencies),
        ERROR_RATE: error_count / count,
        UNIT_COST_USD: math.fsum(costs) / count,
    }
    limits = {
        P95_LATENCY_MS: policy.max_p95_latency_ms,
        ERROR_RATE: policy.max_error_rate,
        UNIT_COST_USD: policy.max_unit_cost_usd,
    }
    checks = tuple(
        SlaCheck(metric=metric, actual=metrics[metric], limit=float(limit), passed=metrics[metric] <= limit)
        for metric, limit in limits.items()
        if limit is not None
    )
    passed = all(check.passed for check in checks)
    return SlaReport(
        count=count,
        error_count=error_count,
        p95_latency_ms=metrics[P95_LATENCY_MS],
        error_rate=metrics[ERROR_RATE],
        unit_cost_usd=metrics[UNIT_COST_USD],
        checks=checks,
        passed=passed,
        exit_code=EXIT_COMPLIANT if passed else EXIT_VIOLATION,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Check a JSONL trace file, print the JSON report and return the exit code."""
    parser = argparse.ArgumentParser(prog="sla-compliance-checker", description=__doc__.splitlines()[0])
    parser.add_argument("traces", help="trace JSONL file")
    parser.add_argument("--max-p95-latency-ms", type=float)
    parser.add_argument("--max-error-rate", type=float)
    parser.add_argument("--max-unit-cost-usd", type=float)
    args = parser.parse_args(argv)

    try:
        policy = SlaPolicy(
            max_p95_latency_ms=args.max_p95_latency_ms,
            max_error_rate=args.max_error_rate,
            max_unit_cost_usd=args.max_unit_cost_usd,
        )
        report = check_sla_compliance(load_trace_jsonl(args.traces), policy)
    except (OSError, UnicodeDecodeError, TypeError, ValueError) as exc:
        print(f"sla-compliance-checker: error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    sys.stdout.write(json.dumps(report.to_dict(), sort_keys=True) + "\n")
    return report.exit_code


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, _ABSENT)
    return getattr(record, name, _ABSENT)


def _number(record: Any, name: str, index: int) -> float:
    value = _field(record, name)
    if value is _ABSENT:
        raise ValueError(f"record {index} is missing {name!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"record {index} {name} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"record {index} {name} must be finite and non-negative, got {value!r}")
    return float(value)


def _is_error(record: Any) -> bool:
    error = _field(record, "error")
    if error is not _ABSENT and error:
        return True
    status = _field(record, "status_code")
    return isinstance(status, int) and not isinstance(status, bool) and status >= 400


def _p95(latencies: list[float]) -> float:
    values = sorted(latencies)
    rank = -(-95 * len(values) // 100)  # nearest rank ceil(0.95 * n) in exact integer arithmetic
    return values[rank - 1]
