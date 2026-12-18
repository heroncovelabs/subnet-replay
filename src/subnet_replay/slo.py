"""Latency percentiles and SLO error-budget evaluation (pure stdlib, deterministic).

Percentiles use the nearest-rank method: for a sorted sample of size n, the
p-th percentile is the value at 1-based rank ceil(p/100 * n).

Error budget: with target success rate T, the budget is the allowed failure
fraction (1 - T). The burn rate is observed_failure_rate / (1 - T); a burn
rate of 1.0 means the budget is being consumed exactly at the allowed pace.
A record counts as successful when its status code is 2xx.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

__all__ = ["compute_latency_percentiles", "evaluate_slo_budget"]


def _nearest_rank(sorted_values: Sequence[float], pct: float) -> float:
    n = len(sorted_values)
    rank = math.ceil(pct / 100.0 * n)
    rank = min(max(rank, 1), n)
    return sorted_values[rank - 1]


def compute_latency_percentiles(durations_ms: Iterable[float]) -> dict[str, Any]:
    """Return p50/p90/p95/p99, min, max, mean and count for latency samples in ms.

    An empty input yields count 0 and None for every statistic.
    """
    values = []
    for d in durations_ms:
        f = float(d)
        if math.isnan(f) or math.isinf(f):
            raise ValueError(f"latency must be finite, got {d!r}")
        if f < 0:
            raise ValueError(f"latency must be non-negative, got {d!r}")
        values.append(f)
    values.sort()
    n = len(values)
    if n == 0:
        return {"p50": None, "p90": None, "p95": None, "p99": None,
                "min": None, "max": None, "mean": None, "count": 0}
    return {
        "p50": _nearest_rank(values, 50),
        "p90": _nearest_rank(values, 90),
        "p95": _nearest_rank(values, 95),
        "p99": _nearest_rank(values, 99),
        "min": values[0],
        "max": values[-1],
        "mean": math.fsum(values) / n,
        "count": n,
    }


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record[name]
    return getattr(record, name)


def evaluate_slo_budget(
    records: Iterable[Any],
    *,
    target_success_rate: float = 0.99,
    p95_limit_ms: float = 500.0,
) -> dict[str, Any]:
    """Evaluate an SLO over trace records (TraceRecord or mappings).

    Each record must provide ``status_code`` and ``latency_ms``.
    Status is "pass" when burn_rate <= 1.0 and p95 <= p95_limit_ms, else "fail".
    Raises ValueError for an empty record set or invalid parameters.
    """
    if not (0.0 < target_success_rate <= 1.0):
        raise ValueError("target_success_rate must be in (0, 1]")
    if not (p95_limit_ms > 0):
        raise ValueError("p95_limit_ms must be positive")

    recs = list(records)
    if not recs:
        raise ValueError("records must not be empty")

    durations = [_field(r, "latency_ms") for r in recs]
    total = len(recs)
    successes = sum(1 for r in recs if 200 <= int(_field(r, "status_code")) < 300)
    failures = total - successes

    success_rate = successes / total
    error_rate = failures / total
    budget_fraction = 1.0 - target_success_rate
    if budget_fraction > 0:
        burn_rate = error_rate / budget_fraction
    else:
        burn_rate = 0.0 if failures == 0 else math.inf

    latency = compute_latency_percentiles(durations)
    p95 = latency["p95"]
    budget_ok = burn_rate <= 1.0 + 1e-9  # tolerate float rounding at exact budget
    latency_ok = p95 <= p95_limit_ms

    return {
        "count": total,
        "successes": successes,
        "failures": failures,
        "success_rate": success_rate,
        "target_success_rate": target_success_rate,
        "error_budget_fraction": budget_fraction,
        "burn_rate": burn_rate,
        "p95_ms": p95,
        "p95_limit_ms": p95_limit_ms,
        "budget_ok": budget_ok,
        "latency_ok": latency_ok,
        "status": "pass" if (budget_ok and latency_ok) else "fail",
    }
