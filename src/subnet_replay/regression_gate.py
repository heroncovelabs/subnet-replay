"""CI regression gate comparing a candidate replay run against a baseline run.

Stdlib only. Each record is a mapping or an object (such as
:class:`~subnet_replay.trace.TraceRecord`) that supplies:

* ``request_digest``: a non-empty str, unique within its run;
* ``latency_ms``: a finite, non-negative number;
* optionally ``status_code`` and ``error``. A record is an error when its
  ``error`` value is truthy or its ``status_code`` is ``>= 400``;
* optionally ``output``, compared by value between matched records.

The gate applies three checks, in this order:

``max_error_delta``
    ``candidate_error_rate - baseline_error_rate`` must not exceed the limit.
``max_p95_ratio``
    ``candidate_p95 / baseline_p95`` (nearest-rank p95 of ``latency_ms``) must
    not exceed the limit. When the baseline p95 is zero the ratio is ``1.0`` if
    the candidate p95 is also zero and ``math.inf`` otherwise.
``zero_mismatches``
    Only when ``require_zero_mismatches`` is true: there must be no request
    mismatches. A mismatch is a digest recorded only in the baseline
    (``missing``), only in the candidate (``extra``), or whose ``output``
    differs between the runs (``output``; a record without ``output`` differs
    from one with it).

Limits are inclusive: a value exactly at its limit passes. Mismatches are
always reported, sorted by ``(request_digest, kind)``, so identical inputs
always produce an identical verdict.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Iterable

__all__ = ["EXIT_FAIL", "EXIT_PASS", "evaluate_ci_replay_gate"]

EXIT_PASS = 0
EXIT_FAIL = 1

MAX_ERROR_DELTA = "max_error_delta"
MAX_P95_RATIO = "max_p95_ratio"
ZERO_MISMATCHES = "zero_mismatches"

MISSING = "missing"
EXTRA = "extra"
OUTPUT = "output"

_ABSENT = object()


def evaluate_ci_replay_gate(
    baseline_records: Iterable[Any],
    candidate_records: Iterable[Any],
    *,
    max_error_delta: float = 0.01,
    max_p95_ratio: float = 1.2,
    require_zero_mismatches: bool = True,
) -> dict[str, Any]:
    """Decide whether ``candidate_records`` may pass CI against ``baseline_records``.

    Returns ``{"passed", "verdict", "exit_code", "baseline", "candidate",
    "checks", "mismatches"}``. ``verdict`` is ``"pass"`` or ``"fail"`` and
    ``exit_code`` is :data:`EXIT_PASS` or :data:`EXIT_FAIL` accordingly.
    ``baseline`` and ``candidate`` hold ``{"count", "error_count",
    "error_rate", "p95_latency_ms"}``. ``checks`` lists ``{"check", "limit",
    "actual", "passed"}`` per applied check. Raises :class:`TypeError` or
    :class:`ValueError` for invalid limits, empty runs or malformed records.
    """
    error_limit = _limit(max_error_delta, MAX_ERROR_DELTA, allow_zero=True)
    ratio_limit = _limit(max_p95_ratio, MAX_P95_RATIO, allow_zero=False)
    if not isinstance(require_zero_mismatches, bool):
        raise TypeError(f"require_zero_mismatches must be a bool, got {require_zero_mismatches!r}")

    baseline_rows = _index_run(baseline_records, "baseline")
    candidate_rows = _index_run(candidate_records, "candidate")
    baseline = _run_stats(baseline_rows)
    candidate = _run_stats(candidate_rows)

    error_delta = candidate["error_rate"] - baseline["error_rate"]
    p95_ratio = _ratio(candidate["p95_latency_ms"], baseline["p95_latency_ms"])
    checks = [_check(MAX_ERROR_DELTA, error_limit, error_delta), _check(MAX_P95_RATIO, ratio_limit, p95_ratio)]

    mismatches = _mismatches(baseline_rows, candidate_rows)
    if require_zero_mismatches:
        checks.append(_check(ZERO_MISMATCHES, 0, len(mismatches)))

    passed = all(check["passed"] for check in checks)
    return {
        "passed": passed,
        "verdict": "pass" if passed else "fail",
        "exit_code": EXIT_PASS if passed else EXIT_FAIL,
        "baseline": baseline,
        "candidate": candidate,
        "checks": checks,
        "mismatches": mismatches,
    }


def _limit(value: Any, name: str, *, allow_zero: bool) -> float:
    bound = ">= 0" if allow_zero else "> 0"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number {bound}, got {value!r}")
    if not math.isfinite(value) or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be a finite number {bound}, got {value!r}")
    return float(value)


def _field(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, _ABSENT)
    return getattr(record, name, _ABSENT)


def _index_run(records: Iterable[Any], label: str) -> dict[str, dict[str, Any]]:
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"{label} records must be an iterable of mappings or objects")
    rows: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        where = f"{label} record {index}"
        digest = _field(record, "request_digest")
        if not isinstance(digest, str) or not digest:
            raise ValueError(f"{where}: request_digest must be a non-empty str")
        if digest in rows:
            raise ValueError(f"{where}: duplicate request_digest {digest!r}")
        latency = _field(record, "latency_ms")
        if isinstance(latency, bool) or not isinstance(latency, (int, float)):
            raise ValueError(f"{where}: latency_ms must be a number")
        if not math.isfinite(latency) or latency < 0:
            raise ValueError(f"{where}: latency_ms must be finite and non-negative")
        rows[digest] = {"latency_ms": float(latency), "error": _is_error(record), "output": _field(record, "output")}
    if not rows:
        raise ValueError(f"{label} records must not be empty")
    return rows


def _is_error(record: Any) -> bool:
    error = _field(record, "error")
    if error is not _ABSENT and error:
        return True
    status = _field(record, "status_code")
    return isinstance(status, int) and not isinstance(status, bool) and status >= 400


def _run_stats(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    latencies = sorted(row["latency_ms"] for row in rows.values())
    error_count = sum(1 for row in rows.values() if row["error"])
    rank = math.ceil(0.95 * len(latencies))
    return {
        "count": len(rows),
        "error_count": error_count,
        "error_rate": error_count / len(rows),
        "p95_latency_ms": latencies[rank - 1],
    }


def _ratio(candidate: float, baseline: float) -> float:
    if baseline == 0:
        return 1.0 if candidate == 0 else math.inf
    return candidate / baseline


def _check(name: str, limit: float, actual: float) -> dict[str, Any]:
    return {"check": name, "limit": limit, "actual": actual, "passed": actual <= limit}


def _mismatches(
    baseline: Mapping[str, Mapping[str, Any]], candidate: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, str]]:
    found = [{"request_digest": digest, "kind": MISSING} for digest in baseline.keys() - candidate.keys()]
    found += [{"request_digest": digest, "kind": EXTRA} for digest in candidate.keys() - baseline.keys()]
    for digest in baseline.keys() & candidate.keys():
        if baseline[digest]["output"] != candidate[digest]["output"]:
            found.append({"request_digest": digest, "kind": OUTPUT})
    found.sort(key=lambda mismatch: (mismatch["request_digest"], mismatch["kind"]))
    return found
