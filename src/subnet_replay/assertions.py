"""Deterministic policy assertions over a set of replay records.

Stdlib only. Each record is a mapping (or a dataclass such as
:class:`~subnet_replay.trace.TraceRecord`). A policy is a mapping that enables
any of these checks:

``max_p95_latency_ms``
    The nearest-rank 95th percentile of ``latency_ms`` must not exceed this.
``max_error_rate``
    The fraction of error records must not exceed this value in ``[0, 1]``. A
    record is an error when its ``error`` value is truthy or its
    ``status_code`` is ``>= 400``.
``required_fields``
    Every record must contain each of these field names.
``deterministic_output_hash``
    When true, all records sharing a ``request_digest`` must have an
    ``output`` with the same canonical SHA-256 hash.

Violations are returned in a fixed order (check order above, then by record
position or request digest), so the same inputs always produce the same report.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from typing import Any, Iterable, Mapping

MAX_P95_LATENCY_MS = "max_p95_latency_ms"
MAX_ERROR_RATE = "max_error_rate"
REQUIRED_FIELDS = "required_fields"
DETERMINISTIC_OUTPUT_HASH = "deterministic_output_hash"

POLICY_KEYS = (MAX_P95_LATENCY_MS, MAX_ERROR_RATE, REQUIRED_FIELDS, DETERMINISTIC_OUTPUT_HASH)


def evaluate_replay_assertions(records: Iterable[Any], policy: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate ``policy`` against ``records``.

    Returns ``{"passed": bool, "violations": list[dict], "summary": dict}``.
    Raises :class:`TypeError` or :class:`ValueError` for malformed records or
    an invalid policy.
    """
    rows = _normalize_records(records)
    _validate_policy(policy)

    latencies = [_latency(row, index) for index, row in enumerate(rows) if row.get("latency_ms") is not None]
    p95 = _p95(latencies)
    error_count = sum(1 for row in rows if _is_error(row))
    error_rate = error_count / len(rows) if rows else 0.0

    violations: list[dict[str, Any]] = []
    if MAX_P95_LATENCY_MS in policy:
        limit = float(policy[MAX_P95_LATENCY_MS])
        if p95 is not None and p95 > limit:
            violations.append({"check": MAX_P95_LATENCY_MS, "limit": limit, "actual": p95})
    if MAX_ERROR_RATE in policy:
        limit = float(policy[MAX_ERROR_RATE])
        if error_rate > limit:
            violations.append(
                {"check": MAX_ERROR_RATE, "limit": limit, "actual": error_rate, "error_count": error_count}
            )
    if REQUIRED_FIELDS in policy:
        fields = sorted(set(policy[REQUIRED_FIELDS]))
        for index, row in enumerate(rows):
            missing = [name for name in fields if name not in row]
            if missing:
                violations.append({"check": REQUIRED_FIELDS, "record_index": index, "missing": missing})
    if policy.get(DETERMINISTIC_OUTPUT_HASH):
        violations.extend(_output_hash_violations(rows))

    return {
        "passed": not violations,
        "violations": violations,
        "summary": {
            "record_count": len(rows),
            "error_count": error_count,
            "error_rate": error_rate,
            "p95_latency_ms": p95,
            "checks": [key for key in POLICY_KEYS if key in policy],
            "violation_count": len(violations),
        },
    }


def _normalize_records(records: Iterable[Any]) -> list[Mapping[str, Any]]:
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of mappings")
    rows: list[Mapping[str, Any]] = []
    for index, record in enumerate(records):
        if dataclasses.is_dataclass(record) and not isinstance(record, type):
            record = dataclasses.asdict(record)
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index}: expected mapping")
        rows.append(record)
    return rows


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_policy(policy: Mapping[str, Any]) -> None:
    if not isinstance(policy, Mapping):
        raise TypeError("policy must be a mapping")
    unknown = sorted(set(policy) - set(POLICY_KEYS))
    if unknown:
        raise ValueError(f"unknown policy keys: {unknown}")
    if MAX_P95_LATENCY_MS in policy:
        value = policy[MAX_P95_LATENCY_MS]
        if not _is_number(value) or value < 0:
            raise ValueError(f"{MAX_P95_LATENCY_MS} must be a finite non-negative number")
    if MAX_ERROR_RATE in policy:
        value = policy[MAX_ERROR_RATE]
        if not _is_number(value) or not 0 <= value <= 1:
            raise ValueError(f"{MAX_ERROR_RATE} must be a number between 0 and 1")
    if REQUIRED_FIELDS in policy:
        fields = policy[REQUIRED_FIELDS]
        if isinstance(fields, (str, bytes)) or not isinstance(fields, (list, tuple, set, frozenset)):
            raise TypeError(f"{REQUIRED_FIELDS} must be a list of field names")
        if not all(isinstance(name, str) and name for name in fields):
            raise ValueError(f"{REQUIRED_FIELDS} must contain non-empty strings")
    if DETERMINISTIC_OUTPUT_HASH in policy and not isinstance(policy[DETERMINISTIC_OUTPUT_HASH], bool):
        raise TypeError(f"{DETERMINISTIC_OUTPUT_HASH} must be a boolean")


def _latency(row: Mapping[str, Any], index: int) -> float:
    value = row["latency_ms"]
    if not _is_number(value) or value < 0:
        raise ValueError(f"record {index}: latency_ms must be a finite non-negative number")
    return float(value)


def _p95(values: list[float]) -> float | None:
    """Nearest-rank 95th percentile, or ``None`` when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = math.ceil(0.95 * len(ordered))
    return ordered[rank - 1]


def _is_error(row: Mapping[str, Any]) -> bool:
    if row.get("error"):
        return True
    status = row.get("status_code")
    return isinstance(status, int) and not isinstance(status, bool) and status >= 400


def _output_hash(output: Any) -> str:
    raw = json.dumps(output, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=repr)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _output_hash_violations(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, dict[str, list[int]]] = {}
    for index, row in enumerate(rows):
        digest = row.get("request_digest")
        if digest is None:
            continue
        hashes = groups.setdefault(str(digest), {})
        hashes.setdefault(_output_hash(row.get("output")), []).append(index)
    violations = []
    for digest in sorted(groups):
        hashes = groups[digest]
        if len(hashes) > 1:
            violations.append(
                {
                    "check": DETERMINISTIC_OUTPUT_HASH,
                    "request_digest": digest,
                    "output_hashes": {value: hashes[value] for value in sorted(hashes)},
                }
            )
    return violations
