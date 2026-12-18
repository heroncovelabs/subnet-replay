"""Compact, deterministic CI artifact summary of trace records (stdlib only).

Records may be mappings or objects (for example
:class:`~subnet_replay.trace.TraceRecord`).  Each record supplies:

* a method name: ``method``, falling back to ``operation``;
* a subnet id: ``netuid``, falling back to ``subnet_uid`` (non-bool int);
* ``latency_ms``: a finite, non-negative number;
* optionally ``status_code`` and ``error``.  A record is an error when its
  ``error`` value is truthy or its ``status_code`` is ``>= 400``.

Percentiles use the nearest-rank method, so every reported latency is an
observed value.  Methods are ranked by descending p95, then descending max,
then name; netuids are listed in ascending order.  The returned dict contains
only JSON-native types, so ``json.dumps(summary, sort_keys=True)`` is
byte-identical for identical inputs.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Iterable

__all__ = ["TOP_SLOW_METHODS", "build_ci_summary_json"]

TOP_SLOW_METHODS = 5

_MISSING = object()


def build_ci_summary_json(records: Iterable[Any], *, run_id: str, top_n: int = TOP_SLOW_METHODS) -> dict[str, Any]:
    """Summarize ``records`` into a compact dict suitable for a CI JSON artifact.

    Returns ``run_id``, ``total_spans``, ``error_count``, ``error_rate``,
    ``latency_ms`` (``p50``/``p95``/``p99``, ``None`` when there are no
    records), ``top_slow_methods`` (at most ``top_n`` entries) and
    ``netuids`` (per-subnet breakdown).  Raises :class:`TypeError` or
    :class:`ValueError` for invalid arguments or malformed records.
    """
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(f"run_id must be a non-empty str, got {run_id!r}")
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0:
        raise ValueError(f"top_n must be an int >= 0, got {top_n!r}")
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"records must be an iterable of mappings or objects, got {type(records).__name__}")

    latencies: list[float] = []
    error_count = 0
    by_method: dict[str, list[float]] = {}
    by_netuid: dict[int, list[tuple[float, bool]]] = {}
    for index, record in enumerate(records):
        method, netuid, latency, is_error = _extract_record(record, index)
        latencies.append(latency)
        error_count += is_error
        by_method.setdefault(method, []).append(latency)
        by_netuid.setdefault(netuid, []).append((latency, is_error))

    methods = [
        {
            "method": method,
            "count": len(values),
            "p95_ms": _percentile(values, 95),
            "max_ms": max(values),
        }
        for method, values in by_method.items()
    ]
    methods.sort(key=lambda m: (-m["p95_ms"], -m["max_ms"], m["method"]))

    netuids = []
    for netuid in sorted(by_netuid):
        entries = by_netuid[netuid]
        errors = sum(1 for _, is_error in entries if is_error)
        netuids.append(
            {
                "netuid": netuid,
                "spans": len(entries),
                "errors": errors,
                "error_rate": _rate(errors, len(entries)),
                "p95_ms": _percentile([latency for latency, _ in entries], 95),
            }
        )

    return {
        "run_id": run_id,
        "total_spans": len(latencies),
        "error_count": error_count,
        "error_rate": _rate(error_count, len(latencies)),
        "latency_ms": {
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
            "p99": _percentile(latencies, 99),
        },
        "top_slow_methods": methods[:top_n],
        "netuids": netuids,
    }


def _extract_record(record: Any, index: int) -> tuple[str, int, float, bool]:
    method = _field(record, index, "method", "operation")
    netuid = _field(record, index, "netuid", "subnet_uid")
    latency = _field(record, index, "latency_ms")
    status = _optional(record, "status_code", None)
    error = _optional(record, "error", None)

    if not isinstance(method, str) or not method.strip():
        raise ValueError(f"record {index}: method must be a non-empty str, got {method!r}")
    if isinstance(netuid, bool) or not isinstance(netuid, int):
        raise ValueError(f"record {index}: netuid must be an int, got {netuid!r}")
    if isinstance(latency, bool) or not isinstance(latency, (int, float)):
        raise ValueError(f"record {index}: latency_ms must be a number, got {latency!r}")
    latency_value = float(latency)
    if not math.isfinite(latency_value) or latency_value < 0:
        raise ValueError(f"record {index}: latency_ms must be finite and >= 0, got {latency!r}")

    is_error = bool(error) or (isinstance(status, int) and not isinstance(status, bool) and status >= 400)
    return method, netuid, latency_value, is_error


def _field(record: Any, index: int, name: str, alias: str | None = None) -> Any:
    for key in (name, alias):
        if key is None:
            continue
        value = _optional(record, key)
        if value is not _MISSING:
            return value
    label = f"{name!r}" if alias is None else f"{name!r} (or alias {alias!r})"
    raise ValueError(f"record {index}: missing required field {label}")


def _optional(record: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _percentile(values: list[float], pct: int) -> float | None:
    """Nearest-rank percentile, or ``None`` when there are no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


def _rate(count: int, total: int) -> float:
    return count / total if total else 0.0
