"""Deterministic Prometheus / OpenMetrics text exposition of subnet trace records.

Stdlib only. Records may be :class:`~subnet_replay.trace.TraceRecord`
instances (or any dataclass instance) or mappings, e.g. as loaded by
:func:`~subnet_replay.jsonl_io.load_trace_jsonl`. Each record needs an int
``subnet_uid``, a str ``operation`` and an int ``status_code``; ``latency_ms``
and ``cost_usd`` are optional finite non-negative numbers (missing or ``None``
values are left out of the latency summary and cost total).

Four metric families are emitted, each prefixed with ``prefix``:

* ``<prefix>_requests_total`` counter, labelled by subnet, operation and status;
* ``<prefix>_errors_total`` counter (``status_code >= 400``), by subnet and operation;
* ``<prefix>_latency_ms`` summary (nearest-rank quantiles, ``_sum``, ``_count``);
* ``<prefix>_cost_usd_total`` counter, by subnet and operation.

Series are sorted by their label values and sums use :func:`math.fsum`, so the
same multiset of records always yields byte-identical output regardless of
record order. With ``openmetrics=True`` counter families are declared without
the ``_total`` suffix and the exposition ends with ``# EOF``.
"""
from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

from .jsonl_io import load_trace_jsonl

__all__ = [
    "DEFAULT_QUANTILES",
    "escape_label_value",
    "export_prometheus",
    "export_prometheus_jsonl",
]

DEFAULT_QUANTILES: tuple[float, ...] = (0.5, 0.9, 0.99)

_METRIC_NAME = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*\Z")


def escape_label_value(value: str) -> str:
    """Escape backslash, double quote and newline as required by the text format."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _format_number(value: int | float) -> str:
    return str(value) if _is_int(value) else repr(float(value))


def _labels(pairs: Iterable[tuple[str, Any]]) -> str:
    body = ",".join(f'{name}="{escape_label_value(str(value))}"' for name, value in pairs)
    return "{" + body + "}"


def _as_mapping(record: Any, index: int) -> Mapping[str, Any]:
    if dataclasses.is_dataclass(record) and not isinstance(record, type):
        return {f.name: getattr(record, f.name) for f in dataclasses.fields(record)}
    if isinstance(record, Mapping):
        return record
    raise TypeError(f"record {index}: must be a mapping or dataclass instance, got {type(record).__name__}")


def _optional_amount(row: Mapping[str, Any], field: str, index: int) -> float | None:
    value = row.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"record {index}: {field} must be a finite non-negative number, got {value!r}")
    return float(value)


def _validate_quantiles(quantiles: Iterable[float]) -> list[float]:
    result = []
    for q in quantiles:
        if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 1:
            raise ValueError(f"quantiles must be numbers in [0, 1], got {q!r}")
        result.append(float(q))
    return sorted(set(result))


def _nearest_rank(sorted_values: list[float], q: float) -> float:
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[rank - 1]


def export_prometheus(
    records: Iterable[Any],
    *,
    prefix: str = "subnet_replay",
    quantiles: Iterable[float] = DEFAULT_QUANTILES,
    openmetrics: bool = False,
) -> str:
    """Render ``records`` as Prometheus (or OpenMetrics) text exposition.

    Raises :class:`TypeError` for unsupported records and :class:`ValueError`
    for invalid fields, an invalid ``prefix`` or quantiles outside ``[0, 1]``.
    Families are always declared, even when there are no samples.
    """
    if not isinstance(prefix, str) or not _METRIC_NAME.match(prefix):
        raise ValueError(f"prefix must be a valid metric name, got {prefix!r}")
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"records must be an iterable of records, got {type(records).__name__}")
    qs = _validate_quantiles(quantiles)

    requests: dict[tuple[int, str, int], int] = {}
    errors: dict[tuple[int, str], int] = {}
    latencies: dict[tuple[int, str], list[float]] = {}
    costs: dict[tuple[int, str], list[float]] = {}
    for index, record in enumerate(records):
        row = _as_mapping(record, index)
        subnet_uid, operation, status = row.get("subnet_uid"), row.get("operation"), row.get("status_code")
        if not _is_int(subnet_uid):
            raise ValueError(f"record {index}: subnet_uid must be an int, got {subnet_uid!r}")
        if not isinstance(operation, str):
            raise ValueError(f"record {index}: operation must be a str, got {operation!r}")
        if not _is_int(status):
            raise ValueError(f"record {index}: status_code must be an int, got {status!r}")
        latency = _optional_amount(row, "latency_ms", index)
        cost = _optional_amount(row, "cost_usd", index)

        key = (subnet_uid, operation)
        requests[key + (status,)] = requests.get(key + (status,), 0) + 1
        errors.setdefault(key, 0)
        if status >= 400:
            errors[key] += 1
        if latency is not None:
            latencies.setdefault(key, []).append(latency)
        if cost is not None:
            costs.setdefault(key, []).append(cost)

    lines: list[str] = []

    def family(name: str, kind: str, help_text: str) -> str:
        declared = name[: -len("_total")] if openmetrics and kind == "counter" else name
        lines.append(f"# HELP {declared} {help_text}")
        lines.append(f"# TYPE {declared} {kind}")
        return name

    name = family(f"{prefix}_requests_total", "counter", "Trace records by subnet, operation and status code.")
    for (uid, op, status), count in sorted(requests.items()):
        labels = _labels((("subnet_uid", uid), ("operation", op), ("status_code", status)))
        lines.append(f"{name}{labels} {count}")

    name = family(f"{prefix}_errors_total", "counter", "Trace records with status_code >= 400.")
    for (uid, op), count in sorted(errors.items()):
        lines.append(f"{name}{_labels((('subnet_uid', uid), ('operation', op)))} {count}")

    name = family(f"{prefix}_latency_ms", "summary", "Request latency in milliseconds.")
    for (uid, op), values in sorted(latencies.items()):
        values = sorted(values)
        base = (("subnet_uid", uid), ("operation", op))
        for q in qs:
            labels = _labels(base + (("quantile", _format_number(q)),))
            lines.append(f"{name}{labels} {_format_number(_nearest_rank(values, q))}")
        lines.append(f"{name}_sum{_labels(base)} {_format_number(math.fsum(values))}")
        lines.append(f"{name}_count{_labels(base)} {len(values)}")

    name = family(f"{prefix}_cost_usd_total", "counter", "Total request cost in USD.")
    for (uid, op), values in sorted(costs.items()):
        lines.append(f"{name}{_labels((('subnet_uid', uid), ('operation', op)))} {_format_number(math.fsum(values))}")

    if openmetrics:
        lines.append("# EOF")
    return "\n".join(lines) + "\n"


def export_prometheus_jsonl(path_or_lines: Any, *, strict: bool = True, **options: Any) -> str:
    """Load a JSONL trace (path or lines) and render it with :func:`export_prometheus`."""
    return export_prometheus(load_trace_jsonl(path_or_lines, strict=strict), **options)
