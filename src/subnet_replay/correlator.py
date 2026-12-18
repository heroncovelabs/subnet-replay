"""Correlate multi-subnet spans into end-to-end requests (pure stdlib).

Each input record is a mapping with:

* ``correlation_id`` (non-empty str), falling back to ``trace_id`` when the
  correlation id is absent or ``None``;
* ``span_id`` (non-empty str, unique within its request);
* ``subnet_uid`` (non-bool int), falling back to ``netuid``;
* ``start_ms`` / ``end_ms`` (finite numbers, ``end_ms >= start_ms``);
* optionally ``operation`` (str or None).

Records sharing a correlation key form one request. The request's wall time
spans from the earliest ``start_ms`` to the latest ``end_ms`` of its spans.
The entry span is the earliest-starting span (ties: longest duration, then
smallest span id); every other span is a downstream hop. The slowest
downstream hop has the largest duration (ties: earliest start, then smallest
span id). Because every tie is broken by span id, the result does not depend
on input order.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

__all__ = ["correlate_traces_by_request"]


def _require_str(record: Mapping[str, Any], key: str, index: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"record {index}: {key} must be a non-empty string")
    return value


def _require_time(record: Mapping[str, Any], key: str, index: int) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"record {index}: {key} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"record {index}: {key} must be finite")
    return value


def _correlation_key(record: Mapping[str, Any], index: int) -> str:
    if record.get("correlation_id") is not None:
        return _require_str(record, "correlation_id", index)
    if record.get("trace_id") is not None:
        return _require_str(record, "trace_id", index)
    raise ValueError(f"record {index}: missing correlation_id and trace_id")


def _subnet_uid(record: Mapping[str, Any], index: int) -> int:
    key = "subnet_uid" if "subnet_uid" in record else "netuid"
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"record {index}: {key} must be an int")
    return value


def _parse_span(record: Any, index: int) -> tuple[str, dict[str, Any]]:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index}: must be a mapping")
    key = _correlation_key(record, index)
    start = _require_time(record, "start_ms", index)
    end = _require_time(record, "end_ms", index)
    if end < start:
        raise ValueError(f"record {index}: end_ms must be >= start_ms")
    operation = record.get("operation")
    if operation is not None and not isinstance(operation, str):
        raise ValueError(f"record {index}: operation must be a string or None")
    return key, {
        "span_id": _require_str(record, "span_id", index),
        "subnet_uid": _subnet_uid(record, index),
        "operation": operation,
        "start_ms": start,
        "end_ms": end,
        "duration_ms": end - start,
    }


def _summarize(correlation_id: str, spans: list[dict[str, Any]]) -> dict[str, Any]:
    start = min(span["start_ms"] for span in spans)
    end = max(span["end_ms"] for span in spans)
    entry = min(spans, key=lambda s: (s["start_ms"], -s["duration_ms"], s["span_id"]))
    downstream = [span for span in spans if span is not entry]
    slowest = min(
        downstream,
        key=lambda s: (-s["duration_ms"], s["start_ms"], s["span_id"]),
        default=None,
    )
    return {
        "correlation_id": correlation_id,
        "span_count": len(spans),
        "subnet_uids": sorted({span["subnet_uid"] for span in spans}),
        "start_ms": start,
        "end_ms": end,
        "wall_time_ms": end - start,
        "entry_span": dict(entry),
        "slowest_downstream_hop": None if slowest is None else dict(slowest),
    }


def correlate_traces_by_request(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Group spans by correlation id (or trace id) and summarize each request.

    Returns a dict keyed by correlation id in sorted order. Each value holds
    ``correlation_id``, ``span_count``, ``subnet_uids`` (sorted, distinct),
    ``start_ms``, ``end_ms``, ``wall_time_ms``, ``entry_span`` and
    ``slowest_downstream_hop`` (``None`` for single-span requests). Span
    entries carry ``span_id``, ``subnet_uid``, ``operation``, ``start_ms``,
    ``end_ms`` and ``duration_ms``. Raises :class:`ValueError` for malformed
    records or a span id repeated within one request.
    """
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be an iterable of mappings")
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    for index, record in enumerate(records):
        key, span = _parse_span(record, index)
        spans = groups.setdefault(key, {})
        if span["span_id"] in spans:
            raise ValueError(f"record {index}: duplicate span_id {span['span_id']!r} in request {key!r}")
        spans[span["span_id"]] = span
    return {key: _summarize(key, list(groups[key].values())) for key in sorted(groups)}
