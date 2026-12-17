"""Deterministic OTLP/JSON span export and multi-subnet cost/latency summaries.

Stdlib only; nothing here performs network I/O. Trace and span IDs are derived
from SHA-256 digests of the workflow id and record position, and span
timestamps are laid out sequentially from the Unix epoch, so the same input
always produces byte-identical output.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from .trace import TraceRecord

SERVICE_NAME = "subnet-replay"
SCOPE_NAME = "subnet_replay.otlp"
SCOPE_VERSION = "0.1.0"

SPAN_KIND_INTERNAL = 1
SPAN_KIND_CLIENT = 3
STATUS_CODE_UNSET = 0
STATUS_CODE_ERROR = 2

_RECORD_FIELDS = ("subnet_uid", "operation", "request_digest", "status_code", "latency_ms", "cost_usd")


@dataclass(frozen=True)
class SubnetSummary:
    subnet_uid: int
    call_count: int
    total_latency_ms: float
    total_cost_usd: float
    error_count: int


@dataclass(frozen=True)
class WorkflowSummary:
    call_count: int
    total_latency_ms: float
    total_cost_usd: float
    error_count: int
    by_subnet: dict[int, SubnetSummary] = field(default_factory=dict)


def is_error_status(status_code: int) -> bool:
    return status_code >= 400


def summarize_workflow(records: Iterable[TraceRecord | Mapping[str, Any]]) -> WorkflowSummary:
    """Aggregate latency, cost and errors overall and per subnet (sorted by uid)."""
    validated = _validate_records(records)
    grouped: dict[int, list[TraceRecord]] = {}
    for rec in validated:
        grouped.setdefault(rec.subnet_uid, []).append(rec)
    by_subnet = {uid: _summarize(grouped[uid], uid) for uid in sorted(grouped)}
    return WorkflowSummary(
        call_count=len(validated),
        total_latency_ms=math.fsum(r.latency_ms for r in validated),
        total_cost_usd=math.fsum(r.cost_usd for r in validated),
        error_count=sum(1 for r in validated if is_error_status(r.status_code)),
        by_subnet=by_subnet,
    )


def export_otlp_json(workflow_id: str, records: Iterable[TraceRecord | Mapping[str, Any]]) -> str:
    """Render records as an OTLP/JSON ``ExportTraceServiceRequest`` document.

    One root span covers the whole workflow; each record becomes a child span
    laid out back-to-back in record order.
    """
    if not isinstance(workflow_id, str) or not workflow_id.strip():
        raise ValueError("workflow_id must be a non-empty string")
    validated = _validate_records(records)
    summary = summarize_workflow(validated)

    trace_id = _hex_digest("trace", workflow_id, length=32)
    root_span_id = _hex_digest("span", workflow_id, "root", length=16)

    spans: list[dict[str, Any]] = []
    cursor_ns = 0
    for index, rec in enumerate(validated):
        end_ns = cursor_ns + _ms_to_ns(rec.latency_ms)
        error = is_error_status(rec.status_code)
        spans.append(
            {
                "traceId": trace_id,
                "spanId": _hex_digest("span", workflow_id, str(index), rec.request_digest, length=16),
                "parentSpanId": root_span_id,
                "name": rec.operation,
                "kind": SPAN_KIND_CLIENT,
                "startTimeUnixNano": str(cursor_ns),
                "endTimeUnixNano": str(end_ns),
                "attributes": [
                    _int_attr("subnet_replay.subnet_uid", rec.subnet_uid),
                    _str_attr("subnet_replay.operation", rec.operation),
                    _str_attr("subnet_replay.request_digest", rec.request_digest),
                    _int_attr("http.response.status_code", rec.status_code),
                    _double_attr("subnet_replay.latency_ms", rec.latency_ms),
                    _double_attr("subnet_replay.cost_usd", rec.cost_usd),
                ],
                "status": {"code": STATUS_CODE_ERROR if error else STATUS_CODE_UNSET},
            }
        )
        cursor_ns = end_ns

    root_span = {
        "traceId": trace_id,
        "spanId": root_span_id,
        "name": "workflow",
        "kind": SPAN_KIND_INTERNAL,
        "startTimeUnixNano": "0",
        "endTimeUnixNano": str(cursor_ns),
        "attributes": [
            _str_attr("subnet_replay.workflow_id", workflow_id),
            _int_attr("subnet_replay.call_count", summary.call_count),
            _int_attr("subnet_replay.error_count", summary.error_count),
            _double_attr("subnet_replay.total_latency_ms", summary.total_latency_ms),
            _double_attr("subnet_replay.total_cost_usd", summary.total_cost_usd),
        ],
        "status": {"code": STATUS_CODE_ERROR if summary.error_count else STATUS_CODE_UNSET},
    }

    document = {
        "resourceSpans": [
            {
                "resource": {"attributes": [_str_attr("service.name", SERVICE_NAME)]},
                "scopeSpans": [
                    {
                        "scope": {"name": SCOPE_NAME, "version": SCOPE_VERSION},
                        "spans": [root_span, *spans],
                    }
                ],
            }
        ]
    }
    return json.dumps(document, sort_keys=True, separators=(",", ":"))


def _summarize(records: list[TraceRecord], subnet_uid: int) -> SubnetSummary:
    return SubnetSummary(
        subnet_uid=subnet_uid,
        call_count=len(records),
        total_latency_ms=math.fsum(r.latency_ms for r in records),
        total_cost_usd=math.fsum(r.cost_usd for r in records),
        error_count=sum(1 for r in records if is_error_status(r.status_code)),
    )


def _validate_records(records: Iterable[TraceRecord | Mapping[str, Any]]) -> list[TraceRecord]:
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of TraceRecord or mappings")
    return [_validate_record(index, item) for index, item in enumerate(records)]


def _validate_record(index: int, item: Any) -> TraceRecord:
    # Error messages name the offending field only, never its value, so
    # payload-derived data cannot leak through exceptions or logs.
    if isinstance(item, TraceRecord):
        values = {name: getattr(item, name) for name in _RECORD_FIELDS}
    elif isinstance(item, Mapping):
        missing = [name for name in _RECORD_FIELDS if name not in item]
        if missing:
            raise ValueError(f"record {index}: missing fields {missing}")
        values = {name: item[name] for name in _RECORD_FIELDS}
    else:
        raise TypeError(f"record {index}: expected TraceRecord or mapping")

    for name in ("subnet_uid", "status_code"):
        value = values[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"record {index}: {name} must be a non-negative integer")
    for name in ("operation", "request_digest"):
        if not isinstance(values[name], str) or not values[name]:
            raise ValueError(f"record {index}: {name} must be a non-empty string")
    for name in ("latency_ms", "cost_usd"):
        value = values[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
            raise ValueError(f"record {index}: {name} must be a finite non-negative number")
        values[name] = float(value)
    return TraceRecord(**values)


def _hex_digest(*parts: str, length: int) -> str:
    raw = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:length]


def _ms_to_ns(latency_ms: float) -> int:
    return int(round(latency_ms * 1_000_000))


def _str_attr(key: str, value: str) -> dict[str, Any]:
    return {"key": key, "value": {"stringValue": value}}


def _int_attr(key: str, value: int) -> dict[str, Any]:
    # OTLP/JSON encodes 64-bit integers as decimal strings.
    return {"key": key, "value": {"intValue": str(value)}}


def _double_attr(key: str, value: float) -> dict[str, Any]:
    return {"key": key, "value": {"doubleValue": value}}
