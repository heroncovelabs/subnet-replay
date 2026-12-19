"""Pre-publication validation of OTLP/JSON span batches (stdlib only).

:func:`validate_otlp_batch` checks an ``ExportTraceServiceRequest`` document,
such as the one produced by :func:`subnet_replay.otlp.export_otlp_json`,
before it is published as a replay artifact:

* ``traceId`` is 32 and ``spanId``/``parentSpanId`` 16 lowercase hex
  characters, never all zeros, and span IDs are unique within a trace;
* ``startTimeUnixNano``/``endTimeUnixNano`` are non-negative integers (or
  their decimal string encoding) and a span never ends before it starts;
* every ``parentSpanId`` names a span of the same trace in the batch and the
  parent links contain no cycles;
* resource, span, event and link attributes hold no residual secrets, as
  judged by :func:`subnet_replay.trace_sanitizer_audit.audit_value`.

All problems are collected and raised together as one
:class:`SpanValidationError`. Messages name locations only and secrets appear
as masked excerpts, so the error is itself safe to log.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from .trace_sanitizer_audit import audit_value

__all__ = ["SpanValidationError", "validate_otlp_batch"]

_HEX = re.compile(r"[0-9a-f]+")
_TRACE_ID_LENGTH = 32
_SPAN_ID_LENGTH = 16
_UNIX_NANO = re.compile(r"[0-9]+")
_MAX_UINT64 = 2**64 - 1


class SpanValidationError(ValueError):
    """Raised when an OTLP batch is malformed or not safe to publish."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = tuple(errors)
        lines = "\n".join(f"  {error}" for error in self.errors)
        super().__init__(f"invalid OTLP span batch ({len(self.errors)} error(s)):\n{lines}")


def validate_otlp_batch(payload: str | bytes | Mapping[str, Any]) -> int:
    """Validate an OTLP/JSON span batch and return the number of spans in it.

    ``payload`` is the JSON text or the already-decoded document. Raises
    :class:`SpanValidationError` listing every problem found.
    """
    document = _load(payload)
    errors: list[str] = []
    spans = _collect_spans(document, errors)
    # trace id -> span id -> (location, parent span id or None)
    traces: dict[str, dict[str, tuple[str, str | None]]] = {}
    for location, span in spans:
        _check_span(location, span, traces, errors)
    _check_links(traces, errors)
    if errors:
        raise SpanValidationError(errors)
    return len(spans)


def _load(payload: Any) -> Mapping[str, Any]:
    if isinstance(payload, (str, bytes, bytearray)):
        try:
            payload = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SpanValidationError([f"$: payload is not valid JSON ({exc.__class__.__name__})"]) from None
    if not isinstance(payload, Mapping):
        raise SpanValidationError(["$: payload must be a JSON object"])
    return payload


def _list_field(obj: Mapping[str, Any], name: str, location: str, errors: list[str]) -> list[Any]:
    value = obj.get(name)
    if not isinstance(value, list):
        errors.append(f"{location}.{name}: must be a list")
        return []
    return value


def _collect_spans(document: Mapping[str, Any], errors: list[str]) -> list[tuple[str, Mapping[str, Any]]]:
    spans: list[tuple[str, Mapping[str, Any]]] = []
    for r_index, resource_spans in enumerate(_list_field(document, "resourceSpans", "$", errors)):
        r_loc = f"$.resourceSpans[{r_index}]"
        if not isinstance(resource_spans, Mapping):
            errors.append(f"{r_loc}: must be an object")
            continue
        resource = resource_spans.get("resource", {})
        if isinstance(resource, Mapping):
            _check_attributes(resource, f"{r_loc}.resource", errors)
        else:
            errors.append(f"{r_loc}.resource: must be an object")
        for s_index, scope_spans in enumerate(_list_field(resource_spans, "scopeSpans", r_loc, errors)):
            s_loc = f"{r_loc}.scopeSpans[{s_index}]"
            if not isinstance(scope_spans, Mapping):
                errors.append(f"{s_loc}: must be an object")
                continue
            for index, span in enumerate(_list_field(scope_spans, "spans", s_loc, errors)):
                location = f"{s_loc}.spans[{index}]"
                if isinstance(span, Mapping):
                    spans.append((location, span))
                else:
                    errors.append(f"{location}: must be an object")
    if not spans and not errors:
        errors.append("$: batch contains no spans")
    return spans


def _check_span(
    location: str,
    span: Mapping[str, Any],
    traces: dict[str, dict[str, tuple[str, str | None]]],
    errors: list[str],
) -> None:
    trace_id = _check_id(span, "traceId", _TRACE_ID_LENGTH, location, errors, required=True)
    span_id = _check_id(span, "spanId", _SPAN_ID_LENGTH, location, errors, required=True)
    parent_id = _check_id(span, "parentSpanId", _SPAN_ID_LENGTH, location, errors, required=False)
    _check_timestamps(span, location, errors)
    _check_attributes(span, location, errors)
    for name in ("events", "links"):
        items = span.get(name, [])
        if not isinstance(items, list):
            errors.append(f"{location}.{name}: must be a list")
            continue
        for index, item in enumerate(items):
            if isinstance(item, Mapping):
                _check_attributes(item, f"{location}.{name}[{index}]", errors)
            else:
                errors.append(f"{location}.{name}[{index}]: must be an object")

    if trace_id is None or span_id is None:
        return
    spans_in_trace = traces.setdefault(trace_id, {})
    if span_id in spans_in_trace:
        errors.append(f"{location}.spanId: duplicates {spans_in_trace[span_id][0]}")
        return
    spans_in_trace[span_id] = (location, parent_id)


def _check_id(
    span: Mapping[str, Any], name: str, length: int, location: str, errors: list[str], *, required: bool
) -> str | None:
    value = span.get(name)
    if not required and value in (None, ""):
        return None
    if not isinstance(value, str) or len(value) != length or _HEX.fullmatch(value) is None:
        errors.append(f"{location}.{name}: must be {length} lowercase hex characters")
        return None
    if not value.strip("0"):
        errors.append(f"{location}.{name}: must not be all zeros")
        return None
    return value


def _check_links(traces: dict[str, dict[str, tuple[str, str | None]]], errors: list[str]) -> None:
    for spans_in_trace in traces.values():
        for span_id, (location, parent_id) in spans_in_trace.items():
            if parent_id is not None and parent_id not in spans_in_trace:
                errors.append(f"{location}.parentSpanId: no span with this id in the same trace")
                continue
            # Walk up the ancestry; revisiting a span means the links form a cycle.
            seen = {span_id}
            while parent_id is not None and parent_id in spans_in_trace:
                if parent_id in seen:
                    errors.append(f"{location}.parentSpanId: parent links form a cycle")
                    break
                seen.add(parent_id)
                parent_id = spans_in_trace[parent_id][1]


def _check_timestamps(span: Mapping[str, Any], location: str, errors: list[str]) -> None:
    times: dict[str, int] = {}
    for name in ("startTimeUnixNano", "endTimeUnixNano"):
        value = span.get(name)
        if isinstance(value, str) and _UNIX_NANO.fullmatch(value):
            value = int(value)
        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= _MAX_UINT64:
            errors.append(f"{location}.{name}: must be an unsigned 64-bit integer")
            continue
        times[name] = value
    if len(times) == 2 and times["endTimeUnixNano"] < times["startTimeUnixNano"]:
        errors.append(f"{location}: endTimeUnixNano precedes startTimeUnixNano")


def _check_attributes(owner: Mapping[str, Any], location: str, errors: list[str]) -> None:
    attributes = owner.get("attributes", [])
    location = f"{location}.attributes"
    if not isinstance(attributes, list):
        errors.append(f"{location}: must be a list")
        return
    decoded = _decode_key_values(attributes, location, errors)
    errors.extend(str(finding) for finding in audit_value(decoded, location=location))


def _decode_key_values(items: list[Any], location: str, errors: list[str]) -> dict[str, Any]:
    decoded: dict[str, Any] = {}
    for index, item in enumerate(items):
        if not isinstance(item, Mapping) or not isinstance(item.get("key"), str) or not item["key"]:
            errors.append(f"{location}[{index}]: must be an object with a non-empty string key")
            continue
        decoded[item["key"]] = _decode_any_value(item.get("value"), f"{location}[{index}].value", errors)
    return decoded


def _decode_any_value(value: Any, location: str, errors: list[str]) -> Any:
    """Turn an OTLP ``AnyValue`` into plain JSON data so it can be audited."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or len(value) != 1:
        errors.append(f"{location}: must be an AnyValue object with exactly one field")
        return None
    (kind, inner), = value.items()
    if kind == "arrayValue":
        items = inner.get("values", []) if isinstance(inner, Mapping) else None
        if not isinstance(items, list):
            errors.append(f"{location}.arrayValue: must hold a list of values")
            return None
        return [_decode_any_value(item, f"{location}.arrayValue.values[{i}]", errors) for i, item in enumerate(items)]
    if kind == "kvlistValue":
        items = inner.get("values", []) if isinstance(inner, Mapping) else None
        if not isinstance(items, list):
            errors.append(f"{location}.kvlistValue: must hold a list of key-values")
            return None
        return _decode_key_values(items, f"{location}.kvlistValue.values", errors)
    if kind in ("stringValue", "intValue", "doubleValue", "boolValue", "bytesValue"):
        return inner
    errors.append(f"{location}: unknown AnyValue field")
    return None
