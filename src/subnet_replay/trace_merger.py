"""Merge multi-host miner and validator JSONL traces into request timelines.

Each trace source is a :class:`TraceSource` naming the ``host`` that wrote it,
its ``role`` (``"validator"`` or ``"miner"``) and its records: a JSONL path or
iterable of text lines for :func:`merge_trace_files`, or an iterable of
mappings for :func:`merge_trace_records`. Every record must carry:

* ``request_digest`` (non-empty str), the key shared by both sides of a
  request;
* ``timestamp_ms`` (finite, non-bool number).

Each record is annotated with its source's ``host`` and ``role``; a record
that already names a different host or role is rejected. Annotated events
that are identical (same canonical JSON) are duplicates, e.g. from a log file
collected twice, and only one copy is kept.

Events are grouped by ``request_digest``. Within a timeline they are ordered
by ``timestamp_ms``, then role (validator before miner), then host, then
canonical JSON, and timelines are ordered by start time then digest, so the
output never depends on source or record order.
"""
from __future__ import annotations

import json
import math
from typing import Any, Iterable, Mapping, NamedTuple

from .jsonl_io import load_trace_jsonl

__all__ = ["ROLES", "TraceSource", "merge_trace_files", "merge_trace_records"]

ROLES = ("validator", "miner")
_ROLE_RANK = {role: rank for rank, role in enumerate(ROLES)}


class TraceSource(NamedTuple):
    host: str
    role: str
    records: Any


def _canonical(event: Mapping[str, Any]) -> str:
    return json.dumps(event, sort_keys=True, separators=(",", ":"))


def _check_source(source: Any, index: int) -> TraceSource:
    host, role, records = source
    if not isinstance(host, str) or not host:
        raise ValueError(f"source {index}: host must be a non-empty string")
    if role not in ROLES:
        raise ValueError(f"source {index}: role must be one of {ROLES}, got {role!r}")
    return TraceSource(host, role, records)


def _annotate(record: Any, source: TraceSource, where: str) -> dict[str, Any]:
    if not isinstance(record, Mapping):
        raise ValueError(f"{where}: must be a mapping")
    digest = record.get("request_digest")
    if not isinstance(digest, str) or not digest:
        raise ValueError(f"{where}: request_digest must be a non-empty string")
    timestamp = record.get("timestamp_ms")
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
        raise ValueError(f"{where}: timestamp_ms must be a finite number")
    for field in ("host", "role"):
        value = getattr(source, field)
        if field in record and record[field] != value:
            raise ValueError(f"{where}: {field} {record[field]!r} conflicts with source {field} {value!r}")
    return {**record, "host": source.host, "role": source.role}


def _event_sort_key(event: Mapping[str, Any]) -> tuple:
    return (event["timestamp_ms"], _ROLE_RANK[event["role"]], event["host"], _canonical(event))


def _timeline(digest: str, events: list[dict[str, Any]], duplicates: int) -> dict[str, Any]:
    events.sort(key=_event_sort_key)
    start = events[0]["timestamp_ms"]
    end = events[-1]["timestamp_ms"]
    roles = {event["role"] for event in events}
    return {
        "request_digest": digest,
        "events": events,
        "event_count": len(events),
        "duplicates_dropped": duplicates,
        "hosts": sorted({event["host"] for event in events}),
        "roles": [role for role in ROLES if role in roles],
        "complete": roles == set(ROLES),
        "start_ms": start,
        "end_ms": end,
        "duration_ms": end - start,
    }


def merge_trace_records(sources: Iterable[TraceSource]) -> list[dict[str, Any]]:
    """Merge and deduplicate parsed trace records into per-request timelines.

    ``sources`` yields :class:`TraceSource` (or equivalent 3-tuples) whose
    ``records`` is an iterable of mappings. Returns one dict per request
    digest holding ``request_digest``, ``events`` (annotated copies),
    ``event_count``, ``duplicates_dropped``, ``hosts`` (sorted, distinct),
    ``roles`` (in :data:`ROLES` order), ``complete`` (both roles present),
    ``start_ms``, ``end_ms`` and ``duration_ms``. Raises :class:`ValueError`
    for an invalid source or malformed record.
    """
    events_by_digest: dict[str, dict[str, dict[str, Any]]] = {}
    duplicates: dict[str, int] = {}
    for source_index, raw_source in enumerate(sources):
        source = _check_source(raw_source, source_index)
        for record_index, record in enumerate(source.records):
            event = _annotate(record, source, f"source {source_index} record {record_index}")
            digest = event["request_digest"]
            events = events_by_digest.setdefault(digest, {})
            key = _canonical(event)
            if key in events:
                duplicates[digest] = duplicates.get(digest, 0) + 1
            else:
                events[key] = event
    timelines = [
        _timeline(digest, list(events.values()), duplicates.get(digest, 0))
        for digest, events in events_by_digest.items()
    ]
    timelines.sort(key=lambda timeline: (timeline["start_ms"], timeline["request_digest"]))
    return timelines


def merge_trace_files(sources: Iterable[TraceSource], *, strict: bool = True) -> list[dict[str, Any]]:
    """Load JSONL trace sources and merge them like :func:`merge_trace_records`.

    Each source's ``records`` is a UTF-8 JSONL path or an iterable of text
    lines, parsed with :func:`subnet_replay.jsonl_io.load_trace_jsonl` using
    ``strict``. Sources are validated before any file is read.
    """
    checked = [_check_source(source, index) for index, source in enumerate(sources)]
    loaded = [source._replace(records=load_trace_jsonl(source.records, strict=strict)) for source in checked]
    return merge_trace_records(loaded)
