"""Deterministic k-way merge of sorted trace streams (pure stdlib).

Each stream is an iterable of span mappings that is already sorted by the
merge key ``(timestamp_utc, trace_id, span_id)``. All three fields are
required and must be strings; ``timestamp_utc`` is expected to be an
ISO-8601 UTC timestamp in a consistent format so that string order matches
chronological order.

Merging rules:

* records are ordered by the merge key; ties are broken by stream index, then
  by position within the stream, so the output never depends on hashing or
  scheduling;
* a stream that is not sorted by the merge key raises :class:`ValueError`;
* with ``dedup_by_span_id=True`` only the first record (in merged order) for
  each ``span_id`` is kept.

The returned records are shallow copies, so mutating the result never alters
the inputs.
"""
from __future__ import annotations

import heapq
from typing import Any, Iterable, Mapping

__all__ = ["MERGE_KEY_FIELDS", "merge_trace_streams"]

MERGE_KEY_FIELDS = ("timestamp_utc", "trace_id", "span_id")


def _merge_key(record: Any, stream_index: int, position: int) -> tuple[str, str, str]:
    where = f"stream {stream_index} record {position}"
    if not isinstance(record, Mapping):
        raise TypeError(f"{where}: expected a mapping, got {type(record).__name__}")
    key = []
    for field in MERGE_KEY_FIELDS:
        if field not in record:
            raise ValueError(f"{where}: missing required field {field!r}")
        value = record[field]
        if not isinstance(value, str):
            raise ValueError(f"{where}: field {field!r} must be a string, got {type(value).__name__}")
        key.append(value)
    return tuple(key)


def _keyed_stream(stream: Iterable[Mapping[str, Any]], stream_index: int) -> list[tuple]:
    entries = []
    previous = None
    for position, record in enumerate(stream):
        key = _merge_key(record, stream_index, position)
        if previous is not None and key < previous:
            raise ValueError(
                f"stream {stream_index} record {position}: out of order, "
                f"{key!r} sorts before preceding {previous!r}"
            )
        previous = key
        entries.append((key, stream_index, position, record))
    return entries


def merge_trace_streams(
    streams: Iterable[Iterable[Mapping[str, Any]]],
    *,
    dedup_by_span_id: bool = True,
) -> list[dict[str, Any]]:
    """Merge sorted trace ``streams`` into one list ordered by the merge key.

    Raises :class:`TypeError` for non-mapping records and :class:`ValueError`
    for missing or non-string key fields or an unsorted stream.
    """
    keyed = [_keyed_stream(stream, index) for index, stream in enumerate(streams)]
    merged: list[dict[str, Any]] = []
    seen_span_ids: set[str] = set()
    for key, _stream_index, _position, record in heapq.merge(*keyed, key=lambda entry: entry[:3]):
        span_id = key[2]
        if dedup_by_span_id:
            if span_id in seen_span_ids:
                continue
            seen_span_ids.add(span_id)
        merged.append(dict(record))
    return merged
