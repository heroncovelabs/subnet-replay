"""Deterministic in-memory replay index for trace record lookups.

``build_trace_index`` consumes an iterable of mapping records exactly once and
builds average-O(1) dict lookup buckets for ``trace_id``, ``netuid`` and
``method``. ``lookup_trace`` answers AND-combined exact-equality filters by
probing the smallest applicable bucket instead of scanning the full corpus.

Index schema::

    {
        "records": [record, ...],               # every record, input order
        "by_trace_id": {value: [record, ...]},  # input-order buckets
        "by_netuid": {value: [record, ...]},
        "by_method": {value: [record, ...]},
    }

Buckets omit records whose indexed field is missing or ``None`` because such
records never satisfy an active filter. Field values are used directly as dict
keys, so key equality is exactly Python equality (``1``, ``1.0`` and ``True``
share a bucket), matching ``subnet_replay.jsonl_io.filter_traces`` rather than
using type-tagged keys. Unhashable field values raise ``TypeError``.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["build_trace_index", "lookup_trace"]

_RECORDS_ERROR = "records must be an iterable of mapping records"
_MISSING = object()
_FILTER_TABLES = (
    ("trace_id", "by_trace_id"),
    ("netuid", "by_netuid"),
    ("method", "by_method"),
)


def _iter_records(records: Any) -> Iterable[Any]:
    if isinstance(records, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(_RECORDS_ERROR)
    try:
        return iter(records)
    except TypeError:
        raise TypeError(_RECORDS_ERROR) from None


def _validate_record(record: Any, index: int) -> Mapping:
    if not isinstance(record, Mapping):
        raise TypeError(
            f"record at index {index} must be a mapping, got {type(record).__name__}"
        )
    return record


def _append_bucket(
    table: dict, value: Any, record: Mapping, field: str, index: int
) -> None:
    try:
        bucket = table.get(value)
    except TypeError:
        raise TypeError(
            f"{field} value at record index {index} must be hashable, "
            f"got {type(value).__name__}"
        ) from None
    if bucket is None:
        table[value] = [record]
    else:
        bucket.append(record)


def build_trace_index(records) -> dict:
    """Build deterministic lookup tables from ``records`` in one pass.

    ``records`` may be any iterable, including a one-shot generator. Records
    must be mappings; they are referenced, not copied or mutated. Input order
    and duplicate records are preserved in every bucket. Records with a
    missing or ``None`` indexed field are kept in ``"records"`` but omitted
    from that field's bucket.
    """
    all_records: list[Mapping] = []
    by_trace_id: dict = {}
    by_netuid: dict = {}
    by_method: dict = {}
    tables = (
        ("trace_id", by_trace_id),
        ("netuid", by_netuid),
        ("method", by_method),
    )

    for index, record in enumerate(_iter_records(records)):
        mapping = _validate_record(record, index)
        all_records.append(mapping)
        for field, table in tables:
            value = mapping.get(field)
            if value is None:
                continue
            _append_bucket(table, value, mapping, field, index)

    return {
        "records": all_records,
        "by_trace_id": by_trace_id,
        "by_netuid": by_netuid,
        "by_method": by_method,
    }


def _matches(record: Mapping, field: str, expected: Any) -> bool:
    value = record.get(field)
    if value is None or value != expected:
        return False
    return True


def lookup_trace(index, *, trace_id=None, netuid=None, method=None) -> list[dict]:
    """Return records matching all active filters, preserving input order.

    A filter value of ``None`` disables that filter; falsy values such as
    ``0``, ``False`` and ``""`` are active. Active filters are ANDed, missing
    or ``None`` record fields never match, and unknown keys yield ``[]``.
    Combined lookups filter only the smallest applicable bucket. Every call
    returns a fresh list, so mutating a result cannot corrupt the index.
    """
    active = [
        (field, table_name, value)
        for (field, table_name), value in zip(
            _FILTER_TABLES, (trace_id, netuid, method)
        )
        if value is not None
    ]
    if not active:
        return list(index["records"])

    smallest: list[Mapping] | None = None
    for field, table_name, value in active:
        try:
            bucket = index[table_name].get(value, _MISSING)
        except TypeError:
            raise TypeError(
                f"{field} filter value must be hashable, "
                f"got {type(value).__name__}"
            ) from None
        if bucket is _MISSING:
            return []
        if smallest is None or len(bucket) < len(smallest):
            smallest = bucket

    return [
        record
        for record in smallest
        if all(_matches(record, field, value) for field, _, value in active)
    ]