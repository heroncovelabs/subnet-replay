"""Deterministic partitioning of recorded subnet traces into shards (pure stdlib).

Records may be mappings or objects (for example
:class:`~subnet_replay.trace.TraceRecord`) providing:

``netuid`` (or ``subnet_uid``)
    Non-negative integer subnet id; the shard key when ``by="netuid"``.
``method`` (or ``operation``)
    Non-empty string; the shard key when ``by="method"``.
``status_code``
    Integer status; a record is an error when it is ``>= 400`` or when its
    optional ``error`` field is truthy.
``latency_ms``
    Finite non-negative duration in milliseconds.
``timestamp``
    Finite number of seconds; required only when ``time_bucket_s`` is given.

With ``time_bucket_s`` each shard is further split into fixed-width time
buckets starting at ``floor(timestamp / time_bucket_s) * time_bucket_s``.
Shards are ordered by key, then bucket start, and keep their records in input
order, so the same records always yield the same partition.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

__all__ = ["PARTITION_KEYS", "partition_traces"]

PARTITION_KEYS = ("netuid", "method")

_MISSING = object()


def partition_traces(
    records: Iterable[Any],
    *,
    by: str = "netuid",
    time_bucket_s: float | None = None,
) -> dict[str, Any]:
    """Group ``records`` into shards keyed by ``by`` and optional time bucket.

    Returns ``{"by", "time_bucket_s", "record_count", "error_count",
    "error_rate", "total_duration_ms", "shards"}``. ``shards`` is a list of
    ``{"key", "bucket_start_s", "count", "error_count", "error_rate",
    "total_duration_ms", "records"}`` sorted by ``(key, bucket_start_s)``;
    ``bucket_start_s`` is ``None`` when ``time_bucket_s`` is ``None``. Error
    rates are ``0.0`` for an empty input. Raises :class:`TypeError` or
    :class:`ValueError` for malformed records or parameters.
    """
    if by not in PARTITION_KEYS:
        raise ValueError(f"by must be one of {PARTITION_KEYS}, got {by!r}")
    _validate_bucket(time_bucket_s)
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of trace records")

    grouped: dict[tuple[Any, float | None], list[tuple[Any, bool, float]]] = {}
    for index, record in enumerate(records):
        key = _netuid(record, index) if by == "netuid" else _method(record, index)
        bucket = None
        if time_bucket_s is not None:
            bucket = _timestamp(record, index) // time_bucket_s * time_bucket_s
        entry = (record, _is_error(record, index), _duration(record, index))
        grouped.setdefault((key, bucket), []).append(entry)

    shards = [_shard(key, bucket, grouped[key, bucket]) for key, bucket in sorted(grouped)]
    record_count = sum(shard["count"] for shard in shards)
    error_count = sum(shard["error_count"] for shard in shards)
    return {
        "by": by,
        "time_bucket_s": time_bucket_s,
        "record_count": record_count,
        "error_count": error_count,
        "error_rate": error_count / record_count if record_count else 0.0,
        "total_duration_ms": math.fsum(shard["total_duration_ms"] for shard in shards),
        "shards": shards,
    }


def _shard(key: Any, bucket: float | None, entries: list[tuple[Any, bool, float]]) -> dict[str, Any]:
    error_count = sum(1 for _, is_error, _ in entries if is_error)
    return {
        "key": key,
        "bucket_start_s": bucket,
        "count": len(entries),
        "error_count": error_count,
        "error_rate": error_count / len(entries),
        "total_duration_ms": math.fsum(duration for _, _, duration in entries),
        "records": [record for record, _, _ in entries],
    }


def _validate_bucket(time_bucket_s: Any) -> None:
    if time_bucket_s is None:
        return
    if isinstance(time_bucket_s, bool) or not isinstance(time_bucket_s, (int, float)):
        raise TypeError(f"time_bucket_s must be a number or None, got {time_bucket_s!r}")
    if not math.isfinite(time_bucket_s) or time_bucket_s <= 0:
        raise ValueError(f"time_bucket_s must be finite and > 0, got {time_bucket_s!r}")


def _get(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, _MISSING)
    return getattr(record, name, _MISSING)


def _field(record: Any, names: tuple[str, ...], index: int) -> Any:
    for name in names:
        value = _get(record, name)
        if value is not _MISSING:
            return value
    raise ValueError(f"record {index} is missing {names[0]!r}")


def _netuid(record: Any, index: int) -> int:
    value = _field(record, ("netuid", "subnet_uid"), index)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"record {index} netuid must be a non-negative integer, got {value!r}")
    return value


def _method(record: Any, index: int) -> str:
    value = _field(record, ("method", "operation"), index)
    if not isinstance(value, str) or not value:
        raise ValueError(f"record {index} method must be a non-empty string, got {value!r}")
    return value


def _is_error(record: Any, index: int) -> bool:
    status = _field(record, ("status_code",), index)
    if isinstance(status, bool) or not isinstance(status, int):
        raise TypeError(f"record {index} status_code must be an integer, got {status!r}")
    error = _get(record, "error")
    return status >= 400 or (error is not _MISSING and bool(error))


def _number(record: Any, name: str, index: int) -> float:
    value = _field(record, (name,), index)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"record {index} {name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"record {index} {name} must be finite, got {value!r}")
    return value


def _duration(record: Any, index: int) -> float:
    value = _number(record, "latency_ms", index)
    if value < 0:
        raise ValueError(f"record {index} latency_ms must be non-negative, got {value!r}")
    return float(value)


def _timestamp(record: Any, index: int) -> float:
    return _number(record, "timestamp", index)
