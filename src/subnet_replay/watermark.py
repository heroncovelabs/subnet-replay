"""Order-independent SHA-256 multiset watermarks for replay corpora.

A corpus watermark records the record count, min/max timestamps and a
multiset checksum. The checksum is the SHA-256 of the sorted list of
per-record SHA-256 digests, so it is independent of record order but
sensitive to duplicates (a multiset, not a set).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from typing import Any, Iterable, Mapping

ALGORITHM = "sha256-multiset-v1"
_TIMESTAMP_KEYS = ("timestamp", "ts")


def _as_mapping(record: Any) -> Mapping[str, Any]:
    if is_dataclass(record) and not isinstance(record, type):
        return asdict(record)
    if isinstance(record, Mapping):
        return record
    raise TypeError(f"unsupported record type: {type(record).__name__}")


def _record_digest(record: Any) -> str:
    raw = json.dumps(_as_mapping(record), sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _timestamp(record: Any) -> float | None:
    mapping = _as_mapping(record)
    for key in _TIMESTAMP_KEYS:
        if key in mapping and mapping[key] is not None:
            value = mapping[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"timestamp field {key!r} must be numeric, got {type(value).__name__}")
            return float(value)
    return None


def _multiset_checksum(digests: list[str]) -> str:
    h = hashlib.sha256()
    for d in sorted(digests):
        h.update(d.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _summarize(records: Iterable[Any]) -> dict[str, Any]:
    digests: list[str] = []
    timestamps: list[float] = []
    for record in records:
        digests.append(_record_digest(record))
        ts = _timestamp(record)
        if ts is not None:
            timestamps.append(ts)
    return {
        "record_count": len(digests),
        "checksum": _multiset_checksum(digests),
        "min_timestamp": min(timestamps) if timestamps else None,
        "max_timestamp": max(timestamps) if timestamps else None,
    }


def compute_corpus_watermark(records: Iterable[Any], *, corpus_name: str) -> dict[str, Any]:
    """Return a watermark dict describing ``records`` independent of their order."""
    if not isinstance(corpus_name, str) or not corpus_name:
        raise ValueError("corpus_name must be a non-empty string")
    summary = _summarize(records)
    return {"algorithm": ALGORITHM, "corpus_name": corpus_name, **summary}


def verify_corpus_watermark(records: Iterable[Any], watermark: Mapping[str, Any]) -> dict[str, Any]:
    """Compare ``records`` against ``watermark``; returns a result dict with ``ok``."""
    if watermark.get("algorithm") != ALGORITHM:
        raise ValueError(f"unsupported watermark algorithm: {watermark.get('algorithm')!r}")
    actual = _summarize(records)
    mismatches = [
        field
        for field in ("record_count", "checksum", "min_timestamp", "max_timestamp")
        if actual[field] != watermark.get(field)
    ]
    return {
        "ok": not mismatches,
        "mismatches": mismatches,
        "expected": {f: watermark.get(f) for f in ("record_count", "checksum", "min_timestamp", "max_timestamp")},
        "actual": actual,
    }


__all__ = ["ALGORITHM", "compute_corpus_watermark", "verify_corpus_watermark"]
