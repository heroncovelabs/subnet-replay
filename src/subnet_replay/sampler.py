"""Deterministic trace deduplication and sampling for offline CI replay corpora.

Everything here is pure stdlib and free of mutable global random state. Sample
ordering is derived from SHA-256 digests, so the same records and seed always
yield the same selection, independent of process, platform or run order.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping

__all__ = ["deduplicate_traces", "deterministic_sample"]


def _canonical(value: Any) -> str:
    """Stable JSON text for ``value``; non-JSON values fall back to ``repr``."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=repr)


def _as_records(records: Iterable[Mapping[str, Any]]) -> list[dict]:
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of trace record mappings")
    out: list[dict] = []
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError(f"trace record must be a mapping, got {type(record).__name__}")
        out.append(dict(record))
    return out


def deduplicate_traces(
    records: Iterable[Mapping[str, Any]],
    *,
    key_fields: Iterable[str] = ("netuid", "method", "status"),
) -> list[dict]:
    """Return records with duplicate ``key_fields`` values removed.

    The first occurrence of each key wins and input order is preserved. Missing
    fields count as ``None``. Input records are not mutated.
    """
    if isinstance(key_fields, str):
        raise TypeError("key_fields must be an iterable of field names, not a string")
    fields = tuple(key_fields)
    for field in fields:
        if not isinstance(field, str):
            raise TypeError(f"key_fields entries must be strings, got {type(field).__name__}")
    seen: set[str] = set()
    result: list[dict] = []
    for record in _as_records(records):
        key = _canonical([record.get(field) for field in fields])
        if key in seen:
            continue
        seen.add(key)
        result.append(record)
    return result


def deterministic_sample(
    records: Iterable[Mapping[str, Any]],
    *,
    limit: int,
    seed: int | str = 0,
) -> list[dict]:
    """Pick up to ``limit`` records using a seeded SHA-256 ordering.

    Each record gets the digest of ``seed`` plus its canonical JSON form; the
    ``limit`` records with the smallest digests are returned in that hash order.
    The result depends only on the records, ``seed`` and ``limit``.
    """
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError(f"limit must be an int, got {type(limit).__name__}")
    if limit < 0:
        raise ValueError("limit must be non-negative")
    if isinstance(seed, bool) or not isinstance(seed, (int, str)):
        raise TypeError("seed must be an int or str")
    items = _as_records(records)
    if limit == 0:
        return []
    seed_text = str(seed)
    scored = []
    for record in items:
        body = _canonical(record)
        digest = hashlib.sha256(f"{seed_text}\x1f{body}".encode("utf-8")).hexdigest()
        scored.append((digest, body, record))
    scored.sort(key=lambda entry: (entry[0], entry[1]))
    return [record for _, _, record in scored[:limit]]
