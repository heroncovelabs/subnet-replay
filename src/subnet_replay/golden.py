"""Golden snapshot building and verification for replay step records.

Each record is a mapping (or dataclass instance) that carries a ``step_key``.
The snapshot stores one canonical SHA-256 digest per step key, computed over
the record with ignored fields stripped and keys sorted. Verification reports
exactly which step keys were added, removed, or changed.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, Iterable, Mapping

DEFAULT_IGNORE_FIELDS = ("timestamp_utc", "duration_ms")
GOLDEN_VERSION = 1
_STEP_KEY_FIELD = "step_key"


def _as_mapping(record: Any) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if dataclasses.is_dataclass(record) and not isinstance(record, type):
        return dataclasses.asdict(record)
    raise TypeError(f"unsupported record type: {type(record).__name__}")


def _step_key(record: Mapping[str, Any]) -> str:
    if _STEP_KEY_FIELD not in record:
        raise ValueError(f"record is missing '{_STEP_KEY_FIELD}'")
    key = record[_STEP_KEY_FIELD]
    if not isinstance(key, str) or not key:
        raise ValueError(f"'{_STEP_KEY_FIELD}' must be a non-empty string")
    return key


def _digest(record: Mapping[str, Any], ignore_fields: Iterable[str]) -> str:
    ignored = set(ignore_fields)
    stripped = {k: v for k, v in record.items() if k not in ignored}
    raw = json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _digest_map(records: Iterable[Any], ignore_fields: Iterable[str]) -> dict[str, str]:
    ignored = tuple(ignore_fields)
    digests: dict[str, str] = {}
    for record in records:
        mapping = _as_mapping(record)
        key = _step_key(mapping)
        if key in digests:
            raise ValueError(f"duplicate step key: {key}")
        digests[key] = _digest(mapping, ignored)
    return digests


def build_golden_snapshot(
    records: Iterable[Any],
    *,
    ignore_fields: Iterable[str] = DEFAULT_IGNORE_FIELDS,
) -> dict:
    """Build a golden snapshot: sorted per-step SHA-256 digests plus the ignore list."""
    ignored = sorted(set(ignore_fields))
    steps = _digest_map(records, ignored)
    return {
        "version": GOLDEN_VERSION,
        "ignore_fields": ignored,
        "steps": {k: steps[k] for k in sorted(steps)},
    }


def verify_against_golden(records: Iterable[Any], golden: Mapping[str, Any]) -> dict:
    """Compare records against a golden snapshot.

    Returns a dict with sorted lists ``added`` (in records, not golden),
    ``removed`` (in golden, not records), ``changed`` (digest differs), and
    ``ok`` (True when all three are empty).
    """
    if not isinstance(golden, Mapping) or "steps" not in golden:
        raise ValueError("golden snapshot must be a mapping with 'steps'")
    expected = dict(golden["steps"])
    ignore = golden.get("ignore_fields", DEFAULT_IGNORE_FIELDS)
    actual = _digest_map(records, ignore)

    added = sorted(k for k in actual if k not in expected)
    removed = sorted(k for k in expected if k not in actual)
    changed = sorted(k for k in actual if k in expected and actual[k] != expected[k])
    return {
        "added": added,
        "removed": removed,
        "changed": changed,
        "ok": not (added or removed or changed),
    }
