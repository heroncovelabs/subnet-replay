"""Strict JSONL loader for swarm eval trace events.

``load_trace_jsonl`` parses one JSON object per line. Blank and
whitespace-only lines are skipped. Every other line either becomes a
``TraceEvent`` or is quarantined as ``(line_no, reason)`` with a 1-based line
number; a bad line never aborts loading of the remaining lines.

Numbers must be finite and non-negative; booleans are never accepted as
numbers, and ``NaN``/``Infinity`` literals are rejected. Cost Honesty is
enforced: ``cost_known=False`` forces ``cost_usd=None``, and a missing or null
``cost_usd`` forces ``cost_known=False``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

__all__ = ["LoadResult", "TraceEvent", "load_trace_jsonl"]

_REQUIRED_STRINGS = ("event_id", "job_id", "miner_id", "phase", "status")
_REQUIRED_NUMBERS = ("timestamp_s", "duration_s")


@dataclass(frozen=True)
class TraceEvent:
    event_id: str
    job_id: str
    miner_id: str
    phase: str
    timestamp_s: float
    duration_s: float
    status: str
    cost_usd: float | None
    cost_known: bool
    lease_ttl_s: float | None = None


@dataclass(frozen=True)
class LoadResult:
    events: tuple[TraceEvent, ...]
    quarantined: tuple[tuple[int, str], ...]


class _RowError(ValueError):
    """A trace line that cannot be turned into a ``TraceEvent``."""


def _reject_constant(token: str) -> Any:
    raise _RowError(f"non-finite number {token}")


def _require_string(row: dict[str, Any], key: str) -> str:
    if key not in row:
        raise _RowError(f"missing required field {key!r}")
    value = row[key]
    if not isinstance(value, str) or not value.strip():
        raise _RowError(f"field {key!r} must be a non-empty string")
    return value


def _as_number(key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _RowError(f"field {key!r} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise _RowError(f"field {key!r} must be finite") from None
    if not math.isfinite(number):
        raise _RowError(f"field {key!r} must be finite")
    if number < 0:
        raise _RowError(f"field {key!r} must be non-negative")
    return number


def _optional_number(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    return None if value is None else _as_number(key, value)


def _parse_event(line: str) -> TraceEvent:
    try:
        row = json.loads(line, parse_constant=_reject_constant)
    except _RowError:
        raise
    except json.JSONDecodeError as exc:
        raise _RowError(f"invalid JSON: {exc.msg}") from None
    except ValueError as exc:  # e.g. integer literals over the digit limit
        raise _RowError(f"invalid JSON: {exc}") from None
    if not isinstance(row, dict):
        raise _RowError("expected a JSON object")

    strings = {key: _require_string(row, key) for key in _REQUIRED_STRINGS}
    numbers = {}
    for key in _REQUIRED_NUMBERS:
        if key not in row:
            raise _RowError(f"missing required field {key!r}")
        numbers[key] = _as_number(key, row[key])

    cost_usd = _optional_number(row, "cost_usd")
    cost_known = row.get("cost_known", cost_usd is not None)
    if not isinstance(cost_known, bool):
        raise _RowError("field 'cost_known' must be a boolean")
    if not cost_known:
        cost_usd = None
    elif cost_usd is None:
        cost_known = False

    return TraceEvent(
        **strings,
        **numbers,
        cost_usd=cost_usd,
        cost_known=cost_known,
        lease_ttl_s=_optional_number(row, "lease_ttl_s"),
    )


def load_trace_jsonl(text: str) -> LoadResult:
    """Parse JSONL ``text`` into valid events and quarantined lines."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    events: list[TraceEvent] = []
    quarantined: list[tuple[int, str]] = []
    for line_no, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            events.append(_parse_event(line))
        except _RowError as exc:
            quarantined.append((line_no, str(exc)))
    return LoadResult(events=tuple(events), quarantined=tuple(quarantined))
