"""Strict JSONL loader for swarm eval trace events.

``load_trace_jsonl`` parses each nonblank line independently. Valid rows become
``TraceEvent`` objects; malformed rows are quarantined as ``(line_no, reason)``
with a 1-based line number, without aborting the rest of the trace.

Cost Honesty: ``cost_known=False`` forces ``cost_usd=None`` and
``cost_usd is None`` forces ``cost_known=False``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

__all__ = ["LoadResult", "TraceEvent", "load_trace_jsonl"]

_REQUIRED_FIELDS = (
    "event_id",
    "job_id",
    "miner_id",
    "phase",
    "timestamp_s",
    "duration_s",
    "status",
    "cost_usd",
    "cost_known",
    "lease_ttl_s",
)
_STRING_FIELDS = ("event_id", "job_id", "miner_id", "phase", "status")
_NUMBER_FIELDS = ("timestamp_s", "duration_s")
_OPTIONAL_NUMBER_FIELDS = ("cost_usd", "lease_ttl_s")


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

    def __post_init__(self) -> None:
        if not self.cost_known and self.cost_usd is not None:
            object.__setattr__(self, "cost_usd", None)
        if self.cost_usd is None and self.cost_known:
            object.__setattr__(self, "cost_known", False)


@dataclass(frozen=True)
class LoadResult:
    events: tuple[TraceEvent, ...]
    quarantined: tuple[tuple[int, str], ...]


class _RowError(ValueError):
    """Raised internally for a row that must be quarantined."""


def _reject_constant(name: str) -> None:
    raise _RowError(f"invalid JSON constant {name}")


def _finite_non_negative(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _RowError(f"field {name!r} must be a finite non-negative number")
    try:
        number = float(value)
    except OverflowError:
        raise _RowError(f"field {name!r} must be a finite non-negative number") from None
    if not math.isfinite(number) or number < 0:
        raise _RowError(f"field {name!r} must be a finite non-negative number")
    return number


def _parse_row(line: str) -> TraceEvent:
    try:
        row = json.loads(line, parse_constant=_reject_constant)
    except _RowError:
        raise
    except ValueError as exc:
        raise _RowError(f"invalid JSON: {exc}") from None
    if not isinstance(row, dict):
        raise _RowError("record must be a JSON object")

    for name in _REQUIRED_FIELDS:
        if name not in row:
            raise _RowError(f"missing required field {name!r}")

    strings: dict[str, str] = {}
    for name in _STRING_FIELDS:
        value = row[name]
        if not isinstance(value, str) or not value.strip():
            raise _RowError(f"field {name!r} must be a non-empty string")
        strings[name] = value

    numbers = {name: _finite_non_negative(name, row[name]) for name in _NUMBER_FIELDS}

    optional: dict[str, float | None] = {}
    for name in _OPTIONAL_NUMBER_FIELDS:
        optional[name] = None if row[name] is None else _finite_non_negative(name, row[name])

    cost_known = row["cost_known"]
    if not isinstance(cost_known, bool):
        raise _RowError("field 'cost_known' must be a boolean")

    return TraceEvent(
        event_id=strings["event_id"],
        job_id=strings["job_id"],
        miner_id=strings["miner_id"],
        phase=strings["phase"],
        timestamp_s=numbers["timestamp_s"],
        duration_s=numbers["duration_s"],
        status=strings["status"],
        cost_usd=optional["cost_usd"],
        cost_known=cost_known,
        lease_ttl_s=optional["lease_ttl_s"],
    )


def load_trace_jsonl(text: str) -> LoadResult:
    """Parse JSONL trace text into valid events and quarantined line reports."""
    events: list[TraceEvent] = []
    quarantined: list[tuple[int, str]] = []
    for line_no, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            events.append(_parse_row(line))
        except _RowError as exc:
            quarantined.append((line_no, str(exc)))
    return LoadResult(events=tuple(events), quarantined=tuple(quarantined))
