"""Strict JSONL trace loader for the Swarm Eval Replay Suite (ticket P7-01).

``load_trace_jsonl`` parses each non-blank line independently. Valid rows become
frozen ``TraceEvent`` records; malformed rows are quarantined as
``(1-based line_no, reason)`` pairs without aborting the load.

Cost Honesty: ``cost_known=False`` forces ``cost_usd=None`` and ``cost_usd is None``
forces ``cost_known=False``.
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
_REQUIRED_STRINGS = ("event_id", "job_id", "miner_id", "phase", "status")
_NON_NEGATIVE_NUMBERS = ("timestamp_s", "duration_s")
_OPTIONAL_NON_NEGATIVE_NUMBERS = ("cost_usd", "lease_ttl_s")


@dataclass(frozen=True)
class TraceEvent:
    """One validated trace event."""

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
    """Valid events plus quarantined ``(line_no, reason)`` pairs."""

    events: tuple[TraceEvent, ...]
    quarantined: tuple[tuple[int, str], ...]


class _RowError(Exception):
    """A row failed validation; the message is the quarantine reason."""


def _reject_constant(name: str) -> Any:
    raise _RowError(f"non-finite constant {name} is not allowed")


def _parse_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _RowError(f"{name} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise _RowError(f"{name} is too large to be finite") from None
    if not math.isfinite(number):
        raise _RowError(f"{name} must be finite")
    if number < 0:
        raise _RowError(f"{name} must be non-negative")
    return number


def _parse_string(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _RowError(f"{name} must be a non-empty string")
    return value


def _build_event(obj: dict) -> TraceEvent:
    for field in _REQUIRED_FIELDS:
        if field not in obj:
            raise _RowError(f"missing required field {field}")

    strings = {name: _parse_string(name, obj[name]) for name in _REQUIRED_STRINGS}
    numbers = {name: _parse_number(name, obj[name]) for name in _NON_NEGATIVE_NUMBERS}

    cost_raw = obj["cost_usd"]
    cost_usd = None if cost_raw is None else _parse_number("cost_usd", cost_raw)

    lease_raw = obj["lease_ttl_s"]
    lease_ttl_s = None if lease_raw is None else _parse_number("lease_ttl_s", lease_raw)

    cost_known = obj["cost_known"]
    if not isinstance(cost_known, bool):
        raise _RowError("cost_known must be a boolean")

    # Cost Honesty invariants.
    if not cost_known:
        cost_usd = None
    if cost_usd is None:
        cost_known = False

    return TraceEvent(
        event_id=strings["event_id"],
        job_id=strings["job_id"],
        miner_id=strings["miner_id"],
        phase=strings["phase"],
        timestamp_s=numbers["timestamp_s"],
        duration_s=numbers["duration_s"],
        status=strings["status"],
        cost_usd=cost_usd,
        cost_known=cost_known,
        lease_ttl_s=lease_ttl_s,
    )


def _parse_row(line: str) -> TraceEvent:
    try:
        obj = json.loads(line, parse_constant=_reject_constant)
    except _RowError:
        raise
    except json.JSONDecodeError as exc:
        raise _RowError(f"invalid JSON: {exc.msg}") from None
    except RecursionError:
        raise _RowError("JSON nesting is too deep") from None
    except (ValueError, TypeError) as exc:
        raise _RowError(f"invalid JSON: {exc}") from None
    if not isinstance(obj, dict):
        raise _RowError("expected JSON object")
    return _build_event(obj)


def load_trace_jsonl(text: str) -> LoadResult:
    """Parse JSONL trace text, returning valid events and quarantined lines.

    Blank and whitespace-only lines are skipped. Line numbers are 1-based and
    count blank lines. Malformed lines never raise; they are reported in
    ``quarantined`` with a reason.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    events: list[TraceEvent] = []
    quarantined: list[tuple[int, str]] = []
    for line_no, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            events.append(_parse_row(line))
        except _RowError as exc:
            quarantined.append((line_no, str(exc)))
    return LoadResult(events=tuple(events), quarantined=tuple(quarantined))
