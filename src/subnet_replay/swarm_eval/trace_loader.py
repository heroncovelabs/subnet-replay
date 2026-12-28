"""Strict JSONL trace loader for the Swarm Eval Replay Suite (P7-01).

Stdlib only. :func:`load_trace_jsonl` never raises for malformed rows: each
non-blank line either becomes a :class:`TraceEvent` or is quarantined as
``(1-based line_no, reason)``.

Cost Honesty: ``cost_known=False`` forces ``cost_usd=None`` and
``cost_usd is None`` forces ``cost_known=False``.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

__all__ = ["LoadResult", "TraceEvent", "load_trace_jsonl"]

_REQUIRED_STRINGS = ("event_id", "job_id", "miner_id", "phase", "status")
_REQUIRED_NONNEG = ("timestamp_s", "duration_s")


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


class _RowError(Exception):
    """A single row is invalid; the message is the quarantine reason."""


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-finite JSON constant {name!r} is not allowed")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _as_nonneg_float(value: Any, field: str) -> float:
    """Return ``value`` as a finite, non-negative float or raise _RowError."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _RowError(f"{field} must be a number")
    try:
        number = float(value)
    except OverflowError:
        raise _RowError(f"{field} is too large to be finite") from None
    if not math.isfinite(number):
        raise _RowError(f"{field} must be finite")
    if number < 0:
        raise _RowError(f"{field} must be non-negative")
    return number


def _required_string(row: dict[str, Any], field: str) -> str:
    if field not in row:
        raise _RowError(f"missing required field {field}")
    value = row[field]
    if not isinstance(value, str):
        raise _RowError(f"{field} must be a string")
    if not value.strip():
        raise _RowError(f"{field} must be a non-empty string")
    return value


def _build_event(row: dict[str, Any]) -> TraceEvent:
    strings = {f: _required_string(row, f) for f in _REQUIRED_STRINGS}

    numbers: dict[str, float] = {}
    for field in _REQUIRED_NONNEG:
        if field not in row:
            raise _RowError(f"missing required field {field}")
        numbers[field] = _as_nonneg_float(row[field], field)

    for field in ("cost_usd", "cost_known"):
        if field not in row:
            raise _RowError(f"missing required field {field}")

    raw_cost = row["cost_usd"]
    cost_usd: float | None
    if raw_cost is None:
        cost_usd = None
    else:
        cost_usd = _as_nonneg_float(raw_cost, "cost_usd")

    cost_known = row["cost_known"]
    if not isinstance(cost_known, bool):
        raise _RowError("cost_known must be a boolean")

    # Cost Honesty: an unknown cost has no value, and a missing value is unknown.
    if not cost_known:
        cost_usd = None
    if cost_usd is None:
        cost_known = False

    raw_ttl = row.get("lease_ttl_s")
    lease_ttl_s = None if raw_ttl is None else _as_nonneg_float(raw_ttl, "lease_ttl_s")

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


def load_trace_jsonl(text: str) -> LoadResult:
    """Parse JSONL ``text`` into events, quarantining malformed lines.

    Raises ``TypeError`` only if ``text`` itself is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")

    events: list[TraceEvent] = []
    quarantined: list[tuple[int, str]] = []
    for line_no, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(
                line,
                parse_constant=_reject_constant,
                object_pairs_hook=_no_duplicate_keys,
            )
            if not isinstance(row, dict):
                raise _RowError("row must be a JSON object")
            events.append(_build_event(row))
        except _RowError as exc:
            quarantined.append((line_no, str(exc)))
        except (ValueError, RecursionError, OverflowError) as exc:
            quarantined.append((line_no, f"invalid JSON: {exc}"))

    return LoadResult(events=tuple(events), quarantined=tuple(quarantined))
