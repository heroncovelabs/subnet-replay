"""Deterministic circuit-breaker replay over recorded RPC outcomes (stdlib only).

Each record is a mapping with:
  - ``ts_ms``: event timestamp in milliseconds (required, number)
  - ``ok``: optional bool; if absent, ``status_code >= 500`` counts as failure
  - ``status_code``: optional int, used when ``ok`` is absent
Records are replayed in chronological order (ties keep input order).

Breaker model:
  CLOSED    -> consecutive failures are counted; reaching ``failure_threshold``
               trips the breaker to OPEN (trip_count += 1). A success resets the count.
  OPEN      -> calls are prevented (not executed) until ``recovery_window_ms`` has
               elapsed since the trip. Prevented calls that would have failed are
               counted as prevented failure calls.
  HALF_OPEN -> the first call after the window is admitted as a probe. Success
               closes the breaker; failure re-opens it (trip_count += 1).
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

__all__ = ["simulate_circuit_breaker"]

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"


def _is_failure(record: Mapping[str, Any]) -> bool:
    if "ok" in record:
        return not bool(record["ok"])
    status = record.get("status_code")
    if status is None:
        return False
    return int(status) >= 500


def _timestamp(record: Mapping[str, Any], index: int) -> float:
    if "ts_ms" not in record:
        raise ValueError(f"record {index} is missing 'ts_ms'")
    ts = record["ts_ms"]
    if isinstance(ts, bool) or not isinstance(ts, (int, float)):
        raise ValueError(f"record {index} has non-numeric 'ts_ms'")
    return float(ts)


def simulate_circuit_breaker(
    records: Iterable[Mapping[str, Any]],
    *,
    failure_threshold: int = 3,
    recovery_window_ms: float = 30000,
) -> dict:
    """Replay recorded outcomes through a circuit breaker and summarise the result.

    Returns a dict with keys:
      trip_count, open_duration_ms, executed_calls, prevented_calls,
      prevented_failure_calls, final_state.
    """
    if isinstance(failure_threshold, bool) or not isinstance(failure_threshold, int) or failure_threshold < 1:
        raise ValueError("failure_threshold must be a positive integer")
    if recovery_window_ms < 0:
        raise ValueError("recovery_window_ms must be non-negative")

    indexed = [(_timestamp(rec, i), i, rec) for i, rec in enumerate(records)]
    indexed.sort(key=lambda item: (item[0], item[1]))

    state = CLOSED
    consecutive_failures = 0
    trip_count = 0
    open_duration = 0.0
    opened_at = 0.0
    reopen_at = 0.0
    executed = 0
    prevented = 0
    prevented_failures = 0
    last_ts = indexed[-1][0] if indexed else 0.0

    for ts, _, rec in indexed:
        failed = _is_failure(rec)

        if state == OPEN and ts < reopen_at:
            prevented += 1
            if failed:
                prevented_failures += 1
            continue

        if state == OPEN:
            # Window elapsed: close out the open interval and admit a half-open probe.
            open_duration += reopen_at - opened_at
            state = HALF_OPEN

        executed += 1
        if state == HALF_OPEN:
            if failed:
                # Failed probe re-opens immediately.
                consecutive_failures = failure_threshold
            else:
                state = CLOSED
                consecutive_failures = 0
                continue
        elif failed:
            consecutive_failures += 1
        else:
            consecutive_failures = 0
            continue

        if consecutive_failures >= failure_threshold:
            trip_count += 1
            state = OPEN
            opened_at = ts
            reopen_at = ts + float(recovery_window_ms)
            consecutive_failures = 0

    if state == OPEN:
        # Still open at the end of the trace: count open time up to the last event.
        open_duration += max(0.0, min(reopen_at, max(last_ts, opened_at)) - opened_at)

    return {
        "trip_count": trip_count,
        "open_duration_ms": open_duration,
        "executed_calls": executed,
        "prevented_calls": prevented,
        "prevented_failure_calls": prevented_failures,
        "final_state": state,
    }
