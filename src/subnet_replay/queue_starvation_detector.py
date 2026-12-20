"""Deterministic queue starvation detector over timestamped queue entries (stdlib only).

A queue entry is a mapping or an object exposing a ``task_id``. It carries:

* ``enqueued_at``: arrival time of the task in the queue (required, finite number);
* ``claimed_at``: claim time, or ``None`` (or absent) while the task is still
  waiting (optional, finite number ``>= enqueued_at``).

Times may be in any consistent unit; the window is expressed in the same unit.
The queue is not replayed or simulated: each entry is judged independently at
an evaluation time ``now``.

A task is a starvation finding when it has not been claimed and its wait --
``now - enqueued_at`` -- is strictly greater than ``window``. A wait exactly
equal to the window (or the exact moment of enqueue, when the wait is zero) is
within the window and is not reported. An unclaimed task enqueued after ``now``
would have a negative wait and is not reported either.

When ``now`` is omitted, the evaluation instant is the latest timestamp
observed among the entries (enqueue times, claim times, and any ``ts_ms`` /
``timestamp`` field present), so the result depends only on the entries and is
independent of the wall clock.

Findings are deterministic: ranked by descending wait (longest-stalled first),
then ascending ``enqueued_at``, and finally by 1-based input position. Each
finding states its 1-based ``rank`` in that order, the task's ``task_id``, its
``wait``, ``enqueued_at``, and ``index`` (0-based position in the input).
Raises :class:`TypeError` or :class:`ValueError` for malformed entries or a
negative/non-finite window.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = ["StarvationFinding", "detectQueueStarvation"]

_ABSENT = object()
_ALIAS_KEYS = ("ts_ms", "timestamp")


@dataclass(frozen=True)
class StarvationFinding:
    """One unclaimed task that has been waiting longer than the window.

    ``rank`` is 1-based in the returned ordering (1 = longest waiting);
    ``index`` is the 0-based position of the entry in the input.
    """

    task_id: Any
    wait: float
    rank: int
    enqueued_at: float
    index: int

    def to_dict(self) -> dict[str, Any]:
        """Return the finding as a plain mapping (friendly to JSON export)."""
        return {
            "task_id": self.task_id,
            "wait": self.wait,
            "rank": self.rank,
            "enqueued_at": self.enqueued_at,
            "index": self.index,
        }


def detectQueueStarvation(
    entries: Iterable[Any],
    window: float,
    now: float | None = None,
) -> list[StarvationFinding]:
    """Find unclaimed tasks that have waited strictly longer than ``window``.

    ``entries`` is any iterable of queue entries (mappings or objects with
    ``task_id`` and ``enqueued_at`` attributes). ``window`` is a finite number
    ``>= 0``. ``now`` is the evaluation time; when ``None`` the latest time
    present in ``entries`` is used. Returns the findings ordered by descending
    wait, then ascending enqueue time, then input order.
    """
    window_value = _finite_number(window, "window")
    if window_value < 0:
        raise ValueError("window must be non-negative")
    if now is not None:
        now = _finite_number(now, "now")
    entries = list(entries)

    evaluated = []  # (index, task_id, enqueued_at, claimed_at)
    latest_time: float | None = None
    for index, entry in enumerate(entries):
        task_id = _field(entry, "task_id", index, required=True)
        enqueued = _finite_number(_field(entry, "enqueued_at", index), f"entry {index} 'enqueued_at'")
        claimed_raw = _field(entry, "claimed_at", index, required=False)
        claimed: float | None
        if claimed_raw is _ABSENT or claimed_raw is None:
            claimed = None
        else:
            claimed = _finite_number(claimed_raw, f"entry {index} 'claimed_at'")
            if claimed < enqueued:
                raise ValueError(f"entry {index} has 'claimed_at' earlier than 'enqueued_at'")
        evaluated.append((index, task_id, enqueued, claimed))
        latest_time = _max_time(latest_time, enqueued)
        if claimed is not None:
            latest_time = _max_time(latest_time, claimed)
        if isinstance(entry, Mapping):
            for alias in _ALIAS_KEYS:
                extra = _field(entry, alias, index, required=False)
                if extra is not _ABSENT:
                    latest_time = _max_time(latest_time, _finite_number(extra, f"entry {index} {alias!r}"))

    if now is None:
        if latest_time is None:
            return []
        now = latest_time

    stalled = []
    for index, task_id, enqueued, claimed in evaluated:
        if claimed is not None:
            continue
        wait = now - enqueued
        if wait > window_value:
            stalled.append((task_id, float(wait), enqueued, index))

    # Longest wait first; earlier enqueue first; then original input order.
    stalled.sort(key=lambda item: (-item[1], item[2], item[3]))
    return [
        StarvationFinding(
            task_id=task_id,
            wait=wait,
            rank=rank,
            enqueued_at=enqueued,
            index=index,
        )
        for rank, (task_id, wait, enqueued, index) in enumerate(stalled, start=1)
    ]


def _max_time(current: float | None, value: float) -> float:
    if current is None or value > current:
        return value
    return current


def _field(entry: Any, key: str, index: int, *, required: bool = True) -> Any:
    if isinstance(entry, Mapping):
        if key in entry:
            return entry[key]
        if not required:
            return _ABSENT
        raise ValueError(f"entry {index} is missing '{key}'")
    if not hasattr(entry, key):
        if not required:
            return _ABSENT
        raise ValueError(f"entry {index} is missing '{key}'")
    return getattr(entry, key)


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number
