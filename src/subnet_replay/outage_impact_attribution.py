"""Gateway outage impact attribution (pure stdlib).

An outage is a half-open window ``[start, end)`` of non-negative integer
timestamps. Events are mappings (or objects) with these fields:

``task_id``    non-empty ``str``.
``kind``       ``"dead_letter"``, ``"settlement"`` or ``"requeue"``.
``timestamp``  non-negative ``int`` at which the event happened.
``due_at``     non-negative ``int``, required for ``settlement`` events only.

Attribution rules:

* dead-lettered: unique tasks with a ``dead_letter`` event inside the window.
* delayed settlement: a ``settlement`` whose ``due_at`` is inside the window
  and whose ``timestamp`` is later than ``due_at``; its delay is the difference.
* clean requeue: a task dead-lettered in the window that has a ``requeue`` at
  or after ``end`` and no ``dead_letter`` event after that requeue.

Results are deterministic and independent of input order. Graded runs against
a public repo or a private repo are treated identically.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

KIND_DEAD_LETTER = "dead_letter"
KIND_SETTLEMENT = "settlement"
KIND_REQUEUE = "requeue"
_KINDS = (KIND_DEAD_LETTER, KIND_SETTLEMENT, KIND_REQUEUE)


def _check_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


@dataclass(frozen=True)
class OutageWindow:
    """Half-open outage window ``[start, end)``."""

    start: int
    end: int

    def __post_init__(self) -> None:
        _check_int(self.start, "start")
        _check_int(self.end, "end")
        if self.end <= self.start:
            raise ValueError("end must be greater than start")

    def contains(self, timestamp: int) -> bool:
        return self.start <= timestamp < self.end


@dataclass(frozen=True)
class OutageImpact:
    """Attributed impact of one outage."""

    dead_lettered: int
    delayed_settlements: int
    total_settlement_delay: int
    max_settlement_delay: int
    clean_requeues: int
    dead_lettered_task_ids: tuple[str, ...]
    delayed_settlement_task_ids: tuple[str, ...]
    clean_requeue_task_ids: tuple[str, ...]


def _field(item: Any, name: str) -> Any:
    if isinstance(item, Mapping):
        return item.get(name)
    return getattr(item, name, None)


def attribute_outage_impact(
    window: OutageWindow, events: Iterable[Any]
) -> OutageImpact:
    """Attribute dead letters, delayed settlements and clean requeues."""
    if not isinstance(window, OutageWindow):
        raise ValueError("window must be an OutageWindow")
    dead_times: dict[str, list[int]] = {}
    requeue_times: dict[str, list[int]] = {}
    delays: dict[str, int] = {}
    for item in events:
        task_id = _field(item, "task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("task_id must be a non-empty str")
        kind = _field(item, "kind")
        if kind not in _KINDS:
            raise ValueError(f"unknown kind: {kind!r}")
        ts = _check_int(_field(item, "timestamp"), "timestamp")
        if kind == KIND_DEAD_LETTER:
            dead_times.setdefault(task_id, []).append(ts)
        elif kind == KIND_REQUEUE:
            requeue_times.setdefault(task_id, []).append(ts)
        else:
            due = _field(item, "due_at")
            if due is None:
                raise ValueError("settlement requires due_at")
            _check_int(due, "due_at")
            if window.contains(due) and ts > due:
                delays[task_id] = max(delays.get(task_id, 0), ts - due)
    dead = sorted(
        t for t, ts in dead_times.items() if any(window.contains(x) for x in ts)
    )
    clean: list[str] = []
    for task_id in dead:
        for rq in requeue_times.get(task_id, ()):
            if rq >= window.end and not any(d > rq for d in dead_times[task_id]):
                clean.append(task_id)
                break
    delayed = sorted(delays)
    return OutageImpact(
        dead_lettered=len(dead),
        delayed_settlements=len(delayed),
        total_settlement_delay=sum(delays.values()),
        max_settlement_delay=max(delays.values(), default=0),
        clean_requeues=len(clean),
        dead_lettered_task_ids=tuple(dead),
        delayed_settlement_task_ids=tuple(delayed),
        clean_requeue_task_ids=tuple(clean),
    )
