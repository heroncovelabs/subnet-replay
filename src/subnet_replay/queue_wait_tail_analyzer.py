"""Deterministic queue-wait tail latency analyzer (pure stdlib).

The analyzer measures how long pending tasks wait in the queue before a miner
lease is granted, summarises the tail of that wait distribution, and reports
*starvation periods*: spans of time during which at least one task had been
waiting past the SLA without receiving a lease.  It never reads the wall
clock and performs no I/O, so identical inputs always produce identical
output.

Tasks
-----
``tasks`` is any iterable of mappings (for example as loaded from JSONL) or
objects exposing the same attributes:

``task_id`` (required)
    Non-empty string, surrounding whitespace stripped; must be unique.
``enqueued_at`` (required)
    Finite, non-negative ``int``/``float`` (``bool`` rejected): the instant the
    task became pending.
``leased_at`` (optional)
    Finite, non-negative number not earlier than ``enqueued_at``: the instant a
    miner lease was granted.  Missing or ``None`` means the task is still
    pending at the evaluation instant.

All times share one unit, which is also the unit of ``sla`` and ``now``.

Wait and starvation
-------------------
The evaluation instant ``now`` defaults to the latest timestamp seen in the
input; an explicit ``now`` must not precede any timestamp.  A task's wait is
``leased_at - enqueued_at``, or ``now - enqueued_at`` while still pending
(a censored wait).  A task *breaches* the SLA when its wait is strictly
greater than ``sla``; a wait exactly equal to the SLA is compliant.

A breaching task starves over ``[enqueued_at + sla, leased_at or now]``.
Overlapping or touching starvation intervals are merged into one
:class:`StarvationPeriod`, ordered by start time.  A period is ``open`` when
one of its tasks is still pending at ``now``.

Percentiles use the nearest-rank method over all task waits.

Raises
------
:class:`TypeError` when ``tasks`` or a task has the wrong shape, and
:class:`ValueError` for a malformed field, a duplicate ``task_id``, a lease
before its enqueue, or an invalid ``sla``/``now``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "QueueWaitTailReport",
    "StarvationPeriod",
    "analyze_queue_wait_tail",
    "nearest_rank_percentile",
    "render_summary",
]

SIGNATURE = "The Ormas team"

_MISSING = object()


@dataclass(frozen=True)
class StarvationPeriod:
    """A merged span during which at least one task waited past the SLA."""

    start: float
    end: float
    task_ids: tuple[str, ...]
    peak_wait: float
    open: bool

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        """Return the period as a plain, JSON-friendly mapping."""
        return {
            "start": self.start,
            "end": self.end,
            "duration": self.duration,
            "task_ids": list(self.task_ids),
            "peak_wait": self.peak_wait,
            "open": self.open,
        }


@dataclass(frozen=True)
class QueueWaitTailReport:
    """Tail summary of queue waits plus the detected starvation periods.

    Percentile fields and ``max_wait`` are ``None`` when there are no tasks.
    """

    sla: float
    now: float | None
    task_count: int
    leased_count: int
    pending_count: int
    breach_count: int
    breach_ratio: float
    p50: float | None
    p90: float | None
    p99: float | None
    max_wait: float | None
    periods: tuple[StarvationPeriod, ...]

    @property
    def total_starved_time(self) -> float:
        return sum(period.duration for period in self.periods)

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a plain, JSON-friendly mapping."""
        return {
            "sla": self.sla,
            "now": self.now,
            "task_count": self.task_count,
            "leased_count": self.leased_count,
            "pending_count": self.pending_count,
            "breach_count": self.breach_count,
            "breach_ratio": self.breach_ratio,
            "p50": self.p50,
            "p90": self.p90,
            "p99": self.p99,
            "max_wait": self.max_wait,
            "total_starved_time": self.total_starved_time,
            "periods": [period.to_dict() for period in self.periods],
        }


@dataclass(frozen=True)
class _Task:
    task_id: str
    enqueued_at: float
    leased_at: float | None


def nearest_rank_percentile(values: Iterable[float], q: float) -> float:
    """Return the nearest-rank ``q``-th percentile (``0 < q <= 100``) of ``values``."""
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 < q <= 100:
        raise ValueError(f"percentile must be a number in (0, 100], got {q!r}")
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot take a percentile of no values")
    rank = math.ceil(q / 100 * len(ordered))
    return ordered[rank - 1]


def analyze_queue_wait_tail(
    tasks: Iterable[Any], sla: float, now: float | None = None
) -> QueueWaitTailReport:
    """Summarise queue-wait tail latency and detect starvation periods.

    See the module docstring for the task format and the definitions used.
    """
    sla = _number(sla, "sla")
    parsed = _parse_tasks(tasks)
    explicit_now = None if now is None else _number(now, "now")

    latest = max(
        (t for task in parsed for t in (task.enqueued_at, task.leased_at) if t is not None),
        default=None,
    )
    if explicit_now is not None and latest is not None and explicit_now < latest:
        raise ValueError(f"now ({explicit_now!r}) precedes the latest task timestamp ({latest!r})")
    eval_now = explicit_now if explicit_now is not None else latest

    if eval_now is None or not parsed:
        return QueueWaitTailReport(sla, eval_now, 0, 0, 0, 0, 0.0, None, None, None, None, ())

    waits: list[float] = []
    intervals: list[tuple[float, float, str, float, bool]] = []
    pending_count = 0
    for task in parsed:
        pending = task.leased_at is None
        pending_count += pending
        end = eval_now if task.leased_at is None else task.leased_at
        wait = end - task.enqueued_at
        waits.append(wait)
        if wait > sla:
            intervals.append((task.enqueued_at + sla, end, task.task_id, wait, pending))

    return QueueWaitTailReport(
        sla=sla,
        now=eval_now,
        task_count=len(parsed),
        leased_count=len(parsed) - pending_count,
        pending_count=pending_count,
        breach_count=len(intervals),
        breach_ratio=len(intervals) / len(parsed),
        p50=nearest_rank_percentile(waits, 50),
        p90=nearest_rank_percentile(waits, 90),
        p99=nearest_rank_percentile(waits, 99),
        max_wait=max(waits),
        periods=_merge(intervals),
    )


def render_summary(report: QueueWaitTailReport) -> str:
    """Render a short, deterministic plain-text summary signed by the team."""

    def fmt(value: float | None) -> str:
        return "n/a" if value is None else f"{value:g}"

    lines = [
        f"Queue-wait tail report (SLA {fmt(report.sla)})",
        f"tasks: {report.task_count} (leased {report.leased_count}, pending {report.pending_count})",
        f"p50 {fmt(report.p50)} | p90 {fmt(report.p90)} | p99 {fmt(report.p99)} | max {fmt(report.max_wait)}",
        f"SLA breaches: {report.breach_count} ({report.breach_ratio:.1%})",
        f"starvation periods: {len(report.periods)} (total {fmt(report.total_starved_time)})",
    ]
    for period in report.periods:
        state = "open" if period.open else "closed"
        lines.append(
            f"- [{fmt(period.start)}, {fmt(period.end)}] {state}, peak wait {fmt(period.peak_wait)}, "
            f"tasks: {', '.join(period.task_ids)}"
        )
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)


def _merge(intervals: list[tuple[float, float, str, float, bool]]) -> tuple[StarvationPeriod, ...]:
    periods: list[StarvationPeriod] = []
    for start, end, task_id, wait, pending in sorted(intervals):
        last = periods[-1] if periods else None
        if last is not None and start <= last.end:
            periods[-1] = StarvationPeriod(
                start=last.start,
                end=max(last.end, end),
                task_ids=tuple(sorted((*last.task_ids, task_id))),
                peak_wait=max(last.peak_wait, wait),
                open=last.open or pending,
            )
        else:
            periods.append(StarvationPeriod(start, end, (task_id,), wait, pending))
    return tuple(periods)


def _parse_tasks(tasks: Any) -> list[_Task]:
    if tasks is None or isinstance(tasks, (str, bytes, Mapping)):
        raise TypeError(f"tasks must be an iterable of mappings or objects, got {type(tasks).__name__}")
    try:
        iterator = iter(tasks)
    except TypeError:
        raise TypeError(f"tasks must be an iterable of mappings or objects, got {type(tasks).__name__}") from None

    parsed: list[_Task] = []
    seen: set[str] = set()
    for index, task in enumerate(iterator):
        label = f"task {index}"
        task_id = _task_id(_field(task, "task_id", label), label)
        if task_id in seen:
            raise ValueError(f"{label}: duplicate task_id {task_id!r}")
        seen.add(task_id)
        enqueued_at = _number(_field(task, "enqueued_at", label), f"{label}: enqueued_at")
        raw_lease = _field(task, "leased_at", label)
        leased_at = None
        if raw_lease is not _MISSING and raw_lease is not None:
            leased_at = _number(raw_lease, f"{label}: leased_at")
            if leased_at < enqueued_at:
                raise ValueError(f"{label}: leased_at precedes enqueued_at for task {task_id!r}")
        parsed.append(_Task(task_id, enqueued_at, leased_at))
    return parsed


def _field(task: Any, name: str, label: str) -> Any:
    if isinstance(task, Mapping):
        return task.get(name, _MISSING)
    if task is None or isinstance(task, (str, bytes, int, float, list, tuple, set, frozenset)):
        raise TypeError(f"{label} must be a mapping or object, got {type(task).__name__}")
    return getattr(task, name, _MISSING)


def _task_id(value: Any, label: str) -> str:
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field 'task_id'")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: task_id must be a non-empty string")
    return value.strip()


def _number(value: Any, label: str) -> float:
    if value is _MISSING:
        raise ValueError(f"{label} is required")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be finite and non-negative, got {value!r}")
    return number
