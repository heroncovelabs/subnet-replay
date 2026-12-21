"""Cross-row write-skew check of org concurrency limits (pure Python standard library).

Several workers admit jobs in parallel.  Each worker produces a *history*: the
ordered job events it committed.  Every admission reads the org's active job
rows and inserts a new one, so two workers that both see ``max_concurrent_jobs
- 1`` active rows can each commit a start and push the org over its limit --
a write skew across rows that no single history shows on its own.

``check_write_skew(histories, limits)`` merges the histories by their global
commit ``seq``, replays them and reports every start that leaves an org with
more active jobs than its ``max_concurrent_jobs``.

``histories``
    Mapping of history id (non-empty ``str``) to an iterable of events.
``limits``
    Mapping of org id (non-empty ``str``) to ``max_concurrent_jobs``
    (non-negative ``int``; ``bool`` rejected).

Each event is a mapping or an object exposing the same attributes:

``seq``
    Global commit order (non-negative ``int``; ``bool`` rejected), unique
    across all histories and strictly increasing within each history.
``org_id``
    Non-empty ``str`` present in ``limits``.
``job_id``
    Non-empty ``str``; a job may be active at most once at a time.
``op``
    ``"start"`` to activate the job or ``"finish"`` to release it.

A violation's ``kind`` is ``"write_skew"`` when the org's active jobs at that
point were started by more than one history, and ``"overrun"`` when a single
history exceeded the limit by itself.  Violations are sorted by ``seq``, so the
report depends only on the set of events, never on input order.

Malformed input raises :class:`TypeError` (wrong container or event type) or
:class:`ValueError` (bad field value, repeated ``seq``, unknown org, starting an
active job or finishing an inactive one).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "WriteSkewReport",
    "WriteSkewViolation",
    "check_write_skew",
]

_OPS = ("start", "finish")
_MISSING = object()


@dataclass(frozen=True)
class WriteSkewViolation:
    """One start event that left ``org_id`` above its concurrency limit."""

    kind: str
    seq: int
    history_id: str
    org_id: str
    job_id: str
    active_count: int
    max_concurrent_jobs: int
    histories: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """The violation as a plain dict with a fixed key order."""
        return {
            "kind": self.kind,
            "seq": self.seq,
            "history_id": self.history_id,
            "org_id": self.org_id,
            "job_id": self.job_id,
            "active_count": self.active_count,
            "max_concurrent_jobs": self.max_concurrent_jobs,
            "histories": list(self.histories),
        }


@dataclass(frozen=True)
class WriteSkewReport:
    """Violations in ``seq`` order and the peak active count per org."""

    violations: tuple[WriteSkewViolation, ...]
    peak_active: tuple[tuple[str, int], ...]

    @property
    def ok(self) -> bool:
        """``True`` when no org ever exceeded its limit."""
        return not self.violations

    def to_dict(self) -> dict[str, Any]:
        """The report as a plain dict with a fixed key order."""
        return {
            "ok": self.ok,
            "violations": [violation.to_dict() for violation in self.violations],
            "peak_active": dict(self.peak_active),
        }


@dataclass(frozen=True)
class _Event:
    seq: int
    history_id: str
    org_id: str
    job_id: str
    op: str


def check_write_skew(
    histories: Mapping[str, Iterable[Any]],
    limits: Mapping[str, int],
) -> WriteSkewReport:
    """Replay ``histories`` in ``seq`` order and report concurrency-limit violations."""
    checked_limits = _parse_limits(limits)
    events = _parse_histories(histories, checked_limits)

    # org -> job -> id of the history that started it
    active: dict[str, dict[str, str]] = {org_id: {} for org_id in checked_limits}
    peak = dict.fromkeys(checked_limits, 0)
    violations = []
    for event in events:
        jobs = active[event.org_id]
        if event.op == "finish":
            if event.job_id not in jobs:
                raise ValueError(f"seq {event.seq}: finish of inactive job {event.job_id!r}")
            del jobs[event.job_id]
            continue
        if event.job_id in jobs:
            raise ValueError(f"seq {event.seq}: start of already active job {event.job_id!r}")
        jobs[event.job_id] = event.history_id
        peak[event.org_id] = max(peak[event.org_id], len(jobs))
        limit = checked_limits[event.org_id]
        if len(jobs) > limit:
            contributors = tuple(sorted(set(jobs.values())))
            violations.append(
                WriteSkewViolation(
                    kind="write_skew" if len(contributors) > 1 else "overrun",
                    seq=event.seq,
                    history_id=event.history_id,
                    org_id=event.org_id,
                    job_id=event.job_id,
                    active_count=len(jobs),
                    max_concurrent_jobs=limit,
                    histories=contributors,
                )
            )
    return WriteSkewReport(violations=tuple(violations), peak_active=tuple(sorted(peak.items())))


def _parse_limits(limits: Any) -> dict[str, int]:
    if not isinstance(limits, Mapping):
        raise TypeError(f"limits must be a mapping, got {type(limits).__name__}")
    checked = {}
    for org_id, limit in limits.items():
        if not isinstance(org_id, str) or not org_id:
            raise ValueError(f"org id must be a non-empty str, got {org_id!r}")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(
                f"org {org_id!r}: max_concurrent_jobs must be a non-negative int, got {limit!r}"
            )
        checked[org_id] = limit
    return checked


def _parse_histories(histories: Any, limits: Mapping[str, int]) -> list[_Event]:
    if not isinstance(histories, Mapping):
        raise TypeError(f"histories must be a mapping, got {type(histories).__name__}")
    events = []
    for history_id, history in histories.items():
        if not isinstance(history_id, str) or not history_id:
            raise ValueError(f"history id must be a non-empty str, got {history_id!r}")
        if history is None or isinstance(history, (str, bytes, Mapping)):
            raise TypeError(
                f"history {history_id!r} must be an iterable of events, got {type(history).__name__}"
            )
        try:
            iterator = iter(history)
        except TypeError:
            raise TypeError(
                f"history {history_id!r} must be an iterable of events, got {type(history).__name__}"
            ) from None
        previous_seq = -1
        for index, raw in enumerate(iterator):
            event = _parse_event(raw, history_id, index, limits)
            if event.seq <= previous_seq:
                raise ValueError(
                    f"history {history_id!r} event {index}: seq must increase, "
                    f"got {event.seq} after {previous_seq}"
                )
            previous_seq = event.seq
            events.append(event)

    events.sort(key=lambda event: event.seq)
    for previous, current in zip(events, events[1:]):
        if previous.seq == current.seq:
            raise ValueError(f"duplicate seq {current.seq}")
    return events


def _parse_event(raw: Any, history_id: str, index: int, limits: Mapping[str, int]) -> _Event:
    label = f"history {history_id!r} event {index}"
    seq = _field(raw, "seq", label)
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError(f"{label}: seq must be a non-negative int, got {seq!r}")
    org_id = _field(raw, "org_id", label)
    if not isinstance(org_id, str) or not org_id:
        raise ValueError(f"{label}: org_id must be a non-empty str, got {org_id!r}")
    if org_id not in limits:
        raise ValueError(f"{label}: no max_concurrent_jobs limit for org {org_id!r}")
    job_id = _field(raw, "job_id", label)
    if not isinstance(job_id, str) or not job_id:
        raise ValueError(f"{label}: job_id must be a non-empty str, got {job_id!r}")
    op = _field(raw, "op", label)
    if op not in _OPS:
        raise ValueError(f"{label}: op must be one of {_OPS}, got {op!r}")
    return _Event(seq=seq, history_id=history_id, org_id=org_id, job_id=job_id, op=op)


def _field(raw: Any, name: str, label: str) -> Any:
    if isinstance(raw, Mapping):
        value = raw.get(name, _MISSING)
    elif raw is None or isinstance(raw, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(raw).__name__}")
    else:
        value = getattr(raw, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value
