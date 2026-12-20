"""Deterministic queue-wait starvation detector over an injected event stream (pure stdlib).

The detector replays a *queue event stream* in input order and reports every
job whose queue-wait age is strictly greater than its credit threshold at the
evaluation instant.  It never reads the wall clock, never touches a queue or
scheduler, and performs no I/O, so identical inputs always produce identical
output.

Events
------
``events`` is any iterable of queue events.  Each event is a mapping (for
example as loaded from JSONL) or an object exposing the same attributes:

``job_id`` (required)
    Non-empty string naming the job, after stripping surrounding whitespace.
    Every event of a job shares the stripped identifier.
``event`` (required)
    Case-insensitive event kind, surrounding whitespace ignored.  The
    recognised kinds are:

    ``"enqueue"`` / ``"enqueued"`` / ``"enqueue_wait"``
        The job enters the queue.  Its ``timestamp`` is required.
    ``"start"`` / ``"started"`` / ``"claim"`` / ``"claimed"`` /
    ``"dequeue"``
        A worker claims the job.  Its ``timestamp`` is required and must not
        precede the job's enqueue time.
    ``"complete"`` / ``"completed"`` / ``"finish"`` / ``"finished"`` /
    ``"cancel"`` / ``"cancelled"`` / ``"expire"`` / ``"expired"``
        The job leaves the queue.  Its ``timestamp`` is required and must not
        precede the job's enqueue time.
    ``"heartbeat"`` / ``"tick"`` / ``"observe"`` / ``"observed"``
        An observation that the job is still waiting.  Its ``timestamp`` is
        required, must not precede the job's enqueue time, and advances the
        observed clock like every timestamped event.

``timestamp`` (required)
    The instant of the event, as finite, non-negative ``int`` or ``float``
    (``bool`` rejected) or a :class:`~datetime.datetime` (naive datetimes are
    taken as UTC).  Times may use any consistent unit: the same unit is used
    for ``credits`` and ``now``.
``credits`` (optional)
    Finite, non-negative number giving the job's credit threshold.  The first
    ``credits`` value seen for a job wins; a later event never changes it.
    When no event of a job supplies ``credits``, the default ``DEFAULT_CREDITS``
    is used.

Options
-------
``options`` is ``None`` or a mapping with any of these keys (unknown keys
raise :class:`ValueError`):

``credits``
    Finite, non-negative number, default :data:`DEFAULT_CREDITS`.  The credit
    threshold used for jobs whose events carry no ``credits`` field.
``now``
    The evaluation instant (finite, non-negative ``int``/``float`` or a
    :class:`~datetime.datetime`, naive datetimes taken as UTC).  When omitted,
    the latest timestamp observed among all events is used, so the result
    depends only on the stream and never on the wall clock.

State machine
-------------
Events are replayed in input order and grouped by job.  A job begins waiting
at its enqueue event.  Its waiting interval ends at its first claim, complete,
cancel or expire event.  A job whose interval has not ended before the
evaluation instant is still waiting there and has a wait age of
``now - enqueued_at``.

A job is *starved* when it is still waiting at the evaluation instant and its
wait age exceeds its credit threshold (``wait_age > credits``).  A wait age
exactly equal to the threshold is still within the credit and is not reported.
A job that was claimed or closed at or before the evaluation instant is never
reported, however long it waited.  A job enqueued after the evaluation instant
is not waiting yet and is not reported.

Records
-------
:func:`detectQueueWaitStarvation` returns a :class:`StarvationRecord` for each
starved job, ordered by descending ``wait_age`` (longest stalled first), then
ascending ``enqueued_at``, then ascending ``job_id``, and finally by the
0-based input position of the job's first enqueue event.  Each record states:

``job_id``
    The job's stripped identifier.
``wait_age``
    ``now - enqueued_at`` at the evaluation instant.
``credits``
    The job's credit threshold.
``enqueued_at``
    The job's enqueue instant.
``now``
    The evaluation instant used by the call.
``starvation_margin``
    ``wait_age - credits``: strictly positive for every reported record.
``rank``
    1-based rank in the returned ordering (1 = longest stalled).
``index``
    0-based position of the job's first enqueue event in the input stream.

Raises
------
:class:`TypeError` when ``events`` or ``options`` has the wrong shape, and
:class:`ValueError` for a malformed event or option value.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "DEFAULT_CREDITS",
    "EVENT_KINDS",
    "StarvationRecord",
    "detectQueueWaitStarvation",
]

#: Credit threshold applied to jobs whose events carry no ``credits`` field.
DEFAULT_CREDITS = 0.0

ENQUEUE = "enqueue"
CLAIM = "claim"
CLOSE = "close"
OBSERVE = "observe"
EVENT_KINDS = (ENQUEUE, CLAIM, CLOSE, OBSERVE)

_ENQUEUE_KINDS = frozenset({"enqueue", "enqueued", "enqueue_wait", "enqueue-wait", "arrive", "arrival"})
_CLAIM_KINDS = frozenset({"start", "started", "claim", "claimed", "dequeue", "dequeued", "take", "taken"})
_CLOSE_KINDS = frozenset(
    {
        "complete",
        "completed",
        "finish",
        "finished",
        "cancel",
        "cancelled",
        "canceled",
        "expire",
        "expired",
        "done",
        "drop",
        "dropped",
        "timeout",
        "timed_out",
    }
)
_OBSERVE_KINDS = frozenset({"heartbeat", "tick", "observe", "observed", "check", "checked", "ping"})
_KIND_ALIASES = {
    **{kind: ENQUEUE for kind in _ENQUEUE_KINDS},
    **{kind: CLAIM for kind in _CLAIM_KINDS},
    **{kind: CLOSE for kind in _CLOSE_KINDS},
    **{kind: OBSERVE for kind in _OBSERVE_KINDS},
}

_OPTION_KEYS = frozenset({"credits", "now"})
_MISSING = object()


@dataclass(frozen=True)
class StarvationRecord:
    """One job whose wait age exceeded its credit threshold while waiting.

    ``wait_age`` and ``starvation_margin`` are ``now - enqueued_at`` and
    ``wait_age - credits`` respectively; the margin is strictly positive.
    ``rank`` is 1-based in the returned ordering (1 = longest waiting) and
    ``index`` is the 0-based position of the job's first enqueue event in the
    input stream.
    """

    job_id: str
    wait_age: float
    credits: float
    enqueued_at: float
    now: float
    starvation_margin: float
    rank: int
    index: int

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain mapping (friendly to JSON export)."""
        return {
            "job_id": self.job_id,
            "wait_age": self.wait_age,
            "credits": self.credits,
            "enqueued_at": self.enqueued_at,
            "now": self.now,
            "starvation_margin": self.starvation_margin,
            "rank": self.rank,
            "index": self.index,
        }


class _Job:
    """Mutable per-job replay state (internal, never exposed)."""

    __slots__ = ("job_id", "enqueued_at", "credits", "index", "closed_at")

    def __init__(self, job_id: str, enqueued_at: float, index: int) -> None:
        self.job_id = job_id
        self.enqueued_at = enqueued_at
        self.credits: float | None = None
        self.index = index
        self.closed_at: float | None = None


def detectQueueWaitStarvation(
    events: Iterable[Any], options: Mapping[str, Any] | None = None
) -> list[StarvationRecord]:
    """Find jobs whose queue-wait age exceeds their credit threshold.

    See the module docstring for the event format, option keys, state machine
    and the deterministic ordering of the returned list.
    """
    default_credits, explicit_now = _parse_options(options)
    iterator = _event_iterator(events)

    jobs: dict[str, _Job] = {}
    enqueued: list[_Job] = []
    latest_time: float | None = None

    for index, event in enumerate(iterator):
        label = f"event {index}"
        job_id = _job_id(_field(event, "job_id", label), label)
        kind = _kind(_field(event, "event", label), label)
        timestamp = _timestamp(_field(event, "timestamp", label), f"{label}: timestamp")
        latest_time = timestamp if latest_time is None or timestamp > latest_time else latest_time

        raw_credits = _field(event, "credits", label, required=False)
        credits = None if raw_credits is _MISSING else _credits(raw_credits, f"{label}: credits")

        job = jobs.get(job_id)
        if kind == ENQUEUE:
            if job is not None:
                raise ValueError(f"{label}: duplicate enqueue for job {job_id!r}")
            job = _Job(job_id, timestamp, index)
            jobs[job_id] = job
            enqueued.append(job)
        elif job is None:
            raise ValueError(f"{label}: {kind} event for job {job_id!r} without prior enqueue")
        elif job.closed_at is not None:
            raise ValueError(f"{label}: {kind} event for job {job_id!r} after it left the queue")
        elif timestamp < job.enqueued_at:
            raise ValueError(f"{label}: {kind} timestamp precedes enqueue for job {job_id!r}")

        if kind in (CLAIM, CLOSE):
            job.closed_at = timestamp
        if credits is not None and job.credits is None:
            job.credits = credits

    now = explicit_now if explicit_now is not None else latest_time
    if now is None:
        return []

    starved: list[tuple[str, float, float, float, int]] = []
    for job in enqueued:
        if job.enqueued_at > now:
            continue
        if job.closed_at is not None and job.closed_at <= now:
            continue
        wait_age = now - job.enqueued_at
        threshold = default_credits if job.credits is None else job.credits
        if wait_age > threshold:
            starved.append((job.job_id, wait_age, job.enqueued_at, threshold, job.index))

    # Longest wait first; earlier enqueue first; then job id; then input order.
    starved.sort(key=lambda item: (-item[1], item[2], item[0], item[4]))
    return [
        StarvationRecord(
            job_id=job_id,
            wait_age=wait_age,
            credits=threshold,
            enqueued_at=enqueued_at,
            now=now,
            starvation_margin=wait_age - threshold,
            rank=rank,
            index=index,
        )
        for rank, (job_id, wait_age, enqueued_at, threshold, index) in enumerate(starved, start=1)
    ]


def _parse_options(options: Any) -> tuple[float, float | None]:
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError(f"options must be a mapping or None, got {type(options).__name__}")
    unknown = sorted(str(key) for key in options if key not in _OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown option(s): {', '.join(unknown)}")

    credits = _credits(options.get("credits", DEFAULT_CREDITS), "options: credits")
    raw_now = options.get("now")
    now = None if raw_now is None else _timestamp(raw_now, "options: now")
    return credits, now


def _event_iterator(events: Any) -> Iterator[Any]:
    if events is None or isinstance(events, (str, bytes, Mapping)):
        raise TypeError(f"events must be an iterable of mappings or objects, got {type(events).__name__}")
    try:
        return iter(events)
    except TypeError:
        raise TypeError(
            f"events must be an iterable of mappings or objects, got {type(events).__name__}"
        ) from None


def _field(event: Any, name: str, label: str, *, required: bool = True) -> Any:
    if isinstance(event, Mapping):
        value = event.get(name, _MISSING)
    elif event is None or isinstance(event, (str, bytes, int, float, bool, list, tuple, set, frozenset)):
        raise TypeError(f"{label} must be a mapping or object, got {type(event).__name__}")
    else:
        value = getattr(event, name, _MISSING)
    if value is _MISSING or value is None:
        if not required:
            return _MISSING
        raise ValueError(f"{label}: missing required field {name!r}")
    return value


def _job_id(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label}: job_id must be a non-empty string, got {type(value).__name__}")
    job_id = value.strip()
    if not job_id:
        raise ValueError(f"{label}: job_id must be a non-empty string")
    return job_id


def _kind(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label}: event must be a string, got {type(value).__name__}")
    kind = _KIND_ALIASES.get(value.strip().lower())
    if kind is None:
        raise ValueError(f"{label}: unknown event kind {value!r}")
    return kind


def _timestamp(value: Any, label: str) -> float:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        value = value.timestamp()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number or datetime, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be finite and non-negative, got {value!r}")
    return number + 0.0


def _credits(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be finite and non-negative, got {value!r}")
    return number + 0.0
