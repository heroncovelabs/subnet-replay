"""Multi-source UTC event-timeline merger for deterministic postmortems (pure stdlib).

Interleaves feeder, gateway, runner, and judge log records into one ordered
timeline per ``job_id``. Each log record is a mapping with:

* ``job_id`` -- non-empty string identifying the job;
* ``timestamp`` -- timezone-aware ISO-8601 string (``Z`` or an explicit offset)
  or an aware :class:`datetime.datetime`; it is normalised to UTC, and naive
  timestamps are rejected because their instant is ambiguous;
* ``event`` -- non-empty string naming what happened;
* any other keys, kept verbatim as event attributes.

Ordering is fully deterministic: events sort by UTC instant, then by the
pipeline order of their source (feeder, gateway, runner, judge), then by
their position in the source log. Input order across jobs and the iteration
order of the ``logs`` mapping never affect the result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping

__all__ = [
    "SOURCES",
    "TimelineEvent",
    "format_timeline",
    "merge_job_timelines",
    "parse_utc_timestamp",
]

SOURCES: tuple[str, ...] = ("feeder", "gateway", "runner", "judge")
_SOURCE_RANK = {source: rank for rank, source in enumerate(SOURCES)}
_RESERVED_FIELDS = ("job_id", "timestamp", "event")
_ONE_MS = timedelta(milliseconds=1)


@dataclass(frozen=True)
class TimelineEvent:
    """One log record placed on a job timeline."""

    job_id: str
    timestamp: datetime
    source: str
    sequence: int
    event: str
    attributes: dict[str, Any] = field(default_factory=dict)

    def sort_key(self) -> tuple[datetime, int, int]:
        return (self.timestamp, _SOURCE_RANK[self.source], self.sequence)


def parse_utc_timestamp(value: Any) -> datetime:
    """Return ``value`` as an aware UTC datetime.

    Raises :class:`TypeError` for values that are neither strings nor
    datetimes and :class:`ValueError` for unparseable or naive timestamps.
    """
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError(f"invalid ISO-8601 timestamp: {value!r}") from None
    else:
        raise TypeError(f"timestamp must be a string or datetime, got {type(value).__name__}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"timestamp must include a UTC offset: {value!r}")
    return parsed.astimezone(timezone.utc)


def _required_text(record: Mapping[str, Any], name: str, where: str) -> str:
    if name not in record:
        raise ValueError(f"{where}: missing required field {name!r}")
    value = record[name]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: field {name!r} must be a non-empty string")
    return value


def _to_event(source: str, sequence: int, record: Any) -> TimelineEvent:
    where = f"{source} record {sequence}"
    if not isinstance(record, Mapping):
        raise TypeError(f"{where}: expected a mapping, got {type(record).__name__}")
    job_id = _required_text(record, "job_id", where)
    event = _required_text(record, "event", where)
    if "timestamp" not in record:
        raise ValueError(f"{where}: missing required field 'timestamp'")
    try:
        timestamp = parse_utc_timestamp(record["timestamp"])
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"{where}: {exc}") from None
    attributes = {key: value for key, value in record.items() if key not in _RESERVED_FIELDS}
    return TimelineEvent(job_id, timestamp, source, sequence, event, attributes)


def merge_job_timelines(
    logs: Mapping[str, Iterable[Mapping[str, Any]]],
    *,
    job_ids: Iterable[str] | None = None,
) -> dict[str, list[TimelineEvent]]:
    """Merge per-source ``logs`` into one ordered timeline per job.

    ``logs`` maps a source name from :data:`SOURCES` to its records; sources
    may be omitted. When ``job_ids`` is given, only those jobs are returned
    (jobs with no events map to an empty list). The result is keyed by job id
    in sorted order.

    Raises :class:`TypeError` for a non-mapping ``logs`` or record and
    :class:`ValueError` for unknown sources or malformed records.
    """
    if not isinstance(logs, Mapping):
        raise TypeError(f"logs must be a mapping of source to records, got {type(logs).__name__}")
    unknown = sorted(str(source) for source in logs if source not in _SOURCE_RANK)
    if unknown:
        raise ValueError(f"unknown log sources {unknown}; expected a subset of {list(SOURCES)}")
    wanted: set[str] | None = None
    if job_ids is not None:
        if isinstance(job_ids, str):
            raise TypeError("job_ids must be an iterable of strings, not a single string")
        wanted = set(job_ids)
        if not all(isinstance(job, str) and job.strip() for job in wanted):
            raise ValueError("job_ids must contain only non-empty strings")

    timelines: dict[str, list[TimelineEvent]] = {job: [] for job in wanted or ()}
    for source in SOURCES:
        for sequence, record in enumerate(logs.get(source, ())):
            event = _to_event(source, sequence, record)
            if wanted is not None and event.job_id not in wanted:
                continue
            timelines.setdefault(event.job_id, []).append(event)
    return {job: sorted(timelines[job], key=TimelineEvent.sort_key) for job in sorted(timelines)}


def format_timeline(events: Iterable[TimelineEvent]) -> str:
    """Render ``events`` as plain-text postmortem lines.

    Each line shows the UTC instant with millisecond precision, the elapsed
    milliseconds since the first event, the source, and the event name,
    followed by attributes as sorted ``key=value`` pairs.
    """
    lines = []
    start: datetime | None = None
    for event in events:
        if start is None:
            start = event.timestamp
        elapsed_ms = (event.timestamp - start) // _ONE_MS
        stamp = event.timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        line = f"{stamp} +{elapsed_ms}ms [{event.source}] {event.job_id} {event.event}"
        if event.attributes:
            pairs = " ".join(f"{key}={event.attributes[key]!r}" for key in sorted(event.attributes))
            line = f"{line} {pairs}"
        lines.append(line)
    return "\n".join(lines)
