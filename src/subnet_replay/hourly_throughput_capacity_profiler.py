"""Profile accepted-outcome throughput per UTC hour of day (pure Python stdlib).

Each job is a mapping or an object exposing the same attributes:

``completed_at``
    Unix epoch seconds (finite, non-negative ``int``/``float``; ``bool``
    rejected) or a :class:`~datetime.datetime` (naive datetimes are taken as
    UTC) at which the job completed.  A missing or ``None`` value marks a job
    that has not completed: it is skipped and never affects the profile.
``outcome``
    Required for a completed job: a string such as ``"accepted"`` or
    ``"rejected"``.  It is compared case-insensitively, ignoring surrounding
    whitespace, against the ``accepted_outcomes`` option.

Any other keys are ignored and never reach the result or error messages.

The **observation window** is every whole UTC hour from the hour of the
earliest completed job to the hour of the latest one, inclusive.  Each hour in
the window is one sample for its hour of day (``0``-``23``) and its rate is the
number of accepted outcomes completed in it (accepted outcomes per hour); hours
of the window without any accepted job count as a rate of ``0``.  Percentiles
are nearest-rank (the value at 1-based rank ``ceil(p / 100 * n)`` of the
sorted rates), so every reported rate is an observed one.

``profileHourlyThroughput(jobs, options)`` returns a tuple of
:class:`ThroughputProfileRecord`, one per hour of day that the window covers,
in ascending hour order (empty when no job completed).  The *peak hours* are
the ``peak_hours`` hours with the highest throughput, ranked by p95 rate, then
p50 rate, then accepted total (all descending) and finally by hour; hours
without any accepted outcome are never peaks.  The result depends only on the
set of jobs, never on their order.

``options`` is ``None`` or a mapping with any of these keys (unknown keys raise
:class:`ValueError`):

``peak_hours``
    Non-bool ``int >= 0``, default :data:`DEFAULT_PEAK_HOURS`: how many peak
    hours to flag.
``accepted_outcomes``
    Non-empty iterable of non-empty strings, default :data:`ACCEPTED_OUTCOMES`:
    the outcomes that count as accepted.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

__all__ = [
    "ACCEPTED_OUTCOMES",
    "DEFAULT_PEAK_HOURS",
    "ThroughputProfileRecord",
    "profileHourlyThroughput",
]

#: Outcomes counted as accepted unless the ``accepted_outcomes`` option is given.
ACCEPTED_OUTCOMES = ("accepted",)

#: Number of peak hours flagged unless the ``peak_hours`` option is given.
DEFAULT_PEAK_HOURS = 3

SECONDS_PER_HOUR = 3600
HOURS_PER_DAY = 24

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ONE_HOUR = timedelta(hours=1)
_OPTION_KEYS = frozenset({"peak_hours", "accepted_outcomes"})
_MISSING = object()


@dataclass(frozen=True)
class ThroughputProfileRecord:
    """Accepted-outcome throughput of one UTC hour of day.

    Rates are accepted outcomes per hour over the ``sample_count`` hours of
    the observation window that fall on ``hour``.  ``peak_rank`` is the
    1-based rank among the peak hours, or ``None`` when the hour is no peak.
    """

    hour: int
    sample_count: int
    completed_total: int
    accepted_total: int
    p50_rate: float
    p95_rate: float
    max_rate: float
    peak_rank: int | None

    @property
    def is_peak(self) -> bool:
        """``True`` when the hour is one of the flagged peak hours."""
        return self.peak_rank is not None

    @property
    def mean_rate(self) -> float:
        """Accepted outcomes per sampled hour."""
        return self.accepted_total / self.sample_count

    def to_dict(self) -> dict[str, Any]:
        """The record as a plain dict with a fixed key order."""
        return {
            "hour": self.hour,
            "sample_count": self.sample_count,
            "completed_total": self.completed_total,
            "accepted_total": self.accepted_total,
            "p50_rate": self.p50_rate,
            "p95_rate": self.p95_rate,
            "max_rate": self.max_rate,
            "peak_rank": self.peak_rank,
        }


def profileHourlyThroughput(
    jobs: Iterable[Any], options: Mapping[str, Any] | None = None
) -> tuple[ThroughputProfileRecord, ...]:
    """Profile accepted throughput per UTC hour of day over ``jobs``.

    See the module docstring for the job format, the options and how rates
    and peak hours are derived.  Raises :class:`TypeError` when ``jobs`` is
    not an iterable of mappings or objects or ``options`` is not a mapping,
    and :class:`ValueError` for malformed jobs or invalid options.
    """
    peak_hours, accepted_outcomes = _options(options)
    if jobs is None or isinstance(jobs, (str, bytes, Mapping)):
        raise TypeError(f"jobs must be an iterable of mappings or objects, got {type(jobs).__name__}")
    try:
        iterator = iter(jobs)
    except TypeError:
        raise TypeError(
            f"jobs must be an iterable of mappings or objects, got {type(jobs).__name__}"
        ) from None

    completed: dict[int, int] = {}
    accepted: dict[int, int] = {}
    for index, job in enumerate(iterator):
        parsed = _parse_job(job, index, accepted_outcomes)
        if parsed is None:
            continue
        bucket, is_accepted = parsed
        completed[bucket] = completed.get(bucket, 0) + 1
        if is_accepted:
            accepted[bucket] = accepted.get(bucket, 0) + 1
    if not completed:
        return ()

    rates: dict[int, list[int]] = {}
    completed_totals: dict[int, int] = {}
    for bucket in range(min(completed), max(completed) + 1):
        hour = bucket % HOURS_PER_DAY
        rates.setdefault(hour, []).append(accepted.get(bucket, 0))
        completed_totals[hour] = completed_totals.get(hour, 0) + completed.get(bucket, 0)

    stats = {}
    for hour, samples in rates.items():
        samples.sort()
        stats[hour] = (float(_nearest_rank(samples, 50)), float(_nearest_rank(samples, 95)), sum(samples))
    candidates = sorted(
        (hour for hour, (_, _, total) in stats.items() if total > 0),
        key=lambda hour: (-stats[hour][1], -stats[hour][0], -stats[hour][2], hour),
    )
    ranks = {hour: rank for rank, hour in enumerate(candidates[:peak_hours], start=1)}

    return tuple(
        ThroughputProfileRecord(
            hour=hour,
            sample_count=len(rates[hour]),
            completed_total=completed_totals[hour],
            accepted_total=stats[hour][2],
            p50_rate=stats[hour][0],
            p95_rate=stats[hour][1],
            max_rate=float(rates[hour][-1]),
            peak_rank=ranks.get(hour),
        )
        for hour in sorted(rates)
    )


def _nearest_rank(ordered: list[int], percentile: int) -> int:
    # Integer arithmetic gives the exact 1-based rank ceil(percentile / 100 * n).
    rank = -(-percentile * len(ordered) // 100)
    return ordered[rank - 1]


def _options(options: Any) -> tuple[int, frozenset[str]]:
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise TypeError(f"options must be a mapping or None, got {type(options).__name__}")
    unknown = sorted(str(key) for key in options if key not in _OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown options: {', '.join(unknown)}")

    peak_hours = options.get("peak_hours", DEFAULT_PEAK_HOURS)
    if isinstance(peak_hours, bool) or not isinstance(peak_hours, int):
        raise TypeError(f"peak_hours must be an int, got {type(peak_hours).__name__}")
    if peak_hours < 0:
        raise ValueError(f"peak_hours must be >= 0, got {peak_hours!r}")

    outcomes = options.get("accepted_outcomes", ACCEPTED_OUTCOMES)
    if outcomes is None or isinstance(outcomes, (str, bytes, Mapping)) or not isinstance(outcomes, Iterable):
        raise TypeError(
            f"accepted_outcomes must be an iterable of strings, got {type(outcomes).__name__}"
        )
    normalised = set()
    for outcome in outcomes:
        if not isinstance(outcome, str) or not outcome.strip():
            raise ValueError("accepted_outcomes must contain only non-empty strings")
        normalised.add(_normalise(outcome))
    if not normalised:
        raise ValueError("accepted_outcomes must not be empty")
    return peak_hours, frozenset(normalised)


def _parse_job(job: Any, index: int, accepted_outcomes: frozenset[str]) -> tuple[int, bool] | None:
    """Return ``(utc_hour_bucket, accepted)`` for a completed job, else ``None``."""
    label = f"job {index}"
    completed_at = _field(job, "completed_at", label)
    if completed_at is _MISSING or completed_at is None:
        return None
    bucket = _hour_bucket(completed_at, label)
    outcome = _field(job, "outcome", label)
    if outcome is _MISSING or outcome is None:
        raise ValueError(f"{label}: completed job is missing 'outcome'")
    if not isinstance(outcome, str):
        raise ValueError(f"{label}: outcome must be a string, got {type(outcome).__name__}")
    return bucket, _normalise(outcome) in accepted_outcomes


def _field(job: Any, name: str, label: str) -> Any:
    if isinstance(job, Mapping):
        return job.get(name, _MISSING)
    if job is None or isinstance(job, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(job).__name__}")
    return getattr(job, name, _MISSING)


def _hour_bucket(value: Any, label: str) -> int:
    """Whole UTC hours since the epoch for a completion timestamp."""
    if isinstance(value, datetime):
        moment = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        if moment < _EPOCH:
            raise ValueError(f"{label}: completed_at must not precede the epoch")
        return (moment - _EPOCH) // _ONE_HOUR
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{label}: completed_at must be epoch seconds or a datetime, got {type(value).__name__}"
        )
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{label}: completed_at must be finite and non-negative, got {value!r}")
    return int(value // SECONDS_PER_HOUR)


def _normalise(outcome: str) -> str:
    return outcome.strip().casefold()
