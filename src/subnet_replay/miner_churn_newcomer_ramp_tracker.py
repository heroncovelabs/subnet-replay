"""Miner churn and newcomer ramp tracking across weekly cohorts.

Pure Python standard library.  Each snapshot describes one miner in one week
and is a mapping or an object exposing the same attributes:

``miner``
    Non-empty string identifying the miner.
``week``
    An ISO week string (``"2026-W05"``), or a :class:`~datetime.date` /
    :class:`~datetime.datetime` falling in that week.  Aware datetimes are
    converted to UTC; naive ones are taken as UTC.
``active``
    Optional boolean, default ``True``.  Whether the miner took part that week.
``accepted_units``
    Optional non-negative ``int``, default ``0``.  Work accepted that week.  An
    inactive snapshot must not carry accepted units.

A miner may have only one snapshot per week.  Unrecognised extra keys are
ignored and never reach the result or error messages.

Timeline
    Every calendar week from the earliest to the latest snapshot (at most
    :data:`MAX_WEEK_SPAN` weeks).  A miner with no snapshot in a week is
    inactive in it, including weeks for which no snapshot exists at all.

Cohorts
    A miner joins the cohort of its first *active* week; miners never active
    belong to no cohort.  The cohort of the first timeline week is flagged
    ``baseline``: its members may be long-standing miners rather than
    newcomers, because nothing earlier was observed.

Weekly churn
    Compared with the preceding week: ``retained`` miners are active in both,
    ``churned`` ones only in the preceding week.  Active miners absent the
    preceding week are either ``new`` (first active week) or ``returning``.
    ``retention_rate`` and ``churn_rate`` are fractions of the preceding week's
    active miners, ``None`` when there were none.

Ramp
    ``age`` counts weeks since the cohort week (``0`` is the joining week).  A
    miner has ramped once it has an active week with ``accepted_units > 0``;
    ``median_weeks_to_first_accepted`` is the nearest-rank median age of that
    first week over ramped members, ``None`` when none ramped.

Results depend only on the set of snapshots, never on their order.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any

__all__ = [
    "MAX_WEEK_SPAN",
    "CohortAge",
    "CohortReport",
    "MinerChurnReport",
    "WeeklyChurn",
    "trackMinerChurnAndRamp",
]

#: Longest timeline, in weeks, between the earliest and latest snapshot.
MAX_WEEK_SPAN = 520

_ISO_WEEK = re.compile(r"([0-9]{4})-W([0-9]{2})")
_MISSING = object()


@dataclass(frozen=True)
class WeeklyChurn:
    """Population movement in one timeline week."""

    week: str
    active_count: int
    new_count: int
    returning_count: int
    retained_count: int
    churned_count: int
    retention_rate: float | None
    churn_rate: float | None
    accepted_units: int
    newcomer_accepted_units: int


@dataclass(frozen=True)
class CohortAge:
    """One cohort, ``age`` weeks after it joined.

    ``retention_rate`` and ``mean_accepted_units`` are both taken over the
    whole cohort, so members that left count as zero.  ``ramped_count`` is
    cumulative: members that had accepted work at or before this age.
    """

    age: int
    week: str
    active_count: int
    retention_rate: float
    accepted_units: int
    mean_accepted_units: float
    ramped_count: int
    ramp_rate: float


@dataclass(frozen=True)
class CohortReport:
    """Retention and ramp of the miners first active in ``week``."""

    week: str
    baseline: bool
    miners: tuple[str, ...]
    ages: tuple[CohortAge, ...]
    median_weeks_to_first_accepted: int | None

    @property
    def size(self) -> int:
        """Number of miners in the cohort."""
        return len(self.miners)


@dataclass(frozen=True)
class MinerChurnReport:
    """Deterministic report returned by :func:`trackMinerChurnAndRamp`.

    ``weeks`` and ``cohorts`` are in chronological order.  ``miner_count``
    counts miners that were active at least once.
    """

    weeks: tuple[WeeklyChurn, ...]
    cohorts: tuple[CohortReport, ...]
    miner_count: int


def trackMinerChurnAndRamp(snapshots: Iterable[Any]) -> MinerChurnReport:
    """Report weekly churn and per-cohort retention and ramp.

    An empty iterable yields an empty report.  Raises :class:`TypeError` when
    ``snapshots`` is not an iterable of mappings or objects, and
    :class:`ValueError` for a malformed or duplicate snapshot or a timeline
    longer than :data:`MAX_WEEK_SPAN` weeks.
    """
    if isinstance(snapshots, (str, bytes, Mapping)) or not isinstance(snapshots, Iterable):
        raise TypeError(
            f"snapshots must be an iterable of mappings or objects, got {type(snapshots).__name__}"
        )

    # Weeks are numbered consecutively, so adjacent weeks differ by one.
    seen: set[tuple[str, int]] = set()
    observed: set[int] = set()
    active: dict[int, dict[str, int]] = {}
    for index, snapshot in enumerate(snapshots):
        miner, week, is_active, units = _parse(snapshot, index)
        if (miner, week) in seen:
            raise ValueError(f"snapshot {index}: duplicate snapshot for miner {miner!r} in {_label(week)}")
        seen.add((miner, week))
        observed.add(week)
        if is_active:
            active.setdefault(week, {})[miner] = units

    if not observed:
        return MinerChurnReport(weeks=(), cohorts=(), miner_count=0)

    first, last = min(observed), max(observed)
    if last - first + 1 > MAX_WEEK_SPAN:
        raise ValueError(f"snapshots span more than {MAX_WEEK_SPAN} weeks")

    known: set[str] = set()
    previous: set[str] = set()
    weeks: list[WeeklyChurn] = []
    joined: dict[int, tuple[str, ...]] = {}
    for week in range(first, last + 1):
        units_by_miner = active.get(week, {})
        current = set(units_by_miner)
        new = current - known
        retained = current & previous
        churned = previous - current
        weeks.append(
            WeeklyChurn(
                week=_label(week),
                active_count=len(current),
                new_count=len(new),
                returning_count=len(current - previous - new),
                retained_count=len(retained),
                churned_count=len(churned),
                retention_rate=len(retained) / len(previous) if previous else None,
                churn_rate=len(churned) / len(previous) if previous else None,
                accepted_units=sum(units_by_miner.values()),
                newcomer_accepted_units=sum(units_by_miner[miner] for miner in new),
            )
        )
        if new:
            joined[week] = tuple(sorted(new))
        known |= new
        previous = current

    cohorts = tuple(
        _cohort(week, members, week == first, last, active) for week, members in joined.items()
    )
    return MinerChurnReport(weeks=tuple(weeks), cohorts=cohorts, miner_count=len(known))


def _cohort(
    start: int,
    members: tuple[str, ...],
    baseline: bool,
    last: int,
    active: dict[int, dict[str, int]],
) -> CohortReport:
    size = len(members)
    first_accepted: dict[str, int] = {}
    ages: list[CohortAge] = []
    for age, week in enumerate(range(start, last + 1)):
        units_by_miner = active.get(week, {})
        present = [miner for miner in members if miner in units_by_miner]
        for miner in present:
            if units_by_miner[miner] > 0:
                first_accepted.setdefault(miner, age)
        units = sum(units_by_miner[miner] for miner in present)
        ages.append(
            CohortAge(
                age=age,
                week=_label(week),
                active_count=len(present),
                retention_rate=len(present) / size,
                accepted_units=units,
                mean_accepted_units=units / size,
                ramped_count=len(first_accepted),
                ramp_rate=len(first_accepted) / size,
            )
        )
    delays = sorted(first_accepted.values())
    return CohortReport(
        week=_label(start),
        baseline=baseline,
        miners=members,
        ages=tuple(ages),
        median_weeks_to_first_accepted=delays[(len(delays) - 1) // 2] if delays else None,
    )


def _parse(snapshot: Any, index: int) -> tuple[str, int, bool, int]:
    if snapshot is None or isinstance(snapshot, (str, bytes, int, float, list, tuple)):
        raise TypeError(
            f"snapshot {index} must be a mapping or object, got {type(snapshot).__name__}"
        )
    miner = _field(snapshot, "miner")
    if not isinstance(miner, str) or not miner.strip():
        raise ValueError(f"snapshot {index}: miner must be a non-empty string")
    week = _week(_field(snapshot, "week"), index)
    is_active = _field(snapshot, "active", True)
    if not isinstance(is_active, bool):
        raise ValueError(f"snapshot {index}: active must be a bool")
    units = _field(snapshot, "accepted_units", 0)
    if isinstance(units, bool) or not isinstance(units, int) or units < 0:
        raise ValueError(f"snapshot {index}: accepted_units must be a non-negative int")
    if units and not is_active:
        raise ValueError(f"snapshot {index}: an inactive snapshot cannot have accepted_units")
    return miner, week, is_active, units


def _field(snapshot: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(snapshot, Mapping):
        return snapshot.get(name, default)
    return getattr(snapshot, name, default)


def _week(value: Any, index: int) -> int:
    """Return the consecutive week number of a ``week`` field."""
    try:
        if isinstance(value, datetime):
            if value.utcoffset() is not None:
                value = value.astimezone(timezone.utc)
            day = value.date()
        elif isinstance(value, date):
            day = value
        else:
            match = _ISO_WEEK.fullmatch(value) if isinstance(value, str) else None
            if match is None:
                raise ValueError
            day = date.fromisocalendar(int(match[1]), int(match[2]), 1)
    except (ValueError, OverflowError):
        raise ValueError(
            f"snapshot {index}: week must be an ISO week such as '2026-W05', a date or a datetime"
        ) from None
    # Ordinal 1 (0001-01-01) is a Monday.
    return (day.toordinal() - 1) // 7


def _label(week: int) -> str:
    year, number, _ = date.fromordinal(week * 7 + 1).isocalendar()
    return f"{year:04d}-W{number:02d}"
