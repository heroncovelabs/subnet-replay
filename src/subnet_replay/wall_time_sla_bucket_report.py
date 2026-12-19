"""Per-cohort wall-time SLA buckets with breach rates (pure stdlib).

Each :class:`WallTimeSample` records the wall time of one job in a cohort.
:func:`build_wall_time_sla_buckets` sorts every sample into one of three
buckets relative to ``target_s`` and ``grace_s``:

``under_target``
    ``wall_time_s <= target_s``.
``within_grace``
    ``target_s < wall_time_s <= target_s + grace_s``.
``breached``
    ``wall_time_s > target_s + grace_s``.

The breach rate of a group is ``breached / jobs``.  Cohorts are ordered by
name and :meth:`WallTimeSlaReport.render` emits a Markdown table, so
identical inputs always yield identical output.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CohortSlaBuckets",
    "WallTimeSample",
    "WallTimeSlaReport",
    "build_wall_time_sla_buckets",
]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class WallTimeSample:
    """Wall time, in seconds, of one job belonging to ``cohort``."""

    cohort: str
    wall_time_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.cohort, str) or not self.cohort.strip():
            raise ValueError(f"cohort must be a non-empty string, got {self.cohort!r}")
        if not _is_number(self.wall_time_s):
            raise TypeError(
                f"wall_time_s must be an int or float, got {type(self.wall_time_s).__name__}"
            )
        if not math.isfinite(self.wall_time_s) or self.wall_time_s < 0:
            raise ValueError(f"wall_time_s must be finite and >= 0, got {self.wall_time_s!r}")


@dataclass(frozen=True)
class CohortSlaBuckets:
    """Bucket counts of one cohort (or of all cohorts for the report total)."""

    cohort: str
    under_target: int
    within_grace: int
    breached: int

    @property
    def jobs(self) -> int:
        return self.under_target + self.within_grace + self.breached

    @property
    def breach_rate(self) -> float | None:
        """Fraction of jobs breaching the SLA, ``None`` when there are no jobs."""
        return self.breached / self.jobs if self.jobs else None


@dataclass(frozen=True)
class WallTimeSlaReport:
    """SLA bucket counts per cohort, ordered by cohort name."""

    target_s: float
    grace_s: float
    cohorts: tuple[CohortSlaBuckets, ...]

    @property
    def total(self) -> CohortSlaBuckets:
        return CohortSlaBuckets(
            cohort="TOTAL",
            under_target=sum(row.under_target for row in self.cohorts),
            within_grace=sum(row.within_grace for row in self.cohorts),
            breached=sum(row.breached for row in self.cohorts),
        )

    def render(self) -> str:
        """Render the report as a Markdown table ending with a newline."""
        lines = [
            f"# Wall-time SLA buckets (target {self.target_s:g}s, grace {self.grace_s:g}s)",
            "",
            "| Cohort | Jobs | Under target | Within grace | Breached | Breach rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in (*self.cohorts, self.total):
            lines.append(
                f"| {_escape_cell(row.cohort)} | {row.jobs} | {row.under_target} "
                f"| {row.within_grace} | {row.breached} | {_percent(row.breach_rate)} |"
            )
        return "\n".join(lines) + "\n"


def build_wall_time_sla_buckets(
    samples: Iterable[WallTimeSample], *, target_s: float, grace_s: float
) -> WallTimeSlaReport:
    """Bucket ``samples`` per cohort against ``target_s`` and ``grace_s``.

    ``target_s`` must be a finite number > 0 and ``grace_s`` a finite number
    >= 0; otherwise :class:`ValueError` is raised before ``samples`` is
    consumed.  Raises :class:`TypeError` when ``samples`` is not an iterable
    of :class:`WallTimeSample`.
    """
    if not _is_number(target_s) or not math.isfinite(target_s) or target_s <= 0:
        raise ValueError(f"target_s must be a finite number > 0, got {target_s!r}")
    if not _is_number(grace_s) or not math.isfinite(grace_s) or grace_s < 0:
        raise ValueError(f"grace_s must be a finite number >= 0, got {grace_s!r}")
    if samples is None or isinstance(samples, (str, bytes)):
        raise TypeError("samples must be an iterable of WallTimeSample")

    limit = target_s + grace_s
    counts: dict[str, list[int]] = {}
    for index, sample in enumerate(samples):
        if not isinstance(sample, WallTimeSample):
            raise TypeError(
                f"sample {index}: expected WallTimeSample, got {type(sample).__name__}"
            )
        if sample.wall_time_s <= target_s:
            slot = 0
        elif sample.wall_time_s <= limit:
            slot = 1
        else:
            slot = 2
        counts.setdefault(sample.cohort, [0, 0, 0])[slot] += 1

    cohorts = tuple(CohortSlaBuckets(cohort, *counts[cohort]) for cohort in sorted(counts))
    return WallTimeSlaReport(target_s=target_s, grace_s=grace_s, cohorts=cohorts)


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate * 100:.1f}%"


def _escape_cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
