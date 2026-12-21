"""Wall-time SLA compliance by task size class (pure stdlib).

Each :class:`TaskWallTime` records the wall time of one Graded task, its
size class (for example ``small`` or ``large``) and the timeout that applies
to it.  :func:`analyze_wall_time_sla` groups tasks by size class and reports
p50/p90/p99 durations (nearest-rank) and the timeout-breach rate, where a
task breaches when ``wall_time_s > timeout_s``.  Classes are ordered by name
and :meth:`WallTimeSlaComplianceReport.render` emits Markdown, so identical
inputs always yield identical output.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SizeClassCompliance",
    "TaskWallTime",
    "WallTimeSlaComplianceReport",
    "analyze_wall_time_sla",
    "nearest_rank_percentile",
]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def nearest_rank_percentile(values: Iterable[float], pct: float) -> float:
    """Nearest-rank percentile of ``values`` for ``0 < pct <= 100``."""
    if not _is_number(pct) or not math.isfinite(pct) or not 0 < pct <= 100:
        raise ValueError(f"pct must be in (0, 100], got {pct!r}")
    ordered = sorted(values)
    if not ordered:
        raise ValueError("values must not be empty")
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return ordered[rank - 1]


@dataclass(frozen=True)
class TaskWallTime:
    """Wall time of one Graded task of ``size_class`` with its ``timeout_s``."""

    size_class: str
    wall_time_s: float
    timeout_s: float

    def __post_init__(self) -> None:
        if not isinstance(self.size_class, str) or not self.size_class.strip():
            raise ValueError(f"size_class must be a non-empty string, got {self.size_class!r}")
        if not _is_number(self.wall_time_s):
            raise TypeError(
                f"wall_time_s must be an int or float, got {type(self.wall_time_s).__name__}"
            )
        if not math.isfinite(self.wall_time_s) or self.wall_time_s < 0:
            raise ValueError(f"wall_time_s must be finite and >= 0, got {self.wall_time_s!r}")
        if not _is_number(self.timeout_s):
            raise TypeError(
                f"timeout_s must be an int or float, got {type(self.timeout_s).__name__}"
            )
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError(f"timeout_s must be finite and > 0, got {self.timeout_s!r}")

    @property
    def breached(self) -> bool:
        return self.wall_time_s > self.timeout_s


@dataclass(frozen=True)
class SizeClassCompliance:
    """Duration percentiles and breach statistics of one size class."""

    size_class: str
    tasks: int
    breaches: int
    p50_s: float
    p90_s: float
    p99_s: float

    @property
    def breach_rate(self) -> float:
        return self.breaches / self.tasks


@dataclass(frozen=True)
class WallTimeSlaComplianceReport:
    """Compliance rows ordered by size class name."""

    classes: tuple[SizeClassCompliance, ...]

    def render(self) -> str:
        """Render the report as a Markdown table ending with a newline."""
        lines = [
            "# Wall-time SLA compliance by size class",
            "",
            "| Size class | Tasks | p50 (s) | p90 (s) | p99 (s) | Breaches | Breach rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in self.classes:
            name = row.size_class.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {name} | {row.tasks} | {row.p50_s:.3f} | {row.p90_s:.3f} "
                f"| {row.p99_s:.3f} | {row.breaches} | {row.breach_rate * 100:.1f}% |"
            )
        return "\n".join(lines) + "\n"


def analyze_wall_time_sla(tasks: Iterable[TaskWallTime]) -> WallTimeSlaComplianceReport:
    """Group ``tasks`` by size class and compute compliance statistics.

    Raises :class:`TypeError` when ``tasks`` is not an iterable of
    :class:`TaskWallTime`.  An empty input yields an empty report.
    """
    if tasks is None or isinstance(tasks, (str, bytes)):
        raise TypeError("tasks must be an iterable of TaskWallTime")
    groups: dict[str, list[TaskWallTime]] = {}
    for index, task in enumerate(tasks):
        if not isinstance(task, TaskWallTime):
            raise TypeError(f"task {index}: expected TaskWallTime, got {type(task).__name__}")
        groups.setdefault(task.size_class, []).append(task)

    rows = []
    for name in sorted(groups):
        group = groups[name]
        times = [t.wall_time_s for t in group]
        rows.append(
            SizeClassCompliance(
                size_class=name,
                tasks=len(group),
                breaches=sum(1 for t in group if t.breached),
                p50_s=nearest_rank_percentile(times, 50),
                p90_s=nearest_rank_percentile(times, 90),
                p99_s=nearest_rank_percentile(times, 99),
            )
        )
    return WallTimeSlaComplianceReport(classes=tuple(rows))
