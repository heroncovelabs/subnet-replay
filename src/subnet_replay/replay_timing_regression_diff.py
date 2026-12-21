"""Replay wall-time regression diff over two sets of timing samples (pure stdlib).

The diff compares a *baseline* replay against a *candidate* replay.  Each side
is an iterable of timing samples; every sample is a mapping (for example as
loaded from JSONL) or an object exposing the same attributes:

``task_id`` (required)
    Non-empty string naming the task, after stripping surrounding whitespace.
``duration_s`` (required)
    Wall-time duration of one execution of the task in seconds, as a finite,
    strictly positive ``int`` or ``float`` (``bool`` rejected).

The median duration is computed per task on each side.  For every task present
on both sides with at least ``min_samples`` samples on each side, the growth is

    ``growth_pct = (candidate_median - baseline_median) / baseline_median * 100``

and the task is classified as:

``"fail"``
    ``growth_pct > fail_pct``.
``"warn"``
    ``warn_pct < growth_pct <= fail_pct``.
``"ok"``
    ``growth_pct <= warn_pct`` (including speed-ups).

A growth exactly equal to a threshold does not cross it.  Tasks seen on only
one side are listed as added or removed; tasks with too few samples on either
side are listed as skipped.  All lists are sorted, so identical inputs always
produce identical output.  Nothing reads the wall clock or performs I/O.

Raises
------
:class:`TypeError` when a sample set, sample or ``thresholds`` argument has
the wrong shape, and
:class:`ValueError` for a malformed sample field or threshold value.
"""
from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_FAIL_PCT",
    "DEFAULT_WARN_PCT",
    "STATUS_FAIL",
    "STATUS_OK",
    "STATUS_WARN",
    "RegressionThresholds",
    "TaskTimingDiff",
    "TimingRegressionReport",
    "diff_replay_timings",
    "render_markdown",
]

DEFAULT_WARN_PCT = 10.0
DEFAULT_FAIL_PCT = 25.0

STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_FAIL = "fail"

_STATUS_ORDER = {STATUS_FAIL: 0, STATUS_WARN: 1, STATUS_OK: 2}
_MISSING = object()


@dataclass(frozen=True)
class RegressionThresholds:
    """Percentage growth thresholds and the minimum samples per side.

    ``warn_pct`` and ``fail_pct`` are finite and non-negative with
    ``warn_pct <= fail_pct``; ``min_samples`` is a positive ``int``.
    """

    warn_pct: float = DEFAULT_WARN_PCT
    fail_pct: float = DEFAULT_FAIL_PCT
    min_samples: int = 1

    def __post_init__(self) -> None:
        warn = _percentage(self.warn_pct, "warn_pct")
        fail = _percentage(self.fail_pct, "fail_pct")
        if warn > fail:
            raise ValueError(f"warn_pct ({warn}) must not exceed fail_pct ({fail})")
        if isinstance(self.min_samples, bool) or not isinstance(self.min_samples, int):
            raise ValueError(f"min_samples must be an int, got {type(self.min_samples).__name__}")
        if self.min_samples < 1:
            raise ValueError(f"min_samples must be at least 1, got {self.min_samples}")
        object.__setattr__(self, "warn_pct", warn)
        object.__setattr__(self, "fail_pct", fail)

    def classify(self, growth_pct: float) -> str:
        """Return the status for ``growth_pct`` under these thresholds."""
        if growth_pct > self.fail_pct:
            return STATUS_FAIL
        if growth_pct > self.warn_pct:
            return STATUS_WARN
        return STATUS_OK


@dataclass(frozen=True)
class TaskTimingDiff:
    """Median wall-time comparison for one task present on both sides."""

    task_id: str
    baseline_median_s: float
    candidate_median_s: float
    baseline_samples: int
    candidate_samples: int
    delta_s: float
    growth_pct: float
    status: str

    def to_dict(self) -> dict[str, Any]:
        """Return the diff as a plain mapping (friendly to JSON export)."""
        return {
            "task_id": self.task_id,
            "baseline_median_s": self.baseline_median_s,
            "candidate_median_s": self.candidate_median_s,
            "baseline_samples": self.baseline_samples,
            "candidate_samples": self.candidate_samples,
            "delta_s": self.delta_s,
            "growth_pct": self.growth_pct,
            "status": self.status,
        }


@dataclass(frozen=True)
class TimingRegressionReport:
    """Result of :func:`diff_replay_timings`.

    ``tasks`` is ordered by status (fail, warn, ok), then descending
    ``growth_pct``, then ascending ``task_id``.  ``added``, ``removed`` and
    ``skipped`` are sorted task ids.
    """

    thresholds: RegressionThresholds
    tasks: tuple[TaskTimingDiff, ...] = ()
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()

    @property
    def regressions(self) -> tuple[TaskTimingDiff, ...]:
        """Tasks whose growth crossed the warn or fail threshold."""
        return tuple(task for task in self.tasks if task.status != STATUS_OK)

    @property
    def failures(self) -> tuple[TaskTimingDiff, ...]:
        """Tasks whose growth crossed the fail threshold."""
        return tuple(task for task in self.tasks if task.status == STATUS_FAIL)

    @property
    def passed(self) -> bool:
        """``True`` when no task crossed the fail threshold."""
        return not self.failures

    def to_dict(self) -> dict[str, Any]:
        """Return the report as a plain mapping (friendly to JSON export)."""
        return {
            "thresholds": {
                "warn_pct": self.thresholds.warn_pct,
                "fail_pct": self.thresholds.fail_pct,
                "min_samples": self.thresholds.min_samples,
            },
            "passed": self.passed,
            "tasks": [task.to_dict() for task in self.tasks],
            "added": list(self.added),
            "removed": list(self.removed),
            "skipped": list(self.skipped),
        }


def diff_replay_timings(
    baseline: Iterable[Any],
    candidate: Iterable[Any],
    thresholds: RegressionThresholds | None = None,
) -> TimingRegressionReport:
    """Compare per-task median wall time between two replays.

    See the module docstring for the sample format and classification rules.
    """
    if thresholds is None:
        thresholds = RegressionThresholds()
    elif not isinstance(thresholds, RegressionThresholds):
        raise TypeError(f"thresholds must be RegressionThresholds or None, got {type(thresholds).__name__}")

    base_groups = _group_samples(baseline, "baseline")
    cand_groups = _group_samples(candidate, "candidate")

    diffs: list[TaskTimingDiff] = []
    skipped: list[str] = []
    for task_id in sorted(base_groups.keys() & cand_groups.keys()):
        base = base_groups[task_id]
        cand = cand_groups[task_id]
        if min(len(base), len(cand)) < thresholds.min_samples:
            skipped.append(task_id)
            continue
        base_median = float(statistics.median(base))
        cand_median = float(statistics.median(cand))
        delta = cand_median - base_median
        growth = delta / base_median * 100.0
        diffs.append(
            TaskTimingDiff(
                task_id=task_id,
                baseline_median_s=base_median,
                candidate_median_s=cand_median,
                baseline_samples=len(base),
                candidate_samples=len(cand),
                delta_s=delta,
                growth_pct=growth,
                status=thresholds.classify(growth),
            )
        )

    diffs.sort(key=lambda d: (_STATUS_ORDER[d.status], -d.growth_pct, d.task_id))
    return TimingRegressionReport(
        thresholds=thresholds,
        tasks=tuple(diffs),
        added=tuple(sorted(cand_groups.keys() - base_groups.keys())),
        removed=tuple(sorted(base_groups.keys() - cand_groups.keys())),
        skipped=tuple(skipped),
    )


def render_markdown(report: TimingRegressionReport) -> str:
    """Render ``report`` as a deterministic Markdown summary."""
    thresholds = report.thresholds
    lines = [
        "# Replay wall-time regression diff",
        "",
        f"Result: **{'PASS' if report.passed else 'FAIL'}** "
        f"(warn > {thresholds.warn_pct:g}%, fail > {thresholds.fail_pct:g}%, "
        f"min samples {thresholds.min_samples})",
        "",
    ]
    regressions = report.regressions
    if regressions:
        lines += [
            "| Task | Status | Baseline median (s) | Candidate median (s) | Growth |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {d.task_id} | {d.status} | {d.baseline_median_s:.3f} | "
            f"{d.candidate_median_s:.3f} | {d.growth_pct:+.1f}% |"
            for d in regressions
        ]
    else:
        lines.append("No task median grew beyond the warn threshold.")
    for title, ids in (("Added tasks", report.added), ("Removed tasks", report.removed), ("Skipped tasks", report.skipped)):
        if ids:
            lines += ["", f"{title}: {', '.join(ids)}"]
    lines += ["", "-- The Ormas team", ""]
    return "\n".join(lines)


def _group_samples(samples: Any, side: str) -> dict[str, list[float]]:
    if samples is None or isinstance(samples, (str, bytes, Mapping)):
        raise TypeError(f"{side} must be an iterable of samples, got {type(samples).__name__}")
    try:
        iterator = iter(samples)
    except TypeError:
        raise TypeError(f"{side} must be an iterable of samples, got {type(samples).__name__}") from None

    groups: dict[str, list[float]] = {}
    for index, sample in enumerate(iterator):
        label = f"{side} sample {index}"
        task_id = _task_id(_field(sample, "task_id", label), label)
        duration = _duration(_field(sample, "duration_s", label), label)
        groups.setdefault(task_id, []).append(duration)
    return groups


def _field(sample: Any, name: str, label: str) -> Any:
    if isinstance(sample, Mapping):
        value = sample.get(name, _MISSING)
    elif sample is None or isinstance(sample, (str, bytes, int, float, bool, list, tuple, set, frozenset)):
        raise TypeError(f"{label} must be a mapping or object, got {type(sample).__name__}")
    else:
        value = getattr(sample, name, _MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value


def _task_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label}: task_id must be a non-empty string, got {value!r}")
    return value.strip()


def _duration(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: duration_s must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label}: duration_s must be finite and positive, got {value!r}")
    return number


def _percentage(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return number
