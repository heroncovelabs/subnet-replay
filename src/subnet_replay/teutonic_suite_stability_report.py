"""Teutonic benchmark suite stability report (pure stdlib).

Given Graded scores of eval tasks across repeated replay batches (run against
the public repo suite), identify tasks whose Graded score varies a lot.

Input records are mappings with ``task_id`` (non-empty str), ``batch``
(non-empty str) and ``score`` (finite int/float in ``[0, 1]``, not bool).
Each ``(task_id, batch)`` pair may appear once. A task is high-variance when
its population standard deviation is ``>= threshold`` and it has at least
``min_batches`` batches.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["TaskStability", "StabilityReport", "build_stability_report", "render_markdown"]


@dataclass(frozen=True)
class TaskStability:
    task_id: str
    batches: int
    mean: float
    stddev: float
    min_score: float
    max_score: float
    high_variance: bool


@dataclass(frozen=True)
class StabilityReport:
    threshold: float
    min_batches: int
    tasks: tuple[TaskStability, ...]
    skipped_tasks: tuple[str, ...]

    @property
    def high_variance_tasks(self) -> tuple[TaskStability, ...]:
        return tuple(t for t in self.tasks if t.high_variance)


def build_stability_report(
    records: Iterable[Mapping[str, Any]],
    threshold: float = 0.2,
    min_batches: int = 2,
) -> StabilityReport:
    """Build a deterministic report; raises ValueError on invalid input."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a number")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative")
    if isinstance(min_batches, bool) or not isinstance(min_batches, int) or min_batches < 2:
        raise ValueError("min_batches must be an int >= 2")

    by_task: dict[str, dict[str, float]] = {}
    for rec in records:
        if not isinstance(rec, Mapping):
            raise ValueError("record must be a mapping")
        task = rec.get("task_id")
        batch = rec.get("batch")
        score = rec.get("score")
        if not isinstance(task, str) or not task:
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(batch, str) or not batch:
            raise ValueError("batch must be a non-empty string")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError("score must be a number")
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("score must be finite and within [0, 1]")
        seen = by_task.setdefault(task, {})
        if batch in seen:
            raise ValueError(f"duplicate record for task {task!r} batch {batch!r}")
        seen[batch] = float(score)

    tasks: list[TaskStability] = []
    skipped: list[str] = []
    for task in sorted(by_task):
        values = [by_task[task][b] for b in sorted(by_task[task])]
        n = len(values)
        if n < min_batches:
            skipped.append(task)
            continue
        mean = math.fsum(values) / n
        std = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / n)
        tasks.append(
            TaskStability(task, n, mean, std, min(values), max(values), std >= threshold)
        )
    tasks.sort(key=lambda t: (-t.stddev, t.task_id))
    return StabilityReport(float(threshold), min_batches, tuple(tasks), tuple(skipped))


def render_markdown(report: StabilityReport) -> str:
    """Render the report as markdown, signed by The Ormas team."""
    lines = [
        "# Teutonic suite stability report",
        "",
        f"Threshold (stddev of Graded score): {report.threshold:.4f}",
        f"High-variance tasks: {len(report.high_variance_tasks)} of {len(report.tasks)}",
        "",
        "| task | batches | mean | stddev | min | max | status |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in report.tasks:
        status = "high-variance" if t.high_variance else "stable"
        lines.append(
            f"| {t.task_id} | {t.batches} | {t.mean:.4f} | {t.stddev:.4f} "
            f"| {t.min_score:.4f} | {t.max_score:.4f} | {status} |"
        )
    if report.skipped_tasks:
        lines += ["", "Skipped (too few batches): " + ", ".join(report.skipped_tasks)]
    lines += ["", "The Ormas team", ""]
    return "\n".join(lines)
