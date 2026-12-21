"""Graded judge turnaround p50/p90/p99 monitor per grading queue (pure stdlib).

Input samples
-------------
``samples`` is any iterable of mappings holding:

``queue``
    Grading queue the Graded job went through: ``"public_repo"`` or
    ``"private_repo"``.
``enqueued_at_ms``
    Finite, non-negative timestamp (milliseconds) when the job entered the
    judge queue.
``graded_at_ms``
    Finite timestamp (milliseconds) when the Graded verdict was produced; it
    must not precede ``enqueued_at_ms``.

``bool`` values are rejected as numbers. Other keys are ignored and never
echoed in error messages.

Output
------
One :class:`QueueTurnaround` is produced per queue, always in the order
public repo, private repo, so a queue without samples still appears (with
``count == 0`` and ``None`` percentiles). Percentiles are nearest-rank (the
value at 1-based rank ``ceil(p / 100 * n)`` of the sorted turnarounds), so
they are always observed values and identical samples in any order yield
identical output.

Budgets
-------
``budgets`` optionally maps a queue to a :class:`TurnaroundBudget`. A queue
with samples whose percentile exceeds its budget reports a breach; queues
without samples or without a budget never breach.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "PERCENTILES",
    "PRIVATE_REPO",
    "PUBLIC_REPO",
    "QUEUES",
    "QueueTurnaround",
    "TurnaroundBudget",
    "TurnaroundReport",
    "monitor_judge_turnaround",
]

PUBLIC_REPO = "public_repo"
PRIVATE_REPO = "private_repo"
QUEUES = (PUBLIC_REPO, PRIVATE_REPO)
PERCENTILES = (50, 90, 99)
SIGNATURE = "The Ormas team"

_LABELS = {PUBLIC_REPO: "public repo", PRIVATE_REPO: "private repo"}


@dataclass(frozen=True)
class TurnaroundBudget:
    """Upper bounds (milliseconds) for a queue's p50, p90 and p99 turnaround."""

    p50_ms: float
    p90_ms: float
    p99_ms: float

    def __post_init__(self) -> None:
        limits = (self.p50_ms, self.p90_ms, self.p99_ms)
        for name, value in zip(("p50_ms", "p90_ms", "p99_ms"), limits):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"budget {name} must be a number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"budget {name} must be finite and positive")
        if not limits[0] <= limits[1] <= limits[2]:
            raise ValueError("budget limits must satisfy p50_ms <= p90_ms <= p99_ms")


@dataclass(frozen=True)
class QueueTurnaround:
    queue: str
    count: int
    p50_ms: float | None
    p90_ms: float | None
    p99_ms: float | None
    breaches: tuple[str, ...]

    @property
    def label(self) -> str:
        return _LABELS[self.queue]


@dataclass(frozen=True)
class TurnaroundReport:
    sample_count: int
    queues: tuple[QueueTurnaround, ...]

    @property
    def healthy(self) -> bool:
        return not any(queue.breaches for queue in self.queues)

    def queue(self, name: str) -> QueueTurnaround:
        """Return the stats for queue ``name``; raises :class:`KeyError` if unknown."""
        for queue in self.queues:
            if queue.queue == name:
                return queue
        raise KeyError(name)

    def render(self) -> str:
        """Render a plain-text Graded judge turnaround summary."""
        lines = ["Graded judge turnaround (p50 / p90 / p99, ms)"]
        for queue in self.queues:
            if queue.count == 0:
                lines.append(f"- {queue.label}: no samples")
                continue
            status = "BREACH " + ", ".join(queue.breaches) if queue.breaches else "ok"
            lines.append(
                f"- {queue.label}: n={queue.count} "
                f"p50={queue.p50_ms:g} p90={queue.p90_ms:g} p99={queue.p99_ms:g} [{status}]"
            )
        lines.append(f"-- {SIGNATURE}")
        return "\n".join(lines)


def _number(sample: Mapping[str, Any], key: str, index: int) -> float:
    if key not in sample:
        raise ValueError(f"sample {index}: missing required field '{key}'")
    value = sample[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"sample {index}: {key} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"sample {index}: {key} must be finite and non-negative")
    return float(value)


def _parse(sample: Any, index: int) -> tuple[str, float]:
    if not isinstance(sample, Mapping):
        raise TypeError(f"sample {index}: must be a mapping, got {type(sample).__name__}")
    queue = sample.get("queue")
    if not isinstance(queue, str) or queue not in QUEUES:
        raise ValueError(f"sample {index}: queue must be 'public_repo' or 'private_repo'")
    enqueued = _number(sample, "enqueued_at_ms", index)
    graded = _number(sample, "graded_at_ms", index)
    if graded < enqueued:
        raise ValueError(f"sample {index}: graded_at_ms must not precede enqueued_at_ms")
    return queue, graded - enqueued


def _validate_budgets(budgets: Mapping[str, TurnaroundBudget] | None) -> dict[str, TurnaroundBudget]:
    if budgets is None:
        return {}
    if not isinstance(budgets, Mapping):
        raise TypeError("budgets must be a mapping of queue to TurnaroundBudget")
    for queue, budget in budgets.items():
        if queue not in QUEUES:
            raise ValueError("budget queues must be 'public_repo' or 'private_repo'")
        if not isinstance(budget, TurnaroundBudget):
            raise TypeError("budget values must be TurnaroundBudget instances")
    return dict(budgets)


def _nearest_rank(ordered: list[float], percentile: int) -> float:
    return ordered[math.ceil(percentile / 100 * len(ordered)) - 1]


def _summarize(queue: str, turnarounds: list[float], budget: TurnaroundBudget | None) -> QueueTurnaround:
    if not turnarounds:
        return QueueTurnaround(queue, 0, None, None, None, ())
    ordered = sorted(turnarounds)
    p50, p90, p99 = (_nearest_rank(ordered, percentile) for percentile in PERCENTILES)
    breaches: tuple[str, ...] = ()
    if budget is not None:
        checks = (("p50", p50, budget.p50_ms), ("p90", p90, budget.p90_ms), ("p99", p99, budget.p99_ms))
        breaches = tuple(name for name, observed, limit in checks if observed > limit)
    return QueueTurnaround(queue, len(ordered), p50, p90, p99, breaches)


def monitor_judge_turnaround(
    samples: Iterable[Any],
    budgets: Mapping[str, TurnaroundBudget] | None = None,
) -> TurnaroundReport:
    """Compute per-queue p50/p90/p99 Graded judge turnaround and budget breaches.

    Raises :class:`TypeError` when ``samples`` is not an iterable of mappings
    or ``budgets`` is malformed, and :class:`ValueError` for an unknown queue
    or an invalid sample.
    """
    if samples is None or isinstance(samples, (str, bytes, Mapping)):
        raise TypeError("samples must be an iterable of mappings")
    limits = _validate_budgets(budgets)
    grouped: dict[str, list[float]] = {queue: [] for queue in QUEUES}
    count = 0
    for index, sample in enumerate(samples):
        queue, turnaround = _parse(sample, index)
        grouped[queue].append(turnaround)
        count += 1
    return TurnaroundReport(
        sample_count=count,
        queues=tuple(_summarize(queue, grouped[queue], limits.get(queue)) for queue in QUEUES),
    )
