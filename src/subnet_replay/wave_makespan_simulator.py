"""Discrete-event makespan simulator for a swarm wave (stdlib only).

A wave is a batch of tasks that are all available at time zero. ``workers``
identical workers pull tasks in index order; when a worker finishes a task it
immediately submits the result to a grading queue and pulls the next task.
``graders`` identical graders serve the grading queue FIFO. A task is Graded
when its grading completes, and the wave makespan is the time at which the
last task is Graded. The model is the same whether tasks come from a
public repo or a private repo.

Durations come either from explicit sequences (:func:`simulate_wave`) or from
seeded :class:`DurationDistribution` instances
(:func:`simulate_wave_from_distributions`), so identical inputs always yield
identical results.

Ties are broken deterministically: events with equal timestamps are processed
in the order they were scheduled, and work is always handed to the
lowest-numbered idle worker or grader.
"""
from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Sequence

__all__ = [
    "DurationDistribution",
    "TaskTiming",
    "WaveResult",
    "simulate_wave",
    "simulate_wave_from_distributions",
]

_TASK_DONE = 0
_GRADE_DONE = 1


def _check_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _check_duration(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return result


@dataclass(frozen=True)
class DurationDistribution:
    """A non-negative duration distribution sampled with a caller-supplied RNG.

    Build instances through the ``constant``, ``uniform``, ``exponential`` and
    ``triangular`` constructors, which validate their parameters.
    """

    kind: str
    params: tuple[float, ...]

    def __post_init__(self) -> None:
        expected = {"constant": 1, "uniform": 2, "exponential": 1, "triangular": 3}
        if self.kind not in expected:
            raise ValueError(f"unknown distribution kind: {self.kind!r}")
        if len(self.params) != expected[self.kind]:
            raise ValueError(f"{self.kind} distribution takes {expected[self.kind]} parameter(s)")
        for i, param in enumerate(self.params):
            _check_duration(f"{self.kind} parameter {i}", param)
        if self.kind == "uniform":
            low, high = self.params
            if low > high:
                raise ValueError("uniform distribution requires low <= high")
        elif self.kind == "exponential":
            if self.params[0] <= 0:
                raise ValueError("exponential distribution requires mean > 0")
        elif self.kind == "triangular":
            low, mode, high = self.params
            if not low <= mode <= high:
                raise ValueError("triangular distribution requires low <= mode <= high")

    @classmethod
    def constant(cls, value: float) -> DurationDistribution:
        return cls("constant", (value,))

    @classmethod
    def uniform(cls, low: float, high: float) -> DurationDistribution:
        return cls("uniform", (low, high))

    @classmethod
    def exponential(cls, mean: float) -> DurationDistribution:
        return cls("exponential", (mean,))

    @classmethod
    def triangular(cls, low: float, mode: float, high: float) -> DurationDistribution:
        return cls("triangular", (low, mode, high))

    def sample(self, rng: random.Random) -> float:
        """Draw one duration from this distribution using ``rng``."""
        if self.kind == "constant":
            return float(self.params[0])
        if self.kind == "uniform":
            return rng.uniform(self.params[0], self.params[1])
        if self.kind == "exponential":
            return rng.expovariate(1.0 / self.params[0])
        low, mode, high = self.params
        return rng.triangular(low, high, mode)


@dataclass(frozen=True)
class TaskTiming:
    """Timeline of one task through work and grading."""

    task_id: int
    worker_id: int
    grader_id: int
    started_at: float
    finished_at: float
    grading_started_at: float
    graded_at: float

    @property
    def queue_wait(self) -> float:
        """Time the finished task waited in the grading queue."""
        return self.grading_started_at - self.finished_at


@dataclass(frozen=True)
class WaveResult:
    """Aggregate outcome of a simulated wave."""

    makespan: float
    tasks: tuple[TaskTiming, ...]
    mean_queue_wait: float
    max_queue_wait: float
    p95_queue_wait: float
    worker_utilization: float
    grader_utilization: float


def _nearest_rank(sorted_values: Sequence[float], fraction: float) -> float:
    rank = max(1, math.ceil(fraction * len(sorted_values)))
    return sorted_values[rank - 1]


def simulate_wave(
    task_durations: Sequence[float],
    grading_durations: Sequence[float],
    *,
    workers: int,
    graders: int,
) -> WaveResult:
    """Simulate one wave with explicit per-task work and grading durations.

    ``task_durations[i]`` and ``grading_durations[i]`` describe task ``i``.
    Raises ``ValueError`` for mismatched lengths, invalid durations, or a
    non-positive worker or grader count.
    """
    _check_positive_int("workers", workers)
    _check_positive_int("graders", graders)
    if len(task_durations) != len(grading_durations):
        raise ValueError("task_durations and grading_durations must have the same length")
    work = [_check_duration(f"task_durations[{i}]", d) for i, d in enumerate(task_durations)]
    grading = [_check_duration(f"grading_durations[{i}]", d) for i, d in enumerate(grading_durations)]
    count = len(work)

    if count == 0:
        return WaveResult(0.0, (), 0.0, 0.0, 0.0, 0.0, 0.0)

    worker_of = [0] * count
    grader_of = [0] * count
    started = [0.0] * count
    finished = [0.0] * count
    grading_started = [0.0] * count
    graded = [0.0] * count

    idle_workers = list(range(workers))
    idle_graders = list(range(graders))
    pending = deque(range(count))
    grading_queue: deque[int] = deque()
    # Event heap entries: (time, sequence, kind, task_id); sequence keeps ties FIFO.
    events: list[tuple[float, int, int, int]] = []
    sequence = 0

    def dispatch(now: float) -> None:
        nonlocal sequence
        while idle_workers and pending:
            task = pending.popleft()
            worker_of[task] = heapq.heappop(idle_workers)
            started[task] = now
            heapq.heappush(events, (now + work[task], sequence, _TASK_DONE, task))
            sequence += 1
        while idle_graders and grading_queue:
            task = grading_queue.popleft()
            grader_of[task] = heapq.heappop(idle_graders)
            grading_started[task] = now
            heapq.heappush(events, (now + grading[task], sequence, _GRADE_DONE, task))
            sequence += 1

    dispatch(0.0)
    while events:
        now, _, kind, task = heapq.heappop(events)
        if kind == _TASK_DONE:
            finished[task] = now
            heapq.heappush(idle_workers, worker_of[task])
            grading_queue.append(task)
        else:
            graded[task] = now
            heapq.heappush(idle_graders, grader_of[task])
        dispatch(now)

    timings = tuple(
        TaskTiming(
            task_id=i,
            worker_id=worker_of[i],
            grader_id=grader_of[i],
            started_at=started[i],
            finished_at=finished[i],
            grading_started_at=grading_started[i],
            graded_at=graded[i],
        )
        for i in range(count)
    )
    makespan = max(graded)
    waits = sorted(t.queue_wait for t in timings)
    worker_utilization = sum(work) / (workers * makespan) if makespan > 0 else 0.0
    grader_utilization = sum(grading) / (graders * makespan) if makespan > 0 else 0.0

    return WaveResult(
        makespan=makespan,
        tasks=timings,
        mean_queue_wait=sum(waits) / count,
        max_queue_wait=waits[-1],
        p95_queue_wait=_nearest_rank(waits, 0.95),
        worker_utilization=worker_utilization,
        grader_utilization=grader_utilization,
    )


def simulate_wave_from_distributions(
    task_count: int,
    task_distribution: DurationDistribution,
    grading_distribution: DurationDistribution,
    *,
    workers: int,
    graders: int,
    seed: int,
) -> WaveResult:
    """Sample durations with a seeded RNG and simulate the resulting wave.

    For each task, the work duration is drawn before the grading duration, so
    the same ``seed`` always reproduces the same wave.
    """
    if isinstance(task_count, bool) or not isinstance(task_count, int) or task_count < 0:
        raise ValueError("task_count must be a non-negative integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    work: list[float] = []
    grading: list[float] = []
    for _ in range(task_count):
        work.append(task_distribution.sample(rng))
        grading.append(grading_distribution.sample(rng))
    return simulate_wave(work, grading, workers=workers, graders=graders)
