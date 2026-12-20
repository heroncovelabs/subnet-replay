"""Swarm parallel-versus-sequential wall-time speedup replay (stdlib only).

Each task has a fixed duration in seconds. The sequential wall time is the sum
of all durations. The parallel wall time is the makespan of a greedy
longest-processing-time schedule: tasks are taken longest first and each one is
assigned to the currently least-loaded worker.

Ties are broken deterministically: tasks of equal duration keep their input
order, and among equally loaded workers the lowest worker index wins.

``speedup`` is ``sequential_seconds / parallel_seconds`` rounded to 2 decimals.
Empty input (or input whose durations are all zero) yields zero times and a
speedup of ``0.0``. A worker count below 1 or a negative/non-finite duration
raises :class:`ValueError`.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterable

__all__ = ["WorkerTask", "SwarmReplay", "replay_swarm"]


@dataclass(frozen=True)
class WorkerTask:
    """A unit of work taking ``seconds`` of wall time on one worker."""

    task_id: str
    seconds: float


@dataclass(frozen=True)
class SwarmReplay:
    """Outcome of replaying a task set sequentially and across a swarm.

    ``assignments`` lists, per worker index, the task ids it ran in order.
    """

    sequential_seconds: float
    parallel_seconds: float
    speedup: float
    worker_count: int
    assignments: tuple[tuple[str, ...], ...]


def replay_swarm(tasks: Iterable[WorkerTask], workers: int) -> SwarmReplay:
    """Compare sequential wall time with a greedy ``workers``-way parallel run."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be an integer >= 1")
    tasks = list(tasks)
    for task in tasks:
        if not math.isfinite(task.seconds) or task.seconds < 0:
            raise ValueError(f"task {task.task_id!r} seconds must be a finite number >= 0")

    # sorted() is stable, so equal durations keep their input order.
    ordered = sorted(tasks, key=lambda task: -task.seconds)
    loads = [0.0] * workers
    assigned: list[list[str]] = [[] for _ in range(workers)]
    heap = [(0.0, index) for index in range(workers)]
    for task in ordered:
        load, index = heapq.heappop(heap)
        loads[index] = load + task.seconds
        assigned[index].append(task.task_id)
        heapq.heappush(heap, (loads[index], index))

    sequential = float(sum(task.seconds for task in tasks))
    parallel = max(loads)
    speedup = round(sequential / parallel, 2) if parallel > 0 else 0.0
    return SwarmReplay(
        sequential_seconds=sequential,
        parallel_seconds=parallel,
        speedup=speedup,
        worker_count=workers,
        assignments=tuple(tuple(ids) for ids in assigned),
    )
