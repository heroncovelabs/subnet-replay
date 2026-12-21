"""Amdahl / DAG speedup model for parallel swarm waves (stdlib only).

Compares running every task of a multi-wave task graph one after another
(sequential execution) with running it on ``N`` concurrent workers. The model
is the same for public repo and private repo jobs, and is meant to size the
worker pool of a Graded job before it is dispatched.

A task graph is an ordered sequence of :class:`TaskWave` objects. Each wave
holds :class:`SwarmTask` objects; a task may depend on tasks of its own wave
or of any earlier wave. Waves are separated by a barrier: wave ``k + 1``
starts only when every task of wave ``k`` has finished, so dependencies on
earlier waves are always satisfied and only in-wave dependencies shape the
schedule of a wave.

For each worker count the model reports:

* ``sequential_time``: total work, the sum of all task durations.
* ``critical_path``: sum over waves of the longest in-wave dependency chain,
  i.e. the makespan with unlimited workers.
* ``parallel_makespan``: makespan of a deterministic list schedule (ready
  tasks ordered by longest remaining chain, then ``task_id``) on ``N``
  workers, summed over waves.
* ``lower_bound_makespan``: sum over waves of ``max(critical path, work / N)``;
  no schedule on ``N`` workers can beat it.
* ``speedup`` / ``efficiency``: ``sequential_time / parallel_makespan`` and
  ``speedup / N``.
* ``speedup_ceiling``: ``sequential_time / critical_path``, the DAG analogue of
  the Amdahl limit for unlimited workers.
* ``serial_fraction``: the Karp-Flatt experimentally determined serial
  fraction of the simulated speedup (``None`` for a single worker), which
  plugs back into :func:`amdahl_speedup`.

Identical inputs always produce identical reports.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "SIGNATURE",
    "SpeedupReport",
    "SwarmTask",
    "TaskWave",
    "WaveTiming",
    "amdahl_speedup",
    "compare_worker_counts",
    "karp_flatt_serial_fraction",
    "model_speedup",
    "render_speedup_markdown",
]

SIGNATURE = "The Ormas team"


def _require_id(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    return value


def _require_workers(value: Any, field_name: str = "workers") -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{field_name} must be >= 1, got {value!r}")
    return value


def _require_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class SwarmTask:
    """One unit of work: a unique id, a positive duration and its dependencies."""

    task_id: str
    duration: float
    depends_on: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_id(self.task_id, "task_id")
        duration = _require_number(self.duration, f"task {self.task_id!r} duration")
        if duration <= 0:
            raise ValueError(f"task {self.task_id!r} duration must be > 0, got {self.duration!r}")
        if isinstance(self.depends_on, (str, bytes)) or not isinstance(self.depends_on, Iterable):
            raise TypeError(f"task {self.task_id!r} depends_on must be an iterable of task ids")
        depends_on = tuple(self.depends_on)
        for dep in depends_on:
            _require_id(dep, f"task {self.task_id!r} dependency")
        if self.task_id in depends_on:
            raise ValueError(f"task {self.task_id!r} cannot depend on itself")
        if len(set(depends_on)) != len(depends_on):
            raise ValueError(f"task {self.task_id!r} lists a dependency more than once")
        object.__setattr__(self, "duration", duration)
        object.__setattr__(self, "depends_on", depends_on)


@dataclass(frozen=True)
class TaskWave:
    """A non-empty group of tasks that runs between two barriers."""

    wave_id: str
    tasks: tuple[SwarmTask, ...]

    def __post_init__(self) -> None:
        _require_id(self.wave_id, "wave_id")
        if isinstance(self.tasks, (str, bytes)) or not isinstance(self.tasks, Iterable):
            raise TypeError(f"wave {self.wave_id!r} tasks must be an iterable of SwarmTask")
        tasks = tuple(self.tasks)
        if not tasks:
            raise ValueError(f"wave {self.wave_id!r} must contain at least one task")
        for task in tasks:
            if not isinstance(task, SwarmTask):
                raise TypeError(f"wave {self.wave_id!r} holds a non-SwarmTask item {task!r}")
        object.__setattr__(self, "tasks", tasks)


@dataclass(frozen=True)
class WaveTiming:
    """Per-wave timings for one worker count."""

    wave_id: str
    work: float
    critical_path: float
    makespan: float


@dataclass(frozen=True)
class SpeedupReport:
    """Sequential vs ``workers``-way parallel comparison of a whole task graph."""

    workers: int
    sequential_time: float
    critical_path: float
    parallel_makespan: float
    lower_bound_makespan: float
    speedup: float
    efficiency: float
    speedup_ceiling: float
    serial_fraction: float | None
    waves: tuple[WaveTiming, ...]

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly mapping of the report (waves as a list of mappings)."""
        return {
            "workers": self.workers,
            "sequential_time": self.sequential_time,
            "critical_path": self.critical_path,
            "parallel_makespan": self.parallel_makespan,
            "lower_bound_makespan": self.lower_bound_makespan,
            "speedup": self.speedup,
            "efficiency": self.efficiency,
            "speedup_ceiling": self.speedup_ceiling,
            "serial_fraction": self.serial_fraction,
            "waves": [
                {
                    "wave_id": wave.wave_id,
                    "work": wave.work,
                    "critical_path": wave.critical_path,
                    "makespan": wave.makespan,
                }
                for wave in self.waves
            ],
        }


def amdahl_speedup(serial_fraction: float, workers: int) -> float:
    """Amdahl's law: ``1 / (s + (1 - s) / N)`` for serial fraction ``s`` in ``[0, 1]``."""
    fraction = _require_number(serial_fraction, "serial_fraction")
    if not 0 <= fraction <= 1:
        raise ValueError(f"serial_fraction must be between 0 and 1, got {serial_fraction!r}")
    count = _require_workers(workers)
    return 1.0 / (fraction + (1.0 - fraction) / count)


def karp_flatt_serial_fraction(speedup: float, workers: int) -> float:
    """Serial fraction implied by an observed ``speedup`` on ``workers >= 2`` workers.

    This is the inverse of :func:`amdahl_speedup`:
    ``(1 / speedup - 1 / N) / (1 - 1 / N)``.
    """
    observed = _require_number(speedup, "speedup")
    count = _require_workers(workers)
    if count < 2:
        raise ValueError("karp_flatt_serial_fraction needs at least 2 workers")
    if not 0 < observed <= count:
        raise ValueError(f"speedup must be in (0, {count}], got {speedup!r}")
    return (1.0 / observed - 1.0 / count) / (1.0 - 1.0 / count)


def _validate_graph(waves: Sequence[TaskWave]) -> tuple[TaskWave, ...]:
    if isinstance(waves, (str, bytes)) or not isinstance(waves, Iterable):
        raise TypeError("waves must be an iterable of TaskWave")
    graph = tuple(waves)
    if not graph:
        raise ValueError("waves must contain at least one wave")
    wave_ids: set[str] = set()
    known: set[str] = set()
    for wave in graph:
        if not isinstance(wave, TaskWave):
            raise TypeError(f"waves holds a non-TaskWave item {wave!r}")
        if wave.wave_id in wave_ids:
            raise ValueError(f"duplicate wave_id {wave.wave_id!r}")
        wave_ids.add(wave.wave_id)
        in_wave = {task.task_id for task in wave.tasks}
        for task in wave.tasks:
            if task.task_id in known:
                raise ValueError(f"duplicate task_id {task.task_id!r}")
        if len(in_wave) != len(wave.tasks):
            raise ValueError(f"wave {wave.wave_id!r} repeats a task_id")
        for task in wave.tasks:
            for dep in task.depends_on:
                if dep not in in_wave and dep not in known:
                    raise ValueError(
                        f"task {task.task_id!r} depends on {dep!r}, which is not in its wave or an earlier one"
                    )
        known |= in_wave
    return graph


def _wave_edges(wave: TaskWave) -> tuple[dict[str, float], dict[str, list[str]], dict[str, int]]:
    """Durations, in-wave successors and in-wave dependency counts of each task."""
    durations = {task.task_id: task.duration for task in wave.tasks}
    successors: dict[str, list[str]] = {task_id: [] for task_id in durations}
    pending = {task_id: 0 for task_id in durations}
    for task in wave.tasks:
        for dep in task.depends_on:
            if dep in durations:
                successors[dep].append(task.task_id)
                pending[task.task_id] += 1
    return durations, successors, pending


def _bottom_levels(wave: TaskWave) -> dict[str, float]:
    """Longest chain (inclusive) from each task to the end of its wave; rejects cycles."""
    durations, successors, pending = _wave_edges(wave)
    order: list[str] = []
    frontier = sorted(task_id for task_id, count in pending.items() if count == 0)
    while frontier:
        task_id = frontier.pop()
        order.append(task_id)
        for succ in successors[task_id]:
            pending[succ] -= 1
            if pending[succ] == 0:
                frontier.append(succ)
    if len(order) != len(durations):
        raise ValueError(f"wave {wave.wave_id!r} has a dependency cycle")
    levels: dict[str, float] = {}
    for task_id in reversed(order):
        tail = max((levels[succ] for succ in successors[task_id]), default=0.0)
        levels[task_id] = durations[task_id] + tail
    return levels


def _schedule_wave(wave: TaskWave, levels: dict[str, float], workers: int) -> float:
    """Makespan of a greedy list schedule: longest remaining chain first, then ``task_id``."""
    durations, successors, pending = _wave_edges(wave)
    ready = [(-levels[task_id], task_id) for task_id, count in pending.items() if count == 0]
    heapq.heapify(ready)
    running: list[tuple[float, str]] = []
    now = 0.0
    while ready or running:
        while ready and len(running) < workers:
            _, task_id = heapq.heappop(ready)
            heapq.heappush(running, (now + durations[task_id], task_id))
        now = running[0][0]
        while running and running[0][0] == now:
            _, done = heapq.heappop(running)
            for succ in successors[done]:
                pending[succ] -= 1
                if pending[succ] == 0:
                    heapq.heappush(ready, (-levels[succ], succ))
    return now


def _report(graph: tuple[TaskWave, ...], levels: list[dict[str, float]], workers: int) -> SpeedupReport:
    timings: list[WaveTiming] = []
    lower_bound = 0.0
    for wave, wave_levels in zip(graph, levels):
        work = math.fsum(task.duration for task in wave.tasks)
        critical = max(wave_levels.values())
        timings.append(WaveTiming(wave.wave_id, work, critical, _schedule_wave(wave, wave_levels, workers)))
        lower_bound += max(critical, work / workers)
    sequential = math.fsum(timing.work for timing in timings)
    critical_path = math.fsum(timing.critical_path for timing in timings)
    makespan = math.fsum(timing.makespan for timing in timings)
    speedup = sequential / makespan
    # A list schedule never beats linear speedup; clamp float noise before Karp-Flatt.
    serial_fraction = karp_flatt_serial_fraction(min(speedup, workers), workers) if workers > 1 else None
    return SpeedupReport(
        workers=workers,
        sequential_time=sequential,
        critical_path=critical_path,
        parallel_makespan=makespan,
        lower_bound_makespan=lower_bound,
        speedup=speedup,
        efficiency=speedup / workers,
        speedup_ceiling=sequential / critical_path,
        serial_fraction=serial_fraction,
        waves=tuple(timings),
    )


def model_speedup(waves: Sequence[TaskWave], workers: int) -> SpeedupReport:
    """Compare sequential execution of ``waves`` with ``workers`` concurrent workers.

    Raises :class:`TypeError` for wrongly typed input and :class:`ValueError`
    for an empty graph, duplicate ids, unknown or forward dependencies,
    dependency cycles or a worker count below one.
    """
    count = _require_workers(workers)
    graph = _validate_graph(waves)
    return _report(graph, [_bottom_levels(wave) for wave in graph], count)


def compare_worker_counts(waves: Sequence[TaskWave], worker_counts: Iterable[int]) -> tuple[SpeedupReport, ...]:
    """One :class:`SpeedupReport` per distinct worker count, in ascending order."""
    if isinstance(worker_counts, (str, bytes)) or not isinstance(worker_counts, Iterable):
        raise TypeError("worker_counts must be an iterable of integers")
    counts = sorted({_require_workers(count, "worker count") for count in worker_counts})
    if not counts:
        raise ValueError("worker_counts must contain at least one worker count")
    graph = _validate_graph(waves)
    levels = [_bottom_levels(wave) for wave in graph]
    return tuple(_report(graph, levels, count) for count in counts)


def render_speedup_markdown(reports: Sequence[SpeedupReport], title: str = "Parallel wave speedup") -> str:
    """Render reports as a Markdown table signed by :data:`SIGNATURE`."""
    rows = tuple(reports)
    if not rows:
        raise ValueError("reports must contain at least one SpeedupReport")
    for report in rows:
        if not isinstance(report, SpeedupReport):
            raise TypeError(f"reports holds a non-SpeedupReport item {report!r}")
    _require_id(title, "title")
    lines = [
        f"# {title}",
        "",
        f"Sequential time: {rows[0].sequential_time:.3f}; "
        f"critical path: {rows[0].critical_path:.3f}; "
        f"speedup ceiling: {rows[0].speedup_ceiling:.3f}x",
        "",
        "| workers | makespan | lower bound | speedup | efficiency | serial fraction |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in rows:
        serial = "n/a" if report.serial_fraction is None else f"{report.serial_fraction:.3f}"
        lines.append(
            f"| {report.workers} | {report.parallel_makespan:.3f} | {report.lower_bound_makespan:.3f} "
            f"| {report.speedup:.3f}x | {report.efficiency:.1%} | {serial} |"
        )
    lines.extend(["", f"-- {SIGNATURE}", ""])
    return "\n".join(lines)
