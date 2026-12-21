"""Single-UID multi-worker scaling efficiency curve (pure Python stdlib).

Measures how accepted-job throughput of one subnet UID scales when the same
workload is run with 1, 2, 3 and 5 concurrent workers.

Each run is a mapping or an object exposing the same attributes:

``worker_count``
    Non-bool ``int``; must be one of :data:`WORKER_COUNTS`.
``accepted_jobs``
    Non-bool ``int >= 0``: jobs Graded as accepted during the run.
``elapsed_seconds``
    Finite ``int``/``float > 0`` (``bool`` rejected): wall-clock run length.
``subnet_uid``
    Optional non-bool ``int >= 0``.  When present (and not ``None``) it must
    equal the UID the curve is built for.

Any other keys are ignored and never reach the result or error messages.

Several runs with the same worker count are pooled: their accepted jobs and
elapsed seconds are summed before the rate is taken.  For every worker count
``n`` the curve reports

* ``jobs_per_hour``: accepted jobs per hour, ``3600 * accepted / seconds``;
* ``jobs_per_worker_hour``: ``jobs_per_hour / n``;
* ``speedup``: ``jobs_per_hour / baseline`` where the baseline is the
  1-worker ``jobs_per_hour``;
* ``efficiency``: ``speedup / n`` (``1.0`` is perfect linear scaling).

Every worker count in :data:`WORKER_COUNTS` needs at least one run, and the
1-worker baseline must have accepted at least one job, otherwise speedup and
efficiency are undefined.  The result depends only on the set of runs, never
on their order.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "WORKER_COUNTS",
    "ThroughputPoint",
    "ThroughputCurve",
    "build_throughput_curve",
]

#: Concurrent worker counts the curve is measured at, in ascending order.
WORKER_COUNTS = (1, 2, 3, 5)

SECONDS_PER_HOUR = 3600

_MISSING = object()


@dataclass(frozen=True)
class ThroughputPoint:
    """Pooled accepted-job throughput at one concurrent worker count."""

    worker_count: int
    run_count: int
    accepted_jobs: int
    elapsed_seconds: float
    jobs_per_hour: float
    jobs_per_worker_hour: float
    speedup: float
    efficiency: float

    def to_dict(self) -> dict[str, Any]:
        """The point as a plain dict with a fixed key order."""
        return {
            "worker_count": self.worker_count,
            "run_count": self.run_count,
            "accepted_jobs": self.accepted_jobs,
            "elapsed_seconds": self.elapsed_seconds,
            "jobs_per_hour": self.jobs_per_hour,
            "jobs_per_worker_hour": self.jobs_per_worker_hour,
            "speedup": self.speedup,
            "efficiency": self.efficiency,
        }


@dataclass(frozen=True)
class ThroughputCurve:
    """Scaling curve of one subnet UID, one point per worker count."""

    subnet_uid: int
    points: tuple[ThroughputPoint, ...]

    def point(self, worker_count: int) -> ThroughputPoint:
        """The point measured at ``worker_count`` workers."""
        for candidate in self.points:
            if candidate.worker_count == worker_count:
                return candidate
        raise KeyError(f"no point for worker_count {worker_count!r}")

    @property
    def peak_point(self) -> ThroughputPoint:
        """The point with the highest ``jobs_per_hour`` (fewest workers on ties)."""
        return max(self.points, key=lambda p: (p.jobs_per_hour, -p.worker_count))

    @property
    def min_efficiency(self) -> float:
        """The lowest scaling efficiency on the curve."""
        return min(p.efficiency for p in self.points)

    def to_dict(self) -> dict[str, Any]:
        """The curve as a plain dict with a fixed key order."""
        return {
            "subnet_uid": self.subnet_uid,
            "points": [p.to_dict() for p in self.points],
            "peak_worker_count": self.peak_point.worker_count,
            "min_efficiency": self.min_efficiency,
        }


def build_throughput_curve(subnet_uid: int, runs: Iterable[Any]) -> ThroughputCurve:
    """Build the scaling curve of ``subnet_uid`` from ``runs``.

    See the module docstring for the run format and the derived metrics.
    Raises :class:`TypeError` when ``subnet_uid`` is not an int or ``runs`` is
    not an iterable of mappings or objects, and :class:`ValueError` for
    malformed runs, runs of another UID, missing worker counts or a 1-worker
    baseline without accepted jobs.
    """
    if isinstance(subnet_uid, bool) or not isinstance(subnet_uid, int):
        raise TypeError(f"subnet_uid must be an int, got {type(subnet_uid).__name__}")
    if subnet_uid < 0:
        raise ValueError(f"subnet_uid must be >= 0, got {subnet_uid!r}")
    if runs is None or isinstance(runs, (str, bytes, Mapping)):
        raise TypeError(f"runs must be an iterable of mappings or objects, got {type(runs).__name__}")
    try:
        iterator = iter(runs)
    except TypeError:
        raise TypeError(
            f"runs must be an iterable of mappings or objects, got {type(runs).__name__}"
        ) from None

    run_counts: dict[int, int] = {}
    accepted: dict[int, int] = {}
    seconds: dict[int, float] = {}
    for index, run in enumerate(iterator):
        workers, jobs, elapsed = _parse_run(run, index, subnet_uid)
        run_counts[workers] = run_counts.get(workers, 0) + 1
        accepted[workers] = accepted.get(workers, 0) + jobs
        seconds[workers] = seconds.get(workers, 0.0) + elapsed

    missing = [str(n) for n in WORKER_COUNTS if n not in run_counts]
    if missing:
        raise ValueError(f"missing runs for worker counts: {', '.join(missing)}")

    rates = {n: SECONDS_PER_HOUR * accepted[n] / seconds[n] for n in WORKER_COUNTS}
    baseline = rates[WORKER_COUNTS[0]]
    if baseline == 0:
        raise ValueError("1-worker baseline has no accepted jobs; scaling efficiency is undefined")

    points = []
    for n in WORKER_COUNTS:
        speedup = rates[n] / baseline
        points.append(
            ThroughputPoint(
                worker_count=n,
                run_count=run_counts[n],
                accepted_jobs=accepted[n],
                elapsed_seconds=seconds[n],
                jobs_per_hour=rates[n],
                jobs_per_worker_hour=rates[n] / n,
                speedup=speedup,
                efficiency=speedup / n,
            )
        )
    return ThroughputCurve(subnet_uid=subnet_uid, points=tuple(points))


def _parse_run(run: Any, index: int, subnet_uid: int) -> tuple[int, int, float]:
    """Return ``(worker_count, accepted_jobs, elapsed_seconds)`` for one run."""
    label = f"run {index}"

    workers = _field(run, "worker_count", label)
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise ValueError(f"{label}: worker_count must be an int, got {type(workers).__name__}")
    if workers not in WORKER_COUNTS:
        allowed = ", ".join(str(n) for n in WORKER_COUNTS)
        raise ValueError(f"{label}: worker_count must be one of {allowed}, got {workers!r}")

    jobs = _field(run, "accepted_jobs", label)
    if isinstance(jobs, bool) or not isinstance(jobs, int):
        raise ValueError(f"{label}: accepted_jobs must be an int, got {type(jobs).__name__}")
    if jobs < 0:
        raise ValueError(f"{label}: accepted_jobs must be >= 0, got {jobs!r}")

    elapsed = _field(run, "elapsed_seconds", label)
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
        raise ValueError(
            f"{label}: elapsed_seconds must be a number, got {type(elapsed).__name__}"
        )
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError(f"{label}: elapsed_seconds must be finite and > 0, got {elapsed!r}")

    uid = _field(run, "subnet_uid", label, required=False)
    if uid is not _MISSING and uid is not None:
        if isinstance(uid, bool) or not isinstance(uid, int):
            raise ValueError(f"{label}: subnet_uid must be an int, got {type(uid).__name__}")
        if uid != subnet_uid:
            raise ValueError(f"{label}: subnet_uid {uid!r} does not match curve UID {subnet_uid!r}")

    return workers, jobs, float(elapsed)


def _field(run: Any, name: str, label: str, *, required: bool = True) -> Any:
    if isinstance(run, Mapping):
        value = run.get(name, _MISSING)
    elif run is None or isinstance(run, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(run).__name__}")
    else:
        value = getattr(run, name, _MISSING)
    if required and (value is _MISSING or value is None):
        raise ValueError(f"{label}: missing '{name}'")
    return value
