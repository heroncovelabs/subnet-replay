"""Greedy LPT shard balancer for replay benchmark test cases.

Stdlib only. :func:`balance_shards` partitions replay test cases (for example
from public repo and private repo benchmark suites) across ``workers`` shards
using the longest-processing-time-first heuristic:

1. cases are sorted by duration, longest first, ties broken by ascending
   case id;
2. each case is assigned to the shard with the smallest current load, ties
   broken by the lowest shard index.

The result is fully deterministic for a given input and its makespan (the
load of the busiest shard) is guaranteed to be at most
``(4/3 - 1/(3 * workers))`` times the optimal makespan.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "Shard",
    "ShardPlan",
    "balance_shards",
]


@dataclass(frozen=True)
class Shard:
    """One worker's share of the cases, in assignment order."""

    index: int
    case_ids: tuple[str, ...]
    load_seconds: float


@dataclass(frozen=True)
class ShardPlan:
    """Outcome of :func:`balance_shards`.

    ``shards`` holds exactly ``workers`` entries ordered by index; shards may
    be empty when there are fewer cases than workers. ``lower_bound_seconds``
    is ``max(total / workers, longest case)``, a bound no schedule can beat.
    """

    shards: tuple[Shard, ...]
    total_seconds: float
    makespan_seconds: float
    lower_bound_seconds: float

    @property
    def worker_count(self) -> int:
        return len(self.shards)

    @property
    def case_count(self) -> int:
        return sum(len(shard.case_ids) for shard in self.shards)

    @property
    def imbalance_ratio(self) -> float:
        """Makespan divided by the lower bound; ``1.0`` when there is no work."""
        if self.lower_bound_seconds == 0:
            return 1.0
        return self.makespan_seconds / self.lower_bound_seconds

    def shard_of(self, case_id: str) -> int:
        """Return the index of the shard holding ``case_id``."""
        for shard in self.shards:
            if case_id in shard.case_ids:
                return shard.index
        raise KeyError(case_id)


def balance_shards(durations: Mapping[str, float], workers: int) -> ShardPlan:
    """Partition ``durations`` (case id -> seconds) across ``workers`` shards.

    Raises :class:`TypeError` or :class:`ValueError` for a non-mapping input,
    empty or non-string case ids, durations that are not finite non-negative
    numbers, and a worker count that is not a positive integer.
    """
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError(f"workers must be an int, got {workers!r}")
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers!r}")
    if not isinstance(durations, Mapping):
        raise TypeError("durations must be a mapping of case id to seconds")
    for case_id, duration in durations.items():
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"case id must be a non-empty string, got {case_id!r}")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)):
            raise TypeError(f"duration of {case_id!r} must be a number, got {duration!r}")
        if not math.isfinite(duration) or duration < 0:
            raise ValueError(f"duration of {case_id!r} must be finite and >= 0, got {duration!r}")

    ordered = sorted(durations, key=lambda case_id: (-durations[case_id], case_id))
    assigned: list[list[str]] = [[] for _ in range(workers)]
    loads = [0.0] * workers
    heap = [(0.0, index) for index in range(workers)]
    for case_id in ordered:
        load, index = heapq.heappop(heap)
        assigned[index].append(case_id)
        loads[index] = load + durations[case_id]
        heapq.heappush(heap, (loads[index], index))

    total = math.fsum(durations.values())
    longest = max(durations.values(), default=0.0)
    return ShardPlan(
        shards=tuple(
            Shard(index=index, case_ids=tuple(assigned[index]), load_seconds=loads[index])
            for index in range(workers)
        ),
        total_seconds=total,
        makespan_seconds=max(loads),
        lower_bound_seconds=max(total / workers, float(longest)),
    )
