"""Bisect a linear history of replay runs to the first failing run.

Stdlib only. ``runs`` is ordered from oldest (known good) to newest (known
bad) and each run is opaque: it is only ever handed to the injected
``is_regression`` predicate, which returns ``True`` when the run fails and
``False`` when it passes.

The first run is probed first, then the last, then midpoints of the remaining
passing/failing bracket. No run is probed twice, and a history of ``n`` runs
costs at most ``2 + ceil(log2(n - 1))`` probes.

A monotonic history passes up to some run and fails from the next run on.
Histories whose endpoints contradict this (the first run fails or the last run
passes) are refused. Because the number of probes is logarithmic, a flaky or
non-monotonic stretch between two good and bad endpoints cannot be detected:
the result is then one pass-to-fail boundary, not necessarily the earliest.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Iterable

__all__ = ["BisectResult", "bisect_regression"]


@dataclass(frozen=True)
class BisectResult:
    """The pass-to-fail boundary of a run history.

    ``first_failing_index`` and ``last_passing_index`` are adjacent positions
    in ``runs``. ``probes`` lists the positions handed to the predicate, in
    the order they were evaluated.
    """

    first_failing_index: int
    last_passing_index: int
    probes: tuple[int, ...]


def bisect_regression(runs: Iterable[Any], is_regression: Callable[[Any], bool]) -> BisectResult:
    """Find where ``runs`` turns from passing to failing.

    Raises :class:`TypeError` when ``runs`` is not an iterable of runs,
    ``is_regression`` is not callable, or it returns something other than a
    ``bool``. Raises :class:`ValueError` when there are fewer than two runs,
    the first run fails, or the last run passes. Exceptions raised by
    ``is_regression`` propagate unchanged.
    """
    if runs is None or isinstance(runs, (str, bytes, Mapping)):
        raise TypeError(f"runs must be an iterable of runs, got {type(runs).__name__}")
    if not callable(is_regression):
        raise TypeError(f"is_regression must be callable, got {type(is_regression).__name__}")
    history = list(runs)
    if len(history) < 2:
        raise ValueError(f"at least two runs are required, got {len(history)}")

    probes: list[int] = []

    def fails(index: int) -> bool:
        probes.append(index)
        verdict = is_regression(history[index])
        if not isinstance(verdict, bool):
            raise TypeError(f"run {index}: is_regression must return a bool, got {type(verdict).__name__}")
        return verdict

    passing, failing = 0, len(history) - 1
    if fails(passing):
        raise ValueError(f"non-monotonic history: first run (index {passing}) must pass")
    if not fails(failing):
        raise ValueError(f"non-monotonic history: last run (index {failing}) must fail")

    while failing - passing > 1:
        middle = (passing + failing) // 2
        if fails(middle):
            failing = middle
        else:
            passing = middle

    return BisectResult(first_failing_index=failing, last_passing_index=passing, probes=tuple(probes))
