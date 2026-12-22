"""Verification-flake retry multiplier over replay cohorts (pure stdlib).

Each record is one execution of a test command, a mapping (as loaded from
JSONL) with:

``cohort_id``
    Non-empty string naming the replay cohort, for example a batch of Graded
    deliveries against a public repo or a private repo.
``run_id``
    Non-empty string or non-bool integer naming one verification of one fixed
    revision.  Retries of that verification share it.
``command``
    Non-empty string, the test command.  Commands are compared verbatim.
``passed``
    Boolean outcome of the execution.
``wall_seconds``
    Finite non-negative ``int`` or ``float`` wall-clock duration.

Extra keys are ignored.

A *verification run* is all executions sharing ``(cohort_id, run_id,
command)``.  It is *flaky* when it holds both a passing and a failing
execution, since the outcome changed while the revision did not.  A run that
only ever fails is a consistent failure, not a flake.  A command is *unstable*
when at least one of its runs, in any cohort, is flaky.

For any slice of the records (everything, one cohort or one command):

``retry_multiplier``
    Executions divided by verification runs.
``wasted_wall_seconds``
    Wall seconds of the failing executions inside flaky runs.
``wall_time_multiplier``
    Total wall seconds divided by total less wasted wall seconds, or ``None``
    when that difference is zero.

``retry_multiplier`` counts every repeat, flaky or not, and is ``None`` for an
empty slice.  Results do not depend on the order of the records.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["FlakeCost", "FlakeRetryCostReport", "calculate_flake_retry_cost"]


@dataclass(frozen=True)
class FlakeCost:
    """Retry cost of one slice of the records.

    ``name`` is the command or cohort id, and ``""`` for the overall totals.
    """

    name: str
    executions: int
    verification_runs: int
    flaky_runs: int
    total_wall_seconds: float
    wasted_wall_seconds: float
    retry_multiplier: float | None
    wall_time_multiplier: float | None

    @property
    def flake_rate(self) -> float | None:
        """``flaky_runs / verification_runs``, or ``None`` when there are no runs."""
        return self.flaky_runs / self.verification_runs if self.verification_runs else None


@dataclass(frozen=True)
class FlakeRetryCostReport:
    """Overall, per-cohort and per-command retry cost.

    ``cohorts`` is ordered by cohort id.  ``commands`` is ordered by wasted
    wall seconds (largest first), then command.
    """

    overall: FlakeCost
    cohorts: tuple[FlakeCost, ...]
    commands: tuple[FlakeCost, ...]

    @property
    def unstable_commands(self) -> tuple[str, ...]:
        """Commands with at least one flaky run, in ``commands`` order."""
        return tuple(cost.name for cost in self.commands if cost.flaky_runs)


# One verification run: (passed, wall_seconds) per execution.
_Run = list[tuple[bool, float]]


def calculate_flake_retry_cost(records: Iterable[Mapping[str, Any]]) -> FlakeRetryCostReport:
    """Build the flake retry cost report for execution ``records``.

    Raises :class:`TypeError` for a record or field of the wrong type and
    :class:`ValueError` for a missing field, an empty identifier or command,
    or a negative or non-finite duration.
    """
    runs: dict[tuple[str, str | int, str], _Run] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        key = (
            _text(record, "cohort_id", index),
            _run_id(record, index),
            _text(record, "command", index),
        )
        runs.setdefault(key, []).append((_passed(record, index), _wall_seconds(record, index)))

    by_cohort: dict[str, list[_Run]] = {}
    by_command: dict[str, list[_Run]] = {}
    for (cohort_id, _, command), run in runs.items():
        by_cohort.setdefault(cohort_id, []).append(run)
        by_command.setdefault(command, []).append(run)

    commands = [_cost(name, group) for name, group in by_command.items()]
    commands.sort(key=lambda cost: (-cost.wasted_wall_seconds, cost.name))
    return FlakeRetryCostReport(
        overall=_cost("", list(runs.values())),
        cohorts=tuple(_cost(name, by_cohort[name]) for name in sorted(by_cohort)),
        commands=tuple(commands),
    )


def _cost(name: str, runs: list[_Run]) -> FlakeCost:
    useful: list[float] = []
    wasted: list[float] = []
    flaky_runs = 0
    for run in runs:
        flaky = len({passed for passed, _ in run}) == 2
        flaky_runs += flaky
        for passed, seconds in run:
            (wasted if flaky and not passed else useful).append(seconds)
    executions = len(useful) + len(wasted)
    total_seconds = math.fsum(useful + wasted)
    useful_seconds = math.fsum(useful)
    return FlakeCost(
        name=name,
        executions=executions,
        verification_runs=len(runs),
        flaky_runs=flaky_runs,
        total_wall_seconds=total_seconds,
        wasted_wall_seconds=math.fsum(wasted),
        retry_multiplier=executions / len(runs) if runs else None,
        wall_time_multiplier=total_seconds / useful_seconds if useful_seconds else None,
    )


def _required(record: Mapping[str, Any], name: str, index: int) -> Any:
    if name not in record:
        raise ValueError(f"record {index} is missing {name!r}")
    return record[name]


def _text(record: Mapping[str, Any], name: str, index: int) -> str:
    value = _required(record, name, index)
    if not isinstance(value, str):
        raise TypeError(f"record {index}: {name} must be a str, got {type(value).__name__}")
    if not value:
        raise ValueError(f"record {index}: {name} must not be empty")
    return value


def _run_id(record: Mapping[str, Any], index: int) -> str | int:
    value = _required(record, "run_id", index)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"record {index}: run_id must be a str or int, got {type(value).__name__}")
    if value == "":
        raise ValueError(f"record {index}: run_id must not be empty")
    return value


def _passed(record: Mapping[str, Any], index: int) -> bool:
    value = _required(record, "passed", index)
    if not isinstance(value, bool):
        raise TypeError(f"record {index}: passed must be a bool, got {type(value).__name__}")
    return value


def _wall_seconds(record: Mapping[str, Any], index: int) -> float:
    value = _required(record, "wall_seconds", index)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"record {index}: wall_seconds must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"record {index}: wall_seconds must be finite and non-negative, got {value!r}")
    return float(value)
