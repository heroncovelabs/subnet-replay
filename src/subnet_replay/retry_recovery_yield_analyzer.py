"""Retry recovery yield analysis over redacted replay ledgers (pure stdlib).

Each ledger record is one delivery attempt, a mapping or an object exposing
the same attributes:

``task_id``
    Non-empty string or non-bool integer naming the task the attempt works
    towards.  All attempts of one task share it.
``attempt_index``
    Positive 1-based position of the attempt within its task: the first try
    is ``1``, the first retry is ``2``, and so on.  ``bool`` is rejected.
``accepted``
    Boolean verdict for the attempt.

Every field is read from a mapping key or, failing that, from an attribute of
the same name.  Unrecognised extra keys (hotkeys, payloads, secrets) are
ignored and never reach the result or error messages.

A task is *eligible* at an attempt index when it has a rejected attempt at a
strictly smaller attempt index, i.e. the task was retried towards that
index.  Eligible tasks are counted once per task.  A task is *recovered* at an
attempt index when its earliest accepted attempt is at that index and the task
is eligible there, so the accepted attempt follows at least one rejection.
A task with at least one rejected attempt is *retried*; a task recovered at
some attempt index is a *retried task that eventually succeeded*.

``RetryAttemptYield``
    One record per attempt index, in ascending order:

    ``attempt_index``
        The 1-based attempt index.
    ``eligible_tasks``
        Tasks with a rejected attempt at a smaller attempt index.
    ``recovered_tasks``
        Tasks whose earliest accepted attempt is at this index after an
        earlier rejection.
    ``yield_rate``
        ``recovered_tasks / eligible_tasks`` as a ``float``, or ``None`` when
        no task was eligible.

``RetryRecoveryYieldReport``
    The deterministic report returned by :func:`analyzeRetryRecoveryYield`:

    ``total_attempts``
        Number of ledger records.
    ``task_count``
        Number of distinct ``task_id`` values.
    ``retried_tasks``
        Number of tasks that have at least one rejected attempt.
    ``recovered_tasks``
        Number of those retried tasks that were eventually accepted.
    ``attempt_indices``, ``eligible_by_attempt``, ``recovered_by_attempt``,
    ``yield_rates``
        Per-attempt tuples spanning every index from ``1`` through the highest
        attempt index seen, sharing one ascending order.  An index with no
        eligible tasks has a ``None`` yield.
    ``recovery_yield`` (property)
        ``recovered_tasks / retried_tasks``, the fraction of retried tasks
        that eventually succeeded, or ``None`` when no task was retried.
    ``by_attempt`` (property)
        Tuple of :class:`RetryAttemptYield`, one per attempt index.

Tasks are identified by ``task_id`` and attempts by their ``attempt_index``,
so the report does not depend on the order of the records.  Rates are computed
with exact fractions and converted to ``float`` once, so identical inputs
always yield identical reports.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "RetryAttemptYield",
    "RetryRecoveryYieldReport",
    "analyzeRetryRecoveryYield",
]


@dataclass(frozen=True)
class RetryAttemptYield:
    """Recovery yield at one 1-based attempt index."""

    attempt_index: int
    eligible_tasks: int
    recovered_tasks: int

    @property
    def yield_rate(self) -> float | None:
        """``recovered_tasks / eligible_tasks``, or ``None`` when nothing was eligible."""
        return _rate(self.recovered_tasks, self.eligible_tasks)


@dataclass(frozen=True)
class RetryRecoveryYieldReport:
    """Deterministic retry recovery yield report.

    ``task_count`` counts every task in the ledger; ``retried_tasks`` counts
    tasks with at least one rejected attempt and ``recovered_tasks`` the
    subset of those that were accepted after a rejection.  Per-attempt tuples
    (``attempt_indices``, ``eligible_by_attempt``, ``recovered_by_attempt``
    and ``yield_rates``) share one ascending order.
    """

    total_attempts: int
    task_count: int
    retried_tasks: int
    recovered_tasks: int
    attempt_indices: tuple[int, ...]
    eligible_by_attempt: tuple[int, ...]
    recovered_by_attempt: tuple[int, ...]
    yield_rates: tuple[float | None, ...]

    @property
    def recovery_yield(self) -> float | None:
        """Fraction of retried tasks that eventually succeeded, ``None`` when no task was retried."""
        return _rate(self.recovered_tasks, self.retried_tasks)

    @property
    def by_attempt(self) -> tuple[RetryAttemptYield, ...]:
        """One :class:`RetryAttemptYield` per attempt index, in ascending order."""
        return tuple(
            RetryAttemptYield(index, eligible, recovered)
            for index, eligible, recovered in zip(
                self.attempt_indices, self.eligible_by_attempt, self.recovered_by_attempt
            )
        )


def _rate(numerator: int, denominator: int) -> float | None:
    return None if not denominator else float(Fraction(numerator, denominator))


def analyzeRetryRecoveryYield(attempts: Iterable[Any]) -> RetryRecoveryYieldReport:
    """Compute the retry recovery yield report for ledger ``attempts``.

    ``attempts`` is any iterable of mappings or objects exposing the fields
    ``task_id``, ``attempt_index`` and ``accepted`` as keys or attributes.

    An empty ``attempts`` yields a report with zero counts, empty per-attempt
    tuples and ``None`` yields.  Raises :class:`TypeError` when ``attempts`` is
    not an iterable of mappings or objects or a record holds a wrong-typed
    value, and :class:`ValueError` for missing fields, a blank ``task_id``, a
    non-positive ``attempt_index`` or a task whose ``attempt_index`` repeats
    (with the same or with a conflicting verdict, since such a ledger is
    ambiguous).
    """
    if attempts is None or isinstance(attempts, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"attempts must be an iterable of mappings or objects, got {type(attempts).__name__}")
    try:
        records = list(attempts)
    except TypeError:
        raise TypeError(
            f"attempts must be an iterable of mappings or objects, got {type(attempts).__name__}"
        ) from None

    # task_id -> attempt_index -> verdict.
    verdicts: dict[Any, dict[int, bool]] = {}
    for position, record in enumerate(records):
        if not isinstance(record, Mapping) and not hasattr(record, "__dict__"):
            raise TypeError(f"record {position} must be a mapping or object, got {type(record).__name__}")
        task_id = _task_id(record, position)
        index = _attempt_index(record, position)
        accepted = _accepted(record, position)
        per_task = verdicts.setdefault(task_id, {})
        if index in per_task:
            if per_task[index] != accepted:
                raise ValueError(
                    f"record {position}: conflicting verdicts for task {task_id!r} attempt {index}"
                )
            raise ValueError(f"record {position}: duplicate entry for task {task_id!r} attempt {index}")
        per_task[index] = accepted

    if not verdicts:
        return RetryRecoveryYieldReport(0, 0, 0, 0, (), (), (), ())

    max_index = max(max(per_task) for per_task in verdicts.values())
    # eligible[i]: tasks with a rejected attempt at some j < i, so the task
    # was retried towards index i.  A task with any rejection is eligible over
    # [first_rejected + 1, max_index], and a task is *retried* when at least
    # one of its attempts was rejected.
    eligible = [0] * (max_index + 1)
    recovered = [0] * (max_index + 1)
    retried_tasks = 0
    recovered_tasks = 0
    for per_task in verdicts.values():
        rejected = [index for index, accepted in per_task.items() if not accepted]
        if not rejected:
            continue
        retried_tasks += 1
        first_rejected = min(rejected)
        for index in range(first_rejected + 1, max_index + 1):
            eligible[index] += 1
        accepted = [index for index, accepted in per_task.items() if accepted]
        if accepted:
            first_acceptance = min(accepted)
            if first_acceptance > first_rejected:
                recovered[first_acceptance] += 1
                recovered_tasks += 1

    indices = tuple(range(1, max_index + 1))
    eligible_by_attempt = tuple(eligible[1:])
    recovered_by_attempt = tuple(recovered[1:])
    yield_rates = tuple(_rate(rec, elig) for elig, rec in zip(eligible_by_attempt, recovered_by_attempt))
    return RetryRecoveryYieldReport(
        total_attempts=len(records),
        task_count=len(verdicts),
        retried_tasks=retried_tasks,
        recovered_tasks=recovered_tasks,
        attempt_indices=indices,
        eligible_by_attempt=eligible_by_attempt,
        recovered_by_attempt=recovered_by_attempt,
        yield_rates=yield_rates,
    )


_MISSING = object()


def _field(record: Any, name: str, position: int) -> Any:
    value = record.get(name, _MISSING) if isinstance(record, Mapping) else getattr(record, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"record {position} is missing {name!r}")
    return value


def _task_id(record: Any, position: int) -> str | int:
    value = _field(record, "task_id", position)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise TypeError(f"record {position}: task_id must be a str or int, got {type(value).__name__}")
    if isinstance(value, str) and not value:
        raise ValueError(f"record {position}: task_id must not be empty")
    return value


def _attempt_index(record: Any, position: int) -> int:
    value = _field(record, "attempt_index", position)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"record {position}: attempt_index must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"record {position}: attempt_index must be >= 1, got {value!r}")
    return value


def _accepted(record: Any, position: int) -> bool:
    value = _field(record, "accepted", position)
    if not isinstance(value, bool):
        raise TypeError(f"record {position}: accepted must be a bool, got {type(value).__name__}")
    return value
