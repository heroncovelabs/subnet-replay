"""Retry survival curve over redacted replay ledgers (pure stdlib).

The curve answers "how likely is a task to be accepted within its first
``k`` attempts?" for ``k`` in ``1 .. max_attempts`` (attempts 1, 2 and 3 by
default), which is the evidence needed to choose a retry cutoff policy.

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

A task is *accepted at* attempt ``k`` when its earliest accepted attempt has
index ``k``.  Acceptances after ``max_attempts`` fall outside the curve: the
task still counts towards ``task_count`` and survives every point, and it is
tallied in ``accepted_beyond_window``.

``SurvivalPoint``
    One record per attempt index ``k``, in ascending order:

    ``attempt_index``
        The 1-based attempt index ``k``.
    ``accepted_at``
        Tasks first accepted at attempt ``k``.
    ``at_risk``
        Tasks not accepted before attempt ``k`` (``task_count`` at ``k = 1``).
    ``cumulative_accepted``
        Tasks first accepted at an attempt ``<= k``.
    ``cumulative_acceptance``
        ``cumulative_accepted / task_count``.
    ``survival``
        ``1 - cumulative_acceptance``, the share of tasks still unaccepted
        after ``k`` attempts.
    ``conditional_acceptance``
        ``accepted_at / at_risk``, the chance that attempt ``k`` succeeds given
        every earlier attempt failed, or ``None`` when nothing was at risk.
    ``marginal_gain``
        ``accepted_at / task_count``, the lift in cumulative acceptance that
        attempt ``k`` contributes.

``RetrySurvivalCurve``
    The deterministic report returned by :func:`analyzeRetrySurvivalCurve`,
    holding ``total_attempts``, ``task_count``, ``max_attempts``,
    ``accepted_beyond_window`` and the ``points`` tuple.  Its
    :meth:`~RetrySurvivalCurve.recommended_cutoff` method returns the number
    of attempts worth allowing for a given minimum marginal gain.

Tasks are identified by ``task_id`` and attempts by their ``attempt_index``,
so the report does not depend on the order of the records.  Rates are computed
with exact fractions and converted to ``float`` once, so identical inputs
always yield identical reports.  An empty ledger yields points with zero
counts and ``None`` rates.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "RetrySurvivalCurve",
    "SurvivalPoint",
    "analyzeRetrySurvivalCurve",
]

DEFAULT_MAX_ATTEMPTS = 3


@dataclass(frozen=True)
class SurvivalPoint:
    """Survival curve values after one 1-based attempt index."""

    attempt_index: int
    accepted_at: int
    at_risk: int
    cumulative_accepted: int
    task_count: int

    @property
    def cumulative_acceptance(self) -> float | None:
        """Share of tasks accepted within ``attempt_index`` attempts, ``None`` without tasks."""
        return _rate(self.cumulative_accepted, self.task_count)

    @property
    def survival(self) -> float | None:
        """Share of tasks still unaccepted after ``attempt_index`` attempts, ``None`` without tasks."""
        return _rate(self.task_count - self.cumulative_accepted, self.task_count)

    @property
    def conditional_acceptance(self) -> float | None:
        """Chance this attempt succeeds after earlier failures, ``None`` when nothing was at risk."""
        return _rate(self.accepted_at, self.at_risk)

    @property
    def marginal_gain(self) -> float | None:
        """Lift in cumulative acceptance from this attempt, ``None`` without tasks."""
        return _rate(self.accepted_at, self.task_count)


@dataclass(frozen=True)
class RetrySurvivalCurve:
    """Deterministic retry survival curve over ``1 .. max_attempts``."""

    total_attempts: int
    task_count: int
    max_attempts: int
    accepted_beyond_window: int
    points: tuple[SurvivalPoint, ...]

    @property
    def cumulative_acceptance(self) -> tuple[float | None, ...]:
        """Cumulative acceptance probability per attempt index, in ascending order."""
        return tuple(point.cumulative_acceptance for point in self.points)

    def recommended_cutoff(self, min_marginal_gain: float) -> int:
        """Return how many attempts to allow before giving up on a task.

        The cutoff is the last attempt index whose marginal gain is at least
        ``min_marginal_gain`` and is never below ``1``: the first attempt is
        always made.  Retries past the cutoff each add less than the threshold
        to the cumulative acceptance probability.

        Raises :class:`TypeError` for a non-numeric threshold and
        :class:`ValueError` for a threshold outside ``[0, 1]``.
        """
        if isinstance(min_marginal_gain, bool) or not isinstance(min_marginal_gain, (int, float)):
            raise TypeError(
                f"min_marginal_gain must be a number, got {type(min_marginal_gain).__name__}"
            )
        if not 0 <= min_marginal_gain <= 1:
            raise ValueError(f"min_marginal_gain must be within [0, 1], got {min_marginal_gain!r}")
        threshold = Fraction(min_marginal_gain)
        cutoff = 1
        for point in self.points:
            if point.task_count and Fraction(point.accepted_at, point.task_count) >= threshold:
                cutoff = point.attempt_index
        return cutoff


def _rate(numerator: int, denominator: int) -> float | None:
    return None if not denominator else float(Fraction(numerator, denominator))


def analyzeRetrySurvivalCurve(
    attempts: Iterable[Any], max_attempts: int = DEFAULT_MAX_ATTEMPTS
) -> RetrySurvivalCurve:
    """Compute the retry survival curve for ledger ``attempts``.

    ``attempts`` is any iterable of mappings or objects exposing the fields
    ``task_id``, ``attempt_index`` and ``accepted`` as keys or attributes.
    ``max_attempts`` is the number of curve points, ``3`` by default.

    Raises :class:`TypeError` when ``attempts`` is not an iterable of mappings
    or objects, ``max_attempts`` is not an int or a record holds a wrong-typed
    value, and :class:`ValueError` for a non-positive ``max_attempts``,
    missing fields, a blank ``task_id``, a non-positive ``attempt_index`` or a
    task whose ``attempt_index`` repeats (such a ledger is ambiguous).
    """
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int):
        raise TypeError(f"max_attempts must be an int, got {type(max_attempts).__name__}")
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts!r}")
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
            raise ValueError(f"record {position}: duplicate entry for task {task_id!r} attempt {index}")
        per_task[index] = accepted

    accepted_at = [0] * (max_attempts + 1)
    accepted_beyond_window = 0
    for per_task in verdicts.values():
        accepted_indices = [index for index, accepted in per_task.items() if accepted]
        if not accepted_indices:
            continue
        first_acceptance = min(accepted_indices)
        if first_acceptance <= max_attempts:
            accepted_at[first_acceptance] += 1
        else:
            accepted_beyond_window += 1

    task_count = len(verdicts)
    points = []
    cumulative = 0
    for index in range(1, max_attempts + 1):
        at_risk = task_count - cumulative
        cumulative += accepted_at[index]
        points.append(SurvivalPoint(index, accepted_at[index], at_risk, cumulative, task_count))
    return RetrySurvivalCurve(
        total_attempts=len(records),
        task_count=task_count,
        max_attempts=max_attempts,
        accepted_beyond_window=accepted_beyond_window,
        points=tuple(points),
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
