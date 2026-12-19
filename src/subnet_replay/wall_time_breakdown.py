"""Decompose replay job wall time into phases per anonymized cohort (pure stdlib).

Traces may be mappings or objects supplying:

``cohort``
    A non-empty string identifying the (already anonymized) cohort.
``queue_wait_s``, ``setup_s``, ``execution_s``, ``verification_s``, ``grading_s``
    Durations in seconds (finite, non-negative ``int``/``float``) of the queue
    wait, environment setup, execution, verification and independent grading
    phases of one replay job.

:func:`summarize_wall_time_phases` totals each phase per cohort; a job's wall
time is the sum of its phases. The dominant (bottleneck) phase of a cohort is
the one with the largest total; ties go to the phase listed first in
:data:`PHASES`, and a cohort with zero total wall time has no dominant phase.
Totals use :func:`math.fsum` and results are ordered by cohort, so identical
inputs always yield identical output.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["PHASES", "PhaseBreakdown", "summarize_wall_time_phases"]

PHASES = ("queue_wait", "setup", "execution", "verification", "grading")

_MISSING = object()


@dataclass(frozen=True)
class PhaseBreakdown:
    """Total seconds spent in each phase by the jobs of one cohort."""

    cohort: str
    job_count: int
    queue_wait_s: float
    setup_s: float
    execution_s: float
    verification_s: float
    grading_s: float
    wall_time_s: float
    dominant_phase: str | None

    @property
    def mean_wall_time_s(self) -> float:
        return self.wall_time_s / self.job_count

    def phase_totals(self) -> dict[str, float]:
        """Return total seconds per phase, keyed in :data:`PHASES` order."""
        return {phase: getattr(self, f"{phase}_s") for phase in PHASES}

    def phase_shares(self) -> dict[str, float]:
        """Return each phase's fraction of wall time (all 0.0 when it is zero)."""
        totals = self.phase_totals()
        if self.wall_time_s == 0:
            return {phase: 0.0 for phase in totals}
        return {phase: seconds / self.wall_time_s for phase, seconds in totals.items()}


def summarize_wall_time_phases(traces: Iterable[Any]) -> list[PhaseBreakdown]:
    """Compute one :class:`PhaseBreakdown` per cohort, ordered by cohort.

    Raises :class:`ValueError` for missing or invalid trace values and
    :class:`TypeError` for a non-iterable ``traces``.
    """
    if traces is None or isinstance(traces, (str, bytes, Mapping)):
        raise TypeError("traces must be an iterable of traces")

    durations: dict[str, list[tuple[float, ...]]] = {}
    for index, trace in enumerate(traces):
        cohort = _field(trace, index, "cohort")
        if not isinstance(cohort, str) or not cohort.strip():
            raise ValueError(f"trace {index}: cohort must be a non-empty string")
        phases = tuple(_duration(trace, index, f"{phase}_s") for phase in PHASES)
        durations.setdefault(cohort, []).append(phases)

    return [_build_breakdown(cohort, durations[cohort]) for cohort in sorted(durations)]


def _build_breakdown(cohort: str, jobs: list[tuple[float, ...]]) -> PhaseBreakdown:
    totals = [math.fsum(column) for column in zip(*jobs)]
    wall_time = math.fsum(seconds for job in jobs for seconds in job)
    dominant = None
    if wall_time > 0:
        dominant = PHASES[max(range(len(PHASES)), key=lambda i: (totals[i], -i))]
    return PhaseBreakdown(
        cohort,
        len(jobs),
        *totals,
        wall_time_s=wall_time,
        dominant_phase=dominant,
    )


def _duration(trace: Any, index: int, name: str) -> float:
    value = _field(trace, index, name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"trace {index}: {name} must be a number of seconds")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"trace {index}: {name} must be finite and non-negative, got {value!r}")
    return float(value)


def _field(trace: Any, index: int, name: str) -> Any:
    if isinstance(trace, Mapping):
        value = trace.get(name, _MISSING)
    else:
        value = getattr(trace, name, _MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"trace {index}: missing required field {name!r}")
    return value
