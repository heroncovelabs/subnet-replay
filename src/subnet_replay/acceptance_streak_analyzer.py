"""Rolling acceptance-streak and consecutive-miss analysis for feeder breakers (pure stdlib).

A feeder circuit breaker watches an ordered stream of delivery outcomes and
trips once ``trip_threshold`` consecutive misses are observed; the next
acceptance closes it again, so every maximal miss run of length
``>= trip_threshold`` produces exactly one trip.

Each outcome is a ``bool`` (``True`` = accepted), the int ``0`` or ``1``, or
one of the strings in :data:`OUTCOME_KINDS` (case-insensitive, surrounding
whitespace ignored); only :data:`ACCEPTED` counts as an acceptance, every
other kind is a miss.

:func:`streak_distribution`
    Histograms of maximal acceptance runs and miss runs keyed by run length.
:func:`rolling_acceptance`
    Acceptance rate and longest miss run for every full sliding window.
:func:`expected_false_trips` / :func:`false_trip_probability`
    Trips a *healthy* feeder is expected to produce when each outcome is an
    independent acceptance with probability ``p`` (miss probability
    ``q = 1 - p``). A trip completes at index ``i`` when outcomes
    ``i-k+1 .. i`` all miss and the outcome before them (if any) accepted::

        expected_trips = q**k * (1 + (n - k) * p)    for n >= k, else 0

    The probability of at least one trip is computed exactly with a dynamic
    program over the current miss-run length.
:func:`analyze_acceptance_streaks`
    Combines the above into an :class:`AcceptanceStreakReport` comparing
    observed trips against the expected false-trip count; the baseline
    acceptance probability defaults to the observed acceptance rate.

All results are deterministic: identical inputs yield identical output.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ACCEPTED",
    "MISSED",
    "OUTCOME_KINDS",
    "REJECTED",
    "TIMED_OUT",
    "AcceptanceStreakReport",
    "RollingWindow",
    "StreakDistribution",
    "analyze_acceptance_streaks",
    "expected_false_trips",
    "false_trip_probability",
    "render_markdown",
    "rolling_acceptance",
    "streak_distribution",
]

#: Outcome kinds an outcome string may name; only ``accepted`` is an acceptance.
ACCEPTED = "accepted"
REJECTED = "rejected"
TIMED_OUT = "timed_out"
MISSED = "missed"
OUTCOME_KINDS = (ACCEPTED, REJECTED, TIMED_OUT, MISSED)

_SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class StreakDistribution:
    """Histograms of maximal runs keyed by run length, in ascending length order."""

    acceptance_runs: dict[int, int]
    miss_runs: dict[int, int]
    longest_acceptance_streak: int
    longest_miss_streak: int

    def runs_at_least(self, length: int) -> int:
        """Number of maximal miss runs of length ``>= length``."""
        threshold = _positive_int(length, "length")
        return sum(count for run, count in self.miss_runs.items() if run >= threshold)


@dataclass(frozen=True)
class RollingWindow:
    """One full sliding window ``outcomes[start:end]``."""

    start: int
    end: int
    accepted: int
    total: int
    acceptance_rate: float
    longest_miss_streak: int


@dataclass(frozen=True)
class AcceptanceStreakReport:
    """Observed streak behaviour against the expected healthy false-trip rate."""

    trials: int
    accepted: int
    acceptance_rate: float
    baseline_acceptance: float
    trip_threshold: int
    observed_trips: int
    expected_trips: float
    expected_trip_rate: float
    trip_probability: float
    distribution: StreakDistribution
    windows: tuple[RollingWindow, ...]

    @property
    def observed_trip_rate(self) -> float:
        """Observed trips per outcome (``0.0`` for an empty stream)."""
        return self.observed_trips / self.trials if self.trials else 0.0

    @property
    def excess_trips(self) -> float:
        """Observed trips above the expected false-trip count (may be negative)."""
        return self.observed_trips - self.expected_trips


def streak_distribution(outcomes: Iterable[Any]) -> StreakDistribution:
    """Histogram the maximal acceptance and miss runs in ``outcomes``."""
    flags = _normalize(outcomes)
    acceptance_runs: dict[int, int] = {}
    miss_runs: dict[int, int] = {}
    for accepted, length in _runs(flags):
        target = acceptance_runs if accepted else miss_runs
        target[length] = target.get(length, 0) + 1
    return StreakDistribution(
        acceptance_runs=dict(sorted(acceptance_runs.items())),
        miss_runs=dict(sorted(miss_runs.items())),
        longest_acceptance_streak=max(acceptance_runs, default=0),
        longest_miss_streak=max(miss_runs, default=0),
    )


def rolling_acceptance(outcomes: Iterable[Any], window: int) -> tuple[RollingWindow, ...]:
    """Summarize every full window of ``window`` consecutive outcomes.

    A stream shorter than ``window`` yields an empty tuple.
    """
    size = _positive_int(window, "window")
    flags = _normalize(outcomes)
    windows: list[RollingWindow] = []
    accepted = sum(flags[:size])
    for start in range(len(flags) - size + 1):
        end = start + size
        if start:
            accepted += flags[end - 1] - flags[start - 1]
        windows.append(
            RollingWindow(
                start=start,
                end=end,
                accepted=accepted,
                total=size,
                acceptance_rate=accepted / size,
                longest_miss_streak=_longest_miss(flags[start:end]),
            )
        )
    return tuple(windows)


def expected_false_trips(trials: int, acceptance_probability: float, trip_threshold: int) -> float:
    """Expected trips over ``trials`` independent outcomes of a healthy feeder."""
    n = _non_negative_int(trials, "trials")
    p = _probability(acceptance_probability, "acceptance_probability")
    k = _positive_int(trip_threshold, "trip_threshold")
    if n < k:
        return 0.0
    return (1.0 - p) ** k * (1.0 + (n - k) * p)


def false_trip_probability(trials: int, acceptance_probability: float, trip_threshold: int) -> float:
    """Exact probability that a healthy feeder trips at least once in ``trials`` outcomes."""
    n = _non_negative_int(trials, "trials")
    p = _probability(acceptance_probability, "acceptance_probability")
    k = _positive_int(trip_threshold, "trip_threshold")
    q = 1.0 - p
    # states[j] = probability of a current miss run of length j without a trip so far.
    states = [1.0] + [0.0] * (k - 1)
    tripped = 0.0
    for _ in range(n):
        tripped += states[-1] * q
        states = [math.fsum(states) * p] + [mass * q for mass in states[:-1]]
    return min(1.0, max(0.0, tripped))


def analyze_acceptance_streaks(
    outcomes: Iterable[Any],
    *,
    trip_threshold: int,
    window: int,
    baseline_acceptance: float | None = None,
) -> AcceptanceStreakReport:
    """Analyze ``outcomes`` for a breaker tripping after ``trip_threshold`` misses.

    ``baseline_acceptance`` is the healthy per-outcome acceptance probability
    used for the expected false-trip figures; it defaults to the observed
    acceptance rate (``1.0`` for an empty stream, i.e. no expected trips).

    Raises :class:`TypeError` for wrongly typed arguments and
    :class:`ValueError` for out-of-range values or unknown outcome kinds.
    """
    threshold = _positive_int(trip_threshold, "trip_threshold")
    size = _positive_int(window, "window")
    flags = _normalize(outcomes)
    trials = len(flags)
    accepted = sum(flags)
    acceptance_rate = accepted / trials if trials else 0.0
    if baseline_acceptance is None:
        baseline = acceptance_rate if trials else 1.0
    else:
        baseline = _probability(baseline_acceptance, "baseline_acceptance")

    distribution = streak_distribution(flags)
    expected = expected_false_trips(trials, baseline, threshold)
    return AcceptanceStreakReport(
        trials=trials,
        accepted=accepted,
        acceptance_rate=acceptance_rate,
        baseline_acceptance=baseline,
        trip_threshold=threshold,
        observed_trips=distribution.runs_at_least(threshold),
        expected_trips=expected,
        expected_trip_rate=expected / trials if trials else 0.0,
        trip_probability=false_trip_probability(trials, baseline, threshold),
        distribution=distribution,
        windows=rolling_acceptance(flags, size),
    )


def render_markdown(report: AcceptanceStreakReport) -> str:
    """Render ``report`` as a short Markdown summary suitable for the public repo."""
    if not isinstance(report, AcceptanceStreakReport):
        raise TypeError(f"report must be an AcceptanceStreakReport, got {type(report).__name__}")
    lines = [
        "## Acceptance streak report",
        "",
        f"- Outcomes: {report.trials} ({report.accepted} accepted, rate {report.acceptance_rate:.4f})",
        f"- Trip threshold: {report.trip_threshold} consecutive misses",
        f"- Observed trips: {report.observed_trips}",
        f"- Expected false trips: {report.expected_trips:.4f} "
        f"(baseline acceptance {report.baseline_acceptance:.4f})",
        f"- Probability of at least one false trip: {report.trip_probability:.4f}",
        f"- Longest miss streak: {report.distribution.longest_miss_streak}",
        "",
        "| Miss run length | Count |",
        "| --- | --- |",
    ]
    lines.extend(f"| {length} | {count} |" for length, count in report.distribution.miss_runs.items())
    lines.extend(["", f"-- {_SIGNATURE}", ""])
    return "\n".join(lines)


def _runs(flags: Sequence[int]) -> list[tuple[bool, int]]:
    runs: list[tuple[bool, int]] = []
    for flag in flags:
        accepted = bool(flag)
        if runs and runs[-1][0] == accepted:
            runs[-1] = (accepted, runs[-1][1] + 1)
        else:
            runs.append((accepted, 1))
    return runs


def _longest_miss(flags: Sequence[int]) -> int:
    return max((length for accepted, length in _runs(flags) if not accepted), default=0)


def _normalize(outcomes: Iterable[Any]) -> list[int]:
    if outcomes is None or isinstance(outcomes, (str, bytes)):
        raise TypeError(f"outcomes must be an iterable of outcomes, got {type(outcomes).__name__}")
    try:
        items = list(outcomes)
    except TypeError:
        raise TypeError(f"outcomes must be an iterable of outcomes, got {type(outcomes).__name__}") from None
    return [_flag(item, index) for index, item in enumerate(items)]


def _flag(value: Any, index: int) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        kind = value.strip().lower()
        if kind in OUTCOME_KINDS:
            return int(kind == ACCEPTED)
        raise ValueError(f"outcome {index}: kind must be one of {OUTCOME_KINDS}")
    if isinstance(value, int) and value in (0, 1):
        return value
    raise TypeError(f"outcome {index}: expected bool, 0/1 or outcome kind, got {type(value).__name__}")


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int >= 1, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    return value


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int >= 0, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be an int >= 0, got {value!r}")
    return value


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number in [0, 1], got {type(value).__name__}")
    if not math.isfinite(value) or value < 0 or value > 1:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return float(value)
