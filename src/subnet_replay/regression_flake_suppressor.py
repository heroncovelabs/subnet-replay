"""Classify replay regressions across multi-run trials (pure stdlib).

Each test is run several times against the same Graded replay. A test that
fails in every run is a deterministic failure; a test that passes in every run
is stable; a test with mixed outcomes is intermittent environment noise (a
flake) and can be suppressed from the regression gate.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DETERMINISTIC",
    "FLAKY",
    "PASSING",
    "FlakeVerdict",
    "classify_trial",
    "classify_trials",
    "suppressed_names",
    "blocking_names",
]

DETERMINISTIC = "deterministic_failure"
FLAKY = "intermittent_flake"
PASSING = "stable_pass"


@dataclass(frozen=True)
class FlakeVerdict:
    """Classification of one test across its runs."""

    name: str
    runs: int
    failures: int
    label: str
    failure_rate: float

    @property
    def suppressed(self) -> bool:
        return self.label == FLAKY


def _check_runs(name: str, outcomes: Iterable[bool], min_runs: int) -> list[bool]:
    if not isinstance(name, str) or not name:
        raise ValueError("name must be a non-empty string")
    if isinstance(min_runs, bool) or not isinstance(min_runs, int) or min_runs < 1:
        raise ValueError("min_runs must be an integer >= 1")
    if isinstance(outcomes, (str, bytes)):
        raise ValueError("outcomes must be an iterable of booleans")
    items = list(outcomes)
    for item in items:
        if not isinstance(item, bool):
            raise ValueError("each outcome must be a bool (True means passed)")
    if len(items) < min_runs:
        raise ValueError(f"need at least {min_runs} runs for {name!r}, got {len(items)}")
    return items


def classify_trial(
    name: str, outcomes: Iterable[bool], min_runs: int = 2
) -> FlakeVerdict:
    """Classify one test; ``outcomes`` holds True for each passing run."""
    items = _check_runs(name, outcomes, min_runs)
    failures = sum(1 for ok in items if not ok)
    if failures == 0:
        label = PASSING
    elif failures == len(items):
        label = DETERMINISTIC
    else:
        label = FLAKY
    return FlakeVerdict(name, len(items), failures, label, failures / len(items))


def classify_trials(
    trials: Mapping[str, Iterable[bool]], min_runs: int = 2
) -> list[FlakeVerdict]:
    """Classify every test, sorted by name for deterministic output."""
    if not isinstance(trials, Mapping):
        raise ValueError("trials must be a mapping of name to outcomes")
    return [classify_trial(n, trials[n], min_runs) for n in sorted(trials)]


def suppressed_names(verdicts: Iterable[FlakeVerdict]) -> list[str]:
    """Names of intermittent flakes that may be suppressed."""
    return sorted(v.name for v in verdicts if v.label == FLAKY)


def blocking_names(verdicts: Iterable[FlakeVerdict]) -> list[str]:
    """Names of deterministic failures that must still block."""
    return sorted(v.name for v in verdicts if v.label == DETERMINISTIC)
