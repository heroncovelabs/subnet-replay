"""Outcome audit of multi-worker concurrency race tests (pure Python standard library).

A race test runs several *trials*; in each trial many workers race to claim a
set of claim keys under a shared cap.  Each trial is a mapping or an object
exposing the same attributes:

``trial_id``
    Non-empty ``str``, unique across the trials.
``cap``
    Positive ``int`` (``bool`` rejected): the most claims the trial may grant.
``attempts``
    Iterable of attempt records (mappings or objects), each with:

    ``worker_id``
        Non-empty ``str`` naming the racing worker.
    ``claim_key``
        Non-empty ``str`` naming the contested claim.
    ``won``
        ``bool``: whether the claim store granted this worker the claim.
    ``observed_winner``
        The winner this worker observed after the race: a non-empty ``str``,
        or ``None`` when it observed no winner.

    A worker attempts each claim key at most once per trial.

The audit reports four kinds of :class:`RaceFinding`:

``multiple_winners``
    A claim key granted to more than one worker; ``workers`` are the winners,
    ``expected`` is ``1`` and ``observed`` the number of winners.
``split_brain``
    Workers disagree about a claim key: their ``observed_winner`` values
    differ, or they agree on a view that contradicts a single (or absent)
    recorded winner.  ``workers`` are all workers that attempted the key,
    ``expected`` is ``1`` and ``observed`` the number of distinct views
    (counting the recorded winner when it contradicts the shared view).
``cap_exceeded``
    The trial granted more claims than ``cap``; ``expected`` is ``cap`` and
    ``observed`` the number of winning attempts.
``cap_shortfall``
    Fewer claim keys were granted than ``min(cap, contested keys)``, so the
    cap was not enforced exactly; ``expected`` is that minimum and
    ``observed`` the number of keys with at least one winner.

Trial-level findings have ``claim_key`` ``None`` and empty ``workers``.
Findings are sorted by ``(trial_id, kind, claim_key)`` and every tuple of
names is sorted, so the report depends only on the trials' contents, never on
input order.

``audit_race_outcomes(trials)`` returns a :class:`RaceAuditReport`; it raises
:class:`TypeError` when ``trials`` (or a trial's ``attempts``) is not an
iterable of mappings or objects and :class:`ValueError` for a malformed
record, a repeated ``trial_id`` or a repeated ``(worker_id, claim_key)``
attempt within a trial.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "RaceAuditReport",
    "RaceFinding",
    "audit_race_outcomes",
]

SIGNATURE = "The Ormas team"

_KIND_ORDER = ("multiple_winners", "split_brain", "cap_exceeded", "cap_shortfall")
_MISSING = object()


@dataclass(frozen=True)
class RaceFinding:
    """One audit finding; see the module docstring for per-kind field meaning."""

    kind: str
    trial_id: str
    claim_key: str | None
    workers: tuple[str, ...]
    expected: int
    observed: int

    def to_dict(self) -> dict[str, Any]:
        """The finding as a plain dict with a fixed key order."""
        return {
            "kind": self.kind,
            "trial_id": self.trial_id,
            "claim_key": self.claim_key,
            "workers": list(self.workers),
            "expected": self.expected,
            "observed": self.observed,
        }


@dataclass(frozen=True)
class RaceAuditReport:
    """Audit result across all trials of a race test."""

    trials: int
    attempts: int
    findings: tuple[RaceFinding, ...]

    @property
    def passed(self) -> bool:
        """True when every trial had single winners, an exact cap and no split brain."""
        return not self.findings

    @property
    def failed_trials(self) -> tuple[str, ...]:
        """Sorted ids of trials with at least one finding."""
        return tuple(sorted({finding.trial_id for finding in self.findings}))

    def to_dict(self) -> dict[str, Any]:
        """The report as a plain dict with a fixed key order."""
        return {
            "trials": self.trials,
            "attempts": self.attempts,
            "passed": self.passed,
            "failed_trials": list(self.failed_trials),
            "findings": [finding.to_dict() for finding in self.findings],
        }

    def render_markdown(self) -> str:
        """A Graded evidence summary suitable for a public repo or private repo review."""
        verdict = "PASS" if self.passed else "FAIL"
        lines = [
            "## Graded concurrency race audit",
            "",
            f"- Verdict: **{verdict}**",
            f"- Trials: {self.trials}",
            f"- Attempts: {self.attempts}",
            f"- Findings: {len(self.findings)}",
        ]
        if self.findings:
            lines += ["", "| trial | kind | claim key | workers | expected | observed |"]
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for finding in self.findings:
                lines.append(
                    f"| {finding.trial_id} | {finding.kind} | {finding.claim_key or '-'} | "
                    f"{', '.join(finding.workers) or '-'} | {finding.expected} | {finding.observed} |"
                )
        lines += ["", f"Signed: {SIGNATURE}"]
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class _Attempt:
    worker_id: str
    claim_key: str
    won: bool
    observed_winner: str | None


def audit_race_outcomes(trials: Iterable[Any]) -> RaceAuditReport:
    """Audit ``trials`` for multiple winners, split brain and inexact cap enforcement."""
    findings: list[RaceFinding] = []
    seen_trials: set[str] = set()
    attempt_total = 0
    for index, trial in enumerate(_records(trials, "trials")):
        label = f"trial {index}"
        trial_id = _non_empty_str(_field(trial, "trial_id", label), "trial_id", label)
        if trial_id in seen_trials:
            raise ValueError(f"duplicate trial_id {trial_id!r}")
        seen_trials.add(trial_id)
        cap = _field(trial, "cap", label)
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError(f"{label}: cap must be a positive int, got {cap!r}")
        attempts = _parse_attempts(_field(trial, "attempts", label), label)
        attempt_total += len(attempts)
        findings += _trial_findings(trial_id, cap, attempts)

    findings.sort(
        key=lambda finding: (
            finding.trial_id,
            _KIND_ORDER.index(finding.kind),
            finding.claim_key or "",
        )
    )
    return RaceAuditReport(trials=len(seen_trials), attempts=attempt_total, findings=tuple(findings))


def _trial_findings(trial_id: str, cap: int, attempts: list[_Attempt]) -> list[RaceFinding]:
    by_key: dict[str, list[_Attempt]] = {}
    for attempt in attempts:
        by_key.setdefault(attempt.claim_key, []).append(attempt)

    findings = []
    grants = 0
    granted_keys = 0
    for claim_key in sorted(by_key):
        racers = by_key[claim_key]
        winners = sorted(attempt.worker_id for attempt in racers if attempt.won)
        grants += len(winners)
        granted_keys += bool(winners)
        if len(winners) > 1:
            findings.append(
                RaceFinding(
                    kind="multiple_winners",
                    trial_id=trial_id,
                    claim_key=claim_key,
                    workers=tuple(winners),
                    expected=1,
                    observed=len(winners),
                )
            )
        views = {attempt.observed_winner for attempt in racers}
        if len(winners) <= 1:
            views.add(winners[0] if winners else None)
        if len(views) > 1:
            findings.append(
                RaceFinding(
                    kind="split_brain",
                    trial_id=trial_id,
                    claim_key=claim_key,
                    workers=tuple(sorted(attempt.worker_id for attempt in racers)),
                    expected=1,
                    observed=len(views),
                )
            )

    if grants > cap:
        findings.append(_trial_finding("cap_exceeded", trial_id, expected=cap, observed=grants))
    required = min(cap, len(by_key))
    if granted_keys < required:
        findings.append(
            _trial_finding("cap_shortfall", trial_id, expected=required, observed=granted_keys)
        )
    return findings


def _trial_finding(kind: str, trial_id: str, *, expected: int, observed: int) -> RaceFinding:
    return RaceFinding(
        kind=kind,
        trial_id=trial_id,
        claim_key=None,
        workers=(),
        expected=expected,
        observed=observed,
    )


def _parse_attempts(raw: Any, trial_label: str) -> list[_Attempt]:
    attempts = []
    seen: set[tuple[str, str]] = set()
    for index, record in enumerate(_records(raw, f"{trial_label}: attempts")):
        label = f"{trial_label} attempt {index}"
        worker_id = _non_empty_str(_field(record, "worker_id", label), "worker_id", label)
        claim_key = _non_empty_str(_field(record, "claim_key", label), "claim_key", label)
        won = _field(record, "won", label)
        if not isinstance(won, bool):
            raise ValueError(f"{label}: won must be a bool, got {won!r}")
        observed_winner = _field(record, "observed_winner", label)
        if observed_winner is not None:
            observed_winner = _non_empty_str(observed_winner, "observed_winner", label)
        if (worker_id, claim_key) in seen:
            raise ValueError(f"{label}: duplicate attempt by {worker_id!r} on {claim_key!r}")
        seen.add((worker_id, claim_key))
        attempts.append(_Attempt(worker_id, claim_key, won, observed_winner))
    return attempts


def _records(raw: Any, name: str) -> Iterable[Any]:
    message = f"{name} must be an iterable of mappings or objects, got {type(raw).__name__}"
    if raw is None or isinstance(raw, (str, bytes, Mapping)):
        raise TypeError(message)
    try:
        return iter(raw)
    except TypeError:
        raise TypeError(message) from None


def _non_empty_str(value: Any, name: str, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label}: {name} must be a non-empty str, got {value!r}")
    return value


def _field(record: Any, name: str, label: str) -> Any:
    if isinstance(record, Mapping):
        value = record.get(name, _MISSING)
    elif record is None or isinstance(record, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(record).__name__}")
    else:
        value = getattr(record, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value
