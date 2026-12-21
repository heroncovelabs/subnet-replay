"""Duplicate-settlement replay verifier (pure Python standard library).

Confirms that replaying receipt/capture submissions for a settlement produces
strictly one financial debit.  The verifier only inspects the submission log
handed to it, so it is safe to run from the public repo; it relies on no
private repo internals.

Each submission is a mapping or an object exposing the same attributes:

``seq``
    Submission sequence number (non-negative ``int``; ``bool`` rejected),
    unique within the log.
``settlement_id``
    Non-empty ``str`` naming the settlement the submission targets.
``kind``
    ``"receipt"`` or ``"capture"``.
``amount``
    Finite, positive ``int``/``float`` (``bool`` rejected) requested by the
    submission.
``debited``
    ``bool``: whether processing the submission posted a financial debit.

Submissions are grouped by settlement and processed in ``seq`` order, so the
result depends only on the set of submissions, never on their input order.
The first submission of a settlement is the original; every later one is a
replay.  The verifier reports three kinds of :class:`IdempotencyFinding`:

``missing_debit``
    A settlement whose submissions posted no debit; ``seqs`` lists all of its
    submissions and ``amount`` is the original amount.
``duplicate_debit``
    A settlement whose submissions posted more than one debit; ``seqs`` lists
    the debiting submissions and ``amount`` sums the redundant (all but the
    first) debits.
``amount_mismatch``
    A replay whose amount differs from the original; ``seqs`` holds the
    replay's ``seq`` and ``amount`` is the replay's amount.

Findings are sorted by first ``seq`` and then kind.  ``render_report`` formats
a :class:`IdempotencyReport` as a Graded-review Markdown summary signed
"The Ormas team".

``verify_settlement_idempotency(submissions)`` raises :class:`TypeError` when
``submissions`` is not an iterable of mappings or objects and
:class:`ValueError` for a malformed submission or a repeated ``seq``.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "IdempotencyFinding",
    "IdempotencyReport",
    "SettlementVerdict",
    "render_report",
    "verify_settlement_idempotency",
]

_KINDS = ("receipt", "capture")
_FINDING_ORDER = ("missing_debit", "duplicate_debit", "amount_mismatch")
_MISSING = object()


@dataclass(frozen=True)
class IdempotencyFinding:
    """One verifier finding; see the module docstring for per-kind meaning."""

    kind: str
    settlement_id: str
    seqs: tuple[int, ...]
    amount: float

    def to_dict(self) -> dict[str, Any]:
        """The finding as a plain dict with a fixed key order."""
        return {
            "kind": self.kind,
            "settlement_id": self.settlement_id,
            "seqs": list(self.seqs),
            "amount": self.amount,
        }


@dataclass(frozen=True)
class SettlementVerdict:
    """Per-settlement replay summary."""

    settlement_id: str
    submission_count: int
    replay_count: int
    debit_count: int
    debited_amount: float

    @property
    def exactly_once(self) -> bool:
        """True when the settlement posted strictly one debit."""
        return self.debit_count == 1


@dataclass(frozen=True)
class IdempotencyReport:
    """Verifier result: per-settlement verdicts plus all findings."""

    verdicts: tuple[SettlementVerdict, ...]
    findings: tuple[IdempotencyFinding, ...]

    @property
    def passed(self) -> bool:
        """True when no finding was raised."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        """The report as a plain dict with a fixed key order."""
        return {
            "passed": self.passed,
            "settlement_count": len(self.verdicts),
            "submission_count": sum(v.submission_count for v in self.verdicts),
            "replay_count": sum(v.replay_count for v in self.verdicts),
            "debit_count": sum(v.debit_count for v in self.verdicts),
            "findings": [finding.to_dict() for finding in self.findings],
        }


@dataclass(frozen=True)
class _Submission:
    seq: int
    settlement_id: str
    kind: str
    amount: float
    debited: bool


def verify_settlement_idempotency(submissions: Iterable[Any]) -> IdempotencyReport:
    """Verify every settlement in ``submissions`` posted strictly one debit."""
    if submissions is None or isinstance(submissions, (str, bytes, Mapping)):
        raise TypeError(
            "submissions must be an iterable of mappings or objects, "
            f"got {type(submissions).__name__}"
        )
    try:
        iterator = iter(submissions)
    except TypeError:
        raise TypeError(
            "submissions must be an iterable of mappings or objects, "
            f"got {type(submissions).__name__}"
        ) from None

    parsed = [_parse(item, index) for index, item in enumerate(iterator)]
    parsed.sort(key=lambda item: item.seq)
    for previous, current in zip(parsed, parsed[1:]):
        if previous.seq == current.seq:
            raise ValueError(f"duplicate seq {current.seq}")

    groups: dict[str, list[_Submission]] = {}
    for item in parsed:
        groups.setdefault(item.settlement_id, []).append(item)

    verdicts = []
    findings: list[IdempotencyFinding] = []
    for settlement_id in sorted(groups):
        group = groups[settlement_id]
        debits = [item for item in group if item.debited]
        verdicts.append(
            SettlementVerdict(
                settlement_id=settlement_id,
                submission_count=len(group),
                replay_count=len(group) - 1,
                debit_count=len(debits),
                debited_amount=math.fsum(item.amount for item in debits),
            )
        )
        findings.extend(_settlement_findings(settlement_id, group, debits))

    findings.sort(key=lambda f: (f.seqs[0], _FINDING_ORDER.index(f.kind)))
    return IdempotencyReport(verdicts=tuple(verdicts), findings=tuple(findings))


def render_report(report: IdempotencyReport) -> str:
    """Render ``report`` as a Markdown summary for Graded review."""
    summary = report.to_dict()
    lines = [
        "# Settlement idempotency replay check",
        "",
        f"Result: {'PASS' if report.passed else 'FAIL'}",
        f"Settlements: {summary['settlement_count']}",
        f"Submissions: {summary['submission_count']} ({summary['replay_count']} replays)",
        f"Debits: {summary['debit_count']}",
    ]
    if report.findings:
        lines += ["", "| kind | settlement | seqs | amount |", "| --- | --- | --- | --- |"]
        for finding in report.findings:
            seqs = ", ".join(str(seq) for seq in finding.seqs)
            lines.append(
                f"| {finding.kind} | {finding.settlement_id} | {seqs} | {finding.amount:.2f} |"
            )
    lines += ["", "-- The Ormas team"]
    return "\n".join(lines) + "\n"


def _settlement_findings(
    settlement_id: str, group: list[_Submission], debits: list[_Submission]
) -> list[IdempotencyFinding]:
    original = group[0]
    findings = []
    if not debits:
        findings.append(
            IdempotencyFinding(
                kind="missing_debit",
                settlement_id=settlement_id,
                seqs=tuple(item.seq for item in group),
                amount=original.amount,
            )
        )
    elif len(debits) > 1:
        findings.append(
            IdempotencyFinding(
                kind="duplicate_debit",
                settlement_id=settlement_id,
                seqs=tuple(item.seq for item in debits),
                amount=math.fsum(item.amount for item in debits[1:]),
            )
        )
    for replay in group[1:]:
        if replay.amount != original.amount:
            findings.append(
                IdempotencyFinding(
                    kind="amount_mismatch",
                    settlement_id=settlement_id,
                    seqs=(replay.seq,),
                    amount=replay.amount,
                )
            )
    return findings


def _parse(item: Any, index: int) -> _Submission:
    label = f"submission {index}"
    seq = _field(item, "seq", label)
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError(f"{label}: seq must be a non-negative int, got {seq!r}")
    settlement_id = _field(item, "settlement_id", label)
    if not isinstance(settlement_id, str) or not settlement_id:
        raise ValueError(f"{label}: settlement_id must be a non-empty str, got {settlement_id!r}")
    kind = _field(item, "kind", label)
    if kind not in _KINDS:
        raise ValueError(f"{label}: kind must be one of {_KINDS}, got {kind!r}")
    amount = _field(item, "amount", label)
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise ValueError(f"{label}: amount must be a number, got {type(amount).__name__}")
    if not math.isfinite(amount) or amount <= 0:
        raise ValueError(f"{label}: amount must be finite and positive, got {amount!r}")
    debited = _field(item, "debited", label)
    if not isinstance(debited, bool):
        raise ValueError(f"{label}: debited must be a bool, got {type(debited).__name__}")
    return _Submission(
        seq=seq, settlement_id=settlement_id, kind=kind, amount=float(amount), debited=debited
    )


def _field(item: Any, name: str, label: str) -> Any:
    if isinstance(item, Mapping):
        value = item.get(name, _MISSING)
    elif item is None or isinstance(item, (str, bytes, int, float)):
        raise TypeError(f"{label} must be a mapping or object, got {type(item).__name__}")
    else:
        value = getattr(item, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"{label}: missing required field {name!r}")
    return value
