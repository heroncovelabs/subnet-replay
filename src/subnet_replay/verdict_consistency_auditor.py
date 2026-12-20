"""Verdict consistency auditor for repeated grading of the same contract (pure stdlib).

The same contract can be graded more than once (re-runs, replays, multiple
graders). Every grading of one contract digest should reach the same verdict;
this module groups verdicts by digest and reports where they disagree.

Input records
-------------
``verdicts`` is any iterable whose items are mappings or objects exposing the
fields below. A field is read from a mapping key or, failing that, from an
attribute of the same name. Any other fields are ignored.

``contract_digest``
    Non-empty string identifying the graded contract. Surrounding whitespace
    is stripped.
``verdict``
    Non-empty verdict label such as ``"accept"`` or ``"reject"``. Labels are
    compared case-insensitively after stripping whitespace and are reported in
    lower case.

Scoring
-------
For each digest the *consistency score* is the share of its verdicts that
match the most common label (``1.0`` when every grading agrees). The
*majority verdict* is that label, or ``None`` when two or more labels tie for
the top count. A digest is a *disagreement* when it received more than one
distinct label.

The report's ``consistency_score`` pools every repeated digest (two or more
verdicts): the number of verdicts matching their digest's most common label
divided by the number of verdicts on repeated digests. It is ``None`` when no
digest was graded more than once, because a single grading cannot disagree.

Ordering
--------
``digests`` is sorted by digest. Per-digest ``verdict_counts`` are sorted by
descending count, then label. ``disagreements`` lists the disagreeing digests
by ascending consistency score, then descending verdict count, then digest,
so the least consistent contracts come first. Results never depend on input
order.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DigestConsistency",
    "VerdictConsistencyReport",
    "auditVerdictConsistency",
]

_MISSING = object()


@dataclass(frozen=True)
class DigestConsistency:
    """Verdict agreement for one contract digest."""

    contract_digest: str
    verdict_count: int
    verdict_counts: tuple[tuple[str, int], ...]
    majority_verdict: str | None
    consistency_score: float

    @property
    def repeated(self) -> bool:
        """Whether the digest was graded more than once."""
        return self.verdict_count > 1

    @property
    def consistent(self) -> bool:
        """Whether every grading of the digest reached the same verdict."""
        return len(self.verdict_counts) == 1


@dataclass(frozen=True)
class VerdictConsistencyReport:
    """Per-digest agreement, the disagreeing digests and the pooled score."""

    digests: tuple[DigestConsistency, ...]
    disagreements: tuple[DigestConsistency, ...]
    verdict_count: int
    digest_count: int
    repeated_digest_count: int
    consistency_score: float | None

    @property
    def disagreement_count(self) -> int:
        """Number of digests whose verdicts disagree."""
        return len(self.disagreements)

    def by_digest(self) -> dict[str, DigestConsistency]:
        """Mapping of contract digest to its consistency, sorted by digest."""
        return {entry.contract_digest: entry for entry in self.digests}


def auditVerdictConsistency(verdicts: Iterable[Any]) -> VerdictConsistencyReport:
    """Audit repeated ``verdicts`` per contract digest.

    An empty ``verdicts`` yields an empty report with a ``None`` score.

    Raises :class:`TypeError` when ``verdicts`` is not an iterable of mappings
    or objects or when a field is not a string. Raises :class:`ValueError`
    for missing or blank fields.
    """
    grouped: dict[str, dict[str, int]] = {}
    verdict_count = 0
    for index, record in enumerate(_records(verdicts)):
        digest = _text(record, "contract_digest", index)
        verdict = _text(record, "verdict", index).lower()
        counts = grouped.setdefault(digest, {})
        counts[verdict] = counts.get(verdict, 0) + 1
        verdict_count += 1

    digests = tuple(_consistency(digest, grouped[digest]) for digest in sorted(grouped))
    disagreements = tuple(
        sorted(
            (entry for entry in digests if not entry.consistent),
            key=lambda entry: (entry.consistency_score, -entry.verdict_count, entry.contract_digest),
        )
    )
    repeated = [entry for entry in digests if entry.repeated]
    repeated_total = sum(entry.verdict_count for entry in repeated)
    agreeing = sum(entry.verdict_counts[0][1] for entry in repeated)

    return VerdictConsistencyReport(
        digests=digests,
        disagreements=disagreements,
        verdict_count=verdict_count,
        digest_count=len(digests),
        repeated_digest_count=len(repeated),
        consistency_score=agreeing / repeated_total if repeated_total else None,
    )


def _consistency(digest: str, counts: dict[str, int]) -> DigestConsistency:
    ranked = tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
    total = sum(counts.values())
    top = ranked[0][1]
    tied = len(ranked) > 1 and ranked[1][1] == top
    return DigestConsistency(
        contract_digest=digest,
        verdict_count=total,
        verdict_counts=ranked,
        majority_verdict=None if tied else ranked[0][0],
        consistency_score=top / total,
    )


def _records(verdicts: Any) -> list[Any]:
    if verdicts is None or isinstance(verdicts, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"verdicts must be an iterable of mappings or objects, got {type(verdicts).__name__}")
    try:
        records = list(verdicts)
    except TypeError:
        raise TypeError(
            f"verdicts must be an iterable of mappings or objects, got {type(verdicts).__name__}"
        ) from None
    for index, record in enumerate(records):
        if record is None or isinstance(record, (str, bytes, bytearray, int, float, complex)):
            raise TypeError(f"verdict {index} must be a mapping or object, got {type(record).__name__}")
    return records


def _text(record: Any, name: str, index: int) -> str:
    value = record.get(name, _MISSING) if isinstance(record, Mapping) else getattr(record, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"verdict {index} is missing {name!r}")
    if not isinstance(value, str):
        raise TypeError(f"verdict {index} {name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"verdict {index} {name} must be a non-empty string")
    return value.strip()
