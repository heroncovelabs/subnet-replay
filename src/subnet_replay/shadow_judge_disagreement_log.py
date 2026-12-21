"""Shadow-vs-primary judge disagreement log (pure stdlib).

Each Graded criterion can be judged by a primary judge and a shadow judge.
This module groups the mismatches by criterion ID and reports them using
neutral anonymized lane tags (``lane-1``, ``lane-2``, ...), assigned by the
sorted order of the raw lane names so results never depend on input order.

Input records are mappings or objects with these fields:

``criterion_id``     non-empty string (whitespace stripped).
``primary_verdict``  non-empty label (compared case-insensitively).
``shadow_verdict``   non-empty label (compared case-insensitively).
``lane``             non-empty string naming the lane; never echoed back.

Invalid input raises ``ValueError`` (or ``TypeError`` for a non-iterable).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CriterionDisagreement",
    "DisagreementLogReport",
    "logShadowJudgeDisagreements",
]

_MISSING = object()


@dataclass(frozen=True)
class CriterionDisagreement:
    """Mismatches for one criterion ID."""

    criterion_id: str
    total: int
    mismatches: int
    mismatch_rate: float
    lane_tags: tuple[str, ...]
    pair_counts: tuple[tuple[str, str, int], ...]


@dataclass(frozen=True)
class DisagreementLogReport:
    """Whole-log summary."""

    total: int
    mismatches: int
    mismatch_rate: float | None
    lane_count: int
    criteria: tuple[CriterionDisagreement, ...]
    disagreements: tuple[CriterionDisagreement, ...]

    def to_dict(self) -> dict[str, Any]:
        def one(c: CriterionDisagreement) -> dict[str, Any]:
            return {
                "criterion_id": c.criterion_id,
                "total": c.total,
                "mismatches": c.mismatches,
                "mismatch_rate": c.mismatch_rate,
                "lane_tags": list(c.lane_tags),
                "pair_counts": [
                    {"primary": p, "shadow": s, "count": n}
                    for p, s, n in c.pair_counts
                ],
            }

        return {
            "total": self.total,
            "mismatches": self.mismatches,
            "mismatch_rate": self.mismatch_rate,
            "lane_count": self.lane_count,
            "criteria": [one(c) for c in self.criteria],
            "disagreements": [one(c) for c in self.disagreements],
        }


def _field(rec: Any, name: str) -> str:
    value = rec.get(name, _MISSING) if isinstance(rec, Mapping) else getattr(rec, name, _MISSING)
    if value is _MISSING:
        raise ValueError(f"record is missing field {name!r}")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"field {name!r} must be a non-empty string")
    return value.strip()


def logShadowJudgeDisagreements(records: Iterable[Any]) -> DisagreementLogReport:
    """Group primary/shadow verdict mismatches by criterion ID."""
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of records")
    rows: list[tuple[str, str, str, str]] = []
    for rec in records:
        rows.append(
            (
                _field(rec, "criterion_id"),
                _field(rec, "primary_verdict").lower(),
                _field(rec, "shadow_verdict").lower(),
                _field(rec, "lane"),
            )
        )
    tags = {
        raw: f"lane-{i}"
        for i, raw in enumerate(sorted({r[3] for r in rows}), start=1)
    }
    by_id: dict[str, list[tuple[str, str, str]]] = {}
    for cid, p, s, lane in rows:
        by_id.setdefault(cid, []).append((p, s, tags[lane]))

    criteria: list[CriterionDisagreement] = []
    for cid in sorted(by_id):
        items = by_id[cid]
        bad = [it for it in items if it[0] != it[1]]
        pairs: dict[tuple[str, str], int] = {}
        for p, s, _ in bad:
            pairs[(p, s)] = pairs.get((p, s), 0) + 1
        lane_tags = sorted({t for _, _, t in bad}, key=lambda t: int(t[5:]))
        criteria.append(
            CriterionDisagreement(
                criterion_id=cid,
                total=len(items),
                mismatches=len(bad),
                mismatch_rate=len(bad) / len(items),
                lane_tags=tuple(lane_tags),
                pair_counts=tuple(
                    (p, s, n)
                    for (p, s), n in sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))
                ),
            )
        )
    disagreements = sorted(
        (c for c in criteria if c.mismatches),
        key=lambda c: (-c.mismatch_rate, -c.mismatches, c.criterion_id),
    )
    total = len(rows)
    mism = sum(c.mismatches for c in criteria)
    return DisagreementLogReport(
        total=total,
        mismatches=mism,
        mismatch_rate=(mism / total) if total else None,
        lane_count=len(tags),
        criteria=tuple(criteria),
        disagreements=tuple(disagreements),
    )
