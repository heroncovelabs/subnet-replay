"""Binary verdict confusion matrix across validator replay runs (pure stdlib).

Each record pairs a Graded verdict from a replay run with the expected
verdict for the same contract. Records are mappings with these keys:

``run_id``
    Non-empty string naming the replay run.
``predicted``
    ``"accept"``, ``"reject"`` or ``"inconclusive"`` (case-insensitive,
    surrounding whitespace stripped).
``expected``
    ``"accept"`` or ``"reject"``.

``accept`` is the positive class. Conclusive records fill the matrix
(true/false positives and negatives). Inconclusive records are counted
separately and do not enter the matrix.

Metrics: precision = tp / (tp + fp), recall = tp / (tp + fn), F1 is their
harmonic mean, inconclusive rate = inconclusive / total records, and
conclusive rate = 1 - inconclusive rate. A metric whose denominator is zero
is ``None``. Output is sorted by run id and never depends on input order.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ConfusionMatrix",
    "ConfusionReport",
    "computeVerdictConfusion",
]

_POSITIVE = "accept"
_NEGATIVE = "reject"
_INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class ConfusionMatrix:
    """Counts and derived metrics for one group of Graded verdicts."""

    run_id: str | None
    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    inconclusive: int
    total: int
    precision: float | None
    recall: float | None
    f1: float | None
    inconclusive_rate: float | None


@dataclass(frozen=True)
class ConfusionReport:
    """Pooled matrix plus one matrix per replay run."""

    overall: ConfusionMatrix
    runs: tuple[ConfusionMatrix, ...]


def _ratio(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def _build(run_id: str | None, tp: int, fp: int, fn: int, tn: int, inc: int) -> ConfusionMatrix:
    total = tp + fp + fn + tn + inc
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    return ConfusionMatrix(
        run_id=run_id,
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
        true_negative=tn,
        inconclusive=inc,
        total=total,
        precision=precision,
        recall=recall,
        f1=f1,
        inconclusive_rate=_ratio(inc, total),
    )


def _label(value: Any, field: str, allowed: tuple[str, ...]) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    label = value.strip().lower()
    if label not in allowed:
        raise ValueError(f"{field} must be one of {', '.join(allowed)}: {value!r}")
    return label


def computeVerdictConfusion(records: Iterable[Mapping[str, Any]]) -> ConfusionReport:
    """Compute the confusion matrix overall and per run.

    Raises ``ValueError`` for a record that is not a mapping, has a missing or
    blank ``run_id``, or has an invalid ``predicted`` or ``expected`` label.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be an iterable of mappings")
    counts: dict[str, list[int]] = {}
    for item in records:
        if not isinstance(item, Mapping):
            raise ValueError("each record must be a mapping")
        run = item.get("run_id")
        if not isinstance(run, str) or not run.strip():
            raise ValueError("run_id must be a non-empty string")
        predicted = _label(item.get("predicted"), "predicted", (_POSITIVE, _NEGATIVE, _INCONCLUSIVE))
        expected = _label(item.get("expected"), "expected", (_POSITIVE, _NEGATIVE))
        c = counts.setdefault(run.strip(), [0, 0, 0, 0, 0])
        if predicted == _INCONCLUSIVE:
            c[4] += 1
        elif predicted == _POSITIVE:
            c[0 if expected == _POSITIVE else 1] += 1
        else:
            c[2 if expected == _POSITIVE else 3] += 1
    runs = tuple(_build(r, *counts[r]) for r in sorted(counts))
    pooled = [sum(c[i] for c in counts.values()) for i in range(5)]
    return ConfusionReport(overall=_build(None, *pooled), runs=runs)
