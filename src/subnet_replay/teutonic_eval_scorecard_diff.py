"""Diff Graded evaluation scorecards between a baseline and a candidate run (pure stdlib).

Each run is an iterable of row mappings with:

* ``category`` (non-empty str, surrounding whitespace is stripped)
* ``passed`` (bool)

Rows are grouped by category. For every category present in either run a
:class:`CategoryDiff` is produced with the pass-rate delta and a one-sided
two-proportion z-test (pooled) for a regression, i.e. the candidate pass rate
being lower than the baseline. A category is flagged as a significant
regression when the p-value is at most ``alpha``. Categories missing from one
run are reported with status ``missing_baseline`` / ``missing_candidate`` and
are never flagged. Output is ordered by category, so results are deterministic.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["CategoryDiff", "diffScorecards", "formatScorecardDiff"]


@dataclass(frozen=True)
class CategoryDiff:
    """Comparison of one category between baseline and candidate."""

    category: str
    baseline_total: int
    baseline_passed: int
    candidate_total: int
    candidate_passed: int
    delta: float | None
    p_value: float | None
    status: str
    significant_regression: bool

    @property
    def baseline_rate(self) -> float | None:
        return self.baseline_passed / self.baseline_total if self.baseline_total else None

    @property
    def candidate_rate(self) -> float | None:
        return self.candidate_passed / self.candidate_total if self.candidate_total else None


def _parse(rows: Iterable[Mapping[str, Any]], name: str) -> dict[str, list[int]]:
    if rows is None or isinstance(rows, (str, bytes, Mapping)):
        raise TypeError(f"{name} must be an iterable of mappings")
    counts: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"{name} row {index}: must be a mapping, got {type(row).__name__}")
        category = row.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"{name} row {index}: category must be a non-empty string, got {category!r}")
        passed = row.get("passed")
        if not isinstance(passed, bool):
            raise ValueError(f"{name} row {index}: passed must be a bool, got {passed!r}")
        cell = counts.setdefault(category.strip(), [0, 0])
        cell[0] += 1
        cell[1] += 1 if passed else 0
    return counts


def _regression_p_value(p1: int, n1: int, p2: int, n2: int) -> float:
    """One-sided p-value that the candidate rate is lower than the baseline."""
    pooled = (p1 + p2) / (n1 + n2)
    variance = pooled * (1.0 - pooled) * (1.0 / n1 + 1.0 / n2)
    diff = p2 / n2 - p1 / n1
    if variance == 0.0:
        return 1.0 if diff >= 0 else 0.0
    z = diff / math.sqrt(variance)
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def diffScorecards(
    baseline: Iterable[Mapping[str, Any]],
    candidate: Iterable[Mapping[str, Any]],
    alpha: float = 0.05,
) -> list[CategoryDiff]:
    """Compare two runs per category and flag significant regressions."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a number")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    base = _parse(baseline, "baseline")
    cand = _parse(candidate, "candidate")
    out: list[CategoryDiff] = []
    for category in sorted(set(base) | set(cand)):
        bt, bp = base.get(category, [0, 0])
        ct, cp = cand.get(category, [0, 0])
        if bt == 0:
            out.append(CategoryDiff(category, bt, bp, ct, cp, None, None, "missing_baseline", False))
            continue
        if ct == 0:
            out.append(CategoryDiff(category, bt, bp, ct, cp, None, None, "missing_candidate", False))
            continue
        delta = cp / ct - bp / bt
        p_value = _regression_p_value(bp, bt, cp, ct)
        if p_value <= alpha and delta < 0:
            status, flagged = "regression", True
        elif delta < 0:
            status, flagged = "decline", False
        elif delta > 0:
            status, flagged = "improvement", False
        else:
            status, flagged = "unchanged", False
        out.append(CategoryDiff(category, bt, bp, ct, cp, delta, p_value, status, flagged))
    return out


def formatScorecardDiff(diffs: Iterable[CategoryDiff]) -> str:
    """Render a plain-text table of the diffs."""
    lines = ["category | baseline | candidate | delta | p_value | status"]
    for d in diffs:
        delta = "n/a" if d.delta is None else f"{d.delta:+.4f}"
        pv = "n/a" if d.p_value is None else f"{d.p_value:.4f}"
        lines.append(
            f"{d.category} | {d.baseline_passed}/{d.baseline_total} | "
            f"{d.candidate_passed}/{d.candidate_total} | {delta} | {pv} | {d.status}"
        )
    return "\n".join(lines)
