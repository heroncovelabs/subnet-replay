"""Rank recurring criterion failures across rejected Graded deliveries (Pareto).

Stdlib only. Each delivery is a mapping with:

``failed_criteria``
    Iterable of non-empty criterion names that failed for the delivery.
``rejected``
    Optional bool (default ``True``). Deliveries with ``rejected`` false are
    skipped, since only rejected deliveries guide contract tightening.

A criterion is counted at most once per delivery (names are lower-cased and
whitespace-collapsed), so the count is the number of rejected deliveries it
hit. :func:`rank_criterion_failures` returns :class:`CriterionRank` rows in
descending count order, ties broken by ascending criterion name, with share
and cumulative percentages (rounded to :data:`PERCENT_PLACES`) and a
``vital_few`` flag marking rows needed to reach the threshold percent of all
failures. ``min_count`` drops rare criteria from the output (percentages still
use the full total) and ``top_n`` truncates it.

Identical inputs always yield identical output; inputs are never mutated.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "DEFAULT_THRESHOLD",
    "PERCENT_PLACES",
    "CriterionRank",
    "rank_criterion_failures",
    "render_pareto_markdown",
]

PERCENT_PLACES = 1
DEFAULT_THRESHOLD = 80.0


@dataclass(frozen=True)
class CriterionRank:
    rank: int
    criterion: str
    count: int
    share_percent: float
    cumulative_percent: float
    vital_few: bool


def _normalize_name(name: object) -> str:
    if not isinstance(name, str):
        raise TypeError("criterion name must be a string")
    text = " ".join(name.lower().split())
    if not text:
        raise ValueError("criterion name must be non-empty")
    return text


def rank_criterion_failures(
    deliveries: Iterable[Mapping],
    *,
    top_n: int | None = None,
    min_count: int = 1,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[CriterionRank]:
    """Return the Pareto ranking of failed criteria over rejected deliveries."""
    if top_n is not None and (isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1):
        raise ValueError("top_n must be a positive integer or None")
    if isinstance(min_count, bool) or not isinstance(min_count, int) or min_count < 1:
        raise ValueError("min_count must be a positive integer")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 < threshold <= 100
    ):
        raise ValueError("threshold must be in (0, 100]")

    counts: Counter[str] = Counter()
    for delivery in deliveries:
        if not isinstance(delivery, Mapping):
            raise TypeError("each delivery must be a mapping")
        rejected = delivery.get("rejected", True)
        if not isinstance(rejected, bool):
            raise TypeError("rejected must be a bool")
        if not rejected:
            continue
        failed = delivery.get("failed_criteria", ())
        if isinstance(failed, (str, bytes)) or not isinstance(failed, Iterable):
            raise TypeError("failed_criteria must be an iterable of strings")
        counts.update({_normalize_name(n) for n in failed})

    total = sum(counts.values())
    if total == 0:
        return []
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    rows: list[CriterionRank] = []
    running = 0
    for criterion, count in ordered:
        before = running * 100.0 / total
        running += count
        rows.append(
            CriterionRank(
                rank=len(rows) + 1,
                criterion=criterion,
                count=count,
                share_percent=round(count * 100.0 / total, PERCENT_PLACES),
                cumulative_percent=round(running * 100.0 / total, PERCENT_PLACES),
                vital_few=before < threshold,
            )
        )
    rows = [r for r in rows if r.count >= min_count]
    if top_n is not None:
        rows = rows[:top_n]
    return rows


def render_pareto_markdown(
    rows: Iterable[CriterionRank], title: str = "Criterion failure Pareto"
) -> str:
    """Render ranked rows as a Markdown table."""
    lines = [
        f"# {title}",
        "",
        "| Rank | Criterion | Count | Share % | Cumulative % | Vital few |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r.rank} | {r.criterion} | {r.count} | {r.share_percent:.{PERCENT_PLACES}f} "
            f"| {r.cumulative_percent:.{PERCENT_PLACES}f} | {'yes' if r.vital_few else 'no'} |"
        )
    return "\n".join(lines) + "\n"
