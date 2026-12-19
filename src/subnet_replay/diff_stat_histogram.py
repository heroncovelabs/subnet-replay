"""Deterministic size histograms for delivered patches in replay cohort reports.

Stdlib only. Each patch may be a mapping or an object and must supply four
non-negative integer size metrics: ``files_changed``, ``lines_added``,
``lines_deleted`` and ``bytes``.

Every metric is bucketed independently into fixed power-of-two bins: ``0``,
``1``, ``2-3``, ``4-7``, ``8-15`` and so on, i.e. bin ``k >= 1`` covers the
inclusive range ``[2 ** (k - 1), 2 ** k - 1]``. Bins are emitted contiguously
from ``0`` up to the bin holding the metric's largest value, so empty
intermediate bins are kept and the output depends only on the multiset of
input values, never on their order.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = ["METRICS", "HistogramBucket", "build_diff_histogram", "render_histogram_md"]

METRICS = ("files_changed", "lines_added", "lines_deleted", "bytes")

BAR_WIDTH = 20

_MISSING = object()


@dataclass(frozen=True)
class HistogramBucket:
    """Count of patches whose ``metric`` lies in ``[lower, upper]`` (inclusive)."""

    metric: str
    lower: int
    upper: int
    count: int

    @property
    def label(self) -> str:
        return str(self.lower) if self.lower == self.upper else f"{self.lower}-{self.upper}"


def build_diff_histogram(patches: Iterable[Any]) -> list[HistogramBucket]:
    """Bucket ``patches`` into power-of-two bins for every metric in :data:`METRICS`.

    Returns buckets grouped by metric in :data:`METRICS` order, each group
    sorted by ascending ``lower``. An empty ``patches`` yields an empty list.

    Raises :class:`TypeError` when ``patches`` is not an iterable of patches
    or a metric is not an ``int`` (``bool`` is rejected), and
    :class:`ValueError` when a metric is missing or negative.
    """
    if patches is None or isinstance(patches, (str, bytes, Mapping)):
        raise TypeError(
            f"patches must be an iterable of mappings or objects, got {type(patches).__name__}"
        )

    counts: dict[str, dict[int, int]] = {metric: {} for metric in METRICS}
    for index, patch in enumerate(patches):
        for metric in METRICS:
            bin_index = _value(patch, metric, index).bit_length()
            counts[metric][bin_index] = counts[metric].get(bin_index, 0) + 1

    buckets: list[HistogramBucket] = []
    for metric in METRICS:
        per_bin = counts[metric]
        if not per_bin:
            continue
        for bin_index in range(max(per_bin) + 1):
            lower, upper = _bin_bounds(bin_index)
            buckets.append(HistogramBucket(metric, lower, upper, per_bin.get(bin_index, 0)))
    return buckets


def render_histogram_md(buckets: Iterable[HistogramBucket]) -> str:
    """Render ``buckets`` as Markdown tables with ASCII bar charts.

    One ``###`` section is emitted per metric, in order of first appearance.
    Each row shows the bin range, its count, its share of the metric's total
    and a ``#`` bar scaled so the metric's largest bin spans ``BAR_WIDTH``
    characters; any non-zero count gets at least one ``#``.

    Raises :class:`TypeError` when an item is not a :class:`HistogramBucket`.
    """
    groups: dict[str, list[HistogramBucket]] = {}
    for bucket in buckets:
        if not isinstance(bucket, HistogramBucket):
            raise TypeError(f"expected HistogramBucket, got {type(bucket).__name__}")
        groups.setdefault(bucket.metric, []).append(bucket)

    lines = ["## Diff size histogram", ""]
    if not groups:
        lines.append("_No patches._")
        return "\n".join(lines) + "\n"

    for metric, group in groups.items():
        total = sum(bucket.count for bucket in group)
        peak = max(bucket.count for bucket in group)
        lines += [
            f"### {metric}",
            "",
            "| Range | Count | Share | Distribution |",
            "| --- | ---: | ---: | --- |",
        ]
        for bucket in group:
            share = 100.0 * bucket.count / total if total else 0.0
            # Ceiling division so small but non-zero bins stay visible.
            width = -(-bucket.count * BAR_WIDTH // peak) if peak else 0
            bar = f"`{'#' * width}`" if width else ""
            lines.append(f"| {bucket.label} | {bucket.count} | {share:.1f}% | {bar} |")
        lines.append("")
    return "\n".join(lines)


def _bin_bounds(bin_index: int) -> tuple[int, int]:
    if bin_index == 0:
        return 0, 0
    return 1 << (bin_index - 1), (1 << bin_index) - 1


def _value(patch: Any, metric: str, index: int) -> int:
    if isinstance(patch, Mapping):
        value = patch.get(metric, _MISSING)
    else:
        value = getattr(patch, metric, _MISSING)
    if value is _MISSING:
        raise ValueError(f"patch {index}: missing required field {metric!r}")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"patch {index}: {metric} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"patch {index}: {metric} must be >= 0, got {value!r}")
    return value
