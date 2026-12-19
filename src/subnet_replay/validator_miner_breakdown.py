"""Split trace spans into validator, network and miner latency buckets (pure stdlib).

Each span is a mapping with:

* ``trace_id`` (non-empty str)
* ``kind`` (one of ``"validator"``, ``"network"`` or ``"miner"``)
* ``start_ms`` / ``end_ms`` (finite numbers, ``end_ms >= start_ms``)

Within a trace every instant covered by at least one span is attributed to
exactly one bucket, by precedence ``miner > network > validator``:

``miner_execution``
    Length of the union of the trace's miner spans.
``network_transit``
    Time covered by network spans but not by any miner span.
``validator_overhead``
    Time covered by validator spans but by no network or miner span.

Overlapping spans are therefore never double counted, and a validator span
that encloses the whole request only contributes its uncovered remainder.
Percentiles are nearest-rank (the value at 1-based rank ``ceil(p / 100 * n)``
of the sorted per-trace values), so they are always observed values. Traces
are reported in ``trace_id`` order, so identical inputs always yield
identical output.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = ["BUCKETS", "PERCENTILES", "compute_breakdown", "format_breakdown_table"]

VALIDATOR_OVERHEAD = "validator_overhead"
NETWORK_TRANSIT = "network_transit"
MINER_EXECUTION = "miner_execution"

BUCKETS = (VALIDATOR_OVERHEAD, NETWORK_TRANSIT, MINER_EXECUTION)
PERCENTILES = (50, 95, 99)

_KIND_TO_BUCKET = {
    "validator": VALIDATOR_OVERHEAD,
    "network": NETWORK_TRANSIT,
    "miner": MINER_EXECUTION,
}


def _require_time(span: Mapping[str, Any], key: str, index: int) -> float:
    value = span.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"span {index}: {key} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"span {index}: {key} must be finite")
    return float(value)


def _parse(spans: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, list[tuple[float, float]]]]:
    if spans is None or isinstance(spans, (str, bytes, Mapping)):
        raise TypeError("spans must be an iterable of mappings")
    traces: dict[str, dict[str, list[tuple[float, float]]]] = {}
    for index, span in enumerate(spans):
        if not isinstance(span, Mapping):
            raise TypeError(f"span {index}: must be a mapping, got {type(span).__name__}")
        trace_id = span.get("trace_id")
        if not isinstance(trace_id, str) or not trace_id:
            raise ValueError(f"span {index}: trace_id must be a non-empty string")
        kind = span.get("kind")
        if not isinstance(kind, str) or kind not in _KIND_TO_BUCKET:
            raise ValueError(
                f"span {index}: kind must be one of {sorted(_KIND_TO_BUCKET)}, got {kind!r}"
            )
        start = _require_time(span, "start_ms", index)
        end = _require_time(span, "end_ms", index)
        if end < start:
            raise ValueError(f"span {index}: end_ms must be >= start_ms")
        buckets = traces.setdefault(trace_id, {bucket: [] for bucket in BUCKETS})
        buckets[_KIND_TO_BUCKET[kind]].append((start, end))
    return traces


def _union_length(intervals: list[tuple[float, float]]) -> float:
    total = 0.0
    current_start = current_end = None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        total += current_end - current_start
    return total


def _split_trace(intervals: dict[str, list[tuple[float, float]]]) -> dict[str, float]:
    miner = intervals[MINER_EXECUTION]
    miner_or_network = miner + intervals[NETWORK_TRANSIT]
    everything = miner_or_network + intervals[VALIDATOR_OVERHEAD]
    miner_ms = _union_length(miner)
    miner_or_network_ms = _union_length(miner_or_network)
    return {
        VALIDATOR_OVERHEAD: _union_length(everything) - miner_or_network_ms,
        NETWORK_TRANSIT: miner_or_network_ms - miner_ms,
        MINER_EXECUTION: miner_ms,
    }


def _nearest_rank(ordered: list[float], percentile: int) -> float:
    return ordered[math.ceil(percentile / 100 * len(ordered)) - 1]


def compute_breakdown(spans: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Split ``spans`` into per-trace buckets and summarize them.

    Returns ``{"traces": [...], "percentiles": {...}}``. Each trace entry has
    ``trace_id``, one float per bucket in :data:`BUCKETS` and ``total_ms``
    (their sum). ``percentiles`` maps each bucket to
    ``{"count", "p50", "p95", "p99"}`` over all traces; the percentile values
    are ``None`` when there are no traces.

    Raises :class:`TypeError` when ``spans`` is not an iterable of mappings
    and :class:`ValueError` for a malformed span.
    """
    traces = _parse(spans)
    rows: list[dict[str, Any]] = []
    for trace_id in sorted(traces):
        split = _split_trace(traces[trace_id])
        rows.append({"trace_id": trace_id, **split, "total_ms": sum(split.values())})

    percentiles: dict[str, dict[str, Any]] = {}
    for bucket in BUCKETS:
        ordered = sorted(row[bucket] for row in rows)
        summary: dict[str, Any] = {"count": len(ordered)}
        for percentile in PERCENTILES:
            summary[f"p{percentile}"] = _nearest_rank(ordered, percentile) if ordered else None
        percentiles[bucket] = summary
    return {"traces": rows, "percentiles": percentiles}


def _format_ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def format_breakdown_table(breakdown: Mapping[str, Any]) -> str:
    """Render the ``percentiles`` of :func:`compute_breakdown` as a Markdown table."""
    header = ["bucket", "count"] + [f"p{percentile} (ms)" for percentile in PERCENTILES]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for bucket in BUCKETS:
        summary = breakdown["percentiles"][bucket]
        cells = [bucket, str(summary["count"])]
        cells += [_format_ms(summary[f"p{percentile}"]) for percentile in PERCENTILES]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
