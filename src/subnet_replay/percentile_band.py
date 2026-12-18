"""Deterministic rolling p50/p95 latency bands over ordered replay records.

Stdlib only. Records may be mappings or objects (for example
:class:`~subnet_replay.trace.TraceRecord`) and must each supply a finite,
non-negative ``latency_ms``. Records are taken in the order given; no sorting
by timestamp is performed.

For every record position ``i`` one band is emitted covering the trailing
window ``records[max(0, i - window_size + 1) : i + 1]``. The first
``window_size - 1`` bands therefore cover partial (warm-up) windows. Each
band reports the nearest-rank 50th and 95th percentiles of the window's
latencies, i.e. the value at 1-based rank ``ceil(p / 100 * n)`` of the sorted
window, so results are always actual observed latencies and never
interpolated.
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from collections.abc import Mapping
from typing import Any, Iterable

__all__ = ["compute_rolling_bands"]

_MISSING = object()


def compute_rolling_bands(records: Iterable[Any], *, window_size: int = 20) -> list[dict]:
    """Compute rolling nearest-rank p50/p95 latency bands for ``records``.

    Returns one dict per record, in input order, with keys ``index`` (record
    position), ``window_start`` and ``window_end`` (inclusive record positions
    covered), ``count`` (window length), ``p50`` and ``p95`` (milliseconds,
    as floats). An empty ``records`` yields an empty list.

    ``window_size`` is validated before ``records`` is consumed and must be an
    ``int >= 1`` (not ``bool``), otherwise :class:`ValueError` is raised.
    Raises :class:`TypeError` when ``records`` is not an iterable of records
    or a latency is not a number, and :class:`ValueError` when a latency is
    missing, negative or not finite.
    """
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
        raise ValueError(f"window_size must be an int >= 1, got {window_size!r}")
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(
            f"records must be an iterable of mappings or objects, got {type(records).__name__}"
        )

    window: deque[float] = deque()
    ordered: list[float] = []
    bands: list[dict] = []
    for index, record in enumerate(records):
        latency = _latency(record, index)
        window.append(latency)
        bisect.insort(ordered, latency)
        if len(window) > window_size:
            expired = window.popleft()
            del ordered[bisect.bisect_left(ordered, expired)]
        bands.append(
            {
                "index": index,
                "window_start": index - len(window) + 1,
                "window_end": index,
                "count": len(window),
                "p50": _nearest_rank(ordered, 50),
                "p95": _nearest_rank(ordered, 95),
            }
        )
    return bands


def _nearest_rank(ordered: list[float], percentile: int) -> float:
    # Integer ceiling division keeps the rank exact for any window length.
    rank = -(-percentile * len(ordered) // 100)
    return ordered[rank - 1]


def _latency(record: Any, index: int) -> float:
    if isinstance(record, Mapping):
        value = record.get("latency_ms", _MISSING)
    else:
        value = getattr(record, "latency_ms", _MISSING)
    if value is _MISSING:
        raise ValueError(f"record {index}: missing required field 'latency_ms'")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"record {index}: latency_ms must be an int or float, got {type(value).__name__}"
        )
    try:
        latency = float(value)
    except OverflowError:
        raise ValueError(f"record {index}: latency_ms must be finite and >= 0, got {value!r}") from None
    if not math.isfinite(latency) or latency < 0:
        raise ValueError(f"record {index}: latency_ms must be finite and >= 0, got {value!r}")
    return latency
