"""Per-cohort miner latency percentiles from JSONL trace streams (pure stdlib).

Each trace is a mapping or a JSONL text line (blank lines are skipped)
holding:

``hotkey``
    Non-empty str identifying the miner. ``cohort``, when present, takes
    precedence so callers can group several miners together.
``latency_ms``
    Finite, non-negative end-to-end wall time in milliseconds.
``queue_ms`` (optional, default ``0``)
    Time spent queued before execution; must not exceed ``latency_ms``.
``execution_ms`` (optional, default ``latency_ms - queue_ms``)
    Time spent executing; ``queue_ms + execution_ms`` must not exceed
    ``latency_ms`` (up to float rounding).
``timed_out`` (optional, default ``False``)
    Bool flagging a request that hit its deadline.

Cohort identities are never reported: each is replaced by ``cohort-`` plus
the first 12 hex digits of its SHA-256 digest, and every other field is
ignored, so neither hotkeys nor secrets carried in traces reach the output or
error messages. Percentiles are nearest-rank (the value at 1-based rank
``ceil(p / 100 * n)`` of the sorted latencies, timeouts included), so they
are always observed values. Wall-time totals use :func:`math.fsum` and
cohorts are ordered by label, so identical inputs in any order yield
identical output.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["PERCENTILES", "LatencyCohortStats", "compute_latency_percentiles", "render_latency_table_md"]

PERCENTILES = (50, 90, 95, 99)
LABEL_PREFIX = "cohort-"
LABEL_HEX_DIGITS = 12


@dataclass(frozen=True)
class LatencyCohortStats:
    cohort: str
    count: int
    timeout_count: int
    timeout_rate: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    queue_ms_total: float
    execution_ms_total: float

    @property
    def queue_share(self) -> float:
        """Fraction of attributed wall time spent queued (``0.0`` when none)."""
        total = self.queue_ms_total + self.execution_ms_total
        return self.queue_ms_total / total if total else 0.0

    @property
    def execution_share(self) -> float:
        """Fraction of attributed wall time spent executing (``0.0`` when none)."""
        total = self.queue_ms_total + self.execution_ms_total
        return self.execution_ms_total / total if total else 0.0


def _anonymize(identity: str) -> str:
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return LABEL_PREFIX + digest[:LABEL_HEX_DIGITS]


def _duration(trace: Mapping[str, Any], key: str, index: int) -> float:
    value = trace[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"trace {index}: {key} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"trace {index}: {key} must be finite and non-negative")
    return float(value)


def _as_mapping(trace: Any, index: int) -> Mapping[str, Any] | None:
    if isinstance(trace, Mapping):
        return trace
    if isinstance(trace, str):
        if not trace.strip():
            return None
        try:
            parsed = json.loads(trace)
        except json.JSONDecodeError:
            # The decoder message would echo the line, which may hold secrets.
            raise ValueError(f"trace {index}: invalid JSON") from None
        if not isinstance(parsed, Mapping):
            raise ValueError(f"trace {index}: JSON line must be an object")
        return parsed
    raise TypeError(f"trace {index}: must be a mapping or JSONL text line, got {type(trace).__name__}")


def _parse(trace: Mapping[str, Any], index: int) -> tuple[str, float, float, float, bool]:
    key = "cohort" if "cohort" in trace else "hotkey"
    identity = trace.get(key)
    if not isinstance(identity, str) or not identity:
        raise ValueError(f"trace {index}: {key} must be a non-empty string")
    if "latency_ms" not in trace:
        raise ValueError(f"trace {index}: missing required field 'latency_ms'")
    latency = _duration(trace, "latency_ms", index)
    queue = _duration(trace, "queue_ms", index) if "queue_ms" in trace else 0.0
    if queue > latency:
        raise ValueError(f"trace {index}: queue_ms must not exceed latency_ms")
    if "execution_ms" in trace:
        execution = _duration(trace, "execution_ms", index)
        split = queue + execution
        # Tolerate float rounding such as 0.1 + 0.2 against a latency of 0.3.
        if split > latency and not math.isclose(split, latency):
            raise ValueError(f"trace {index}: queue_ms + execution_ms must not exceed latency_ms")
    else:
        execution = latency - queue
    timed_out = trace.get("timed_out", False)
    if not isinstance(timed_out, bool):
        raise ValueError(f"trace {index}: timed_out must be a bool")
    return identity, latency, queue, execution, timed_out


def _nearest_rank(ordered: list[float], percentile: int) -> float:
    return ordered[math.ceil(percentile / 100 * len(ordered)) - 1]


def compute_latency_percentiles(traces: Iterable[Any]) -> list[LatencyCohortStats]:
    """Summarize ``traces`` into one :class:`LatencyCohortStats` per cohort.

    Cohorts are sorted by anonymized label. Raises :class:`TypeError` when
    ``traces`` is not an iterable of mappings or text lines and
    :class:`ValueError` for a malformed trace.
    """
    if traces is None or isinstance(traces, (str, bytes, Mapping)):
        raise TypeError("traces must be an iterable of mappings or JSONL text lines")
    groups: dict[str, list[tuple[float, float, float, bool]]] = {}
    for index, raw in enumerate(traces):
        trace = _as_mapping(raw, index)
        if trace is None:
            continue
        identity, *sample = _parse(trace, index)
        groups.setdefault(_anonymize(identity), []).append(tuple(sample))

    stats: list[LatencyCohortStats] = []
    for label in sorted(groups):
        samples = groups[label]
        ordered = sorted(latency for latency, _, _, _ in samples)
        timeouts = sum(1 for *_, timed_out in samples if timed_out)
        p50, p90, p95, p99 = (_nearest_rank(ordered, percentile) for percentile in PERCENTILES)
        stats.append(
            LatencyCohortStats(
                cohort=label,
                count=len(samples),
                timeout_count=timeouts,
                timeout_rate=timeouts / len(samples),
                p50_ms=p50,
                p90_ms=p90,
                p95_ms=p95,
                p99_ms=p99,
                queue_ms_total=math.fsum(queue for _, queue, _, _ in samples),
                execution_ms_total=math.fsum(execution for _, _, execution, _ in samples),
            )
        )
    return stats


def render_latency_table_md(stats: Iterable[LatencyCohortStats]) -> str:
    """Render ``stats`` as a Markdown table, one row per cohort in the given order."""
    header = ["cohort", "count", "timeout rate"]
    header += [f"p{percentile} (ms)" for percentile in PERCENTILES]
    header += ["queue %", "execution %"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in stats:
        cells = [
            row.cohort,
            str(row.count),
            f"{row.timeout_rate * 100:.2f}%",
            f"{row.p50_ms:.3f}",
            f"{row.p90_ms:.3f}",
            f"{row.p95_ms:.3f}",
            f"{row.p99_ms:.3f}",
            f"{row.queue_share * 100:.2f}%",
            f"{row.execution_share * 100:.2f}%",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
