"""Deterministic stratified trace selection for public replay galleries.

A gallery should show what a run really looked like without shipping every
trace. Selection happens in three priority tiers, each filled greedily within
the policy's count and byte budgets:

1. ``outlier`` -- tail-latency traces at or above the policy's latency quantile,
   slowest first.
2. ``rare_failure`` -- one exemplar for every failure class seen at most
   ``rare_failure_max_count`` times, rarest class first.
3. ``representative`` -- accepted runs drawn round-robin across strata (by
   default ``(netuid, method)``) so every stratum is shown before any repeats.

Ordering inside a tier is derived from SHA-256 digests of the policy seed and
the trace id, so the same traces and policy always yield the same gallery,
independent of input order, process or platform. Pure stdlib.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

__all__ = ["GallerySelection", "SamplingPolicy", "select_gallery_traces"]

ACCEPTED = "accepted"
UNKNOWN_FAILURE = "unknown"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class SamplingPolicy:
    """Budgets and tier settings for :func:`select_gallery_traces`.

    ``max_traces`` and ``max_total_bytes`` cap the whole gallery; ``None``
    disables a cap. ``tail_quantile`` is a nearest-rank latency quantile in
    ``(0, 1]``. A failure class is rare when it occurs at most
    ``rare_failure_max_count`` times.
    """

    max_traces: int | None = 50
    max_total_bytes: int | None = 5_000_000
    tail_quantile: float = 0.99
    max_outliers: int = 5
    rare_failure_max_count: int = 3
    representatives_per_stratum: int = 2
    stratum_fields: tuple[str, ...] = ("netuid", "method")
    seed: int | str = 0

    def __post_init__(self) -> None:
        for name in ("max_traces", "max_total_bytes"):
            value = getattr(self, name)
            if value is not None and (not _is_int(value) or value < 0):
                raise ValueError(f"{name} must be a non-negative int or None")
        for name in ("max_outliers", "rare_failure_max_count", "representatives_per_stratum"):
            value = getattr(self, name)
            if not _is_int(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        if not _is_number(self.tail_quantile) or not 0 < self.tail_quantile <= 1:
            raise ValueError("tail_quantile must be a number in (0, 1]")
        if isinstance(self.stratum_fields, str) or not all(
            isinstance(field, str) for field in self.stratum_fields
        ):
            raise TypeError("stratum_fields must be a tuple of field names")
        object.__setattr__(self, "stratum_fields", tuple(self.stratum_fields))
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, str)):
            raise TypeError("seed must be an int or str")


@dataclass(frozen=True)
class GallerySelection:
    """Outcome of a gallery selection.

    ``traces`` are copies of the chosen records in selection order and
    ``reasons`` maps each chosen ``trace_id`` to its tier. ``skipped`` lists
    candidate trace ids that were dropped because a budget was exhausted.
    """

    traces: tuple[dict, ...]
    reasons: Mapping[str, str]
    total_bytes: int
    skipped: tuple[str, ...]

    @property
    def trace_ids(self) -> tuple[str, ...]:
        return tuple(trace["trace_id"] for trace in self.traces)


def _validate(traces: Iterable[Mapping[str, Any]]) -> list[dict]:
    if isinstance(traces, (str, bytes, Mapping)):
        raise TypeError("traces must be an iterable of trace mappings")
    records: list[dict] = []
    seen: set[str] = set()
    for trace in traces:
        if not isinstance(trace, Mapping):
            raise TypeError(f"trace must be a mapping, got {type(trace).__name__}")
        trace_id = trace.get("trace_id")
        if not isinstance(trace_id, str) or not trace_id:
            raise ValueError("trace_id must be a non-empty string")
        if trace_id in seen:
            raise ValueError(f"duplicate trace_id {trace_id!r}")
        seen.add(trace_id)
        latency = trace.get("latency_ms")
        if not _is_number(latency) or not math.isfinite(latency) or latency < 0:
            raise ValueError(f"trace {trace_id!r}: latency_ms must be a finite non-negative number")
        size = trace.get("size_bytes")
        if not _is_int(size) or size < 0:
            raise ValueError(f"trace {trace_id!r}: size_bytes must be a non-negative int")
        if not isinstance(trace.get("outcome"), str):
            raise ValueError(f"trace {trace_id!r}: outcome must be a string")
        records.append(dict(trace))
    return records


def _hash_key(seed: int | str, trace_id: str) -> str:
    return hashlib.sha256(f"{seed}\x1f{trace_id}".encode("utf-8")).hexdigest()


def _failure_class(trace: Mapping[str, Any]) -> str:
    value = trace.get("failure_class")
    return value if isinstance(value, str) and value else UNKNOWN_FAILURE


def _outlier_candidates(records: list[dict], policy: SamplingPolicy) -> list[dict]:
    if not records or policy.max_outliers == 0:
        return []
    latencies = sorted(trace["latency_ms"] for trace in records)
    rank = math.ceil(policy.tail_quantile * len(latencies))
    threshold = latencies[max(rank, 1) - 1]
    tail = [trace for trace in records if trace["latency_ms"] >= threshold]
    tail.sort(key=lambda trace: (-trace["latency_ms"], trace["trace_id"]))
    return tail[: policy.max_outliers]


def _rare_failure_candidates(records: list[dict], policy: SamplingPolicy) -> list[dict]:
    by_class: dict[str, list[dict]] = {}
    for trace in records:
        if trace["outcome"] != ACCEPTED:
            by_class.setdefault(_failure_class(trace), []).append(trace)
    rare = [
        (len(members), name, members)
        for name, members in by_class.items()
        if len(members) <= policy.rare_failure_max_count
    ]
    rare.sort(key=lambda entry: (entry[0], entry[1]))
    return [
        min(members, key=lambda trace: _hash_key(policy.seed, trace["trace_id"]))
        for _, _, members in rare
    ]


def _representative_candidates(records: list[dict], policy: SamplingPolicy) -> list[dict]:
    strata: dict[str, list[dict]] = {}
    for trace in records:
        if trace["outcome"] == ACCEPTED:
            key = json.dumps(
                [trace.get(field) for field in policy.stratum_fields],
                sort_keys=True,
                default=repr,
            )
            strata.setdefault(key, []).append(trace)
    ordered = [
        sorted(members, key=lambda trace: _hash_key(policy.seed, trace["trace_id"]))
        for _, members in sorted(strata.items())
    ]
    return [
        members[rank]
        for rank in range(policy.representatives_per_stratum)
        for members in ordered
        if rank < len(members)
    ]


def select_gallery_traces(
    traces: Iterable[Mapping[str, Any]],
    policy: SamplingPolicy | None = None,
) -> GallerySelection:
    """Select a deterministic, size-capped gallery sample from ``traces``.

    Each trace needs a unique ``trace_id``, ``latency_ms``, ``size_bytes`` and
    ``outcome`` (``"accepted"`` for successful runs); failed traces may carry a
    ``failure_class``. Earlier tiers claim budget first, and a candidate that
    does not fit is skipped while smaller later candidates may still fit.
    Input mappings are never mutated.
    """
    policy = SamplingPolicy() if policy is None else policy
    if not isinstance(policy, SamplingPolicy):
        raise TypeError("policy must be a SamplingPolicy")
    records = _validate(traces)

    tiers = (
        ("outlier", _outlier_candidates(records, policy)),
        ("rare_failure", _rare_failure_candidates(records, policy)),
        ("representative", _representative_candidates(records, policy)),
    )
    selected: list[dict] = []
    reasons: dict[str, str] = {}
    skipped: list[str] = []
    total_bytes = 0
    for reason, candidates in tiers:
        for trace in candidates:
            trace_id = trace["trace_id"]
            if trace_id in reasons or trace_id in skipped:
                continue
            over_count = policy.max_traces is not None and len(selected) >= policy.max_traces
            over_bytes = (
                policy.max_total_bytes is not None
                and total_bytes + trace["size_bytes"] > policy.max_total_bytes
            )
            if over_count or over_bytes:
                skipped.append(trace_id)
                continue
            selected.append(trace)
            reasons[trace_id] = reason
            total_bytes += trace["size_bytes"]
    return GallerySelection(tuple(selected), reasons, total_bytes, tuple(skipped))
