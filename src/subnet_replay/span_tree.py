"""Reconstruct parent-child trace trees and compute critical-path durations.

Stdlib only. Each input record is a mapping with:

* ``trace_id`` (non-empty str)
* ``span_id`` (non-empty str, unique within its trace)
* ``parent_span_id`` (non-empty str, or None/absent for a root span)
* ``start_ms`` / ``end_ms`` (finite numbers, ``end_ms >= start_ms``)

Orphans are spans whose ``parent_span_id`` names a span missing from the same
trace; they become roots flagged ``orphan=True`` and are listed in the trace's
``orphans``. Spans whose parent chain loops back on itself, and every span
hanging below such a loop, never reach a root; they are omitted from ``roots``
and each distinct loop is reported in the trace's ``cycles`` as a sorted list
of span ids.

Critical path: the self time of a span is its duration minus the length of the
union of its children's intervals (clipped to the span). The critical path of a
span is its self time plus the best critical path among its children, i.e. the
maximum total self time along any root-to-leaf chain. Ties are broken by the
smaller span id, which keeps the output deterministic.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

__all__ = ["build_span_trees", "compute_critical_path"]


def _require_str(record: Mapping[str, Any], key: str, index: int) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"record {index}: {key} must be a non-empty string")
    return value


def _require_time(record: Mapping[str, Any], key: str, index: int) -> float:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"record {index}: {key} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"record {index}: {key} must be finite")
    return value


def _parse(records: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    if isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be an iterable of mappings")
    traces: dict[str, dict[str, dict[str, Any]]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index}: must be a mapping")
        trace_id = _require_str(record, "trace_id", index)
        span_id = _require_str(record, "span_id", index)
        parent = record.get("parent_span_id")
        if parent is not None and (not isinstance(parent, str) or not parent):
            raise ValueError(f"record {index}: parent_span_id must be a non-empty string or None")
        start = _require_time(record, "start_ms", index)
        end = _require_time(record, "end_ms", index)
        if end < start:
            raise ValueError(f"record {index}: end_ms must be >= start_ms")
        spans = traces.setdefault(trace_id, {})
        if span_id in spans:
            raise ValueError(f"record {index}: duplicate span_id {span_id!r} in trace {trace_id!r}")
        spans[span_id] = {
            "span_id": span_id,
            "parent_span_id": parent,
            "start_ms": start,
            "end_ms": end,
        }
    return traces


def _find_cycles(spans: dict[str, dict[str, Any]]) -> tuple[set[str], list[list[str]]]:
    """Return (ids that never reach a root or orphan, sorted list of distinct loops)."""
    # state: absent = unvisited, "open" = on current walk, "ok" = reaches root/orphan,
    # "bad" = never reaches a root/orphan.
    state: dict[str, str] = {}
    loops: list[list[str]] = []
    loop_keys: set[tuple[str, ...]] = set()
    for start_id in sorted(spans):
        if start_id in state:
            continue
        chain: list[str] = []
        current: str | None = start_id
        outcome = "ok"
        while True:
            if current is None or current not in spans:
                outcome = "ok"  # reached a root or an orphan
                break
            if current in state:
                if state[current] == "open":
                    # Loop: members are the chain from the first occurrence onward.
                    members = chain[chain.index(current):]
                    key = tuple(sorted(members))
                    if key not in loop_keys:
                        loop_keys.add(key)
                        loops.append(list(key))
                    outcome = "bad"
                else:
                    outcome = state[current]
                break
            state[current] = "open"
            chain.append(current)
            current = spans[current]["parent_span_id"]
        for span_id in chain:
            state[span_id] = outcome
    cyclic = {span_id for span_id, st in state.items() if st == "bad"}
    return cyclic, sorted(loops)


def _make_node(span: dict[str, Any], children: list[dict[str, Any]], orphan: bool) -> dict[str, Any]:
    return {
        "span_id": span["span_id"],
        "parent_span_id": span["parent_span_id"],
        "start_ms": span["start_ms"],
        "end_ms": span["end_ms"],
        "duration_ms": span["end_ms"] - span["start_ms"],
        "orphan": orphan,
        "children": children,
    }


def _build_one(trace_id: str, spans: dict[str, dict[str, Any]]) -> dict[str, Any]:
    cyclic, loops = _find_cycles(spans)
    children_of: dict[str, list[str]] = {}
    root_ids: list[str] = []
    orphan_ids: list[str] = []
    for span_id in sorted(spans):
        if span_id in cyclic:
            continue
        parent = spans[span_id]["parent_span_id"]
        if parent is None:
            root_ids.append(span_id)
        elif parent in spans:
            children_of.setdefault(parent, []).append(span_id)
        else:
            orphan_ids.append(span_id)
            root_ids.append(span_id)

    def build(span_id: str, orphan: bool) -> dict[str, Any]:
        kids = sorted(children_of.get(span_id, []), key=lambda c: (spans[c]["start_ms"], c))
        return _make_node(spans[span_id], [build(c, False) for c in kids], orphan)

    ordered_roots = sorted(root_ids, key=lambda r: (spans[r]["start_ms"], r))
    return {
        "trace_id": trace_id,
        "span_count": len(spans),
        "roots": [build(r, r in orphan_ids) for r in ordered_roots],
        "orphans": sorted(orphan_ids),
        "cycles": loops,
    }


def build_span_trees(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Group records by trace and build one tree dict per trace, sorted by trace_id."""
    traces = _parse(records)
    return [_build_one(trace_id, traces[trace_id]) for trace_id in sorted(traces)]


def _union_length(intervals: list[tuple[float, float]]) -> float:
    total = 0.0
    cur_start: float | None = None
    cur_end = 0.0
    for start, end in sorted(intervals):
        if cur_start is None or start > cur_end:
            if cur_start is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_start is not None:
        total += cur_end - cur_start
    return total


def _self_time(node: dict[str, Any]) -> float:
    lo, hi = node["start_ms"], node["end_ms"]
    clipped = []
    for child in node["children"]:
        s, e = max(child["start_ms"], lo), min(child["end_ms"], hi)
        if e > s:
            clipped.append((s, e))
    return node["duration_ms"] - _union_length(clipped)


def _best_path(node: dict[str, Any]) -> tuple[float, list[str]]:
    best_total = 0.0
    best_path: list[str] = []
    found = False
    for child in sorted(node["children"], key=lambda c: c["span_id"]):
        total, path = _best_path(child)
        if not found or total > best_total:
            best_total, best_path, found = total, path, True
    return _self_time(node) + best_total, [node["span_id"]] + best_path


def compute_critical_path(tree: Mapping[str, Any]) -> dict[str, Any]:
    """Compute the critical path of a tree dict from build_span_trees.

    Also accepts a single node dict. Returns ``{"trace_id", "duration_ms", "path"}``;
    ``path`` lists span ids from the chosen root down to a leaf. A tree with no
    roots yields duration 0.0 and an empty path.
    """
    if "roots" in tree:
        roots = tree["roots"]
        trace_id = tree.get("trace_id")
    else:
        roots = [tree]
        trace_id = None
    best_total = 0.0
    best_path: list[str] = []
    found = False
    for root in sorted(roots, key=lambda r: r["span_id"]):
        total, path = _best_path(root)
        if not found or total > best_total:
            best_total, best_path, found = total, path, True
    return {"trace_id": trace_id, "duration_ms": best_total, "path": best_path}
