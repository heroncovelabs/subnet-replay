"""Deterministic span-level diffing of a baseline and a candidate trace run.

Stdlib only. Each record is a mapping identified by its ``trace_id`` and
``span_id``; the optional ``output`` value is compared structurally and by
value, and the optional ``latency_ms`` value is compared as a percentage
change. Findings are always returned sorted by ``(trace_id, span_id, kind)``
so the same inputs produce an identical report.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

MISSING_SPAN = "missing_span"
EXTRA_SPAN = "extra_span"
SCHEMA_DRIFT = "schema_drift"
OUTPUT_MISMATCH = "output_mismatch"
LATENCY_REGRESSION = "latency_regression"

FINDING_KINDS = (EXTRA_SPAN, LATENCY_REGRESSION, MISSING_SPAN, OUTPUT_MISMATCH, SCHEMA_DRIFT)

_SpanKey = tuple[str, str]


def diff_trace_runs(
    baseline_records: Iterable[Mapping[str, Any]],
    candidate_records: Iterable[Mapping[str, Any]],
    *,
    latency_regression_pct: float = 25.0,
) -> dict[str, Any]:
    """Compare two runs span by span and return a deterministic report.

    Spans present only in the baseline are ``missing_span``; spans present only
    in the candidate are ``extra_span``. For matched spans, a change in the
    output's shape (keys or value types) is ``schema_drift``; otherwise any
    change in value is ``output_mismatch``. A candidate latency more than
    ``latency_regression_pct`` percent above a positive baseline latency is a
    ``latency_regression``.
    """
    if (
        not isinstance(latency_regression_pct, (int, float))
        or isinstance(latency_regression_pct, bool)
        or not math.isfinite(latency_regression_pct)
        or latency_regression_pct < 0
    ):
        raise ValueError("latency_regression_pct must be a finite non-negative number")

    baseline = _index_records(baseline_records, "baseline")
    candidate = _index_records(candidate_records, "candidate")

    findings: list[dict[str, Any]] = []
    for key in baseline.keys() - candidate.keys():
        findings.append(_finding(MISSING_SPAN, key, {}))
    for key in candidate.keys() - baseline.keys():
        findings.append(_finding(EXTRA_SPAN, key, {}))
    matched = baseline.keys() & candidate.keys()
    for key in matched:
        findings.extend(_compare_span(key, baseline[key], candidate[key], float(latency_regression_pct)))
    findings.sort(key=lambda f: (f["trace_id"], f["span_id"], f["kind"]))

    counts = {kind: 0 for kind in FINDING_KINDS}
    for finding in findings:
        counts[finding["kind"]] += 1

    return {
        "baseline_span_count": len(baseline),
        "candidate_span_count": len(candidate),
        "matched_span_count": len(matched),
        "latency_regression_pct": float(latency_regression_pct),
        "counts": counts,
        "findings": findings,
        "ok": not findings,
    }


def summarize_diff(diff_report: Mapping[str, Any]) -> str:
    """Render a report from :func:`diff_trace_runs` as stable plain text."""
    counts = diff_report["counts"]
    findings = diff_report["findings"]
    lines = [
        "spans: baseline={} candidate={} matched={}".format(
            diff_report["baseline_span_count"],
            diff_report["candidate_span_count"],
            diff_report["matched_span_count"],
        ),
        "findings: {} ({})".format(
            len(findings), ", ".join(f"{kind}={counts[kind]}" for kind in sorted(counts))
        ),
    ]
    if not findings:
        lines.append("no differences found")
    for finding in findings:
        line = f"- {finding['kind']} {finding['trace_id']}/{finding['span_id']}"
        detail = _describe(finding["kind"], finding["detail"])
        lines.append(f"{line}: {detail}" if detail else line)
    return "\n".join(lines)


def _index_records(records: Iterable[Mapping[str, Any]], label: str) -> dict[_SpanKey, Mapping[str, Any]]:
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"{label} records must be an iterable of mappings")
    indexed: dict[_SpanKey, Mapping[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"{label} record {index}: expected mapping")
        for name in ("trace_id", "span_id"):
            if not isinstance(record.get(name), str) or not record[name]:
                raise ValueError(f"{label} record {index}: {name} must be a non-empty string")
        latency = record.get("latency_ms")
        if latency is not None and (
            not isinstance(latency, (int, float))
            or isinstance(latency, bool)
            or not math.isfinite(latency)
            or latency < 0
        ):
            raise ValueError(f"{label} record {index}: latency_ms must be a finite non-negative number")
        key = (record["trace_id"], record["span_id"])
        if key in indexed:
            raise ValueError(f"{label} record {index}: duplicate trace_id/span_id pair")
        indexed[key] = record
    return indexed


def _compare_span(
    key: _SpanKey, baseline: Mapping[str, Any], candidate: Mapping[str, Any], threshold_pct: float
) -> list[dict[str, Any]]:
    findings = []
    base_output = baseline.get("output")
    cand_output = candidate.get("output")
    base_schema = _schema(base_output)
    cand_schema = _schema(cand_output)
    if base_schema != cand_schema:
        findings.append(_finding(SCHEMA_DRIFT, key, _schema_delta(base_schema, cand_schema)))
    elif base_output != cand_output:
        findings.append(_finding(OUTPUT_MISMATCH, key, {"baseline": base_output, "candidate": cand_output}))

    base_latency = baseline.get("latency_ms")
    cand_latency = candidate.get("latency_ms")
    if base_latency is not None and cand_latency is not None and base_latency > 0:
        change_pct = (cand_latency - base_latency) / base_latency * 100.0
        if change_pct > threshold_pct:
            findings.append(
                _finding(
                    LATENCY_REGRESSION,
                    key,
                    {
                        "baseline_ms": float(base_latency),
                        "candidate_ms": float(cand_latency),
                        "regression_pct": round(change_pct, 2),
                    },
                )
            )
    return findings


def _finding(kind: str, key: _SpanKey, detail: dict[str, Any]) -> dict[str, Any]:
    return {"kind": kind, "trace_id": key[0], "span_id": key[1], "detail": detail}


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, Mapping):
        return "object"
    if isinstance(value, (list, tuple)):
        return "array"
    return type(value).__name__


def _schema(value: Any) -> dict[str, tuple[str, ...]]:
    """Map each JSON path in ``value`` to the sorted set of types seen there.

    Array elements share the ``[]`` path so a change in length is not drift.
    """
    found: dict[str, set[str]] = {}
    _collect_schema(value, "$", found)
    return {path: tuple(sorted(types)) for path, types in found.items()}


def _collect_schema(value: Any, path: str, found: dict[str, set[str]]) -> None:
    found.setdefault(path, set()).add(_type_name(value))
    if isinstance(value, Mapping):
        for name, item in value.items():
            _collect_schema(item, f"{path}.{name}", found)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_schema(item, f"{path}[]", found)


def _schema_delta(baseline: dict[str, tuple[str, ...]], candidate: dict[str, tuple[str, ...]]) -> dict[str, Any]:
    return {
        "added": sorted(candidate.keys() - baseline.keys()),
        "removed": sorted(baseline.keys() - candidate.keys()),
        "changed": [
            {"path": path, "baseline": list(baseline[path]), "candidate": list(candidate[path])}
            for path in sorted(baseline.keys() & candidate.keys())
            if baseline[path] != candidate[path]
        ],
    }


def _describe(kind: str, detail: Mapping[str, Any]) -> str:
    if kind == SCHEMA_DRIFT:
        parts = []
        if detail["added"]:
            parts.append("added " + ", ".join(detail["added"]))
        if detail["removed"]:
            parts.append("removed " + ", ".join(detail["removed"]))
        for change in detail["changed"]:
            parts.append(
                "changed {} {} -> {}".format(
                    change["path"], "|".join(change["baseline"]), "|".join(change["candidate"])
                )
            )
        return "; ".join(parts)
    if kind == OUTPUT_MISMATCH:
        return f"{detail['baseline']!r} -> {detail['candidate']!r}"
    if kind == LATENCY_REGRESSION:
        return "{:g}ms -> {:g}ms (+{:.2f}%)".format(
            detail["baseline_ms"], detail["candidate_ms"], detail["regression_pct"]
        )
    return ""
