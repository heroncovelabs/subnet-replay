"""Deterministic Markdown rendering of replay diff and SLO reports (stdlib only).

The input is a report from :func:`subnet_replay.diff.diff_trace_runs` and,
optionally, one from :func:`subnet_replay.slo.evaluate_slo_budget`. All
user-controlled text (trace ids, span ids, output values) is escaped so it can
never break the surrounding Markdown, and every list is emitted in a stable
order so the same inputs always render byte-identical output.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from .diff import LATENCY_REGRESSION, OUTPUT_MISMATCH

__all__ = ["TOP_LATENCY_REGRESSIONS", "escape_markdown", "render_replay_report_markdown"]

TOP_LATENCY_REGRESSIONS = 5

# Characters that can start inline Markdown/HTML syntax or split a table cell.
_MARKDOWN_SPECIAL = frozenset("\\`*_[]<>#|~")


def escape_markdown(text: str) -> str:
    """Backslash-escape Markdown syntax and flatten line breaks to ``<br>``.

    The result is safe to embed in paragraphs and table cells alike.
    """
    escaped = "".join("\\" + ch if ch in _MARKDOWN_SPECIAL else ch for ch in text)
    return escaped.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br>")


def render_replay_report_markdown(
    diff_report: Mapping[str, Any], slo_report: Mapping[str, Any] | None = None
) -> str:
    """Render a diff report, and optionally an SLO report, as Markdown."""
    findings = diff_report["findings"]
    diff_ok = bool(diff_report["ok"])
    slo_ok = slo_report is None or slo_report["status"] == "pass"

    lines = [
        "# Replay report",
        "",
        f"**Overall:** {_badge(diff_ok and slo_ok)}",
        f"**Diff:** {_badge(diff_ok)} ({_plural(len(findings), 'finding')})",
    ]
    if slo_report is not None:
        lines.append(f"**SLO:** {_badge(slo_ok)} ({_slo_reason(slo_report)})")

    lines += ["", "## Diff summary", "", "| Metric | Value |", "| --- | --- |"]
    lines.append(f"| Baseline spans | {diff_report['baseline_span_count']} |")
    lines.append(f"| Candidate spans | {diff_report['candidate_span_count']} |")
    lines.append(f"| Matched spans | {diff_report['matched_span_count']} |")
    for kind, count in sorted(diff_report["counts"].items()):
        lines.append(f"| {escape_markdown(kind)} | {count} |")

    if slo_report is not None:
        lines += ["", "## SLO", ""] + _slo_table(slo_report)

    lines += ["", "## Top latency regressions", ""] + _latency_section(findings, diff_report)
    lines += ["", "## Output mismatches", ""] + _mismatch_section(findings)
    return "\n".join(lines) + "\n"


def _badge(ok: bool) -> str:
    return "✅ PASS" if ok else "❌ FAIL"


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _slo_reason(slo_report: Mapping[str, Any]) -> str:
    return "burn rate {}, p95 {}ms / limit {}ms".format(
        _fmt_rate(slo_report["burn_rate"]), _fmt_num(slo_report["p95_ms"]), _fmt_num(slo_report["p95_limit_ms"])
    )


def _slo_table(slo_report: Mapping[str, Any]) -> list[str]:
    rows = [
        ("Records", str(slo_report["count"])),
        ("Failures", str(slo_report["failures"])),
        ("Success rate", _fmt_pct(slo_report["success_rate"])),
        ("Target success rate", _fmt_pct(slo_report["target_success_rate"])),
        ("Burn rate", _fmt_rate(slo_report["burn_rate"])),
        ("Error budget", _badge(bool(slo_report["budget_ok"]))),
        ("p95 latency (ms)", _fmt_num(slo_report["p95_ms"])),
        ("p95 limit (ms)", _fmt_num(slo_report["p95_limit_ms"])),
        ("Latency", _badge(bool(slo_report["latency_ok"]))),
    ]
    return ["| Metric | Value |", "| --- | --- |"] + [f"| {name} | {value} |" for name, value in rows]


def _latency_section(findings: list[Mapping[str, Any]], diff_report: Mapping[str, Any]) -> list[str]:
    regressions = [f for f in findings if f["kind"] == LATENCY_REGRESSION]
    if not regressions:
        return ["_No latency regressions._"]
    regressions.sort(key=lambda f: (-f["detail"]["regression_pct"], f["trace_id"], f["span_id"]))
    shown = regressions[:TOP_LATENCY_REGRESSIONS]
    lines = [
        "Threshold: +{:.2f}%. Showing {} of {}.".format(
            diff_report["latency_regression_pct"], len(shown), len(regressions)
        ),
        "",
        "| Trace | Span | Baseline (ms) | Candidate (ms) | Regression |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for finding in shown:
        detail = finding["detail"]
        lines.append(
            "| {} | {} | {} | {} | +{:.2f}% |".format(
                escape_markdown(finding["trace_id"]),
                escape_markdown(finding["span_id"]),
                _fmt_num(detail["baseline_ms"]),
                _fmt_num(detail["candidate_ms"]),
                detail["regression_pct"],
            )
        )
    return lines


def _mismatch_section(findings: list[Mapping[str, Any]]) -> list[str]:
    mismatches = [f for f in findings if f["kind"] == OUTPUT_MISMATCH]
    if not mismatches:
        return ["_No output mismatches._"]
    mismatches.sort(key=lambda f: (f["trace_id"], f["span_id"]))
    lines = ["| Trace | Span | Baseline | Candidate |", "| --- | --- | --- | --- |"]
    for finding in mismatches:
        detail = finding["detail"]
        lines.append(
            "| {} | {} | {} | {} |".format(
                escape_markdown(finding["trace_id"]),
                escape_markdown(finding["span_id"]),
                escape_markdown(_fmt_value(detail["baseline"])),
                escape_markdown(_fmt_value(detail["candidate"])),
            )
        )
    return lines


def _fmt_value(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)


def _fmt_num(value: Any) -> str:
    return "n/a" if value is None else f"{value:g}"


def _fmt_pct(fraction: float) -> str:
    return f"{fraction * 100:.2f}%"


def _fmt_rate(rate: float) -> str:
    return "∞" if rate == float("inf") else f"{rate:.2f}"
