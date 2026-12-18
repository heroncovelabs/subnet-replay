"""Self-contained static HTML view of a replay diff report (stdlib only).

The input is a report from :func:`subnet_replay.diff.diff_trace_runs`. The page
opens with a summary table (span counts and per-kind finding counts) followed
by one side-by-side table per finding kind, each row showing the span's
baseline value next to its candidate value:

``missing_span`` / ``extra_span``
    ``present`` versus ``missing``.
``output_mismatch``
    The baseline and candidate outputs as canonical JSON.
``schema_drift``
    Removed and changed paths with their baseline types versus added and
    changed paths with their candidate types.
``latency_regression``
    Baseline and candidate latency, with the percentage change as a note.

Finding kinds not listed above get their own table with the ``detail`` mapping
shown as JSON in the note column. Every rendered value, including the title,
passes through :func:`html.escape`, and the page carries no external scripts,
styles, or other resources, so the same report always produces byte-identical,
inert HTML.
"""
from __future__ import annotations

import html
import json
from typing import Any, Mapping

from .diff import EXTRA_SPAN, LATENCY_REGRESSION, MISSING_SPAN, OUTPUT_MISMATCH, SCHEMA_DRIFT

__all__ = ["render_diff_html"]

_STYLE = """\
body{font-family:system-ui,sans-serif;margin:1.5rem;color:#222}
table{border-collapse:collapse;width:100%;margin-bottom:1.5rem}
th,td{border-bottom:1px solid #ddd;padding:.25rem .5rem;text-align:left;vertical-align:top}
td.num{text-align:right;font-variant-numeric:tabular-nums}
td.baseline{background:#fdf0f0}
td.candidate{background:#f0f6fd}
.status.pass{color:#2a7a2a}
.status.fail{color:#b02a2a}
code{font-size:.85em;white-space:pre-wrap}"""


def render_diff_html(diff_report: Mapping[str, Any], *, title: str = "Replay Diff Report") -> str:
    """Render ``diff_report`` as a static HTML page of side-by-side tables.

    Raises :class:`TypeError` for a non-string title, a non-mapping report or
    a non-mapping finding, and :class:`ValueError` when the report has no
    ``findings`` list.
    """
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    if not isinstance(diff_report, Mapping):
        raise TypeError("diff_report must be a mapping")
    findings = diff_report.get("findings")
    if not isinstance(findings, (list, tuple)):
        raise ValueError("diff_report must contain a 'findings' list")
    for index, finding in enumerate(findings):
        if not isinstance(finding, Mapping):
            raise TypeError(f"finding {index}: expected mapping")

    escaped_title = _escape(title)
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">",
        f"<title>{escaped_title}</title>",
        f"<style>\n{_STYLE}\n</style>",
        "</head>",
        "<body>",
        f"<h1>{escaped_title}</h1>",
    ]
    lines += _summary_section(diff_report, findings)
    if not findings:
        lines.append('<p class="empty">No differences found.</p>')
    for kind in sorted({str(finding.get("kind", "")) for finding in findings}):
        lines += _kind_section(kind, [f for f in findings if str(f.get("kind", "")) == kind])
    lines += ["</body>", "</html>"]
    return "\n".join(lines) + "\n"


def _summary_section(diff_report: Mapping[str, Any], findings: list[Mapping[str, Any]]) -> list[str]:
    ok = not findings
    status = '<span class="status pass">PASS</span>' if ok else '<span class="status fail">FAIL</span>'
    rows = [
        ("Baseline spans", diff_report.get("baseline_span_count")),
        ("Candidate spans", diff_report.get("candidate_span_count")),
        ("Matched spans", diff_report.get("matched_span_count")),
    ]
    counts = diff_report.get("counts")
    if isinstance(counts, Mapping):
        rows += sorted((str(kind), count) for kind, count in counts.items())
    lines = [
        f'<p class="summary">{status} {_escape(_plural(len(findings), "finding"))}</p>',
        '<table class="summary">',
        "<thead><tr><th>Metric</th><th>Value</th></tr></thead>",
        "<tbody>",
    ]
    lines += [f'<tr><td>{_escape(name)}</td><td class="num">{_escape(value)}</td></tr>' for name, value in rows]
    lines += ["</tbody>", "</table>"]
    return lines


def _kind_section(kind: str, findings: list[Mapping[str, Any]]) -> list[str]:
    lines = [
        f'<h2 id="{_escape(kind)}">{_escape(kind)} ({len(findings)})</h2>',
        f'<table class="findings" data-kind="{_escape(kind)}">',
        "<thead><tr><th>Trace</th><th>Span</th><th>Baseline</th><th>Candidate</th><th>Note</th></tr></thead>",
        "<tbody>",
    ]
    for finding in findings:
        detail = finding.get("detail")
        baseline, candidate, note = _sides(kind, detail if isinstance(detail, Mapping) else {})
        cells = [
            f"<td>{_escape(finding.get('trace_id'))}</td>",
            f"<td>{_escape(finding.get('span_id'))}</td>",
            f'<td class="baseline">{_join(baseline)}</td>',
            f'<td class="candidate">{_join(candidate)}</td>',
            f"<td>{_join(note)}</td>",
        ]
        lines.append("<tr>" + "".join(cells) + "</tr>")
    lines += ["</tbody>", "</table>"]
    return lines


def _sides(kind: str, detail: Mapping[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Return the ``(baseline, candidate, note)`` cell lines for a finding."""
    if kind == MISSING_SPAN:
        return ["present"], ["missing"], []
    if kind == EXTRA_SPAN:
        return ["missing"], ["present"], []
    if kind == OUTPUT_MISMATCH:
        return [_fmt_json(detail.get("baseline"))], [_fmt_json(detail.get("candidate"))], []
    if kind == SCHEMA_DRIFT:
        baseline = [f"removed {path}" for path in detail.get("removed", [])]
        candidate = [f"added {path}" for path in detail.get("added", [])]
        for change in detail.get("changed", []):
            baseline.append(f"{change['path']}: {'|'.join(change['baseline'])}")
            candidate.append(f"{change['path']}: {'|'.join(change['candidate'])}")
        return baseline, candidate, []
    if kind == LATENCY_REGRESSION:
        return (
            [f"{_fmt_ms(detail.get('baseline_ms'))} ms"],
            [f"{_fmt_ms(detail.get('candidate_ms'))} ms"],
            [f"+{detail.get('regression_pct', 0):.2f}%"],
        )
    return [], [], ([_fmt_json(dict(detail))] if detail else [])


def _join(parts: list[str]) -> str:
    return "<br>".join(f"<code>{_escape(part)}</code>" for part in parts)


def _escape(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _fmt_json(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(value)


def _fmt_ms(value: Any) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"
