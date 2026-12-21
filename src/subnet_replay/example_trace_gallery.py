"""Redacted example subnet traces and an interactive HTML gallery (stdlib only).

:func:`build_example_traces` returns a few small, fully deterministic example
workflows spanning several Bittensor subnets: a healthy fan-out, a run
dominated by one slow subnet, and a run with failed calls. The raw spans carry
stand-in credentials (``Authorization`` headers, ``api_key`` fields, URL
passwords) that are scrubbed with
:func:`~subnet_replay.redact.redact_trace_record` before being returned, so the
examples double as a demonstration of redaction.

:func:`summarize_example_trace` reports where a trace's time went (per
subnet/operation totals and shares) and where it failed, and
:func:`render_trace_gallery_html` turns a list of examples into one
self-contained HTML page: a waterfall and time breakdown per example, tabs to
switch between examples and a "failures only" toggle, driven by a small inline
script. The page loads no external resources, every rendered value passes
through :func:`html.escape`, and the same inputs always produce byte-identical
output.

Each span is a mapping with:

``latency_ms``
    Required finite non-negative duration.
``start_ms``
    Optional finite start time. Spans without one start where the previous
    span ended (the first at ``0``).
``span_id``, ``subnet_uid``, ``operation``, ``status_code``, ``error``
    Optional labels. A span failed when ``status_code >= 400`` or ``error`` is
    a non-empty value.
``request``
    Optional (already redacted) request details, shown as JSON.
"""
from __future__ import annotations

import html
import json
import math
from typing import Any, Iterable, Mapping

from .redact import redact_trace_record

__all__ = ["build_example_traces", "render_trace_gallery_html", "summarize_example_trace"]

# Stand-in secrets; every one must be gone after redaction.
_DEMO_PASSWORD = "hunter2"
_DEMO_BEARER = "Bearer demo-" + "token"

# (span_id, subnet_uid, operation, start_ms, latency_ms, status_code, error)
_EXAMPLES: tuple[tuple[str, str, tuple[tuple[Any, ...], ...]], ...] = (
    (
        "healthy-fanout",
        "Prompt, rank and price calls that all succeed in parallel.",
        (
            ("s1", 1, "prompt", 0.0, 182.5, 200, None),
            ("s2", 18, "score", 0.0, 96.0, 200, None),
            ("s3", 76, "quote", 0.0, 141.25, 200, None),
            ("s4", 18, "score", 182.5, 40.0, 200, None),
        ),
    ),
    (
        "slow-subnet",
        "Sequential calls where subnet 1 dominates the request time.",
        (
            ("s1", 76, "quote", 0.0, 120.0, 200, None),
            ("s2", 1, "prompt", 120.0, 1450.0, 200, None),
            ("s3", 18, "score", 1570.0, 90.0, 200, None),
        ),
    ),
    (
        "partial-failure",
        "A timed-out prompt is retried, and a price lookup fails outright.",
        (
            ("s1", 1, "prompt", 0.0, 3000.0, 504, "upstream timeout"),
            ("s2", 1, "prompt", 3000.0, 210.0, 200, None),
            ("s3", 76, "quote", 3000.0, 35.0, 500, "price feed unavailable"),
            ("s4", 18, "score", 3210.0, 88.0, 200, None),
        ),
    ),
)

_STYLE = """\
body{font-family:system-ui,sans-serif;margin:1.5rem;color:#222}
nav button{margin-right:.25rem;padding:.25rem .75rem;border:1px solid #888;background:#fff;cursor:pointer}
nav button[aria-selected=true]{background:#4a7bd0;color:#fff}
table{border-collapse:collapse;width:100%;margin-bottom:1rem}
th,td{border-bottom:1px solid #ddd;padding:.25rem .5rem;text-align:left;vertical-align:top}
td.num{text-align:right;font-variant-numeric:tabular-nums}
td.lane{width:40%}
.track{position:relative;height:1rem;background:#f3f3f3}
.bar{position:absolute;top:0;height:100%;min-width:1px;background:#4a7bd0}
tr.failed .bar{background:#d04a4a}
tr.failed td.status{color:#b02a2a;font-weight:bold}
body.failures-only tr.span:not(.failed){display:none}
pre{margin:0;font-size:.8em;white-space:pre-wrap}"""

_SCRIPT = """\
(function(){
var tabs=Array.prototype.slice.call(document.querySelectorAll('nav button[data-example]'));
var sections=Array.prototype.slice.call(document.querySelectorAll('section.example'));
function show(id){
sections.forEach(function(s){s.hidden=s.id!==id;});
tabs.forEach(function(b){b.setAttribute('aria-selected',String(b.getAttribute('data-example')===id));});
}
tabs.forEach(function(b){b.addEventListener('click',function(){show(b.getAttribute('data-example'));});});
var toggle=document.getElementById('failures-only');
toggle.addEventListener('change',function(){document.body.classList.toggle('failures-only',toggle.checked);});
if(tabs.length){show(tabs[0].getAttribute('data-example'));}
})();"""


def build_example_traces() -> list[dict[str, Any]]:
    """Return the built-in example traces, redacted.

    Each example is a dict with ``name``, ``description`` and ``spans`` (span
    records as described in the module docstring). Every call builds fresh
    objects, so callers may mutate the result freely.
    """
    examples = []
    for name, description, spans in _EXAMPLES:
        records = [_raw_span(name, *span) for span in spans]
        examples.append(
            {
                "name": name,
                "description": description,
                "spans": [redact_trace_record(record) for record in records],
            }
        )
    return examples


def _raw_span(
    trace_id: str,
    span_id: str,
    subnet_uid: int,
    operation: str,
    start_ms: float,
    latency_ms: float,
    status_code: int,
    error: str | None,
) -> dict[str, Any]:
    span: dict[str, Any] = {
        "trace_id": trace_id,
        "span_id": span_id,
        "subnet_uid": subnet_uid,
        "operation": operation,
        "start_ms": start_ms,
        "latency_ms": latency_ms,
        "status_code": status_code,
        "request": {
            "url": f"https://validator:{_DEMO_PASSWORD}@subnet-{subnet_uid}.example/{operation}",
            "headers": {"Authorization": _DEMO_BEARER, "Content-Type": "application/json"},
            "body": {"api_key": _DEMO_PASSWORD, "operation": operation},
        },
    }
    if error is not None:
        span["error"] = error
    return span


def summarize_example_trace(spans: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize where a trace's request time went and where it failed.

    Returns a dict with ``span_count``, ``wall_ms`` (earliest start to latest
    end), ``busy_ms`` (sum of latencies), ``breakdown`` (one entry per
    ``(subnet_uid, operation)`` with ``calls``, ``failures``, ``total_ms`` and
    ``share_pct`` of ``busy_ms``, largest ``total_ms`` first) and ``failures``
    (``span_id``, ``subnet_uid``, ``operation``, ``status_code``, ``error``
    and ``offset_ms`` of each failed span, in input order).

    Raises :class:`TypeError` for non-mapping spans and :class:`ValueError`
    for missing or invalid timing fields.
    """
    rows = _rows(spans)
    timings = _timings(rows)
    origin = min((start for start, _ in timings), default=0.0)
    wall = max((start + latency for start, latency in timings), default=0.0) - origin
    busy = sum(latency for _, latency in timings)

    groups: dict[tuple[str, str], dict[str, Any]] = {}
    failures = []
    for row, (start, latency) in zip(rows, timings):
        subnet, operation = _label(row.get("subnet_uid")), _label(row.get("operation"))
        entry = groups.setdefault(
            (subnet, operation),
            {"subnet_uid": row.get("subnet_uid"), "operation": operation, "calls": 0, "failures": 0, "total_ms": 0.0},
        )
        entry["calls"] += 1
        entry["total_ms"] += latency
        if _is_failure(row):
            entry["failures"] += 1
            failures.append(
                {
                    "span_id": row.get("span_id"),
                    "subnet_uid": row.get("subnet_uid"),
                    "operation": operation,
                    "status_code": row.get("status_code"),
                    "error": row.get("error"),
                    "offset_ms": start - origin,
                }
            )

    breakdown = sorted(groups.items(), key=lambda item: (-item[1]["total_ms"], item[0]))
    for _, entry in breakdown:
        entry["share_pct"] = entry["total_ms"] / busy * 100 if busy > 0 else 0.0
    return {
        "span_count": len(rows),
        "wall_ms": wall,
        "busy_ms": busy,
        "breakdown": [entry for _, entry in breakdown],
        "failures": failures,
    }


def render_trace_gallery_html(
    examples: Iterable[Mapping[str, Any]], *, title: str = "Subnet Replay Example Traces"
) -> str:
    """Render ``examples`` (as returned by :func:`build_example_traces`) as one HTML page.

    Each example needs a non-empty, unique string ``name`` and a ``spans``
    list; ``description`` is optional. Raises :class:`TypeError` for a
    non-string title or malformed examples, and :class:`ValueError` for
    duplicate names or invalid span timing.
    """
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    items = _examples(examples)

    escaped_title = _escape(title)
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; "
        "style-src 'unsafe-inline'; script-src 'unsafe-inline'\">",
        f"<title>{escaped_title}</title>",
        f"<style>\n{_STYLE}\n</style>",
        "</head>",
        "<body>",
        f"<h1>{escaped_title}</h1>",
    ]
    if not items:
        lines.append('<p class="empty">No example traces.</p>')
    else:
        lines.append("<nav>")
        for index, (name, _, _) in enumerate(items):
            lines.append(f'<button type="button" data-example="example-{index}">{_escape(name)}</button>')
        lines += [
            "</nav>",
            '<p><label><input type="checkbox" id="failures-only"> Show failed spans only</label></p>',
        ]
        for index, (name, description, spans) in enumerate(items):
            lines += _render_example(index, name, description, spans)
        lines.append(f"<script>\n{_SCRIPT}\n</script>")
    lines += ["</body>", "</html>"]
    return "\n".join(lines) + "\n"


def _examples(examples: Iterable[Mapping[str, Any]]) -> list[tuple[str, str, list[Mapping[str, Any]]]]:
    if isinstance(examples, (str, bytes, Mapping)):
        raise TypeError("examples must be an iterable of example mappings")
    items = []
    seen: set[str] = set()
    for index, example in enumerate(examples):
        if not isinstance(example, Mapping):
            raise TypeError(f"example {index}: must be a mapping, got {type(example).__name__}")
        name = example.get("name")
        if not isinstance(name, str) or not name:
            raise TypeError(f"example {index}: 'name' must be a non-empty string")
        if name in seen:
            raise ValueError(f"example {index}: duplicate name {name!r}")
        seen.add(name)
        description = example.get("description", "")
        if not isinstance(description, str):
            raise TypeError(f"example {index}: 'description' must be a string")
        spans = example.get("spans")
        if not isinstance(spans, (list, tuple)):
            raise TypeError(f"example {index}: 'spans' must be a list")
        items.append((name, description, _rows(spans)))
    return items


def _render_example(index: int, name: str, description: str, spans: list[Mapping[str, Any]]) -> list[str]:
    summary = summarize_example_trace(spans)
    lines = [f'<section class="example" id="example-{index}">', f"<h2>{_escape(name)}</h2>"]
    if description:
        lines.append(f'<p class="description">{_escape(description)}</p>')
    if not spans:
        return lines + ['<p class="empty">No spans recorded.</p>', "</section>"]

    lines.append(
        f'<p class="summary">{summary["span_count"]} spans, wall time {_fmt_ms(summary["wall_ms"])} ms, '
        f'busy time {_fmt_ms(summary["busy_ms"])} ms, {len(summary["failures"])} failed</p>'
    )
    lines += [
        "<h3>Where the time went</h3>",
        '<table class="breakdown">',
        "<thead><tr><th>Subnet</th><th>Operation</th><th>Calls</th><th>Failures</th>"
        "<th>Total (ms)</th><th>Share</th></tr></thead>",
        "<tbody>",
    ]
    for entry in summary["breakdown"]:
        lines.append(
            f"<tr><td>{_escape(_label(entry['subnet_uid']))}</td><td>{_escape(entry['operation'])}</td>"
            f'<td class="num">{entry["calls"]}</td><td class="num">{entry["failures"]}</td>'
            f'<td class="num">{_fmt_ms(entry["total_ms"])}</td><td class="num">{entry["share_pct"]:.1f}%</td></tr>'
        )
    lines += ["</tbody>", "</table>"]

    lines += [
        "<h3>Waterfall</h3>",
        '<table class="waterfall">',
        "<thead><tr><th>Span</th><th>Subnet</th><th>Operation</th><th>Status</th><th>Offset (ms)</th>"
        "<th>Latency (ms)</th><th>Timeline</th><th>Request</th></tr></thead>",
        "<tbody>",
    ]
    timings = _timings(spans)
    origin = min(start for start, _ in timings)
    wall = summary["wall_ms"]
    for row, (start, latency) in zip(spans, timings):
        offset = start - origin
        left = offset / wall * 100 if wall > 0 else 0.0
        width = latency / wall * 100 if wall > 0 else 0.0
        failed = _is_failure(row)
        status = _label(row.get("status_code"))
        if failed and row.get("error"):
            status = f"{status} {_label(row['error'])}".strip()
        request = row.get("request")
        request_cell = "" if request is None else f"<pre>{_escape(json.dumps(request, sort_keys=True, indent=1, default=str))}</pre>"
        lines.append(
            f'<tr class="{"span failed" if failed else "span"}">'
            f"<td>{_escape(_label(row.get('span_id')))}</td>"
            f"<td>{_escape(_label(row.get('subnet_uid')))}</td>"
            f"<td>{_escape(_label(row.get('operation')))}</td>"
            f'<td class="status">{_escape(status)}</td>'
            f'<td class="num">{_fmt_ms(offset)}</td>'
            f'<td class="num">{_fmt_ms(latency)}</td>'
            f'<td class="lane"><div class="track"><div class="bar" style="left:{left:.3f}%;width:{width:.3f}%"></div></div></td>'
            f"<td>{request_cell}</td></tr>"
        )
    lines += ["</tbody>", "</table>", "</section>"]
    return lines


def _rows(spans: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(spans, (str, bytes, Mapping)):
        raise TypeError("spans must be an iterable of span mappings")
    rows = list(spans)
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"span {index}: must be a mapping, got {type(row).__name__}")
    return rows


def _timings(rows: list[Mapping[str, Any]]) -> list[tuple[float, float]]:
    """Return ``(start_ms, latency_ms)`` per span, chaining missing starts."""
    timings = []
    cursor = 0.0
    for index, row in enumerate(rows):
        if "latency_ms" not in row:
            raise ValueError(f"span {index}: missing 'latency_ms'")
        latency = _number(row["latency_ms"], "latency_ms", index)
        if latency < 0:
            raise ValueError(f"span {index}: 'latency_ms' must be non-negative")
        start = _number(row["start_ms"], "start_ms", index) if row.get("start_ms") is not None else cursor
        timings.append((start, latency))
        cursor = start + latency
    return timings


def _number(value: Any, field: str, index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"span {index}: '{field}' must be a number")
    if not math.isfinite(value):
        raise ValueError(f"span {index}: '{field}' must be finite")
    return float(value)


def _is_failure(row: Mapping[str, Any]) -> bool:
    status = row.get("status_code")
    if isinstance(status, int) and not isinstance(status, bool) and status >= 400:
        return True
    return bool(row.get("error"))


def _label(value: Any) -> str:
    return "" if value is None else str(value)


def _fmt_ms(value: float) -> str:
    return f"{value:.2f}"


def _escape(text: str) -> str:
    return html.escape(text, quote=True)
