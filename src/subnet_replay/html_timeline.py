"""Self-contained static HTML waterfall view of trace records (stdlib only).

Each record is a mapping (or a dataclass such as
:class:`~subnet_replay.trace.TraceRecord`) providing:

``latency_ms``
    Required finite non-negative duration; the width of the record's bar.
``start_ms``
    Optional finite start time. Records without one start where the previous
    record ended (the first at ``0``), matching a sequential replay.
``subnet_uid``, ``operation``, ``status_code``
    Optional labels shown in their own columns. A ``status_code >= 400``
    marks the bar as an error.

Any other fields are listed as ``key=value`` pairs in a final column. Bars are
positioned relative to the earliest start, as percentages of the overall time
span. Every rendered value, including the title, passes through
:func:`html.escape`, and the page carries no external scripts, styles, or other
resources, so the same inputs always produce byte-identical, inert HTML.
"""
from __future__ import annotations

import dataclasses
import html
import math
from typing import Any, Iterable, Mapping

__all__ = ["render_trace_timeline_html"]

_LABEL_FIELDS = ("subnet_uid", "operation", "status_code")
_TIMING_FIELDS = ("start_ms", "latency_ms")

_STYLE = """\
body{font-family:system-ui,sans-serif;margin:1.5rem;color:#222}
table{border-collapse:collapse;width:100%}
th,td{border-bottom:1px solid #ddd;padding:.25rem .5rem;text-align:left;vertical-align:top}
td.num{text-align:right;font-variant-numeric:tabular-nums}
td.lane{width:40%}
.track{position:relative;height:1rem;background:#f3f3f3}
.bar{position:absolute;top:0;height:100%;min-width:1px;background:#4a7bd0}
.bar.error{background:#d04a4a}
code{font-size:.85em}"""


def render_trace_timeline_html(records: Iterable[Any], *, title: str = "Subnet Replay Timeline") -> str:
    """Render ``records`` as a static HTML waterfall page.

    Raises :class:`TypeError` for a non-string title or unsupported record
    types, and :class:`ValueError` for missing or invalid timing fields.
    """
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    rows = [_as_mapping(record, index) for index, record in enumerate(records)]
    spans = _spans(rows)

    escaped_title = html.escape(title)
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
    if not rows:
        lines.append('<p class="empty">No records.</p>')
    else:
        origin = min(start for start, _ in spans)
        total = max(start + latency for start, latency in spans) - origin
        lines.append(f'<p class="summary">{_plural(len(rows), "record")}, total span {_fmt_ms(total)} ms</p>')
        lines += [
            "<table>",
            "<thead><tr><th>#</th><th>Subnet</th><th>Operation</th><th>Status</th>"
            "<th>Offset (ms)</th><th>Latency (ms)</th><th>Waterfall</th><th>Fields</th></tr></thead>",
            "<tbody>",
        ]
        for index, (row, (start, latency)) in enumerate(zip(rows, spans)):
            lines.append(_render_row(index, row, start - origin, latency, total))
        lines += ["</tbody>", "</table>"]
    lines += ["</body>", "</html>"]
    return "\n".join(lines) + "\n"


def _as_mapping(record: Any, index: int) -> Mapping[str, Any]:
    if isinstance(record, Mapping):
        return record
    if dataclasses.is_dataclass(record) and not isinstance(record, type):
        return dataclasses.asdict(record)
    raise TypeError(f"record {index}: unsupported record type: {type(record).__name__}")


def _spans(rows: list[Mapping[str, Any]]) -> list[tuple[float, float]]:
    """Return ``(start_ms, latency_ms)`` per row, chaining missing starts."""
    spans = []
    cursor = 0.0
    for index, row in enumerate(rows):
        if "latency_ms" not in row:
            raise ValueError(f"record {index}: missing 'latency_ms'")
        latency = _number(row["latency_ms"], "latency_ms", index)
        if latency < 0:
            raise ValueError(f"record {index}: 'latency_ms' must be non-negative")
        start = _number(row["start_ms"], "start_ms", index) if row.get("start_ms") is not None else cursor
        spans.append((start, latency))
        cursor = start + latency
    return spans


def _number(value: Any, field: str, index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"record {index}: '{field}' must be a number")
    if not math.isfinite(value):
        raise ValueError(f"record {index}: '{field}' must be finite")
    return float(value)


def _render_row(index: int, row: Mapping[str, Any], offset: float, latency: float, total: float) -> str:
    left = offset / total * 100 if total > 0 else 0.0
    width = latency / total * 100 if total > 0 else 0.0
    status = row.get("status_code")
    is_error = isinstance(status, int) and not isinstance(status, bool) and status >= 400
    bar_class = "bar error" if is_error else "bar"
    operation = row.get("operation")
    tooltip = _escape(f"{'' if operation is None else operation} +{_fmt_ms(offset)} ms, {_fmt_ms(latency)} ms")
    extras = " ".join(
        f"<code>{_escape(key)}={_escape(value)}</code>"
        for key, value in sorted(row.items(), key=lambda item: str(item[0]))
        if key not in _LABEL_FIELDS and key not in _TIMING_FIELDS
    )
    cells = [
        f'<td class="num">{index + 1}</td>',
        f"<td>{_escape(row.get('subnet_uid', ''))}</td>",
        f"<td>{_escape(row.get('operation', ''))}</td>",
        f"<td>{_escape(row.get('status_code', ''))}</td>",
        f'<td class="num">{_fmt_ms(offset)}</td>',
        f'<td class="num">{_fmt_ms(latency)}</td>',
        f'<td class="lane"><div class="track"><div class="{bar_class}" '
        f'style="left:{left:.4f}%;width:{width:.4f}%" title="{tooltip}"></div></div></td>',
        f"<td>{extras}</td>",
    ]
    return "<tr>" + "".join(cells) + "</tr>"


def _escape(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _fmt_ms(value: float) -> str:
    return f"{value:.2f}"


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"
