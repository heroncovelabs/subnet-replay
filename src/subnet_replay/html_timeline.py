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
``cost_usd``
    Optional finite non-negative cost as an ``int``, ``float``, ``str`` or
    ``Decimal``, summed exactly per operation. Floats are converted through
    their shortest ``repr``.

Any other fields are listed as ``key=value`` pairs in a final column. Bars are
positioned relative to the earliest start, as percentages of the overall time
span. Below the waterfall, a per-operation table (sorted by operation name)
shows call and error counts, total, mean and max latency, and total cost.
Every rendered value, including the title, passes through
:func:`html.escape`, and the page carries no external scripts, styles, or other
resources, so the same inputs always produce byte-identical, inert HTML.
"""
from __future__ import annotations

import dataclasses
import decimal
import html
import math
from decimal import Decimal
from typing import Any, Iterable, Mapping

__all__ = ["render_trace_timeline_html"]

_LABEL_FIELDS = ("subnet_uid", "operation", "status_code")
_TIMING_FIELDS = ("start_ms", "latency_ms")

# Cost sums never round in this context, whatever the caller's global context.
_EXACT = decimal.Context(prec=decimal.MAX_PREC)

_STYLE = """\
body{font-family:system-ui,sans-serif;margin:1.5rem;color:#222}
table{border-collapse:collapse;width:100%}
th,td{border-bottom:1px solid #ddd;padding:.25rem .5rem;text-align:left;vertical-align:top}
td.num{text-align:right;font-variant-numeric:tabular-nums}
td.lane{width:40%}
.track{position:relative;height:1rem;background:#f3f3f3}
.bar{position:absolute;top:0;height:100%;min-width:1px;background:#4a7bd0}
.bar.error{background:#d04a4a}
td.error{color:#b02a2a;font-weight:bold}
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
            '<table class="waterfall">',
            "<thead><tr><th>#</th><th>Subnet</th><th>Operation</th><th>Status</th>"
            "<th>Offset (ms)</th><th>Latency (ms)</th><th>Waterfall</th><th>Fields</th></tr></thead>",
            "<tbody>",
        ]
        for index, (row, (start, latency)) in enumerate(zip(rows, spans)):
            lines.append(_render_row(index, row, start - origin, latency, total))
        lines += ["</tbody>", "</table>"]
        lines += _operations_section(rows, spans)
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


def _cost(row: Mapping[str, Any], index: int) -> Decimal:
    """Return the row's ``cost_usd`` as an exact decimal (``0`` when absent)."""
    value = row.get("cost_usd")
    if value is None:
        return Decimal(0)
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ValueError(f"record {index}: 'cost_usd' must be a number")
    try:
        cost = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"record {index}: 'cost_usd' must be a number") from None
    if not cost.is_finite():
        raise ValueError(f"record {index}: 'cost_usd' must be finite")
    if cost < 0:
        raise ValueError(f"record {index}: 'cost_usd' must be non-negative")
    return cost


def _is_error(row: Mapping[str, Any]) -> bool:
    status = row.get("status_code")
    return isinstance(status, int) and not isinstance(status, bool) and status >= 400


def _operations_section(rows: list[Mapping[str, Any]], spans: list[tuple[float, float]]) -> list[str]:
    """Render the per-operation table of call, error, latency and cost totals."""
    stats: dict[str, dict[str, Any]] = {}
    for index, (row, (_, latency)) in enumerate(zip(rows, spans)):
        operation = row.get("operation")
        entry = stats.setdefault(
            "" if operation is None else str(operation),
            {"calls": 0, "errors": 0, "latency": 0.0, "max": 0.0, "cost": Decimal(0)},
        )
        entry["calls"] += 1
        entry["errors"] += _is_error(row)
        entry["latency"] += latency
        entry["max"] = max(entry["max"], latency)
        entry["cost"] = _EXACT.add(entry["cost"], _cost(row, index))

    lines = [
        "<h2>Per-operation summary</h2>",
        '<table class="operations">',
        "<thead><tr><th>Operation</th><th>Calls</th><th>Errors</th><th>Total latency (ms)</th>"
        "<th>Mean latency (ms)</th><th>Max latency (ms)</th><th>Total cost (USD)</th></tr></thead>",
        "<tbody>",
    ]
    for operation, entry in sorted(stats.items()):
        error_class = ' class="num error"' if entry["errors"] else ' class="num"'
        cells = [
            f"<td>{_escape(operation)}</td>",
            f'<td class="num">{entry["calls"]}</td>',
            f'<td{error_class}>{entry["errors"]}</td>',
            f'<td class="num">{_fmt_ms(entry["latency"])}</td>',
            f'<td class="num">{_fmt_ms(entry["latency"] / entry["calls"])}</td>',
            f'<td class="num">{_fmt_ms(entry["max"])}</td>',
            f'<td class="num">{entry["cost"]:f}</td>',
        ]
        lines.append("<tr>" + "".join(cells) + "</tr>")
    lines += ["</tbody>", "</table>"]
    return lines


def _render_row(index: int, row: Mapping[str, Any], offset: float, latency: float, total: float) -> str:
    left = offset / total * 100 if total > 0 else 0.0
    width = latency / total * 100 if total > 0 else 0.0
    bar_class = "bar error" if _is_error(row) else "bar"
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
