"""Standalone SVG/HTML latency and cost trend chart across replay runs (stdlib only).

``runs`` is either a mapping of run id to records or an iterable of
``(run_id, records)`` pairs, taken in the given (chronological) order. Run ids
must be unique non-empty strings. Records may be mappings or objects (for
example :class:`~subnet_replay.trace.TraceRecord`) supplying finite,
non-negative ``latency_ms`` and ``cost_usd`` values.

:func:`summarize_runs` reduces every run to its record count, mean latency,
nearest-rank p95 latency and total cost. A run without records has no
latency (``None``) and a total cost of ``0.0``.

:func:`render_trend_svg` draws two stacked panels sharing one x axis with a
point per run: latency (mean and p95 lines) and total cost. Latency lines
break across runs without records. Every point carries a ``<title>`` tooltip
and all text is escaped with :func:`~subnet_replay.flamegraph_svg.escape_xml`.
:func:`render_trend_html` wraps the SVG in a standalone HTML page together
with a summary table. Neither output references external resources, and the
same inputs always produce byte-identical output.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Iterable

from .flamegraph_svg import escape_xml

__all__ = ["render_trend_html", "render_trend_svg", "summarize_runs"]

_LEFT = 80
_RIGHT = 20
_HEADER_HEIGHT = 30
_PANEL_TITLE_HEIGHT = 20
_PANEL_GAP = 20
_AXIS_LABEL_HEIGHT = 30
_POINT_RADIUS = 3
_MEAN_COLOR = "#1f77b4"
_P95_COLOR = "#ff7f0e"
_COST_COLOR = "#2ca02c"
_AXIS_COLOR = "#888888"

_MISSING = object()


def summarize_runs(runs: Mapping[str, Iterable[Any]] | Iterable[tuple[str, Iterable[Any]]]) -> list[dict]:
    """Summarize each run, in input order.

    Returns one dict per run with keys ``run_id``, ``count``,
    ``mean_latency_ms``, ``p95_latency_ms`` (both ``None`` for an empty run)
    and ``total_cost_usd``.

    Raises :class:`TypeError` for malformed runs, records or field types, and
    :class:`ValueError` for empty or duplicate run ids and missing, negative
    or non-finite field values.
    """
    if runs is None or isinstance(runs, (str, bytes)):
        raise TypeError(f"runs must be a mapping or an iterable of (run_id, records) pairs, got {type(runs).__name__}")
    pairs = runs.items() if isinstance(runs, Mapping) else runs

    summaries: list[dict] = []
    seen: set[str] = set()
    for position, pair in enumerate(pairs):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError(f"run {position}: expected a (run_id, records) pair")
        run_id, records = pair
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError(f"run {position}: run_id must be a non-empty string")
        if run_id in seen:
            raise ValueError(f"run {position}: duplicate run_id {run_id!r}")
        seen.add(run_id)
        summaries.append(_summarize(run_id, records))
    return summaries


def render_trend_svg(
    runs: Mapping[str, Iterable[Any]] | Iterable[tuple[str, Iterable[Any]]],
    *,
    title: str = "Subnet Replay Trend",
    width: int = 800,
    panel_height: int = 200,
) -> str:
    """Render the latency and cost trend of ``runs`` as a standalone SVG document.

    Raises :class:`TypeError` for a non-string title and :class:`ValueError`
    for invalid layout options, besides the errors of :func:`summarize_runs`.
    """
    _validate_options(title, width, panel_height)
    return _render_svg(summarize_runs(runs), title, width, panel_height)


def render_trend_html(
    runs: Mapping[str, Iterable[Any]] | Iterable[tuple[str, Iterable[Any]]],
    *,
    title: str = "Subnet Replay Trend",
    width: int = 800,
    panel_height: int = 200,
) -> str:
    """Render a standalone HTML page holding the trend SVG and a per-run summary table.

    Raises the same errors as :func:`render_trend_svg`.
    """
    _validate_options(title, width, panel_height)
    summaries = summarize_runs(runs)
    svg = _render_svg(summaries, title, width, panel_height)
    svg_body = svg.split("\n", 1)[1]  # drop the XML declaration for inline embedding

    rows = [
        "<tr>"
        f"<td>{escape_xml(s['run_id'])}</td>"
        f"<td>{s['count']}</td>"
        f"<td>{_label(s['mean_latency_ms'])}</td>"
        f"<td>{_label(s['p95_latency_ms'])}</td>"
        f"<td>{_label(s['total_cost_usd'])}</td>"
        "</tr>"
        for s in summaries
    ]
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        f"<title>{escape_xml(title)}</title>",
        "<style>body{font-family:monospace;margin:16px}"
        "table{border-collapse:collapse;margin-top:16px}"
        "th,td{border:1px solid #cccccc;padding:4px 8px;text-align:right}"
        "th:first-child,td:first-child{text-align:left}</style>",
        "</head>",
        "<body>",
        f"<h1>{escape_xml(title)}</h1>",
        svg_body.rstrip("\n"),
        "<table>",
        "<thead><tr><th>run</th><th>records</th><th>mean latency (ms)</th>"
        "<th>p95 latency (ms)</th><th>total cost (USD)</th></tr></thead>",
        "<tbody>",
        *rows,
        "</tbody>",
        "</table>",
        "</body>",
        "</html>",
    ]
    return "\n".join(lines) + "\n"


def _validate_options(title: Any, width: Any, panel_height: Any) -> None:
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    if isinstance(width, bool) or not isinstance(width, int) or width < _LEFT + _RIGHT + 1:
        raise ValueError(f"width must be an integer >= {_LEFT + _RIGHT + 1}")
    if isinstance(panel_height, bool) or not isinstance(panel_height, int) or panel_height < _PANEL_TITLE_HEIGHT + 1:
        raise ValueError(f"panel_height must be an integer >= {_PANEL_TITLE_HEIGHT + 1}")


def _render_svg(summaries: list[dict], title: str, width: int, panel_height: int) -> str:
    height = _HEADER_HEIGHT + 2 * (panel_height + _PANEL_GAP) + _AXIS_LABEL_HEIGHT
    plot_width = width - _LEFT - _RIGHT
    count = len(summaries)
    xs = [_LEFT + (plot_width / 2 if count == 1 else index * plot_width / (count - 1)) for index in range(count)]
    heading = f"{title} - {count} runs" if count else f"{title} - no runs"

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="monospace" font-size="12">',
        f"<title>{escape_xml(title)}</title>",
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="10" y="20" font-weight="bold">{escape_xml(heading)}</text>',
    ]
    latency_top = _HEADER_HEIGHT
    cost_top = latency_top + panel_height + _PANEL_GAP
    lines += _panel(
        "latency (ms)",
        [("mean", "mean_latency_ms", _MEAN_COLOR), ("p95", "p95_latency_ms", _P95_COLOR)],
        summaries,
        xs,
        latency_top,
        width,
        panel_height,
    )
    lines += _panel(
        "cost (USD)",
        [("total", "total_cost_usd", _COST_COLOR)],
        summaries,
        xs,
        cost_top,
        width,
        panel_height,
    )
    label_y = cost_top + panel_height + 16
    for x, summary in zip(xs, summaries):
        lines.append(
            f'<text class="run-label" x="{_trim(x)}" y="{label_y}" text-anchor="middle">'
            f"{escape_xml(summary['run_id'])}</text>"
        )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _panel(
    name: str,
    series: list[tuple[str, str, str]],
    summaries: list[dict],
    xs: list[float],
    top: int,
    width: int,
    panel_height: int,
) -> list[str]:
    plot_top = top + _PANEL_TITLE_HEIGHT
    bottom = top + panel_height
    values = [s[key] for s in summaries for _, key, _ in series if s[key] is not None]
    peak = max(values, default=0.0) or 1.0

    def y_of(value: float) -> float:
        return bottom - value / peak * (bottom - plot_top)

    legend = ", ".join(label for label, _, _ in series)
    lines = [
        f'<g class="panel" data-metric="{escape_xml(name)}">',
        f'<text x="10" y="{top + 14}" font-weight="bold">{escape_xml(f"{name}: {legend}")}</text>',
        f'<line x1="{_LEFT}" y1="{bottom}" x2="{width - _RIGHT}" y2="{bottom}" stroke="{_AXIS_COLOR}"/>',
        f'<line x1="{_LEFT}" y1="{plot_top}" x2="{_LEFT}" y2="{bottom}" stroke="{_AXIS_COLOR}"/>',
        f'<text x="{_LEFT - 4}" y="{plot_top + 4}" text-anchor="end">{_label(peak)}</text>',
        f'<text x="{_LEFT - 4}" y="{bottom}" text-anchor="end">0</text>',
    ]
    for label, key, color in series:
        for segment in _segments(xs, [s[key] for s in summaries]):
            points = " ".join(f"{_trim(x)},{_trim(y_of(v))}" for x, v in segment)
            lines.append(
                f'<polyline class="series-{label}" points="{points}" fill="none" stroke="{color}" stroke-width="2"/>'
            )
        for x, summary in zip(xs, summaries):
            value = summary[key]
            if value is None:
                continue
            tooltip = f"{summary['run_id']} {label}: {_label(value)}"
            lines.append(
                f'<circle class="point-{label}" cx="{_trim(x)}" cy="{_trim(y_of(value))}" r="{_POINT_RADIUS}" '
                f'fill="{color}"><title>{escape_xml(tooltip)}</title></circle>'
            )
    lines.append("</g>")
    return lines


def _segments(xs: list[float], values: list[float | None]) -> list[list[tuple[float, float]]]:
    """Split the series into runs of consecutive present values with at least two points."""
    segments: list[list[tuple[float, float]]] = [[]]
    for x, value in zip(xs, values):
        if value is None:
            segments.append([])
        else:
            segments[-1].append((x, value))
    return [segment for segment in segments if len(segment) >= 2]


def _summarize(run_id: str, records: Iterable[Any]) -> dict:
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"run {run_id!r}: records must be an iterable of mappings or objects")
    latencies: list[float] = []
    total_cost = 0.0
    for index, record in enumerate(records):
        latencies.append(_number(record, "latency_ms", run_id, index))
        total_cost += _number(record, "cost_usd", run_id, index)
    if not latencies:
        return {"run_id": run_id, "count": 0, "mean_latency_ms": None, "p95_latency_ms": None, "total_cost_usd": 0.0}
    ordered = sorted(latencies)
    # Nearest-rank p95: 1-based rank ceil(0.95 * n) via exact integer arithmetic.
    rank = -(-95 * len(ordered) // 100)
    return {
        "run_id": run_id,
        "count": len(latencies),
        "mean_latency_ms": math.fsum(latencies) / len(latencies),
        "p95_latency_ms": ordered[rank - 1],
        "total_cost_usd": total_cost,
    }


def _number(record: Any, name: str, run_id: str, index: int) -> float:
    if isinstance(record, Mapping):
        value = record.get(name, _MISSING)
    else:
        value = getattr(record, name, _MISSING)
    where = f"run {run_id!r} record {index}"
    if value is _MISSING:
        raise ValueError(f"{where}: missing required field {name!r}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{where}: {name} must be an int or float, got {type(value).__name__}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"{where}: {name} must be finite and >= 0, got {value!r}") from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{where}: {name} must be finite and >= 0, got {value!r}")
    return number


def _label(value: float | None) -> str:
    return "-" if value is None else f"{value:.6g}"


def _trim(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text
