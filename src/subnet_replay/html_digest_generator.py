"""Self-contained static HTML daily replay digest (stdlib only).

:func:`render_replay_digest_html` turns one day's replay ``summary`` and its
``traces`` into a single HTML document with no external scripts, stylesheets,
fonts or images: all styling lives in one inline ``<style>`` block, a
Content-Security-Policy forbids loading anything else, and there is no
JavaScript at all.

``summary`` is a mapping with:

``date``
    Non-empty str naming the digest day (for example ``"2026-12-19"``).
``title``
    Optional non-empty str; defaults to :data:`DEFAULT_TITLE`.
``regressions``
    Optional iterable of mappings ``{"name", "url", "delta_pct"}``. The
    ``top_regressions`` largest ``delta_pct`` values (ties broken by name)
    are listed. An entry is linked to its ``url`` only when that is an
    ``http``/``https`` or relative URL without whitespace or control
    characters; other URLs (such as ``javascript:``) are shown as plain text.

Each trace is a mapping or an object (for example
:class:`~subnet_replay.trace.TraceRecord`) providing an operation name
(``operation``, falling back to ``method``), a finite non-negative
``latency_ms`` and optionally ``status_code``, ``error`` and ``cost_usd``. A
trace failed when its ``error`` is truthy or its ``status_code`` is ``>= 400``.

The page shows KPI cards (trace count, error rate, p50/p95 latency, total
cost), one latency bar per operation scaled to the slowest operation's
nearest-rank p95, and the top regression links. Every untrusted string is
passed through :func:`html.escape`, and identical inputs always render
byte-identical output.
"""
from __future__ import annotations

import html
import math
from collections.abc import Mapping
from typing import Any, Iterable
from urllib.parse import urlsplit

__all__ = ["DEFAULT_TITLE", "TOP_REGRESSIONS", "render_replay_digest_html"]

DEFAULT_TITLE = "Daily replay digest"
TOP_REGRESSIONS = 5

_SAFE_SCHEMES = ("", "http", "https")
_MISSING = object()

_STYLE = """\
body{font-family:system-ui,sans-serif;margin:2rem;color:#1f2933;background:#fff}
h1{margin:0}
.date{color:#52606d;margin-top:.25rem}
.kpis{display:flex;flex-wrap:wrap;gap:1rem;margin:1.5rem 0}
.kpi{border:1px solid #cbd2d9;border-radius:6px;padding:.75rem 1rem;min-width:8rem}
.kpi .label{display:block;font-size:.8rem;color:#52606d}
.kpi .value{display:block;font-size:1.4rem;font-weight:600}
table.bars{border-collapse:collapse;width:100%}
table.bars td,table.bars th{padding:.25rem .5rem;text-align:left}
.track{background:#e4e7eb;border-radius:3px;height:.9rem;width:100%}
.bar{background:#3e7bfa;border-radius:3px;height:100%}
.num{text-align:right;white-space:nowrap}
.delta{color:#c81e1e;font-weight:600}
.empty{color:#52606d;font-style:italic}"""

_CSP = "default-src 'none'; style-src 'unsafe-inline'"


def render_replay_digest_html(
    summary: Mapping[str, Any],
    traces: Iterable[Any],
    *,
    top_regressions: int = TOP_REGRESSIONS,
) -> str:
    """Render the daily replay digest for ``summary`` and ``traces`` as HTML.

    Returns a complete ``<!DOCTYPE html>`` document ending with a newline.
    Raises :class:`TypeError` or :class:`ValueError` for a malformed summary,
    malformed traces or an invalid ``top_regressions``.
    """
    if not isinstance(summary, Mapping):
        raise TypeError(f"summary must be a mapping, got {type(summary).__name__}")
    if traces is None or isinstance(traces, (str, bytes, Mapping)):
        raise TypeError(f"traces must be an iterable of mappings or objects, got {type(traces).__name__}")
    if isinstance(top_regressions, bool) or not isinstance(top_regressions, int) or top_regressions < 0:
        raise ValueError(f"top_regressions must be an int >= 0, got {top_regressions!r}")

    date = _text(summary.get("date", _MISSING), "summary.date")
    title = _text(summary.get("title", DEFAULT_TITLE), "summary.title")
    regressions = _parse_regressions(summary.get("regressions", ()))
    rows = [_parse_trace(trace, index) for index, trace in enumerate(traces)]

    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{_CSP}">',
        f"<title>{_esc(title)} - {_esc(date)}</title>",
        f"<style>\n{_STYLE}\n</style>",
        "</head>",
        "<body>",
        f"<h1>{_esc(title)}</h1>",
        f'<p class="date">{_esc(date)}</p>',
        *_kpi_section(rows),
        *_latency_section(rows),
        *_regression_section(regressions[:top_regressions], len(regressions)),
        "</body>",
        "</html>",
    ]
    return "\n".join(lines) + "\n"


def _kpi_section(rows: list[tuple[str, float, bool, float]]) -> list[str]:
    latencies = sorted(latency for _, latency, _, _ in rows)
    failures = sum(1 for _, _, failed, _ in rows if failed)
    kpis = [
        ("Traces", str(len(rows))),
        ("Error rate", f"{100 * failures / len(rows):.1f}%" if rows else "n/a"),
        ("p50 latency", _fmt_ms(_nearest_rank(latencies, 50)) if rows else "n/a"),
        ("p95 latency", _fmt_ms(_nearest_rank(latencies, 95)) if rows else "n/a"),
        ("Total cost", f"${math.fsum(cost for _, _, _, cost in rows):.4f}"),
    ]
    cards = [
        f'<div class="kpi"><span class="label">{label}</span><span class="value">{value}</span></div>'
        for label, value in kpis
    ]
    return ['<section class="kpis">', *cards, "</section>"]


def _latency_section(rows: list[tuple[str, float, bool, float]]) -> list[str]:
    lines = ["<section>", "<h2>Latency by operation (p95)</h2>"]
    by_operation: dict[str, list[float]] = {}
    for operation, latency, _, _ in rows:
        by_operation.setdefault(operation, []).append(latency)
    if not by_operation:
        return lines + ['<p class="empty">No traces recorded.</p>', "</section>"]

    stats = sorted(
        ((operation, len(values), _nearest_rank(sorted(values), 95)) for operation, values in by_operation.items()),
        key=lambda item: (-item[2], item[0]),
    )
    slowest = stats[0][2]
    lines.append('<table class="bars">')
    lines.append('<tr><th>Operation</th><th class="num">Calls</th><th>Relative</th><th class="num">p95 latency</th></tr>')
    for operation, count, p95 in stats:
        width = 100 * p95 / slowest if slowest > 0 else 0.0
        lines.append(
            f"<tr><td>{_esc(operation)}</td><td class=\"num\">{count}</td>"
            f'<td><div class="track"><div class="bar" style="width:{width:.1f}%"></div></div></td>'
            f'<td class="num">{_fmt_ms(p95)}</td></tr>'
        )
    return lines + ["</table>", "</section>"]


def _regression_section(shown: list[tuple[str, str, float]], total: int) -> list[str]:
    lines = ["<section>", "<h2>Top regressions</h2>"]
    if not total:
        return lines + ['<p class="empty">No regressions.</p>', "</section>"]
    if shown:
        lines.append('<ol class="regressions">')
        for name, url, delta in shown:
            label = f'<a href="{_esc(url)}">{_esc(name)}</a>' if _is_safe_url(url) else _esc(name)
            lines.append(f'<li>{label} <span class="delta">{delta:+.1f}%</span></li>')
        lines.append("</ol>")
    hidden = total - len(shown)
    if hidden > 0:
        lines.append(f'<p class="empty">{hidden} more regression{"s" if hidden != 1 else ""} not shown.</p>')
    return lines + ["</section>"]


def _parse_regressions(value: Any) -> list[tuple[str, str, float]]:
    if value is None or isinstance(value, (str, bytes, Mapping)):
        raise TypeError(f"summary.regressions must be an iterable of mappings, got {type(value).__name__}")
    parsed = []
    for index, item in enumerate(value):
        label = f"summary.regressions[{index}]"
        if not isinstance(item, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(item).__name__}")
        name = _text(item.get("name", _MISSING), f"{label}.name")
        url = item.get("url", _MISSING)
        if not isinstance(url, str):
            raise TypeError(f"{label}.url must be a str, got {url!r}")
        delta = _finite(item.get("delta_pct", _MISSING), f"{label}.delta_pct")
        parsed.append((name, url, delta))
    parsed.sort(key=lambda item: (-item[2], item[0]))
    return parsed


def _parse_trace(trace: Any, index: int) -> tuple[str, float, bool, float]:
    label = f"trace {index}"
    operation = _get(trace, "operation")
    if operation is _MISSING:
        operation = _get(trace, "method")
    operation = _text(operation, f"{label}: operation")
    latency = _finite(_get(trace, "latency_ms"), f"{label}: latency_ms")
    cost = _finite(_get(trace, "cost_usd", 0), f"{label}: cost_usd")
    if latency < 0 or cost < 0:
        raise ValueError(f"{label}: latency_ms and cost_usd must be >= 0")
    status = _get(trace, "status_code", None)
    if status is not None and (isinstance(status, bool) or not isinstance(status, int)):
        raise TypeError(f"{label}: status_code must be an int or None, got {status!r}")
    failed = bool(_get(trace, "error", None)) or (status is not None and status >= 400)
    return operation, latency, failed, cost


def _is_safe_url(url: str) -> bool:
    if not url or any(ch.isspace() or not ch.isprintable() for ch in url):
        return False
    try:
        scheme = urlsplit(url).scheme
    except ValueError:
        return False
    return scheme.lower() in _SAFE_SCHEMES


def _nearest_rank(ordered: list[float], percentile: int) -> float:
    return ordered[max(1, math.ceil(percentile / 100 * len(ordered))) - 1]


def _text(value: Any, label: str) -> str:
    if value is _MISSING:
        raise ValueError(f"missing required field {label}")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty str, got {value!r}")
    return value


def _finite(value: Any, label: str) -> float:
    if value is _MISSING:
        raise ValueError(f"missing required field {label}")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _get(source: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _fmt_ms(value: float) -> str:
    return f"{value:.2f} ms"
