"""Side-by-side HTML and Markdown comparison of two trace runs (stdlib only).

Each record is a mapping or an object (such as
:class:`~subnet_replay.trace.TraceRecord`) that supplies:

* ``operation``: a non-empty string;
* ``latency_ms`` and ``cost_usd``: finite, non-negative numbers;
* optionally ``status_code`` and ``error``. A record is an error when its
  ``error`` value is truthy or its ``status_code`` is an int ``>= 400``.

Records are grouped by operation. For each operation and run the comparison
reports the call count, mean latency, total cost and error count, followed by
the candidate-minus-baseline deltas. An operation present in only one run is
``added`` or ``removed``; otherwise it is ``changed`` when any delta is
non-zero and ``unchanged`` otherwise.

Positive deltas are regressions and negative deltas improvements. The HTML
view marks delta cells with the ``worse``, ``better`` or ``same`` class; the
Markdown view prints regressions in bold. Operations are sorted by name and
every value is escaped, so the same runs always render byte-identical output.
"""
from __future__ import annotations

import html
import math
from collections.abc import Mapping
from typing import Any, Iterable

__all__ = ["compare_runs", "render_diff_html", "render_diff_markdown"]

ADDED = "added"
REMOVED = "removed"
CHANGED = "changed"
UNCHANGED = "unchanged"

_MISSING = object()

_STYLE = """\
body{font-family:system-ui,sans-serif;margin:1.5rem;color:#222}
table{border-collapse:collapse;width:100%}
th,td{border-bottom:1px solid #ddd;padding:.25rem .5rem;text-align:left}
td.num{text-align:right;font-variant-numeric:tabular-nums}
td.baseline{background:#fdf0f0}
td.candidate{background:#f0f6fd}
td.worse{color:#b02a2a;font-weight:bold}
td.better{color:#2a7a2a}"""

_HEADERS = (
    "Operation",
    "Status",
    "Calls (base)",
    "Calls (cand)",
    "Latency ms (base)",
    "Latency ms (cand)",
    "Δ Latency ms",
    "Cost USD (base)",
    "Cost USD (cand)",
    "Δ Cost USD",
    "Errors (base)",
    "Errors (cand)",
    "Δ Errors",
)


def compare_runs(baseline: Iterable[Any], candidate: Iterable[Any]) -> list[dict[str, Any]]:
    """Return one comparison row per operation, sorted by operation name.

    Each row holds ``operation``, ``status``, ``baseline`` and ``candidate``
    (``None`` when the operation is absent from that run, otherwise
    ``{"calls", "mean_latency_ms", "total_cost_usd", "errors"}``) and the
    deltas ``latency_delta_ms``, ``latency_delta_pct``, ``cost_delta_usd`` and
    ``error_delta``. Absent sides count as zero for the deltas;
    ``latency_delta_pct`` is ``None`` unless both sides exist and the baseline
    mean latency is positive. Raises :class:`TypeError` or :class:`ValueError`
    for malformed records.
    """
    base_stats = _aggregate(baseline, "baseline")
    cand_stats = _aggregate(candidate, "candidate")
    rows = []
    for operation in sorted(base_stats.keys() | cand_stats.keys()):
        base = base_stats.get(operation)
        cand = cand_stats.get(operation)
        base_latency = base["mean_latency_ms"] if base else 0.0
        cand_latency = cand["mean_latency_ms"] if cand else 0.0
        latency_delta = cand_latency - base_latency
        cost_delta = (cand["total_cost_usd"] if cand else 0.0) - (base["total_cost_usd"] if base else 0.0)
        error_delta = (cand["errors"] if cand else 0) - (base["errors"] if base else 0)
        latency_pct = None
        if base and cand and base_latency > 0:
            latency_pct = latency_delta / base_latency * 100.0
        if base is None:
            status = ADDED
        elif cand is None:
            status = REMOVED
        elif latency_delta or cost_delta or error_delta or base["calls"] != cand["calls"]:
            status = CHANGED
        else:
            status = UNCHANGED
        rows.append(
            {
                "operation": operation,
                "status": status,
                "baseline": base,
                "candidate": cand,
                "latency_delta_ms": latency_delta,
                "latency_delta_pct": latency_pct,
                "cost_delta_usd": cost_delta,
                "error_delta": error_delta,
            }
        )
    return rows


def render_diff_markdown(
    baseline: Iterable[Any], candidate: Iterable[Any], *, title: str = "Trace Run Comparison"
) -> str:
    """Render the comparison of two runs as a Markdown table."""
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    rows = compare_runs(baseline, candidate)
    lines = [f"# {_md_escape(title)}", "", _summary_line(rows), ""]
    if not rows:
        lines.append("_No operations recorded in either run._")
        return "\n".join(lines) + "\n"
    lines.append("| " + " | ".join(_HEADERS) + " |")
    lines.append("|" + "|".join(["---", "---"] + ["---:"] * (len(_HEADERS) - 2)) + "|")
    for row in rows:
        cells = [
            _md_escape(row["operation"]),
            row["status"],
            _side(row["baseline"], "calls", "{}"),
            _side(row["candidate"], "calls", "{}"),
        ]
        for base_text, cand_text, delta_text, direction in _metric_cells(row):
            cells += [base_text, cand_text, f"**{delta_text}**" if direction == "worse" else delta_text]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def render_diff_html(
    baseline: Iterable[Any], candidate: Iterable[Any], *, title: str = "Trace Run Comparison"
) -> str:
    """Render the comparison of two runs as a self-contained static HTML page."""
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    rows = compare_runs(baseline, candidate)
    escaped_title = html.escape(title, quote=True)
    lines = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        f"<title>{escaped_title}</title>",
        f"<style>\n{_STYLE}\n</style>",
        "</head>",
        "<body>",
        f"<h1>{escaped_title}</h1>",
        f'<p class="summary">{html.escape(_summary_line(rows))}</p>',
    ]
    if rows:
        header = "".join(f"<th>{html.escape(name)}</th>" for name in _HEADERS)
        lines += ['<table class="diff">', f"<thead><tr>{header}</tr></thead>", "<tbody>"]
        for row in rows:
            cells = [
                f"<td>{html.escape(row['operation'], quote=True)}</td>",
                f'<td class="status">{row["status"]}</td>',
                f'<td class="num baseline">{_side(row["baseline"], "calls", "{}")}</td>',
                f'<td class="num candidate">{_side(row["candidate"], "calls", "{}")}</td>',
            ]
            for base_text, cand_text, delta_text, direction in _metric_cells(row):
                cells += [
                    f'<td class="num baseline">{base_text}</td>',
                    f'<td class="num candidate">{cand_text}</td>',
                    f'<td class="num {direction}">{html.escape(delta_text)}</td>',
                ]
            lines.append(f'<tr data-status="{row["status"]}">' + "".join(cells) + "</tr>")
        lines += ["</tbody>", "</table>"]
    else:
        lines.append('<p class="empty">No operations recorded in either run.</p>')
    lines += ["</body>", "</html>"]
    return "\n".join(lines) + "\n"


def _metric_cells(row: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
    """Return ``(baseline, candidate, delta, direction)`` for latency, cost and errors."""
    base, cand = row["baseline"], row["candidate"]
    latency_delta = _signed(row["latency_delta_ms"], 2)
    if row["latency_delta_pct"] is not None:
        latency_delta += f" ({_signed(row['latency_delta_pct'], 1)}%)"
    return [
        (
            _side(base, "mean_latency_ms", "{:.2f}"),
            _side(cand, "mean_latency_ms", "{:.2f}"),
            latency_delta,
            _direction(row["latency_delta_ms"]),
        ),
        (
            _side(base, "total_cost_usd", "{:.6f}"),
            _side(cand, "total_cost_usd", "{:.6f}"),
            _signed(row["cost_delta_usd"], 6),
            _direction(row["cost_delta_usd"]),
        ),
        (
            _side(base, "errors", "{}"),
            _side(cand, "errors", "{}"),
            _signed(row["error_delta"], 0),
            _direction(row["error_delta"]),
        ),
    ]


def _summary_line(rows: list[dict[str, Any]]) -> str:
    counts = {status: 0 for status in (CHANGED, ADDED, REMOVED, UNCHANGED)}
    for row in rows:
        counts[row["status"]] += 1
    parts = ", ".join(f"{count} {status}" for status, count in counts.items())
    return f"{len(rows)} operations: {parts}"


def _side(stats: Mapping[str, Any] | None, key: str, fmt: str) -> str:
    return "—" if stats is None else fmt.format(stats[key])


def _signed(value: float, digits: int) -> str:
    if value == 0:
        value = 0  # avoid rendering "-0.00"
    return f"{value:+.{digits}f}"


def _direction(delta: float) -> str:
    if delta > 0:
        return "worse"
    if delta < 0:
        return "better"
    return "same"


def _md_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _aggregate(records: Iterable[Any], run: str) -> dict[str, dict[str, Any]]:
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"{run}: records must be an iterable of records")
    totals: dict[str, list[float]] = {}
    for index, record in enumerate(records):
        where = f"{run} record {index}"
        operation = _field(record, "operation", where)
        if not isinstance(operation, str) or not operation:
            raise ValueError(f"{where}: operation must be a non-empty string")
        latency = _number(_field(record, "latency_ms", where), f"{where} latency_ms")
        cost = _number(_field(record, "cost_usd", where), f"{where} cost_usd")
        entry = totals.setdefault(operation, [0, 0.0, 0.0, 0])
        entry[0] += 1
        entry[1] += latency
        entry[2] += cost
        entry[3] += _is_error(record)
    return {
        operation: {
            "calls": calls,
            "mean_latency_ms": latency_sum / calls,
            "total_cost_usd": cost_sum,
            "errors": errors,
        }
        for operation, (calls, latency_sum, cost_sum, errors) in totals.items()
    }


def _field(record: Any, name: str, where: str) -> Any:
    if isinstance(record, Mapping):
        if name not in record:
            raise ValueError(f"{where}: missing required field {name!r}")
        return record[name]
    value = getattr(record, name, _MISSING)
    if value is _MISSING:
        raise TypeError(f"{where}: object has no field {name!r}")
    return value


def _optional(record: Any, name: str) -> Any:
    if isinstance(record, Mapping):
        return record.get(name)
    return getattr(record, name, None)


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{where} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{where} must be finite and non-negative, got {value!r}")
    return float(value)


def _is_error(record: Any) -> bool:
    status = _optional(record, "status_code")
    if isinstance(status, int) and not isinstance(status, bool) and status >= 400:
        return True
    return bool(_optional(record, "error"))
