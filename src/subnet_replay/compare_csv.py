"""Spreadsheet-friendly CSV export and import for diff reports.

Stdlib only. Columns are fixed and ordered (``kind, trace_id, span_id,
detail``), rows follow the report's finding order, and the ``detail`` mapping
is serialised as canonical JSON (sorted keys) so the same report always yields
byte-identical CSV. Any cell whose first character is ``=``, ``+``, ``-`` or
``@`` is prefixed with a single apostrophe so spreadsheet applications do not
evaluate it as a formula; the import side removes that apostrophe again.
"""
from __future__ import annotations

import csv
import io
import json
from typing import Any, Mapping

COLUMNS: tuple[str, ...] = ("kind", "trace_id", "span_id", "detail")

_FORMULA_PREFIXES = ("=", "+", "-", "@")
_ESCAPE = "'"
# A cell starting with one of these chars gets an apostrophe prepended. The
# apostrophe is itself in the set, so an escaped cell is always "'" followed by
# a set char and the round trip is exact.
_ESCAPE_TRIGGERS = _FORMULA_PREFIXES + (_ESCAPE,)


def _escape_cell(value: str) -> str:
    if value.startswith(_ESCAPE_TRIGGERS):
        return _ESCAPE + value
    return value


def _unescape_cell(value: str) -> str:
    if len(value) > 1 and value.startswith(_ESCAPE) and value[1] in _ESCAPE_TRIGGERS:
        return value[1:]
    return value


def _encode_detail(detail: Any) -> str:
    return json.dumps(detail, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def export_comparison_csv(diff_report: Mapping[str, Any]) -> str:
    """Render the findings of a :func:`diff_trace_runs` report as CSV text.

    The header row is always present, even when there are no findings.
    """
    if not isinstance(diff_report, Mapping):
        raise TypeError("diff_report must be a mapping")
    findings = diff_report.get("findings")
    if not isinstance(findings, (list, tuple)):
        raise ValueError("diff_report must contain a 'findings' list")

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(COLUMNS)
    for index, finding in enumerate(findings):
        if not isinstance(finding, Mapping):
            raise TypeError(f"finding {index}: expected mapping")
        row = [
            _escape_cell(str(finding.get("kind", ""))),
            _escape_cell(str(finding.get("trace_id", ""))),
            _escape_cell(str(finding.get("span_id", ""))),
            _escape_cell(_encode_detail(finding.get("detail", {}))),
        ]
        writer.writerow(row)
    return buffer.getvalue()


def import_comparison_csv(csv_text: str) -> list[dict[str, str]]:
    """Parse CSV produced by :func:`export_comparison_csv` back into rows.

    Each row is returned as a dict keyed by the column names; escaping is
    undone, but ``detail`` stays as its JSON text. Empty input yields ``[]``.
    """
    if not isinstance(csv_text, str):
        raise TypeError("csv_text must be a string")
    if not csv_text.strip():
        return []
    reader = csv.reader(io.StringIO(csv_text))
    try:
        header = next(reader)
    except StopIteration:
        return []
    if tuple(header) != COLUMNS:
        raise ValueError(f"unexpected CSV header: {header!r}")
    rows: list[dict[str, str]] = []
    for line_no, cells in enumerate(reader, start=2):
        if not cells:
            continue
        if len(cells) != len(COLUMNS):
            raise ValueError(f"line {line_no}: expected {len(COLUMNS)} cells, got {len(cells)}")
        rows.append({name: _unescape_cell(cell) for name, cell in zip(COLUMNS, cells)})
    return rows
