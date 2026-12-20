"""Deterministic CSV and JSON export of benchmark result records (stdlib only).

Records may be mappings, dataclass instances, or plain objects exposing
attributes.  Each record is flattened into a single-level row: nested
mappings become dotted column names (``{"meta": {"hotkey": "x"}}`` ->
``meta.hotkey``) and lists or tuples become canonical JSON text.

The column order is stable for a given set of records: known benchmark fields
come first in their conventional order when present, followed by every other
column sorted by name.  Records are emitted in the order supplied, so the same
records always produce byte-identical output.

Cells are rendered as:

* ``None`` / missing -> empty cell;
* ``bool`` -> ``true`` / ``false``;
* ``int`` / ``float`` -> ``repr`` (exact and locale independent);
* everything else -> ``str``.

String cells whose first character is ``=``, ``+``, ``-``, ``@``, tab or
carriage return are prefixed with a single apostrophe so spreadsheet
applications do not evaluate them as formulas.  Numeric cells are never
escaped, so negative numbers stay numeric.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import json
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "BENCHMARK_COLUMNS",
    "BenchmarkExporter",
    "exportBenchmarkResults",
    "export_benchmark_results",
    "flatten_record",
    "neutralize_formula",
    "render_benchmark_csv",
    "render_benchmark_json",
]

# Preferred column order for common benchmark result fields.  Any columns not
# listed here follow in ascending name order.
BENCHMARK_COLUMNS: tuple[str, ...] = (
    "benchmark",
    "run_id",
    "wave_id",
    "cohort",
    "model",
    "subnet_uid",
    "operation",
    "status_code",
    "accepted_count",
    "rejected_count",
    "error_count",
    "latency_ms",
    "p50_latency_ms",
    "p95_latency_ms",
    "p99_latency_ms",
    "cost_usd",
    "spend",
    "pass_rate",
    "throughput",
    "timestamp",
)

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_ESCAPE = "'"


def neutralize_formula(value: str) -> str:
    """Prefix ``value`` with an apostrophe if a spreadsheet could run it as a formula."""
    if value.startswith(_FORMULA_PREFIXES):
        return _ESCAPE + value
    return value


def flatten_record(record: Any) -> dict[str, Any]:
    """Flatten one record into a single-level dict keyed by dotted column names.

    Raises :class:`TypeError` for unsupported records or non-``str`` keys and
    :class:`ValueError` when two paths flatten to the same column name.
    """
    if dataclasses.is_dataclass(record) and not isinstance(record, type):
        source: Mapping[str, Any] = {f.name: getattr(record, f.name) for f in dataclasses.fields(record)}
    elif isinstance(record, Mapping):
        source = record
    elif isinstance(record, (str, bytes, bytearray)) or record is None:
        raise TypeError(f"record must be a mapping or dataclass instance, got {type(record).__name__}")
    elif hasattr(record, "__dict__"):
        source = vars(record)
    else:
        raise TypeError(f"record must be a mapping or dataclass instance, got {type(record).__name__}")
    flat: dict[str, Any] = {}
    _flatten_into(flat, source, "")
    return flat


def _flatten_into(flat: dict[str, Any], source: Mapping[str, Any], prefix: str) -> None:
    for key, value in source.items():
        if not isinstance(key, str) or not key:
            raise TypeError(f"keys must be non-empty str, got {key!r}")
        name = prefix + key
        if isinstance(value, Mapping) and value:
            _flatten_into(flat, value, name + ".")
            continue
        if name in flat:
            raise ValueError(f"duplicate column after flattening: {name!r}")
        if isinstance(value, Mapping):
            value = {}
        elif isinstance(value, (list, tuple)):
            value = list(value)
        flat[name] = value


def _flatten_all(records: Iterable[Any]) -> list[dict[str, Any]]:
    if records is None or isinstance(records, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"records must be an iterable of records, got {type(records).__name__}")
    try:
        iterator = iter(records)
    except TypeError:
        raise TypeError(f"records must be an iterable of records, got {type(records).__name__}") from None
    rows = []
    for index, record in enumerate(iterator):
        try:
            rows.append(flatten_record(record))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return rows


def _columns(rows: list[dict[str, Any]]) -> list[str]:
    seen = {name for row in rows for name in row}
    preferred = [name for name in BENCHMARK_COLUMNS if name in seen]
    return preferred + sorted(seen.difference(BENCHMARK_COLUMNS))


def _render_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, dict)):
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    else:
        text = str(value)
    return neutralize_formula(text)


def _render_csv(rows: list[dict[str, Any]]) -> str:
    buffer = io.StringIO()
    columns = _columns(rows)
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow([neutralize_formula(name) for name in columns])
    for row in rows:
        writer.writerow([_render_cell(row.get(name)) for name in columns])
    return buffer.getvalue()


def render_benchmark_csv(records: Iterable[Any]) -> str:
    """Render ``records`` as CSV text with a header row and ``\\n`` line endings."""
    return _render_csv(_flatten_all(records))


def render_benchmark_json(records: Iterable[Any]) -> str:
    """Render ``records`` as canonical JSON text (sorted keys, two-space indent).

    The document contains ``columns`` (the stable CSV column order) and
    ``records`` as a list of flat objects.  Values remain JSON-native; no
    spreadsheet escaping is applied.
    """
    rows = _flatten_all(records)
    document = {
        "columns": _columns(rows),
        "records": rows,
    }
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _export_rows(rows: list[dict[str, Any]], fmt: str) -> str:
    if not isinstance(fmt, str):
        raise TypeError(f"format must be a string, got {type(fmt).__name__}")
    normalized = fmt.strip().lower()
    if normalized == "csv":
        return _render_csv(rows)
    if normalized == "json":
        return render_benchmark_json(rows)
    raise ValueError(f"unsupported export format {fmt!r}; expected 'csv' or 'json'")


def export_benchmark_results(records: Iterable[Any], format: str = "csv") -> str:
    """Export benchmark results in the selected ``format`` (``csv`` or ``json``)."""
    return _export_rows(_flatten_all(records), format)


# Camel-case alias matching the Ormas packet vocabulary.
exportBenchmarkResults = export_benchmark_results  # noqa: N816


class BenchmarkExporter:
    """Export benchmark result records as deterministic CSV or JSON payloads."""

    def __init__(self, format: str = "csv") -> None:
        if not isinstance(format, str):
            raise TypeError(f"format must be a string, got {type(format).__name__}")
        normalized = format.strip().lower()
        if normalized not in ("csv", "json"):
            raise ValueError(f"unsupported export format {format!r}; expected 'csv' or 'json'")
        self.format = normalized

    def export(self, records: Iterable[Any], format: str | None = None) -> str:
        """Export ``records`` using an explicit ``format`` or the instance default."""
        return export_benchmark_results(records, self.format if format is None else format)

    def export_csv(self, records: Iterable[Any]) -> str:
        """Export ``records`` as CSV text."""
        return export_benchmark_results(records, "csv")

    def export_json(self, records: Iterable[Any]) -> str:
        """Export ``records`` as canonical JSON text."""
        return export_benchmark_results(records, "json")

    def exportMany(self, records: Iterable[Any], format: str | None = None) -> str:  # noqa: N802
        """Alias for :meth:`export`."""
        return self.export(records, format)

    def __call__(self, records: Iterable[Any], format: str | None = None) -> str:
        return self.export(records, format)

    def __repr__(self) -> str:
        return f"BenchmarkExporter(format={self.format!r})"
