"""Deterministic CSV and summary JSON export of subnet trace records.

Stdlib only. Records may be :class:`~subnet_replay.trace.TraceRecord`
instances (or any dataclass instance) or mappings with ``str`` keys. Each
record is flattened into a single-level row: nested mappings become dotted
column names (``{"meta": {"hotkey": "x"}}`` -> ``meta.hotkey``) and lists or
tuples become canonical JSON text.

Columns are ordered with the :class:`TraceRecord` fields first (those that
occur in at least one record), followed by every other column sorted by name,
so the same records always yield byte-identical output. Cells are rendered as:

* ``None`` / missing -> empty cell;
* ``bool`` -> ``true`` / ``false``;
* ``int`` / ``float`` -> ``repr`` (exact and locale independent);
* everything else -> ``str``.

String cells whose first character is ``=``, ``+``, ``-``, ``@``, tab or
carriage return are prefixed with a single apostrophe so spreadsheet
applications do not evaluate them as formulas. Numeric cells are never
escaped, so negative numbers stay numeric.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import json
import math
from collections.abc import Mapping
from typing import Any, Iterable

__all__ = [
    "CORE_COLUMNS",
    "export_records_csv",
    "export_summary_json",
    "flatten_record",
    "neutralize_formula",
]

CORE_COLUMNS: tuple[str, ...] = (
    "subnet_uid",
    "operation",
    "request_digest",
    "status_code",
    "latency_ms",
    "cost_usd",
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
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"records must be an iterable of records, got {type(records).__name__}")
    rows = []
    for index, record in enumerate(records):
        try:
            rows.append(flatten_record(record))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
    return rows


def _columns(rows: list[dict[str, Any]]) -> list[str]:
    seen = {name for row in rows for name in row}
    core = [name for name in CORE_COLUMNS if name in seen]
    return core + sorted(seen.difference(CORE_COLUMNS))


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


def export_records_csv(records: Iterable[Any]) -> str:
    """Render ``records`` as CSV text with a header row and ``\\n`` line endings.

    Empty input yields an empty string, since there are no columns to name.
    """
    rows = _flatten_all(records)
    if not rows:
        return ""
    columns = _columns(rows)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow([neutralize_formula(name) for name in columns])
    for row in rows:
        writer.writerow([_render_cell(row.get(name)) for name in columns])
    return buffer.getvalue()


def export_summary_json(records: Iterable[Any]) -> str:
    """Summarize ``records`` as canonical JSON text (sorted keys, two-space indent).

    The summary holds ``record_count``, ``columns`` (in CSV order),
    ``subnets`` (per ``subnet_uid``: ``records``, ``errors`` for
    ``status_code >= 400``, ``total_latency_ms`` and ``total_cost_usd``) and
    ``status_codes`` (counts keyed by code). Records without an int
    ``subnet_uid`` are counted but not broken down. Totals use
    :func:`math.fsum`, so they do not depend on record order. Raises
    :class:`ValueError` for non-finite latency or cost values.
    """
    rows = _flatten_all(records)
    subnets: dict[int, dict[str, Any]] = {}
    status_codes: dict[str, int] = {}
    for index, row in enumerate(rows):
        status = row.get("status_code")
        if _is_int(status):
            status_codes[str(status)] = status_codes.get(str(status), 0) + 1
        subnet_uid = row.get("subnet_uid")
        if not _is_int(subnet_uid):
            continue
        entry = subnets.setdefault(subnet_uid, {"records": 0, "errors": 0, "latency": [], "cost": []})
        entry["records"] += 1
        if _is_int(status) and status >= 400:
            entry["errors"] += 1
        for field, bucket in (("latency_ms", "latency"), ("cost_usd", "cost")):
            value = row.get(field)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"record {index}: {field} must be a finite number, got {value!r}")
            entry[bucket].append(value)

    summary = {
        "record_count": len(rows),
        "columns": _columns(rows),
        "subnets": [
            {
                "subnet_uid": uid,
                "records": subnets[uid]["records"],
                "errors": subnets[uid]["errors"],
                "total_latency_ms": math.fsum(subnets[uid]["latency"]),
                "total_cost_usd": math.fsum(subnets[uid]["cost"]),
            }
            for uid in sorted(subnets)
        ],
        "status_codes": status_codes,
    }
    return json.dumps(summary, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
