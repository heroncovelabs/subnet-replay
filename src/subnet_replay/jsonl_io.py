"""Deterministic JSONL loading, writing, and filtering for trace records.

``load_trace_jsonl`` accepts a UTF-8 filesystem path or an iterable of text
lines and parses each nonblank line independently. ``write_trace_jsonl`` emits
compact, recursively key-sorted JSON with one trailing newline per record.
``filter_traces`` applies exact ``netuid``/``status`` matching and an inclusive
``duration_ms`` threshold; all active filters are ANDed.
"""
from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from numbers import Rational, Real
from typing import Any

__all__ = ["filter_traces", "load_trace_jsonl", "write_trace_jsonl"]

_PATH_OR_LINES_ERROR = "path_or_lines must be a filesystem path or an iterable of text lines"
_RECORDS_ERROR = "records must be an iterable of mappings"


def _json_kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def _parse_lines(lines: Iterable[str], strict: bool) -> list[dict]:
    records: list[dict] = []
    for lineno, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError(f"line {lineno}: expected a text line, got {type(line).__name__}")
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            if strict:
                raise ValueError(f"line {lineno}: invalid JSON: {exc.msg}") from None
            continue
        if not isinstance(value, dict):
            if strict:
                raise ValueError(f"line {lineno}: expected JSON object, got {_json_kind(value)}")
            continue
        records.append(value)
    return records


def _iter_line_container(path_or_lines: Any) -> Iterable[str]:
    if isinstance(path_or_lines, (bytes, bytearray, memoryview, Mapping)):
        raise TypeError(_PATH_OR_LINES_ERROR)
    try:
        return iter(path_or_lines)
    except TypeError:
        raise TypeError(_PATH_OR_LINES_ERROR) from None


def load_trace_jsonl(path_or_lines, *, strict=True) -> list[dict]:
    """Load trace records from a UTF-8 JSONL path or an iterable of text lines.

    Whitespace-only lines are skipped and physical line numbers (counting
    blank lines) are used in errors. In strict mode malformed JSON and
    non-object JSON values raise ``ValueError``; in lenient mode they are
    skipped. File I/O and decoding failures always propagate.
    """
    if isinstance(path_or_lines, (str, os.PathLike)):
        with open(path_or_lines, "r", encoding="utf-8") as handle:
            return _parse_lines(handle, strict)
    return _parse_lines(_iter_line_container(path_or_lines), strict)


def _iter_records(records: Any) -> Iterable[Any]:
    if isinstance(records, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(_RECORDS_ERROR)
    try:
        return iter(records)
    except TypeError:
        raise TypeError(_RECORDS_ERROR) from None


def _validate_record(record: Any, index: int) -> Mapping:
    if not isinstance(record, Mapping):
        raise TypeError(f"record at index {index} must be a mapping, got {type(record).__name__}")
    return record


def write_trace_jsonl(records, path) -> int:
    """Write mapping records as compact, key-sorted UTF-8 JSONL.

    Every record, including the last, is followed by one newline. Returns the
    number of records written. Inputs are not mutated and parent directories
    are not created.
    """
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError("path must be a str or os.PathLike")
    rendered: list[str] = []
    for index, record in enumerate(_iter_records(records)):
        mapping = _validate_record(record, index)
        rendered.append(
            json.dumps(dict(mapping), sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        )
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(rendered)
    return len(rendered)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    if isinstance(value, Rational):
        return True
    try:
        return math.isfinite(value)
    except (TypeError, ValueError, OverflowError):
        return False


def _validate_min_duration(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("min_duration_ms must be a real finite number")
    if not _is_finite_number(value):
        raise ValueError("min_duration_ms must be finite")
    return value


def filter_traces(records, *, netuid=None, status=None, min_duration_ms=None) -> list[dict]:
    """Return records matching all active filters, preserving input order.

    ``netuid`` and ``status`` use exact equality; ``duration_ms`` must be a
    finite non-bool number greater than or equal to ``min_duration_ms``. A
    filter value of ``None`` disables that filter, while zero is active.
    Missing or ``None`` fields never satisfy an active filter.
    """
    threshold = _validate_min_duration(min_duration_ms)
    matched: list[dict] = []
    for index, record in enumerate(_iter_records(records)):
        mapping = _validate_record(record, index)
        if netuid is not None:
            value = mapping.get("netuid")
            if value is None or value != netuid:
                continue
        if status is not None:
            value = mapping.get("status")
            if value is None or value != status:
                continue
        if threshold is not None:
            duration = mapping.get("duration_ms")
            if not _is_finite_number(duration) or duration < threshold:
                continue
        matched.append(record)
    return matched