"""Classify failed subnet trace spans into a deterministic error taxonomy (stdlib only)."""
from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping

from .trace import TraceRecord

CATEGORIES = ("timeout", "rate_limit", "auth_error", "schema_error", "upstream_5xx", "unknown")
TOP_METHODS_LIMIT = 5


def _field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _error_text(record: Any) -> str:
    parts = []
    for key in ("error", "error_type", "message"):
        value = _field(record, key)
        if value:
            parts.append(str(value))
    return " ".join(parts).lower()


def _status(record: Any) -> int | None:
    value = _field(record, "status_code")
    if value is None:
        value = _field(record, "status")
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def is_failed(record: Any) -> bool:
    """A span failed when its status is >= 400, or it carries an error marker with no success status."""
    status = _status(record)
    if status is not None:
        return status >= 400
    return bool(_error_text(record))


def classify_error(record: Any) -> str:
    """Return one taxonomy category for a failed record."""
    status = _status(record)
    text = _error_text(record)
    if status in (408, 504) or "timeout" in text or "timed out" in text:
        return "timeout"
    if status == 429 or "rate limit" in text or "rate_limit" in text:
        return "rate_limit"
    if status in (401, 403) or "auth" in text or "unauthorized" in text or "forbidden" in text:
        return "auth_error"
    if status in (400, 422) or "schema" in text or "validation" in text:
        return "schema_error"
    if status is not None and 500 <= status <= 599:
        return "upstream_5xx"
    return "unknown"


def classify_trace_errors(records: Iterable[Any]) -> dict[str, Any]:
    """Summarise failed subnet spans.

    Returns a dict with ``total_spans``, ``failed_spans``, ``counts`` (every
    category present, zero-filled) and ``top_failing_methods`` — a list of
    ``{"method": str, "failed": int}`` sorted by descending failure count and
    then method name, limited to the top five.
    """
    total = 0
    failed = 0
    counts: Counter[str] = Counter({c: 0 for c in CATEGORIES})
    methods: Counter[str] = Counter()
    for record in records:
        total += 1
        if not is_failed(record):
            continue
        failed += 1
        category = classify_error(record)
        counts[category] += 1
        method = _field(record, "operation")
        methods[str(method) if method is not None else "unknown"] += 1
    ranked = sorted(methods.items(), key=lambda item: (-item[1], item[0]))[:TOP_METHODS_LIMIT]
    return {
        "total_spans": total,
        "failed_spans": failed,
        "counts": {c: counts[c] for c in CATEGORIES},
        "top_failing_methods": [{"method": m, "failed": n} for m, n in ranked],
    }


__all__ = ["CATEGORIES", "TraceRecord", "classify_error", "classify_trace_errors", "is_failed"]
