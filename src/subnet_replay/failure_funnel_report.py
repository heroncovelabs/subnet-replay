"""Failure funnel over trace spans, rendered as Markdown or JSON.

Stdlib only. Each span is a mapping or an object with matching attributes (such
as :class:`~subnet_replay.trace.TraceRecord`). Failed spans are grouped by:

stage
    ``stage``, falling back to ``operation``, then ``"unknown"``.
HTTP status
    ``status_code``, falling back to ``status``; ``None`` when neither is an
    integer value.
error class
    An explicit ``error_class``, otherwise the category assigned by
    :func:`~subnet_replay.error_taxonomy.classify_error`.

A span failed when :func:`~subnet_replay.error_taxonomy.is_failed` says so, or
when it has no integer status but does carry an ``error_class``.

Percentages are floats rounded to two places.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Iterable, Mapping

from .error_taxonomy import _field, _status, classify_error, is_failed

__all__ = ["build_failure_funnel", "render_json", "render_markdown"]

DEFAULT_TOP_STAGES = 5
UNKNOWN_STAGE = "unknown"


def build_failure_funnel(records: Iterable[Any], *, top_n: int = DEFAULT_TOP_STAGES) -> dict[str, Any]:
    """Return the failure funnel for ``records``.

    The result holds ``total_spans``, ``failed_spans``, ``failure_rate_pct``
    and two lists:

    ``bottleneck_stages``
        At most ``top_n`` stages with at least one failure, ordered by
        descending failure count, then descending failure rate, then name.
        Each row carries the stage's most frequent HTTP status and error class.
    ``groups``
        Every (stage, HTTP status, error class) combination of failed spans,
        ordered by descending count, then stage, status (missing last) and
        error class.

    ``failure_rate_pct`` is relative to the spans seen (overall or in the
    stage) and is ``None`` for empty input. ``share_of_failures_pct`` is
    relative to all failed spans. Raises :class:`ValueError` unless ``top_n``
    is a positive integer, and :class:`TypeError` if ``records`` is a single
    mapping or a string.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError(f"top_n must be a positive integer, got {top_n!r}")
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of spans")

    stage_totals: Counter[str] = Counter()
    groups: Counter[tuple[str, int | None, str]] = Counter()
    for record in records:
        stage = _label(record, "stage") or _label(record, "operation") or UNKNOWN_STAGE
        stage_totals[stage] += 1
        status = _status(record)
        explicit_class = _label(record, "error_class")
        if is_failed(record) or (status is None and explicit_class):
            groups[stage, status, explicit_class or classify_error(record)] += 1

    total = sum(stage_totals.values())
    failed = sum(groups.values())
    statuses: dict[str, Counter[int | None]] = {}
    classes: dict[str, Counter[str]] = {}
    for (stage, status, error_class), count in groups.items():
        statuses.setdefault(stage, Counter())[status] += count
        classes.setdefault(stage, Counter())[error_class] += count

    stages = []
    for stage, by_status in statuses.items():
        stage_failed = sum(by_status.values())
        stages.append(
            {
                "stage": stage,
                "total_spans": stage_totals[stage],
                "failed_spans": stage_failed,
                "failure_rate_pct": _pct(stage_failed, stage_totals[stage]),
                "share_of_failures_pct": _pct(stage_failed, failed),
                "top_http_status": min(by_status, key=lambda s: (-by_status[s], _status_order(s))),
                "top_error_class": min(classes[stage], key=lambda c: (-classes[stage][c], c)),
            }
        )
    # Compare exact ratios, not the rounded percentages.
    stages.sort(key=lambda row: (-row["failed_spans"], -row["failed_spans"] / row["total_spans"], row["stage"]))

    ordered = sorted(groups.items(), key=lambda item: (-item[1], item[0][0], _status_order(item[0][1]), item[0][2]))
    return {
        "total_spans": total,
        "failed_spans": failed,
        "failure_rate_pct": _pct(failed, total),
        "bottleneck_stages": stages[:top_n],
        "groups": [
            {
                "stage": stage,
                "http_status": status,
                "error_class": error_class,
                "failed_spans": count,
                "share_of_failures_pct": _pct(count, failed),
            }
            for (stage, status, error_class), count in ordered
        ],
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a :func:`build_failure_funnel` result as Markdown."""
    lines = [
        "# Failure funnel",
        "",
        f"- Spans: {report['total_spans']}",
        f"- Failed: {report['failed_spans']} ({_fmt_pct(report['failure_rate_pct'])})",
    ]
    stage_rows = [
        [
            _escape(row["stage"]),
            str(row["failed_spans"]),
            str(row["total_spans"]),
            _fmt_pct(row["failure_rate_pct"]),
            _fmt_pct(row["share_of_failures_pct"]),
            _fmt_status(row["top_http_status"]),
            _escape(row["top_error_class"]),
        ]
        for row in report["bottleneck_stages"]
    ]
    lines += ["", "## Top bottleneck stages", ""]
    lines += _md_table(
        ["Stage", "Failed", "Spans", "Failure rate", "Share of failures", "Top status", "Top error class"], stage_rows
    )
    group_rows = [
        [
            _escape(row["stage"]),
            _fmt_status(row["http_status"]),
            _escape(row["error_class"]),
            str(row["failed_spans"]),
            _fmt_pct(row["share_of_failures_pct"]),
        ]
        for row in report["groups"]
    ]
    lines += ["", "## Failures by stage, status and error class", ""]
    lines += _md_table(["Stage", "HTTP status", "Error class", "Failed", "Share of failures"], group_rows)
    return "\n".join(lines) + "\n"


def render_json(report: Mapping[str, Any]) -> str:
    """Render a :func:`build_failure_funnel` result as indented JSON."""
    return json.dumps(report, indent=2) + "\n"


def _label(record: Any, name: str) -> str:
    value = _field(record, name)
    return "" if value is None else str(value).strip()


def _status_order(status: int | None) -> tuple[bool, int]:
    return (status is None, status or 0)


def _pct(part: int, whole: int) -> float | None:
    return None if whole == 0 else round(part * 100 / whole, 2)


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    if not rows:
        return ["_None._"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _escape(text: str) -> str:
    return " ".join(text.splitlines()).replace("\\", "\\\\").replace("|", "\\|")


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}%"


def _fmt_status(status: int | None) -> str:
    return "n/a" if status is None else str(status)
