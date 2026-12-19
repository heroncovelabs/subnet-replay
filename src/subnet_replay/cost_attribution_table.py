"""Cost attribution tables over trace records, rendered as Markdown or JSON.

Stdlib only. Each record is a mapping or an object with matching attributes
(such as :class:`~subnet_replay.trace.TraceRecord`) providing:

``subnet_uid`` (or ``netuid``)
    Non-negative integer subnet id.
``operation``
    Non-empty operation name.
``status_code``
    Integer status; a call is a failure when it is not 2xx.
``latency_ms``
    Finite non-negative latency in milliseconds.
``cost_usd``
    Finite non-negative cost as an ``int``, ``float``, ``str`` or ``Decimal``.
    Floats are converted through their shortest ``repr`` so sums are exact.

Latency percentiles use the nearest-rank method: the p-th percentile is the
value at 1-based rank ``ceil(p / 100 * n)`` of the sorted latencies, so it is
always an observed value. Percentages are rounded half-even to
:data:`PERCENT_PLACES`, independent of the caller's decimal context.
"""
from __future__ import annotations

import decimal
import json
import math
from decimal import Decimal
from typing import Any, Iterable, Mapping

__all__ = ["build_cost_attribution", "render_json", "render_markdown"]

PERCENT_PLACES = Decimal("0.01")
DIVISION_PRECISION = 28

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_ZERO = Decimal(0)


def build_cost_attribution(records: Iterable[Any]) -> dict[str, Any]:
    """Return the cost attribution table for ``records``.

    The result holds overall totals (``call_count``, ``failure_count``,
    ``total_cost``, ``failure_cost``, ``failure_cost_pct``, ``p50_latency_ms``,
    ``p95_latency_ms``) plus three breakdowns:

    ``per_operation`` / ``per_subnet``
        One row per operation name / subnet uid with the same counters, the
        group's ``cost_share_pct`` of the total cost and its own latency
        percentiles. ``failure_cost_pct`` is the share of the group's cost
        spent on failed calls.
    ``failures_by_status``
        One row per non-2xx status code with ``failure_count``,
        ``failure_cost`` and ``failure_cost_share_pct`` of all failure cost.

    Operation and subnet rows are ordered by descending cost, then by key;
    status rows by ascending status code. Percentages whose denominator is
    zero, and latency percentiles of an empty input, are ``None``. Raises
    :class:`TypeError` or :class:`ValueError` for malformed records.
    """
    parsed = [_parse(record, index) for index, record in enumerate(records)]
    overall = _aggregate(parsed)
    total_cost = overall["total_cost"]

    failures: dict[int, dict[str, Any]] = {}
    for _, _, status, _, cost in parsed:
        if not _is_success(status):
            bucket = failures.setdefault(status, {"failure_count": 0, "failure_cost": _ZERO})
            bucket["failure_count"] += 1
            bucket["failure_cost"] = _EXACT.add(bucket["failure_cost"], cost)

    return {
        **overall,
        "per_operation": _group(parsed, "operation", 1, total_cost),
        "per_subnet": _group(parsed, "subnet_uid", 0, total_cost),
        "failures_by_status": [
            {
                "status_code": status,
                **failures[status],
                "failure_cost_share_pct": _pct(failures[status]["failure_cost"], overall["failure_cost"]),
            }
            for status in sorted(failures)
        ],
    }


def render_markdown(table: Mapping[str, Any]) -> str:
    """Render a :func:`build_cost_attribution` result as Markdown."""
    lines = [
        "# Cost attribution",
        "",
        f"- Calls: {table['call_count']} ({table['failure_count']} failed)",
        f"- Total cost (USD): {table['total_cost']}",
        f"- Failure cost (USD): {table['failure_cost']} ({_fmt_pct(table['failure_cost_pct'])})",
        f"- Latency p50 / p95 (ms): {_fmt_ms(table['p50_latency_ms'])} / {_fmt_ms(table['p95_latency_ms'])}",
    ]
    group_columns = ["Calls", "Failed", "Cost (USD)", "Cost share", "p50 (ms)", "p95 (ms)", "Failure cost (USD)", "Failure %"]
    for title, key, field, label in (
        ("Per operation", "per_operation", "operation", "Operation"),
        ("Per subnet", "per_subnet", "subnet_uid", "Subnet"),
    ):
        rows = [
            [
                _escape(str(row[field])),
                str(row["call_count"]),
                str(row["failure_count"]),
                str(row["total_cost"]),
                _fmt_pct(row["cost_share_pct"]),
                _fmt_ms(row["p50_latency_ms"]),
                _fmt_ms(row["p95_latency_ms"]),
                str(row["failure_cost"]),
                _fmt_pct(row["failure_cost_pct"]),
            ]
            for row in table[key]
        ]
        lines += ["", f"## {title}", ""] + _md_table([label, *group_columns], rows)
    status_rows = [
        [str(row["status_code"]), str(row["failure_count"]), str(row["failure_cost"]), _fmt_pct(row["failure_cost_share_pct"])]
        for row in table["failures_by_status"]
    ]
    lines += ["", "## Failure cost by status", ""]
    lines += _md_table(["Status", "Failed", "Failure cost (USD)", "Share of failure cost"], status_rows)
    return "\n".join(lines) + "\n"


def render_json(table: Mapping[str, Any]) -> str:
    """Render a :func:`build_cost_attribution` result as indented JSON.

    Decimal costs and percentages are emitted as strings to stay exact.
    """
    return json.dumps(table, indent=2, default=_json_default) + "\n"


def _group(parsed: list[tuple], key: str, position: int, total_cost: Decimal) -> list[dict[str, Any]]:
    groups: dict[Any, list[tuple]] = {}
    for item in parsed:
        groups.setdefault(item[position], []).append(item)
    rows = []
    for value, items in groups.items():
        stats = _aggregate(items)
        rows.append(
            {
                key: value,
                "call_count": stats["call_count"],
                "failure_count": stats["failure_count"],
                "total_cost": stats["total_cost"],
                "cost_share_pct": _pct(stats["total_cost"], total_cost),
                "p50_latency_ms": stats["p50_latency_ms"],
                "p95_latency_ms": stats["p95_latency_ms"],
                "failure_cost": stats["failure_cost"],
                "failure_cost_pct": stats["failure_cost_pct"],
            }
        )
    rows.sort(key=lambda row: (-row["total_cost"], row[key]))
    return rows


def _aggregate(items: list[tuple]) -> dict[str, Any]:
    total_cost = failure_cost = _ZERO
    failure_count = 0
    for _, _, status, _, cost in items:
        total_cost = _EXACT.add(total_cost, cost)
        if not _is_success(status):
            failure_count += 1
            failure_cost = _EXACT.add(failure_cost, cost)
    latencies = sorted(item[3] for item in items)
    return {
        "call_count": len(items),
        "failure_count": failure_count,
        "total_cost": total_cost,
        "failure_cost": failure_cost,
        "failure_cost_pct": _pct(failure_cost, total_cost),
        "p50_latency_ms": _nearest_rank(latencies, 50),
        "p95_latency_ms": _nearest_rank(latencies, 95),
    }


def _nearest_rank(ordered: list[float], percentile: int) -> float | None:
    if not ordered:
        return None
    rank = -(-percentile * len(ordered) // 100)
    return ordered[rank - 1]


def _pct(part: Decimal, whole: Decimal) -> Decimal | None:
    if whole == 0:
        return None
    with decimal.localcontext(decimal.Context(prec=DIVISION_PRECISION)):
        return (part * 100 / whole).quantize(PERCENT_PLACES, rounding=decimal.ROUND_HALF_EVEN)


def _is_success(status: int) -> bool:
    return 200 <= status < 300


def _parse(record: Any, index: int) -> tuple[int, str, int, float, Decimal]:
    has_netuid = "netuid" in record if isinstance(record, Mapping) else hasattr(record, "netuid")
    subnet = _field(record, "netuid" if has_netuid else "subnet_uid", index)
    if isinstance(subnet, bool) or not isinstance(subnet, int) or subnet < 0:
        raise ValueError(f"record {index} subnet_uid must be a non-negative integer, got {subnet!r}")
    operation = _field(record, "operation", index)
    if not isinstance(operation, str) or not operation:
        raise ValueError(f"record {index} operation must be a non-empty string, got {operation!r}")
    status = _field(record, "status_code", index)
    if isinstance(status, bool) or not isinstance(status, int):
        raise TypeError(f"record {index} status_code must be an integer, got {status!r}")
    return subnet, operation, status, _latency(_field(record, "latency_ms", index), index), _cost(_field(record, "cost_usd", index), index)


def _field(record: Any, name: str, index: int) -> Any:
    if isinstance(record, Mapping):
        if name not in record:
            raise ValueError(f"record {index} is missing {name!r}")
        return record[name]
    if not hasattr(record, name):
        raise ValueError(f"record {index} is missing {name!r}")
    return getattr(record, name)


def _latency(value: Any, index: int) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"record {index} latency_ms must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"record {index} latency_ms must be finite and non-negative, got {value!r}")
    return float(value)


def _cost(value: Any, index: int) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise TypeError(f"record {index} cost_usd must be a number, got {value!r}")
    try:
        cost = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    except decimal.InvalidOperation:
        raise ValueError(f"record {index} cost_usd is not a valid number: {value!r}") from None
    if not cost.is_finite() or cost < 0:
        raise ValueError(f"record {index} cost_usd must be finite and non-negative, got {value!r}")
    return cost


def _md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    if not rows:
        return ["_None._"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _fmt_pct(value: Decimal | None) -> str:
    return "n/a" if value is None else f"{value}%"


def _fmt_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _json_default(value: Any) -> str:
    if isinstance(value, Decimal):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
