"""Rank the top latency and cost bottleneck stages of a trace (pure stdlib).

Each record is a mapping or an object with matching attributes (such as
:class:`~subnet_replay.trace.TraceRecord`) providing:

``stage`` (or ``operation``)
    Non-empty stage name; ``operation`` is used when ``stage`` is absent.
``latency_ms``
    Finite non-negative latency in milliseconds.
``cost_usd``
    Finite non-negative cost as an ``int``, ``float``, ``str`` or ``Decimal``.

Latencies and costs are summed per stage with exact :class:`decimal.Decimal`
arithmetic (floats are converted through their shortest ``repr``), so the
attribution does not depend on record order or the caller's decimal context.
A stage's attribution is its share of the trace total, rounded half-even to
:data:`PERCENT_PLACES`. Stages are ranked by descending total, then by name;
stages contributing nothing to a dimension are never reported as bottlenecks.
"""
from __future__ import annotations

import decimal
import math
from decimal import Decimal
from typing import Any, Iterable, Mapping

__all__ = ["DEFAULT_TOP_N", "rank_bottlenecks", "render_advice"]

DEFAULT_TOP_N = 3
PERCENT_PLACES = Decimal("0.01")
DIVISION_PRECISION = 28

_EXACT = decimal.Context(prec=decimal.MAX_PREC)
_ZERO = Decimal(0)
_MISSING = object()


def rank_bottlenecks(records: Iterable[Any], *, top_n: int = DEFAULT_TOP_N) -> dict[str, Any]:
    """Return the ``top_n`` latency and cost bottleneck stages of ``records``.

    The result is ``{"record_count", "stage_count", "total_latency_ms",
    "total_cost_usd", "latency", "cost"}``. ``latency`` and ``cost`` each list
    up to ``top_n`` rows ``{"rank", "stage", "call_count", "total", "pct",
    "cumulative_pct"}`` where ``total`` is the stage's summed latency (ms) or
    cost (USD), ``pct`` its share of the trace total and ``cumulative_pct``
    the share covered by this row and all higher-ranked rows. Raises
    :class:`TypeError` or :class:`ValueError` for malformed records or an
    invalid ``top_n``.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError(f"top_n must be an integer, got {top_n!r}")
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n!r}")

    stages: dict[str, dict[str, Any]] = {}
    total_latency = total_cost = _ZERO
    record_count = 0
    for index, record in enumerate(records):
        stage, latency, cost = _parse(record, index)
        bucket = stages.setdefault(stage, {"call_count": 0, "latency": _ZERO, "cost": _ZERO})
        bucket["call_count"] += 1
        bucket["latency"] = _EXACT.add(bucket["latency"], latency)
        bucket["cost"] = _EXACT.add(bucket["cost"], cost)
        total_latency = _EXACT.add(total_latency, latency)
        total_cost = _EXACT.add(total_cost, cost)
        record_count += 1

    return {
        "record_count": record_count,
        "stage_count": len(stages),
        "total_latency_ms": total_latency,
        "total_cost_usd": total_cost,
        "latency": _rank(stages, "latency", total_latency, top_n),
        "cost": _rank(stages, "cost", total_cost, top_n),
    }


def render_advice(report: Mapping[str, Any]) -> str:
    """Render a :func:`rank_bottlenecks` result as plain-text advice lines."""
    lines = [f"Bottleneck advice ({report['record_count']} records, {report['stage_count']} stages)"]
    for title, key, unit in (("Latency", "latency", "ms"), ("Cost", "cost", "USD")):
        total = report["total_latency_ms"] if key == "latency" else report["total_cost_usd"]
        lines.append(f"{title} (total {total} {unit}):")
        if not report[key]:
            lines.append("  no bottlenecks")
        for row in report[key]:
            lines.append(
                f"  {row['rank']}. {row['stage']}: {row['pct']}% of total {key} "
                f"({row['total']} {unit} over {row['call_count']} calls)"
            )
    return "\n".join(lines) + "\n"


def _rank(stages: dict[str, dict[str, Any]], key: str, total: Decimal, top_n: int) -> list[dict[str, Any]]:
    ordered = sorted(
        ((stage, bucket) for stage, bucket in stages.items() if bucket[key] > 0),
        key=lambda item: (-item[1][key], item[0]),
    )
    rows = []
    covered = _ZERO
    for rank, (stage, bucket) in enumerate(ordered[:top_n], start=1):
        covered = _EXACT.add(covered, bucket[key])
        rows.append(
            {
                "rank": rank,
                "stage": stage,
                "call_count": bucket["call_count"],
                "total": bucket[key],
                "pct": _pct(bucket[key], total),
                "cumulative_pct": _pct(covered, total),
            }
        )
    return rows


def _pct(part: Decimal, whole: Decimal) -> Decimal:
    with decimal.localcontext(decimal.Context(prec=DIVISION_PRECISION)):
        return (part * 100 / whole).quantize(PERCENT_PLACES, rounding=decimal.ROUND_HALF_EVEN)


def _parse(record: Any, index: int) -> tuple[str, Decimal, Decimal]:
    stage = _field(record, "stage", index, required=False)
    if stage is _MISSING:
        stage = _field(record, "operation", index)
    if not isinstance(stage, str) or not stage:
        raise ValueError(f"record {index} stage must be a non-empty string, got {stage!r}")
    return stage, _latency(_field(record, "latency_ms", index), index), _cost(_field(record, "cost_usd", index), index)


def _field(record: Any, name: str, index: int, *, required: bool = True) -> Any:
    if isinstance(record, Mapping):
        value = record.get(name, _MISSING)
    else:
        value = getattr(record, name, _MISSING)
    if value is _MISSING and required:
        raise ValueError(f"record {index} is missing {name!r}")
    return value


def _latency(value: Any, index: int) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"record {index} latency_ms must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"record {index} latency_ms must be finite and non-negative, got {value!r}")
    return Decimal(repr(value)) if isinstance(value, float) else Decimal(value)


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
