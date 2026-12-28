"""JSON and Markdown reports for a swarm eval pipeline run (ticket P7-07).

Stdlib only. The report is a ``PipelineReport`` or any mapping/object
exposing ``gate_passed``, ``counts``, ``costs``, ``anomalies``,
``quarantined`` and ``failure_reasons``. Dataclasses (such as
``CostSummary``, ``AnomalyFinding`` and ``ComparisonResult``), mappings and
sequences inside it are converted to plain JSON values.

:func:`render_json_report` emits canonical JSON (``sort_keys=True``); the
``comparison`` key is only present when a comparison is given.
:func:`render_markdown_report` renders an executive summary. Cost Honesty:
an unknown (``None``) cost is rendered as ``unknown``, never ``$0.00``.
Cost fields are recognised by name: ``*_micros`` values are integer
microdollars and ``*_usd`` values are dollars.
"""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from typing import Any

__all__ = ["render_json_report", "render_markdown_report"]

REPORT_FIELDS = ("gate_passed", "counts", "costs", "anomalies", "quarantined", "failure_reasons")
MICROS_PER_USD = 1_000_000
UNKNOWN = "unknown"
NOT_AVAILABLE = "N/A"


def render_json_report(report: Any, comparison: Any = None) -> str:
    """Render ``report`` (and ``comparison`` if given) as canonical JSON."""
    return json.dumps(_payload(report, comparison), sort_keys=True, indent=2, allow_nan=False) + "\n"


def render_markdown_report(report: Any, comparison: Any = None) -> str:
    """Render ``report`` (and ``comparison`` if given) as a Markdown summary."""
    payload = _payload(report, comparison)
    status = "PASSED" if payload["gate_passed"] else "FAILED"
    lines = ["# Swarm Eval Report", "", f"**Status:** {status}", ""]

    lines += ["## Jobs and costs", "", "| Metric | Value |", "| --- | --- |"]
    for key, value in sorted(_as_mapping("counts", payload["counts"]).items()):
        lines.append(f"| {_cell(key)} | {_cell(_plain(value))} |")
    for key, value in sorted(_as_mapping("costs", payload["costs"]).items()):
        lines.append(f"| {_cell(key)} | {_cell(_cost(key, value))} |")
    lines.append("")

    lines += ["## Anomalies", ""]
    lines += [f"- {_anomaly(item)}" for item in payload["anomalies"]] or ["None."]
    lines.append("")

    lines += ["## Failure reasons", ""]
    lines += _bullets(payload["failure_reasons"])
    lines.append("")

    lines += ["## Quarantined lines", ""]
    lines += [f"- {_quarantined(item)}" for item in payload["quarantined"]] or ["None."]
    lines.append("")

    if "comparison" in payload:
        lines += _comparison_block(payload["comparison"])

    return "\n".join(lines)


def _payload(report: Any, comparison: Any) -> dict[str, Any]:
    payload = {name: _jsonable(_field(report, name)) for name in REPORT_FIELDS}
    if not isinstance(payload["gate_passed"], bool):
        raise TypeError(f"gate_passed must be a bool, got {type(payload['gate_passed']).__name__}")
    for name in ("anomalies", "quarantined"):
        if not isinstance(payload[name], list):
            raise TypeError(f"{name} must be a sequence, got {type(payload[name]).__name__}")
    if comparison is not None:
        payload["comparison"] = _jsonable(comparison)
    return payload


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        if name not in obj:
            raise ValueError(f"report is missing field {name!r}")
        return obj[name]
    if not hasattr(obj, name):
        raise ValueError(f"report is missing field {name!r}")
    return getattr(obj, name)


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"cannot serialize {type(value).__name__} in report")


def _as_mapping(name: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping or dataclass, got {type(value).__name__}")
    return value


def _cost(key: str, value: Any) -> str:
    if value is None:
        return UNKNOWN
    if key.endswith("_micros"):
        return _usd(value / MICROS_PER_USD)
    if key.endswith("_usd"):
        return _usd(value)
    return _plain(value)


def _usd(amount: float) -> str:
    return f"${amount:,.4f}"


def _plain(value: Any) -> str:
    return UNKNOWN if value is None else str(value)


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _anomaly(item: Any) -> str:
    if not isinstance(item, dict):
        return str(item)
    severity = item.get("severity", "unknown")
    rule = item.get("rule", "anomaly")
    where = ", ".join(f"{key} `{item[key]}`" for key in ("job_id", "miner_id") if item.get(key))
    text = f"**{severity}** `{rule}`"
    if where:
        text += f" ({where})"
    if item.get("detail"):
        text += f": {item['detail']}"
    return text


def _quarantined(item: Any) -> str:
    if isinstance(item, list) and len(item) == 2:
        line_no, reason = item
        return f"line {line_no}: {reason}"
    return str(item)


def _bullets(value: Any) -> list[str]:
    if isinstance(value, dict):
        items = [f"{key}: {item}" for key, item in sorted(value.items())]
    elif isinstance(value, list):
        items = [str(item) for item in value]
    else:
        items = [str(value)] if value else []
    return [f"- {item}" for item in items] or ["None."]


def _comparison_block(comparison: Any) -> list[str]:
    data = _as_mapping("comparison", comparison)
    delta = data.get("pass_rate_delta_pp")
    speedup = data.get("speedup_ratio")
    cost_ratio = data.get("cost_ratio")
    flags = data.get("regression_flags") or []
    return [
        "## Comparison",
        "",
        f"**Verdict:** {str(data.get('verdict', UNKNOWN)).upper()}",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Baseline | {_cell(_plain(data.get('baseline_name')))} |",
        f"| Candidate | {_cell(_plain(data.get('candidate_name')))} |",
        f"| Pass rate delta | {NOT_AVAILABLE if delta is None else f'{delta:+.2f} pp'} |",
        f"| Speedup | {NOT_AVAILABLE if speedup is None else f'{speedup:.2f}x'} |",
        f"| Cost ratio | {NOT_AVAILABLE if cost_ratio is None else f'{cost_ratio:.2f}x'} |",
        f"| Regression flags | {_cell(', '.join(str(flag) for flag in flags) or 'none')} |",
        "",
    ]
