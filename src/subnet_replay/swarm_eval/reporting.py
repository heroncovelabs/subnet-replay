"""Renderers for swarm evaluation reports (P7-07).

:func:`render_json_report` returns canonical JSON (``sort_keys=True``) and
:func:`render_markdown_report` returns a short executive summary. Both accept a
:class:`~subnet_replay.swarm_eval.pipeline.PipelineReport` (or any object with
the same attributes) and an optional
:class:`~subnet_replay.swarm_eval.run_comparator.ComparisonResult`.

Job counts come from ``report.costs`` and quarantine data from
``report.load_result.quarantined``; a ``PipelineReport`` has no ``counts``
attribute.

Cost honesty: an unknown cost (``None`` micros or ratio) is rendered as
``unknown`` in Markdown and as ``null`` in JSON, never as ``$0.00`` or ``0``.

Stdlib only. Wrong types raise :class:`TypeError`; wrong values raise
:class:`ValueError`.
"""
from __future__ import annotations

import json
import math
from typing import Any

from .run_comparator import ComparisonResult

__all__ = ["render_json_report", "render_markdown_report"]

_MICROS_PER_USD = 1_000_000
_VERDICTS = frozenset({"promote", "hold", "reject"})
_UNKNOWN = "unknown"


def _require_attrs(obj: Any, names: tuple[str, ...], label: str) -> None:
    for name in names:
        if not hasattr(obj, name):
            raise TypeError(f"{label} is missing required attribute {name!r}")


def _count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _micros(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TypeError(f"{name} must be a non-negative int or None, got {value!r}")
    return value


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large, got {value!r}") from exc


def _optional_number(name: str, value: Any) -> float | None:
    if value is None:
        return None
    return _number(name, value)


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {value!r}")
    return value


def _text_tuple(name: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)):
        raise TypeError(f"{name} must be a tuple of strings, got {value!r}")
    return tuple(_text(name, item) for item in value)


def _validate_report(report: Any) -> dict[str, Any]:
    """Check every field the renderers read and return them as plain values."""
    _require_attrs(
        report,
        ("load_result", "schedule", "anomalies", "costs", "gate_passed", "failure_reasons"),
        "report",
    )
    gate_passed = report.gate_passed
    if not isinstance(gate_passed, bool):
        raise TypeError(f"gate_passed must be a bool, got {gate_passed!r}")

    costs = report.costs
    _require_attrs(
        costs,
        (
            "total_jobs",
            "accepted_jobs",
            "failed_jobs",
            "known_cost_jobs",
            "unknown_cost_jobs",
            "paid_micros",
            "failed_micros",
            "all_in_cost_per_accepted_usd",
            "known_only_cost_per_accepted_usd",
        ),
        "costs",
    )
    job_counts = {
        "total_jobs": _count("total_jobs", costs.total_jobs),
        "accepted_jobs": _count("accepted_jobs", costs.accepted_jobs),
        "failed_jobs": _count("failed_jobs", costs.failed_jobs),
        "known_cost_jobs": _count("known_cost_jobs", costs.known_cost_jobs),
        "unknown_cost_jobs": _count("unknown_cost_jobs", costs.unknown_cost_jobs),
    }
    money = {
        "paid_micros": _micros("paid_micros", costs.paid_micros),
        "failed_micros": _micros("failed_micros", costs.failed_micros),
        "all_in_cost_per_accepted_usd": _optional_number(
            "all_in_cost_per_accepted_usd", costs.all_in_cost_per_accepted_usd
        ),
        "known_only_cost_per_accepted_usd": _optional_number(
            "known_only_cost_per_accepted_usd", costs.known_only_cost_per_accepted_usd
        ),
    }

    load_result = report.load_result
    _require_attrs(load_result, ("quarantined",), "load_result")
    if not isinstance(load_result.quarantined, (tuple, list)):
        raise TypeError("load_result.quarantined must be a tuple")
    quarantined: list[dict[str, Any]] = []
    for item in load_result.quarantined:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise TypeError(f"quarantined entries must be (line, reason) pairs, got {item!r}")
        line_no, reason = item
        quarantined.append({"line": _count("line", line_no), "reason": _text("reason", reason)})

    anomalies: list[dict[str, str]] = []
    if not isinstance(report.anomalies, (tuple, list)):
        raise TypeError("anomalies must be a tuple")
    for finding in report.anomalies:
        _require_attrs(finding, ("rule", "severity", "job_id", "miner_id", "detail"), "anomaly")
        anomalies.append(
            {
                "rule": _text("rule", finding.rule),
                "severity": _text("severity", finding.severity),
                "job_id": _text("job_id", finding.job_id),
                "miner_id": _text("miner_id", finding.miner_id),
                "detail": _text("detail", finding.detail),
            }
        )

    return {
        "gate_passed": gate_passed,
        "job_counts": job_counts,
        "money": money,
        "quarantined": quarantined,
        "anomalies": anomalies,
        "failure_reasons": list(_text_tuple("failure_reasons", report.failure_reasons)),
    }


def _validate_comparison(comparison: Any) -> dict[str, Any] | None:
    if comparison is None:
        return None
    if not isinstance(comparison, ComparisonResult):
        raise TypeError(f"comparison must be a ComparisonResult or None, got {comparison!r}")
    verdict = _text("verdict", comparison.verdict)
    if verdict not in _VERDICTS:
        raise ValueError(f"verdict must be one of {sorted(_VERDICTS)}, got {verdict!r}")
    return {
        "baseline_name": _text("baseline_name", comparison.baseline_name),
        "candidate_name": _text("candidate_name", comparison.candidate_name),
        "pass_rate_delta_pp": _number("pass_rate_delta_pp", comparison.pass_rate_delta_pp),
        "speedup_ratio": _optional_number("speedup_ratio", comparison.speedup_ratio),
        "cost_ratio": _optional_number("cost_ratio", comparison.cost_ratio),
        "regression_flags": list(
            _text_tuple("regression_flags", comparison.regression_flags)
        ),
        "verdict": verdict,
    }


def _build(report: Any, comparison: Any) -> tuple[dict[str, Any], dict[str, Any] | None]:
    data = _validate_report(report)
    return data, _validate_comparison(comparison)


def render_json_report(report: Any, comparison: ComparisonResult | None = None) -> str:
    """Render ``report`` (and optional ``comparison``) as canonical JSON."""
    data, comp = _build(report, comparison)
    jobs = data["job_counts"]
    money = data["money"]
    payload = {
        "gate_passed": data["gate_passed"],
        "counts": {
            **jobs,
            "quarantined_lines": len(data["quarantined"]),
        },
        "costs": {
            "paid_micros": money["paid_micros"],
            "failed_micros": money["failed_micros"],
            "all_in_cost_per_accepted_usd": money["all_in_cost_per_accepted_usd"],
            "known_only_cost_per_accepted_usd": money["known_only_cost_per_accepted_usd"],
        },
        "anomalies": data["anomalies"],
        "quarantined": data["quarantined"],
        "failure_reasons": data["failure_reasons"],
        "comparison": comp,
    }
    return json.dumps(payload, sort_keys=True, allow_nan=False)


def _cell(value: str) -> str:
    return " ".join(value.split()).replace("|", "\\|")


def _usd_from_micros(micros: int | None) -> str:
    if micros is None:
        return _UNKNOWN
    whole, frac = divmod(micros, _MICROS_PER_USD)
    return f"${whole}.{frac:06d}"


def _usd_per_job(value: float | None) -> str:
    if value is None:
        return _UNKNOWN
    return f"${value:.6f}"


def _ratio(value: float | None) -> str:
    if value is None:
        return _UNKNOWN
    return f"{value:.4f}"


def render_markdown_report(report: Any, comparison: ComparisonResult | None = None) -> str:
    """Render ``report`` (and optional ``comparison``) as Markdown."""
    data, comp = _build(report, comparison)
    jobs = data["job_counts"]
    money = data["money"]
    lines: list[str] = [
        "# Swarm Eval Report",
        "",
        f"**Status:** {'PASS' if data['gate_passed'] else 'FAIL'}",
        "",
    ]
    if data["failure_reasons"]:
        lines.append("Failure reasons:")
        lines.extend(f"- {_cell(reason)}" for reason in data["failure_reasons"])
    else:
        lines.append("Failure reasons: none")
    lines += [
        "",
        "## Jobs and cost",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total jobs | {jobs['total_jobs']} |",
        f"| Accepted jobs | {jobs['accepted_jobs']} |",
        f"| Failed jobs | {jobs['failed_jobs']} |",
        f"| Known-cost jobs | {jobs['known_cost_jobs']} |",
        f"| Unknown-cost jobs | {jobs['unknown_cost_jobs']} |",
        f"| Quarantined lines | {len(data['quarantined'])} |",
        f"| Paid cost (accepted) | {_usd_from_micros(money['paid_micros'])} |",
        f"| Failed cost | {_usd_from_micros(money['failed_micros'])} |",
        f"| All-in cost per accepted job | {_usd_per_job(money['all_in_cost_per_accepted_usd'])} |",
        f"| Known-only cost per accepted job | {_usd_per_job(money['known_only_cost_per_accepted_usd'])} |",
        "",
        "## Anomalies",
        "",
    ]
    if data["anomalies"]:
        for finding in data["anomalies"]:
            lines.append(
                f"- [{_cell(finding['severity'])}] {_cell(finding['rule'])}: "
                f"job {_cell(finding['job_id'])}, miner {_cell(finding['miner_id'])} "
                f"- {_cell(finding['detail'])}"
            )
    else:
        lines.append("None")

    if comp is not None:
        lines += [
            "",
            "## Comparison",
            "",
            f"Baseline `{_cell(comp['baseline_name'])}` vs candidate "
            f"`{_cell(comp['candidate_name'])}`",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Verdict | {comp['verdict']} |",
            f"| Pass-rate delta (pp) | {comp['pass_rate_delta_pp']:.4f} |",
            f"| Speedup ratio | {_ratio(comp['speedup_ratio'])} |",
            f"| Cost ratio | {_ratio(comp['cost_ratio'])} |",
            f"| Regression flags | {_cell(', '.join(comp['regression_flags']) or 'none')} |",
        ]
    return "\n".join(lines) + "\n"
