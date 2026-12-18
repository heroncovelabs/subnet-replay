"""One-call replay suite combining diff, SLO, cost, CI gate and report rendering.

Stdlib only. Each record is a mapping that carries every field the combined
checks need: ``trace_id`` and ``span_id`` (span diff), ``request_digest`` (CI
gate), ``status_code`` and ``latency_ms`` (SLO and gate), ``netuid`` or
``subnet_uid`` and ``cost_usd`` (cost ledger), and optionally ``output``.

The optional ``policy`` is a mapping whose keys tune the underlying checks;
any key left out keeps that check's own default:

``latency_regression_pct``
    Passed to :func:`~subnet_replay.diff.diff_trace_runs`.
``target_success_rate``, ``p95_limit_ms``
    Passed to :func:`~subnet_replay.slo.evaluate_slo_budget` for the
    candidate run.
``max_error_delta``, ``max_p95_ratio``, ``require_zero_mismatches``
    Passed to :func:`~subnet_replay.regression_gate.evaluate_ci_replay_gate`.
``timeline_title``
    Title of the candidate timeline from
    :func:`~subnet_replay.html_timeline.render_trace_timeline_html`.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from .cost_ledger import summarize_trace_costs
from .diff import diff_trace_runs
from .html_timeline import render_trace_timeline_html
from .regression_gate import EXIT_FAIL, EXIT_PASS, evaluate_ci_replay_gate
from .report_md import render_replay_report_markdown
from .slo import evaluate_slo_budget

__all__ = ["POLICY_KEYS", "run_replay_suite"]

_DIFF_KEYS = ("latency_regression_pct",)
_SLO_KEYS = ("target_success_rate", "p95_limit_ms")
_GATE_KEYS = ("max_error_delta", "max_p95_ratio", "require_zero_mismatches")
_TIMELINE_KEYS = ("timeline_title",)

POLICY_KEYS = frozenset(_DIFF_KEYS + _SLO_KEYS + _GATE_KEYS + _TIMELINE_KEYS)


def run_replay_suite(
    baseline_records: Iterable[Mapping[str, Any]],
    candidate_records: Iterable[Mapping[str, Any]],
    *,
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run every replay check on a baseline and a candidate run.

    Returns ``{"passed", "verdict", "exit_code", "diff", "slo", "costs",
    "gate", "report_markdown", "timeline_html"}``. ``slo`` evaluates the
    candidate run; ``costs`` holds the ``baseline`` and ``candidate`` cost
    summaries. The suite passes only when the diff is clean, the SLO passes
    and the CI gate passes. Raises :class:`TypeError` or :class:`ValueError`
    for an invalid policy or records rejected by any underlying check.
    """
    policy = _validate_policy(policy)
    baseline = _materialize(baseline_records, "baseline")
    candidate = _materialize(candidate_records, "candidate")

    diff = diff_trace_runs(baseline, candidate, **_pick(policy, _DIFF_KEYS))
    slo = evaluate_slo_budget(candidate, **_pick(policy, _SLO_KEYS))
    costs = {"baseline": summarize_trace_costs(baseline), "candidate": summarize_trace_costs(candidate)}
    gate = evaluate_ci_replay_gate(baseline, candidate, **_pick(policy, _GATE_KEYS))
    title = policy.get("timeline_title")
    timeline_kwargs = {} if title is None else {"title": title}

    passed = bool(diff["ok"]) and slo["status"] == "pass" and bool(gate["passed"])
    return {
        "passed": passed,
        "verdict": "pass" if passed else "fail",
        "exit_code": EXIT_PASS if passed else EXIT_FAIL,
        "diff": diff,
        "slo": slo,
        "costs": costs,
        "gate": gate,
        "report_markdown": render_replay_report_markdown(diff, slo),
        "timeline_html": render_trace_timeline_html(candidate, **timeline_kwargs),
    }


def _validate_policy(policy: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if policy is None:
        return {}
    if not isinstance(policy, Mapping):
        raise TypeError(f"policy must be a mapping, got {type(policy).__name__}")
    unknown = sorted(str(key) for key in policy if key not in POLICY_KEYS)
    if unknown:
        raise ValueError(f"unknown policy keys: {', '.join(unknown)}")
    return policy


def _materialize(records: Iterable[Mapping[str, Any]], label: str) -> list[Mapping[str, Any]]:
    # Each check iterates the records, so a one-shot iterator must be copied first.
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise TypeError(f"{label} records must be an iterable of mappings")
    return list(records)


def _pick(policy: Mapping[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {key: policy[key] for key in keys if key in policy}
