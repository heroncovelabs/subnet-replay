import dataclasses
import json
from decimal import Decimal

import pytest

from subnet_replay.swarm_eval.anomaly_rules import AnomalyFinding
from subnet_replay.swarm_eval.clock_engine import ReplaySchedule
from subnet_replay.swarm_eval.cost_ledger import CostSummary
from subnet_replay.swarm_eval.pipeline import PipelineConfig, run_swarm_eval
from subnet_replay.swarm_eval.reporting import (
    render_json_report,
    render_markdown_report,
)
from subnet_replay.swarm_eval.run_comparator import ComparisonResult, RunMetrics, compare_runs
from subnet_replay.swarm_eval.trace_loader import LoadResult


def row(event_id, *, job="j1", miner="m1", ts=0.0, dur=10.0, status="accepted",
        cost=0.1, known=True, lease=None):
    return {
        "event_id": event_id,
        "job_id": job,
        "miner_id": miner,
        "phase": "deliver",
        "timestamp_s": ts,
        "duration_s": dur,
        "status": status,
        "cost_usd": cost,
        "cost_known": known,
        "lease_ttl_s": lease,
    }


def text(*rows):
    return "\n".join(json.dumps(r) for r in rows)


def make_costs(**overrides):
    base = dict(
        total_jobs=2,
        accepted_jobs=1,
        failed_jobs=1,
        known_cost_jobs=2,
        unknown_cost_jobs=0,
        paid_micros=100_000,
        failed_micros=50_000,
        all_in_cost_per_accepted_usd=0.15,
        known_only_cost_per_accepted_usd=0.15,
    )
    base.update(overrides)
    return CostSummary(**base)


def make_report(*, costs=None, anomalies=(), quarantined=(), gate_passed=True,
                failure_reasons=()):
    return _FakeReport(
        load_result=LoadResult(events=(), quarantined=tuple(quarantined)),
        schedule=ReplaySchedule(ordered_ids=(), watermark_s=0.0, late_event_ids=(),
                                max_skew_s=0.0),
        anomalies=tuple(anomalies),
        costs=costs if costs is not None else make_costs(),
        gate_passed=gate_passed,
        failure_reasons=tuple(failure_reasons),
    )


@dataclasses.dataclass(frozen=True)
class _FakeReport:
    load_result: object
    schedule: object
    anomalies: tuple
    costs: object
    gate_passed: object
    failure_reasons: object


def make_comparison(**overrides):
    base = dict(
        baseline_name="base",
        candidate_name="cand",
        pass_rate_delta_pp=-5.0,
        speedup_ratio=1.5,
        cost_ratio=2.0,
        regression_flags=("pass_rate_regression", "slower_wall_clock"),
        verdict="reject",
    )
    base.update(overrides)
    return ComparisonResult(**base)


def finding(rule="latency_spike", severity="medium", job="j1", miner="m1", detail="slow"):
    return AnomalyFinding(rule=rule, severity=severity, job_id=job, miner_id=miner, detail=detail)


# --- real pipeline integration ---

def test_json_accepts_real_pipeline_report_without_counts_attribute():
    report = run_swarm_eval(text(row("e1"), row("e2", status="failed", cost=0.2)))
    assert not hasattr(report, "counts")
    payload = json.loads(render_json_report(report))
    assert payload["counts"]["total_jobs"] == 2
    assert payload["counts"]["accepted_jobs"] == 1
    assert payload["counts"]["failed_jobs"] == 1
    assert payload["counts"]["quarantined_lines"] == 0
    assert payload["gate_passed"] is True
    assert payload["costs"]["paid_micros"] == 100_000
    assert payload["costs"]["failed_micros"] == 200_000


def test_markdown_accepts_real_pipeline_report():
    report = run_swarm_eval(text(row("e1", status="no_delivery", cost=0.0)))
    md = render_markdown_report(report)
    assert "| Total jobs | 1 |" in md
    assert "| Failed jobs | 1 |" in md


def test_real_pipeline_quarantine_and_critical_anomaly_are_rendered():
    jsonl = text(row("e1", lease=1.0)) + "\nnot json\n"
    report = run_swarm_eval(jsonl, PipelineConfig(strict=True))
    payload = json.loads(render_json_report(report))
    assert payload["gate_passed"] is False
    assert payload["counts"]["quarantined_lines"] == 1
    assert payload["quarantined"][0]["line"] == 2
    assert payload["quarantined"][0]["reason"]
    assert any(a["rule"] == "stale_lease_ttl" for a in payload["anomalies"])
    assert payload["failure_reasons"] == list(report.failure_reasons)
    md = render_markdown_report(report)
    assert "**Status:** FAIL" in md
    assert "stale_lease_ttl" in md
    assert "| Quarantined lines | 1 |" in md


def test_empty_report_renders_both_formats():
    report = run_swarm_eval("")
    payload = json.loads(render_json_report(report))
    assert payload["counts"]["total_jobs"] == 0
    assert payload["costs"]["all_in_cost_per_accepted_usd"] is None
    assert payload["anomalies"] == []
    md = render_markdown_report(report)
    assert "Failure reasons: none" in md
    assert "None" in md


# --- JSON determinism and shape ---

def test_json_uses_sorted_keys():
    out = render_json_report(make_report())
    payload = json.loads(out)
    assert out == json.dumps(payload, sort_keys=True, allow_nan=False)
    assert list(payload) == sorted(payload)


def test_json_is_deterministic_across_calls():
    report = make_report(anomalies=[finding(), finding(job="j0")])
    assert render_json_report(report) == render_json_report(report)


def test_json_required_top_level_fields_present():
    payload = json.loads(render_json_report(make_report()))
    for key in ("gate_passed", "counts", "costs", "anomalies", "quarantined",
                "failure_reasons", "comparison"):
        assert key in payload


def test_json_counts_come_from_costs_and_quarantine():
    report = make_report(
        costs=make_costs(total_jobs=5, accepted_jobs=3, failed_jobs=2,
                         known_cost_jobs=4, unknown_cost_jobs=1),
        quarantined=[(7, "bad json"), (9, "missing field")],
    )
    counts = json.loads(render_json_report(report))["counts"]
    assert counts == {
        "total_jobs": 5,
        "accepted_jobs": 3,
        "failed_jobs": 2,
        "known_cost_jobs": 4,
        "unknown_cost_jobs": 1,
        "quarantined_lines": 2,
    }


def test_json_unknown_paid_cost_is_null_not_zero():
    report = make_report(costs=make_costs(paid_micros=None, all_in_cost_per_accepted_usd=None,
                                          known_only_cost_per_accepted_usd=None,
                                          unknown_cost_jobs=1, known_cost_jobs=1))
    costs = json.loads(render_json_report(report))["costs"]
    assert costs["paid_micros"] is None
    assert costs["all_in_cost_per_accepted_usd"] is None
    assert costs["known_only_cost_per_accepted_usd"] is None
    assert costs["failed_micros"] == 50_000


def test_json_unknown_failed_cost_is_null():
    report = make_report(costs=make_costs(failed_micros=None))
    assert json.loads(render_json_report(report))["costs"]["failed_micros"] is None


def test_json_preserves_legitimate_zero_cost():
    report = make_report(costs=make_costs(paid_micros=0, failed_micros=0,
                                          all_in_cost_per_accepted_usd=0.0,
                                          known_only_cost_per_accepted_usd=0.0))
    costs = json.loads(render_json_report(report))["costs"]
    assert costs["paid_micros"] == 0
    assert costs["failed_micros"] == 0
    assert costs["all_in_cost_per_accepted_usd"] == 0.0


def test_json_anomalies_and_failure_reasons_serialized():
    report = make_report(anomalies=[finding()], gate_passed=False,
                         failure_reasons=["critical_anomalies=1"])
    payload = json.loads(render_json_report(report))
    assert payload["gate_passed"] is False
    assert payload["anomalies"] == [{
        "rule": "latency_spike", "severity": "medium", "job_id": "j1",
        "miner_id": "m1", "detail": "slow",
    }]
    assert payload["failure_reasons"] == ["critical_anomalies=1"]


# --- comparison handling ---

def test_json_comparison_none_is_null():
    assert json.loads(render_json_report(make_report()))["comparison"] is None


def test_json_comparison_block_serialized():
    payload = json.loads(render_json_report(make_report(), make_comparison()))
    assert payload["comparison"] == {
        "baseline_name": "base",
        "candidate_name": "cand",
        "pass_rate_delta_pp": -5.0,
        "speedup_ratio": 1.5,
        "cost_ratio": 2.0,
        "regression_flags": ["pass_rate_regression", "slower_wall_clock"],
        "verdict": "reject",
    }


def test_json_comparison_unknown_ratios_are_null():
    cmp = make_comparison(cost_ratio=None, speedup_ratio=None, verdict="hold",
                          regression_flags=("incomplete_cost_coverage",))
    comp = json.loads(render_json_report(make_report(), cmp))["comparison"]
    assert comp["cost_ratio"] is None
    assert comp["speedup_ratio"] is None
    assert comp["verdict"] == "hold"


def test_markdown_without_comparison_has_no_comparison_section():
    assert "## Comparison" not in render_markdown_report(make_report())


def test_markdown_comparison_block_rendered():
    md = render_markdown_report(make_report(), make_comparison())
    assert "## Comparison" in md
    assert "`base`" in md and "`cand`" in md
    assert "| Verdict | reject |" in md
    assert "| Pass-rate delta (pp) | -5.0000 |" in md
    assert "| Cost ratio | 2.0000 |" in md
    assert "pass_rate_regression, slower_wall_clock" in md


def test_markdown_comparison_unknown_cost_ratio_is_unknown():
    cmp = make_comparison(cost_ratio=None, verdict="hold",
                          regression_flags=("incomplete_cost_coverage",))
    md = render_markdown_report(make_report(), cmp)
    assert "| Cost ratio | unknown |" in md
    assert "$0.00" not in md.split("## Comparison")[1]


def test_comparison_from_compare_runs_roundtrip():
    cmp = compare_runs(
        RunMetrics("base", 10, 9, 100.0, 1.0),
        RunMetrics("cand", 10, 10, 80.0, 1.2),
    )
    payload = json.loads(render_json_report(make_report(), cmp))
    assert payload["comparison"]["verdict"] == cmp.verdict
    assert payload["comparison"]["regression_flags"] == list(cmp.regression_flags)


# --- Markdown cost honesty ---

def test_markdown_unknown_costs_rendered_as_unknown():
    report = make_report(costs=make_costs(paid_micros=None, failed_micros=None,
                                          all_in_cost_per_accepted_usd=None,
                                          known_only_cost_per_accepted_usd=None,
                                          known_cost_jobs=0, unknown_cost_jobs=2))
    md = render_markdown_report(report)
    assert "| Paid cost (accepted) | unknown |" in md
    assert "| Failed cost | unknown |" in md
    assert "| All-in cost per accepted job | unknown |" in md
    assert "| Known-only cost per accepted job | unknown |" in md
    assert "$0.00" not in md


def test_markdown_known_costs_formatted_from_micros():
    md = render_markdown_report(make_report(costs=make_costs(paid_micros=1_234_567,
                                                             failed_micros=5)))
    assert "| Paid cost (accepted) | $1.234567 |" in md
    assert "| Failed cost | $0.000005 |" in md
    assert "| All-in cost per accepted job | $0.150000 |" in md


def test_markdown_legitimate_zero_cost_shown_as_dollars():
    md = render_markdown_report(make_report(costs=make_costs(paid_micros=0, failed_micros=0,
                                                             all_in_cost_per_accepted_usd=0.0,
                                                             known_only_cost_per_accepted_usd=0.0)))
    assert "| Paid cost (accepted) | $0.000000 |" in md
    assert "| Failed cost | $0.000000 |" in md


def test_markdown_partial_unknown_paid_only():
    md = render_markdown_report(make_report(costs=make_costs(paid_micros=None)))
    assert "| Paid cost (accepted) | unknown |" in md
    assert "| Failed cost | $0.050000 |" in md


# --- Markdown status and anomalies ---

def test_markdown_status_pass_and_fail():
    assert "**Status:** PASS" in render_markdown_report(make_report(gate_passed=True))
    assert "**Status:** FAIL" in render_markdown_report(make_report(gate_passed=False))


def test_markdown_lists_failure_reasons():
    md = render_markdown_report(make_report(gate_passed=False,
                                            failure_reasons=("late_events=2",)))
    assert "- late_events=2" in md


def test_markdown_lists_anomalies():
    md = render_markdown_report(make_report(anomalies=[finding(rule="no_delivery_streak",
                                                               severity="high")]))
    assert "- [high] no_delivery_streak: job j1, miner m1 - slow" in md


def test_markdown_escapes_pipes_in_table_cells():
    cmp = make_comparison(baseline_name="a|b", candidate_name="c\nd")
    md = render_markdown_report(make_report(), cmp)
    assert "a\\|b" in md
    assert "c d" in md


# --- input validation ---

def test_rejects_report_missing_attribute():
    with pytest.raises(TypeError):
        render_json_report(object())
    with pytest.raises(TypeError):
        render_markdown_report(object())


def test_rejects_non_bool_gate_passed():
    with pytest.raises(TypeError):
        render_json_report(make_report(gate_passed=1))
    with pytest.raises(TypeError):
        render_markdown_report(make_report(gate_passed="yes"))


def test_rejects_non_int_count():
    with pytest.raises(TypeError):
        render_json_report(make_report(costs=make_costs(total_jobs=2.0)))


def test_rejects_bool_count():
    with pytest.raises(TypeError):
        render_markdown_report(make_report(costs=make_costs(accepted_jobs=True)))


def test_rejects_negative_count():
    with pytest.raises(TypeError):
        render_json_report(make_report(costs=make_costs(failed_jobs=-1)))


def test_rejects_non_int_micros():
    with pytest.raises(TypeError):
        render_json_report(make_report(costs=make_costs(paid_micros=1.5)))


def test_rejects_non_finite_ratio():
    with pytest.raises(ValueError):
        render_json_report(make_report(costs=make_costs(all_in_cost_per_accepted_usd=float("nan"))))


def test_rejects_too_large_int_ratio_with_value_error():
    with pytest.raises(ValueError):
        render_markdown_report(make_report(costs=make_costs(known_only_cost_per_accepted_usd=10 ** 400)))


def test_rejects_non_string_failure_reason_list_item():
    with pytest.raises(TypeError):
        render_json_report(make_report(failure_reasons=[["nested"]]))


def test_rejects_non_tuple_failure_reasons():
    report = make_report()
    raw = _FakeReport(report.load_result, report.schedule, report.anomalies,
                      report.costs, True, "late_events=1")
    with pytest.raises(TypeError):
        render_json_report(raw)


def test_rejects_anomaly_with_non_string_field():
    bad = AnomalyFinding(rule="latency_spike", severity="medium", job_id=["j1"],
                         miner_id="m1", detail="slow")
    with pytest.raises(TypeError):
        render_json_report(make_report(anomalies=[bad]))


def test_rejects_malformed_quarantine_entry():
    with pytest.raises(TypeError):
        render_json_report(make_report(quarantined=[(1,)]))


def test_rejects_comparison_of_wrong_type():
    with pytest.raises(TypeError):
        render_json_report(make_report(), comparison={"verdict": "promote"})
    with pytest.raises(TypeError):
        render_markdown_report(make_report(), comparison="promote")


def test_rejects_unknown_verdict():
    cmp = make_comparison(verdict="maybe")
    with pytest.raises(ValueError):
        render_json_report(make_report(), cmp)


def test_rejects_non_finite_pass_rate_delta():
    cmp = make_comparison(pass_rate_delta_pp=float("inf"))
    with pytest.raises(ValueError):
        render_markdown_report(make_report(), cmp)


def test_comparison_is_not_inspected_when_none():
    # None means "not given"; it must not be treated as a wrong value.
    assert json.loads(render_json_report(make_report(), None))["comparison"] is None
