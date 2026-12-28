import json
from dataclasses import dataclass
from typing import Any

import pytest

from subnet_replay.swarm_eval.anomaly_rules import AnomalyFinding
from subnet_replay.swarm_eval.cost_ledger import summarize_costs
from subnet_replay.swarm_eval.reporting import render_json_report, render_markdown_report
from subnet_replay.swarm_eval.run_comparator import RunMetrics, compare_runs


@dataclass(frozen=True)
class FakeReport:
    gate_passed: bool
    counts: Any
    costs: Any
    anomalies: Any
    quarantined: Any
    failure_reasons: Any


def _report(*, unknown_cost=False, gate_passed=True):
    events = [
        {"status": "accepted", "cost_known": True, "cost_usd": 0.25},
        {"status": "accepted", "cost_known": not unknown_cost, "cost_usd": None if unknown_cost else 0.5},
        {"status": "failed", "cost_known": True, "cost_usd": 0.1},
    ]
    return FakeReport(
        gate_passed=gate_passed,
        counts={"total_events": 3, "quarantined_lines": 1},
        costs=summarize_costs(events),
        anomalies=(
            AnomalyFinding("stale_lease_ttl", "critical", "job-2", "miner-b", "event e2: lease_ttl_s=30 below 120"),
            AnomalyFinding("latency_spike", "medium", "job-1", "miner-a", "event e1: duration_s=400 exceeds 300"),
        ),
        quarantined=((4, "invalid JSON: Expecting value"),),
        failure_reasons={"timeout": 1},
    )


def _comparison(candidate_cost=1.0):
    baseline = RunMetrics("baseline", 10, 8, 100.0, 2.0)
    candidate = RunMetrics("candidate", 10, 9, 80.0, candidate_cost, 0 if candidate_cost is not None else 1)
    return compare_runs(baseline, candidate)


def test_json_report_contains_all_fields_without_comparison():
    data = json.loads(render_json_report(_report()))
    assert sorted(data) == sorted(
        ["gate_passed", "counts", "costs", "anomalies", "quarantined", "failure_reasons"]
    )
    assert data["gate_passed"] is True
    assert data["counts"] == {"total_events": 3, "quarantined_lines": 1}
    assert data["costs"]["paid_micros"] == 750_000
    assert data["costs"]["failed_micros"] == 100_000
    assert data["anomalies"][0] == {
        "rule": "stale_lease_ttl",
        "severity": "critical",
        "job_id": "job-2",
        "miner_id": "miner-b",
        "detail": "event e2: lease_ttl_s=30 below 120",
    }
    assert data["quarantined"] == [[4, "invalid JSON: Expecting value"]]
    assert data["failure_reasons"] == {"timeout": 1}


def test_json_report_is_canonical_and_deterministic():
    text = render_json_report(_report(), _comparison())
    data = json.loads(text)
    assert text == json.dumps(data, sort_keys=True, indent=2) + "\n"
    assert text == render_json_report(_report(), _comparison())


def test_json_report_keeps_unknown_cost_as_null():
    data = json.loads(render_json_report(_report(unknown_cost=True)))
    assert data["costs"]["paid_micros"] is None
    assert data["costs"]["all_in_cost_per_accepted_usd"] is None
    assert data["costs"]["unknown_cost_jobs"] == 1


def test_json_report_includes_comparison_when_given():
    data = json.loads(render_json_report(_report(), _comparison()))
    assert data["comparison"]["verdict"] == "promote"
    assert data["comparison"]["regression_flags"] == []
    assert data["comparison"]["baseline_name"] == "baseline"
    assert data["comparison"]["speedup_ratio"] == pytest.approx(1.25)


def test_json_report_accepts_mapping_report():
    report = {
        "gate_passed": False,
        "counts": {"total": 0},
        "costs": {"paid_micros": None},
        "anomalies": [],
        "quarantined": [],
        "failure_reasons": ["gate: no accepted jobs"],
    }
    data = json.loads(render_json_report(report))
    assert data["gate_passed"] is False
    assert data["failure_reasons"] == ["gate: no accepted jobs"]


def test_markdown_report_shows_status_costs_and_anomalies():
    md = render_markdown_report(_report())
    assert "**Status:** PASSED" in md
    assert "| total_events | 3 |" in md
    assert "| paid_micros | $0.7500 |" in md
    assert "| failed_micros | $0.1000 |" in md
    assert "| all_in_cost_per_accepted_usd | $0.4250 |" in md
    assert "- **critical** `stale_lease_ttl` (job_id `job-2`, miner_id `miner-b`)" in md
    assert "- **medium** `latency_spike`" in md
    assert "- line 4: invalid JSON: Expecting value" in md
    assert "- timeout: 1" in md
    assert "## Comparison" not in md


def test_markdown_report_renders_unknown_cost_explicitly():
    md = render_markdown_report(_report(unknown_cost=True))
    assert "| paid_micros | unknown |" in md
    assert "| all_in_cost_per_accepted_usd | unknown |" in md
    assert "| failed_micros | $0.1000 |" in md
    assert "$0.00 " not in md and "$0.0000" not in md


def test_markdown_report_keeps_known_zero_cost():
    report = FakeReport(True, {}, {"paid_micros": 0}, (), (), ())
    md = render_markdown_report(report)
    assert "| paid_micros | $0.0000 |" in md


def test_markdown_report_failed_gate_and_empty_sections():
    report = FakeReport(False, {"total": 0}, {}, (), (), ())
    md = render_markdown_report(report)
    assert "**Status:** FAILED" in md
    assert md.count("None.") == 3


def test_markdown_report_comparison_block():
    md = render_markdown_report(_report(), _comparison())
    assert "## Comparison" in md
    assert "**Verdict:** PROMOTE" in md
    assert "| Pass rate delta | +10.00 pp |" in md
    assert "| Speedup | 1.25x |" in md
    assert "| Cost ratio | 0.44x |" in md
    assert "| Regression flags | none |" in md


def test_markdown_report_comparison_with_unknown_cost_ratio():
    md = render_markdown_report(_report(), _comparison(candidate_cost=None))
    assert "**Verdict:** HOLD" in md
    assert "| Cost ratio | N/A |" in md
    assert "| Regression flags | incomplete_cost_coverage |" in md


def test_markdown_escapes_table_pipes():
    report = FakeReport(True, {"a|b": 1}, {}, (), (), ())
    assert "| a\\|b | 1 |" in render_markdown_report(report)


def test_missing_report_field_is_rejected():
    with pytest.raises(ValueError, match="gate_passed"):
        render_json_report({"counts": {}})
    with pytest.raises(ValueError, match="costs"):
        render_markdown_report({"gate_passed": True, "counts": {}})


def test_invalid_report_values_are_rejected():
    with pytest.raises(TypeError, match="gate_passed"):
        render_json_report(FakeReport("yes", {}, {}, (), (), ()))
    with pytest.raises(TypeError, match="anomalies"):
        render_json_report(FakeReport(True, {}, {}, "oops", (), ()))
    with pytest.raises(TypeError, match="cannot serialize"):
        render_json_report(FakeReport(True, {"x": object()}, {}, (), (), ()))
    with pytest.raises(TypeError, match="costs"):
        render_markdown_report(FakeReport(True, {}, [1], (), (), ()))
