import dataclasses
import json

import pytest

from subnet_replay.swarm_eval.anomaly_rules import detect_anomalies
from subnet_replay.swarm_eval.clock_engine import ReplaySchedule
from subnet_replay.swarm_eval.cost_ledger import summarize_costs
from subnet_replay.swarm_eval.pipeline import PipelineConfig, PipelineReport, run_swarm_eval
from subnet_replay.swarm_eval.trace_loader import LoadResult


def _row(event_id, timestamp_s, *, status="accepted", miner_id="m1", job_id=None, **extra):
    row = {
        "event_id": event_id,
        "job_id": job_id or f"job-{event_id}",
        "miner_id": miner_id,
        "phase": "solve",
        "timestamp_s": timestamp_s,
        "duration_s": 10.0,
        "status": status,
        "cost_usd": 0.25,
    }
    row.update(extra)
    return row


def _jsonl(*rows):
    return "\n".join(row if isinstance(row, str) else json.dumps(row) for row in rows)


def test_config_defaults_and_frozen():
    config = PipelineConfig()
    assert config == PipelineConfig(
        allowed_lateness_s=0.0,
        latency_spike_s=300.0,
        min_lease_ttl_s=120.0,
        no_delivery_streak_threshold=3,
        strict=False,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.strict = True


def test_empty_input_passes_in_both_modes():
    for config in (None, PipelineConfig(strict=True)):
        report = run_swarm_eval("", config)
        assert report.load_result == LoadResult(events=(), quarantined=())
        assert report.schedule == ReplaySchedule(ordered_ids=(), watermark_s=0.0, late_event_ids=(), max_skew_s=0.0)
        assert report.anomalies == ()
        assert report.costs.total_jobs == 0
        assert report.costs.paid_micros == 0
        assert report.gate_passed is True
        assert report.failure_reasons == ()


def test_blank_lines_only_is_empty():
    report = run_swarm_eval("\n  \n\t\n", PipelineConfig(strict=True))
    assert report.load_result.events == ()
    assert report.gate_passed is True


def test_clean_trace_passes_and_reports_costs():
    text = _jsonl(
        _row("a", 1.0),
        _row("b", 2.0, status="failed", cost_usd=0.5),
        _row("c", 3.0, cost_usd=0.75),
    )
    report = run_swarm_eval(text, PipelineConfig(strict=True))
    assert isinstance(report, PipelineReport)
    assert report.schedule.ordered_ids == ("a", "b", "c")
    assert report.anomalies == ()
    assert report.costs.total_jobs == 3
    assert report.costs.accepted_jobs == 2
    assert report.costs.paid_micros == 1_000_000
    assert report.costs.failed_micros == 500_000
    assert report.gate_passed is True
    assert report.failure_reasons == ()


def test_critical_anomaly_fails_default_gate():
    text = _jsonl(_row("a", 1.0, lease_ttl_s=30.0), _row("b", 2.0))
    report = run_swarm_eval(text)
    assert [finding.rule for finding in report.anomalies] == ["stale_lease_ttl"]
    assert report.gate_passed is False
    assert report.failure_reasons == ("critical_anomalies=1",)


def test_non_critical_issues_pass_default_but_fail_strict():
    text = _jsonl(
        _row("a", 5.0, duration_s=900.0),  # latency_spike (medium)
        "{not json",  # quarantined line 2
        _row("b", 1.0),  # late: arrives behind watermark 5.0
    )
    default = run_swarm_eval(text)
    assert default.load_result.quarantined[0][0] == 2
    assert default.schedule.late_event_ids == ("b",)
    assert [finding.severity for finding in default.anomalies] == ["medium"]
    assert default.gate_passed is True
    assert default.failure_reasons == ()

    strict = run_swarm_eval(text, PipelineConfig(strict=True))
    assert strict.gate_passed is False
    assert strict.failure_reasons == ("quarantined_lines=1", "late_events=1", "anomalies=1")


def test_strict_reasons_include_critical_first():
    text = _jsonl(_row("a", 1.0, lease_ttl_s=10.0), _row("b", 2.0, duration_s=1000.0))
    report = run_swarm_eval(text, PipelineConfig(strict=True))
    assert report.gate_passed is False
    assert report.failure_reasons == ("critical_anomalies=1", "anomalies=2")


@pytest.mark.parametrize("check", ["quarantined", "late", "anomaly"])
def test_each_strict_check_alone_fails_gate(check):
    rows = [_row("a", 2.0), _row("b", 3.0)]
    expected = {
        "quarantined": "quarantined_lines=1",
        "late": "late_events=1",
        "anomaly": "anomalies=1",
    }[check]
    if check == "quarantined":
        rows.append('{"event_id": "x"}')
    elif check == "late":
        rows.append(_row("c", 1.0))
    else:
        rows.append(_row("c", 4.0, duration_s=301.0))
    text = _jsonl(*rows)
    assert run_swarm_eval(text).gate_passed is True
    strict = run_swarm_eval(text, PipelineConfig(strict=True))
    assert strict.gate_passed is False
    assert strict.failure_reasons == (expected,)


def test_allowed_lateness_is_forwarded():
    text = _jsonl(_row("a", 5.0), _row("b", 4.0))
    assert run_swarm_eval(text, PipelineConfig(strict=True)).failure_reasons == ("late_events=1",)
    lenient = run_swarm_eval(text, PipelineConfig(strict=True, allowed_lateness_s=1.0))
    assert lenient.schedule.late_event_ids == ()
    assert lenient.gate_passed is True


def test_anomaly_thresholds_are_forwarded():
    text = _jsonl(_row("a", 1.0, duration_s=50.0, lease_ttl_s=130.0))
    assert run_swarm_eval(text).anomalies == ()
    report = run_swarm_eval(text, PipelineConfig(latency_spike_s=40.0, min_lease_ttl_s=140.0))
    assert sorted(finding.rule for finding in report.anomalies) == ["latency_spike", "stale_lease_ttl"]
    assert report.failure_reasons == ("critical_anomalies=1",)


def test_anomalies_see_canonical_order_not_arrival_order():
    # Arrival order: nd@1, nd@3, accepted@2 -> a streak of two in arrival order,
    # but canonically the accepted event at t=2 breaks the streak.
    rows = [
        _row("e1", 1.0, status="no_delivery"),
        _row("e3", 3.0, status="no_delivery"),
        _row("e2", 2.0),
    ]
    report = run_swarm_eval(_jsonl(*rows), PipelineConfig(no_delivery_streak_threshold=2))
    assert report.schedule.ordered_ids == ("e1", "e2", "e3")
    assert report.anomalies == ()
    arrival = detect_anomalies(report.load_result.events, no_delivery_streak_threshold=2)
    assert [finding.rule for finding in arrival] == ["no_delivery_streak"]


def test_no_delivery_streak_in_canonical_order_is_detected():
    rows = [_row(f"e{i}", float(i), status="no_delivery") for i in (3, 1, 2)]
    report = run_swarm_eval(_jsonl(*rows), PipelineConfig(allowed_lateness_s=5.0))
    assert [finding.rule for finding in report.anomalies] == ["no_delivery_streak"]
    assert report.anomalies[0].detail == "3 consecutive no_delivery events (events e1..e3)"
    assert report.gate_passed is True


def test_ties_order_by_event_id():
    text = _jsonl(_row("b", 1.0), _row("a", 1.0), _row("c", 0.5))
    report = run_swarm_eval(text, PipelineConfig(allowed_lateness_s=1.0))
    assert report.schedule.ordered_ids == ("c", "a", "b")


def test_costs_ignore_non_billable_statuses_and_stay_honest():
    text = _jsonl(
        _row("a", 1.0, cost_usd=0.1),
        _row("b", 2.0, status="no_delivery"),
        _row("c", 3.0, status="failed", cost_known=False),
    )
    report = run_swarm_eval(text)
    assert report.costs.total_jobs == 2
    assert report.costs.unknown_cost_jobs == 1
    assert report.costs.paid_micros == 100_000
    assert report.costs.failed_micros is None
    assert report.costs.all_in_cost_per_accepted_usd is None
    billable = [event for event in report.load_result.events if event.status != "no_delivery"]
    assert report.costs == summarize_costs(billable)


def test_all_lines_quarantined():
    text = _jsonl("[]", "nope", '{"event_id": 1}')
    default = run_swarm_eval(text)
    assert default.load_result.events == ()
    assert [line_no for line_no, _ in default.load_result.quarantined] == [1, 2, 3]
    assert default.gate_passed is True
    strict = run_swarm_eval(text, PipelineConfig(strict=True))
    assert strict.failure_reasons == ("quarantined_lines=3",)


def test_report_is_deterministic():
    text = _jsonl(
        _row("z", 9.0, lease_ttl_s=1.0),
        _row("y", 2.0, duration_s=999.0),
        "garbage",
        _row("x", 2.0, status="no_delivery"),
    )
    config = PipelineConfig(strict=True)
    assert run_swarm_eval(text, config) == run_swarm_eval(text, config)


def test_invalid_config_propagates_errors():
    with pytest.raises(ValueError):
        run_swarm_eval("", PipelineConfig(allowed_lateness_s=-1.0))
    with pytest.raises(ValueError):
        run_swarm_eval("", PipelineConfig(no_delivery_streak_threshold=0))
