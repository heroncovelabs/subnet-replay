import dataclasses
import json

import pytest

from subnet_replay.swarm_eval.anomaly_rules import AnomalyFinding
from subnet_replay.swarm_eval.clock_engine import ReplaySchedule
from subnet_replay.swarm_eval.cost_ledger import CostSummary
from subnet_replay.swarm_eval.pipeline import (
    PipelineConfig,
    PipelineReport,
    run_swarm_eval,
)
from subnet_replay.swarm_eval.trace_loader import LoadResult


def row(
    event_id,
    *,
    job="j1",
    miner="m1",
    ts=0.0,
    dur=10.0,
    status="accepted",
    cost=0.1,
    known=True,
    lease=None,
):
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


# --- dataclasses ---

def test_config_defaults():
    cfg = PipelineConfig()
    assert cfg == PipelineConfig(0.0, 300.0, 120.0, 3, False)
    assert cfg.strict is False


def test_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        PipelineConfig().strict = True


def test_report_is_frozen_and_has_no_counts_attribute():
    report = run_swarm_eval("")
    assert isinstance(report, PipelineReport)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.gate_passed = False
    assert not hasattr(report, "counts")


# --- empty input ---

def test_empty_text_gives_empty_report():
    report = run_swarm_eval("")
    assert isinstance(report.load_result, LoadResult)
    assert report.load_result.events == ()
    assert report.load_result.quarantined == ()
    assert isinstance(report.schedule, ReplaySchedule)
    assert report.schedule.ordered_ids == ()
    assert report.schedule.watermark_s == 0.0
    assert report.schedule.late_event_ids == ()
    assert report.schedule.max_skew_s == 0.0
    assert report.anomalies == ()
    assert isinstance(report.costs, CostSummary)
    assert report.costs.total_jobs == 0
    assert report.costs.paid_micros == 0
    assert report.costs.all_in_cost_per_accepted_usd is None
    assert report.gate_passed is True
    assert report.failure_reasons == ()


def test_blank_lines_only_is_empty():
    report = run_swarm_eval("\n   \n\n")
    assert report.load_result.events == ()
    assert report.gate_passed is True


def test_empty_text_strict_passes():
    report = run_swarm_eval("", PipelineConfig(strict=True))
    assert report.gate_passed is True
    assert report.failure_reasons == ()


# --- clean run and costs ---

def test_clean_run_default_gate_passes():
    report = run_swarm_eval(
        text(row("e1", ts=1.0, cost=0.5), row("e2", job="j2", ts=2.0, cost=0.25))
    )
    assert report.anomalies == ()
    assert report.gate_passed is True
    assert report.failure_reasons == ()


def test_costs_in_exact_micros_and_rates():
    report = run_swarm_eval(
        text(
            row("e1", ts=1.0, status="accepted", cost=0.5),
            row("e2", job="j2", ts=2.0, status="no_delivery", cost=0.25),
        )
    )
    costs = report.costs
    assert costs.total_jobs == 2
    assert costs.accepted_jobs == 1
    assert costs.failed_jobs == 1
    assert costs.known_cost_jobs == 2
    assert costs.unknown_cost_jobs == 0
    assert costs.paid_micros == 500_000
    assert costs.failed_micros == 250_000
    assert costs.all_in_cost_per_accepted_usd == pytest.approx(0.75)
    assert costs.known_only_cost_per_accepted_usd == pytest.approx(0.75)


def test_zero_cost_known_is_kept_as_zero_micros():
    report = run_swarm_eval(text(row("e1", cost=0.0, known=True)))
    assert report.costs.paid_micros == 0
    assert report.costs.all_in_cost_per_accepted_usd == 0.0


def test_unknown_accepted_cost_makes_paid_micros_none():
    report = run_swarm_eval(text(row("e1", cost=None, known=False)))
    assert report.costs.paid_micros is None
    assert report.costs.unknown_cost_jobs == 1
    assert report.costs.all_in_cost_per_accepted_usd is None
    assert report.costs.known_only_cost_per_accepted_usd is None


def test_failed_jobs_counted_for_every_non_accepted_status():
    rows = [
        row("e1", job="a", ts=1.0, status="failed", cost=0.1),
        row("e2", job="b", ts=2.0, status="rejected", cost=0.1),
        row("e3", job="c", ts=3.0, status="timeout", cost=0.1),
        row("e4", job="d", ts=4.0, status="accepted", cost=0.2),
    ]
    report = run_swarm_eval(text(*rows))
    assert report.costs.total_jobs == 4
    assert report.costs.accepted_jobs == 1
    assert report.costs.failed_jobs == 3
    assert report.costs.failed_micros == 300_000


# --- anomalies and gate ---

def test_no_delivery_streak_is_high_not_critical_so_default_passes():
    rows = [
        row(f"e{i}", job=f"j{i}", ts=float(i), status="no_delivery", cost=0.0)
        for i in range(1, 4)
    ]
    report = run_swarm_eval(text(*rows))
    assert [f.rule for f in report.anomalies] == ["no_delivery_streak"]
    assert report.anomalies[0].severity == "high"
    assert report.gate_passed is True
    assert report.failure_reasons == ()


def test_critical_anomaly_fails_default_gate():
    report = run_swarm_eval(text(row("e1", ts=1.0, lease=10.0)))
    assert [f.rule for f in report.anomalies] == ["stale_lease_ttl"]
    assert report.gate_passed is False
    assert report.failure_reasons == ("critical_anomalies=1",)


def test_critical_anomaly_failure_reason_counts_all_critical():
    report = run_swarm_eval(
        text(
            row("e1", job="a", ts=1.0, lease=10.0),
            row("e2", job="b", ts=2.0, lease=20.0),
        )
    )
    assert report.gate_passed is False
    assert report.failure_reasons == ("critical_anomalies=2",)


def test_non_critical_anomaly_passes_default_gate():
    report = run_swarm_eval(text(row("e1", ts=1.0, dur=400.0)))
    assert [f.rule for f in report.anomalies] == ["latency_spike"]
    assert report.gate_passed is True
    assert report.failure_reasons == ()


def test_non_critical_anomaly_fails_strict_gate():
    report = run_swarm_eval(
        text(row("e1", ts=1.0, dur=400.0)), PipelineConfig(strict=True)
    )
    assert report.gate_passed is False
    assert report.failure_reasons == ("anomalies=1",)


def test_strict_reasons_include_critical_after_anomaly_count():
    report = run_swarm_eval(
        text(row("e1", ts=1.0, lease=10.0), row("e2", job="j2", ts=2.0, dur=400.0)),
        PipelineConfig(strict=True),
    )
    assert report.gate_passed is False
    assert report.failure_reasons == ("anomalies=2", "critical_anomalies=1")


def test_config_thresholds_are_forwarded_to_anomalies():
    report = run_swarm_eval(
        text(row("e1", ts=1.0, dur=50.0)), PipelineConfig(latency_spike_s=40.0)
    )
    assert [f.rule for f in report.anomalies] == ["latency_spike"]
    assert isinstance(report.anomalies[0], AnomalyFinding)


def test_min_lease_threshold_is_forwarded():
    report = run_swarm_eval(
        text(row("e1", ts=1.0, lease=50.0)), PipelineConfig(min_lease_ttl_s=60.0)
    )
    assert report.gate_passed is False
    assert report.failure_reasons == ("critical_anomalies=1",)


def test_streak_threshold_is_forwarded():
    rows = [
        row("e1", job="a", ts=1.0, status="no_delivery", cost=0.0),
        row("e2", job="b", ts=2.0, status="no_delivery", cost=0.0),
    ]
    report = run_swarm_eval(text(*rows), PipelineConfig(no_delivery_streak_threshold=2))
    assert [f.rule for f in report.anomalies] == ["no_delivery_streak"]


# --- quarantine ---

def test_quarantined_line_passes_default_gate_but_fails_strict():
    bad = "{not json"
    body = text(row("e1", ts=1.0), )
    report = run_swarm_eval(body + "\n" + bad)
    assert report.load_result.quarantined[0][0] == 2
    assert report.gate_passed is True
    assert report.failure_reasons == ()

    strict = run_swarm_eval(body + "\n" + bad, PipelineConfig(strict=True))
    assert strict.gate_passed is False
    assert strict.failure_reasons == ("quarantined_lines=1",)


def test_quarantined_rows_excluded_from_costs():
    report = run_swarm_eval(text(row("e1", ts=1.0, cost=0.5), "[]"))
    assert report.costs.total_jobs == 1
    assert report.load_result.quarantined == ((2, "row must be a JSON object"),)


# --- late events and ordering ---

def test_late_event_detected_in_arrival_order():
    # e2 (ts 100) arrives before e1 (ts 50), so e1 is late.
    report = run_swarm_eval(
        text(row("e2", job="a", ts=100.0), row("e1", job="b", ts=50.0))
    )
    assert report.schedule.late_event_ids == ("e1",)
    assert report.schedule.watermark_s == 100.0
    assert report.schedule.max_skew_s == 50.0
    assert report.gate_passed is True


def test_late_event_fails_strict_gate():
    report = run_swarm_eval(
        text(row("e2", job="a", ts=100.0), row("e1", job="b", ts=50.0)),
        PipelineConfig(strict=True),
    )
    assert report.gate_passed is False
    assert report.failure_reasons == ("late_events=1",)


def test_allowed_lateness_absorbs_late_event():
    report = run_swarm_eval(
        text(row("e2", job="a", ts=100.0), row("e1", job="b", ts=50.0)),
        PipelineConfig(allowed_lateness_s=50.0, strict=True),
    )
    assert report.schedule.late_event_ids == ()
    assert report.gate_passed is True


def test_schedule_is_canonically_ordered_with_id_tiebreak():
    report = run_swarm_eval(
        text(
            row("c", job="a", ts=5.0),
            row("a", job="b", ts=5.0),
            row("b", job="c", ts=1.0),
        )
    )
    assert report.schedule.ordered_ids == ("b", "a", "c")


def test_anomalies_are_sorted_deterministically():
    report = run_swarm_eval(
        text(
            row("e1", job="j2", ts=1.0, lease=1.0),
            row("e2", job="j1", ts=2.0, lease=1.0),
        )
    )
    keys = [(f.job_id, f.miner_id, f.rule) for f in report.anomalies]
    assert keys == sorted(keys)


def test_same_input_same_report():
    body = text(row("e2", job="a", ts=9.0, dur=400.0), row("e1", job="b", ts=3.0))
    assert run_swarm_eval(body, PipelineConfig(strict=True)) == run_swarm_eval(
        body, PipelineConfig(strict=True)
    )


# --- input validation ---

def test_non_string_text_raises_type_error():
    with pytest.raises(TypeError):
        run_swarm_eval(None)


def test_non_pipeline_config_raises_type_error():
    with pytest.raises(TypeError):
        run_swarm_eval("", config={"strict": True})


def test_invalid_threshold_propagates_value_error():
    with pytest.raises(ValueError):
        run_swarm_eval("", PipelineConfig(latency_spike_s=0))


def test_invalid_lateness_propagates_value_error():
    with pytest.raises(ValueError):
        run_swarm_eval("", PipelineConfig(allowed_lateness_s=-1.0))


# --- bad input is reported and the run goes on ---

def test_oversized_integer_is_quarantined_and_good_row_survives():
    huge = '{"event_id": "x", "job_id": "j", "miner_id": "m", "phase": "p", ' \
        '"timestamp_s": 1, "duration_s": 1, "status": "accepted", ' \
        f'"cost_usd": {10 ** 400}, "cost_known": true}}'
    report = run_swarm_eval(huge + "\n" + text(row("good", ts=1.0)))
    assert [line for line, _ in report.load_result.quarantined] == [1]
    assert [e.event_id for e in report.load_result.events] == ["good"]
    assert report.costs.total_jobs == 1


def test_deeply_nested_brackets_are_quarantined_and_good_row_survives():
    deep = "[" * 100000 + "]" * 100000
    report = run_swarm_eval(deep + "\n" + text(row("good", ts=1.0)))
    assert [line for line, _ in report.load_result.quarantined] == [1]
    assert [e.event_id for e in report.load_result.events] == ["good"]
    assert report.schedule.ordered_ids == ("good",)


def test_valid_json_non_object_is_quarantined_and_good_row_survives():
    report = run_swarm_eval("[1, 2, 3]\n\"text\"\n42\n" + text(row("good", ts=1.0)))
    assert [line for line, _ in report.load_result.quarantined] == [1, 2, 3]
    assert [e.event_id for e in report.load_result.events] == ["good"]
    assert report.gate_passed is True


@pytest.mark.parametrize(
    "field",
    ["event_id", "job_id", "miner_id", "phase", "timestamp_s",
     "duration_s", "status", "cost_usd", "cost_known"],
)
def test_row_missing_each_required_field_is_quarantined(field):
    bad = row("bad", ts=2.0)
    del bad[field]
    report = run_swarm_eval(json.dumps(bad) + "\n" + text(row("good", ts=1.0)))
    assert [line for line, _ in report.load_result.quarantined] == [1]
    assert [e.event_id for e in report.load_result.events] == ["good"]


def test_lease_ttl_missing_defaults_to_none_and_row_is_kept():
    bad = row("e1", ts=1.0)
    del bad["lease_ttl_s"]
    report = run_swarm_eval(json.dumps(bad))
    assert report.load_result.quarantined == ()
    assert report.load_result.events[0].lease_ttl_s is None
    assert report.gate_passed is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("cost_usd", True),
        ("duration_s", True),
        ("timestamp_s", -1.0),
        ("duration_s", -2.0),
        ("cost_usd", -0.5),
        ("timestamp_s", "1.0"),
    ],
)
def test_invalid_numeric_values_are_quarantined(field, value):
    bad = row("bad", ts=1.0)
    bad[field] = value
    report = run_swarm_eval(json.dumps(bad) + "\n" + text(row("good", ts=2.0)))
    assert [line for line, _ in report.load_result.quarantined] == [1]
    assert [e.event_id for e in report.load_result.events] == ["good"]


def test_nan_literal_is_quarantined():
    report = run_swarm_eval('{"timestamp_s": NaN}\n' + text(row("good", ts=1.0)))
    assert [line for line, _ in report.load_result.quarantined] == [1]
    assert [e.event_id for e in report.load_result.events] == ["good"]


def test_cost_unknown_row_with_null_cost_is_kept_and_counted_unknown():
    report = run_swarm_eval(
        text(row("e1", ts=1.0, cost=None, known=False), row("e2", job="j2", ts=2.0))
    )
    assert report.load_result.quarantined == ()
    assert report.costs.unknown_cost_jobs == 1
    assert report.costs.paid_micros is None


def test_every_anomaly_has_all_fields_populated():
    report = run_swarm_eval(
        text(
            row("e1", job="a", ts=1.0, dur=400.0, lease=10.0, status="no_delivery"),
            row("e2", job="a", ts=2.0, status="no_delivery"),
            row("e3", job="a", ts=3.0, status="no_delivery"),
        )
    )
    assert sorted(f.rule for f in report.anomalies) == [
        "latency_spike",
        "no_delivery_streak",
        "stale_lease_ttl",
    ]
    for finding in report.anomalies:
        for name in ("rule", "severity", "job_id", "miner_id", "detail"):
            value = getattr(finding, name)
            assert isinstance(value, str) and value
        assert finding.job_id == "a" and finding.miner_id == "m1"


def test_streak_resets_on_other_status_in_pipeline():
    rows = [
        row("e1", job="a", ts=1.0, status="no_delivery", cost=0.0),
        row("e2", job="b", ts=2.0, status="no_delivery", cost=0.0),
        row("e3", job="c", ts=3.0, status="accepted", cost=0.1),
        row("e4", job="d", ts=4.0, status="no_delivery", cost=0.0),
        row("e5", job="e", ts=5.0, status="no_delivery", cost=0.0),
    ]
    report = run_swarm_eval(text(*rows))
    assert report.anomalies == ()
    assert report.costs.failed_jobs == 4
    assert report.costs.failed_micros == 0
