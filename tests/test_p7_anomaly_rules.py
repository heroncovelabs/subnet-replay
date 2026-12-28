from types import SimpleNamespace

import pytest

from subnet_replay.swarm_eval.anomaly_rules import AnomalyFinding, detect_anomalies


def ev(event_id, job_id="j1", miner_id="m1", duration_s=10.0, status="delivered", lease_ttl_s=600.0):
    return {
        "event_id": event_id,
        "job_id": job_id,
        "miner_id": miner_id,
        "duration_s": duration_s,
        "status": status,
        "lease_ttl_s": lease_ttl_s,
    }


def rules(findings):
    return [f.rule for f in findings]


def test_no_events_yields_empty_tuple():
    assert detect_anomalies([]) == ()


def test_clean_events_yield_no_findings():
    assert detect_anomalies([ev("e1"), ev("e2", miner_id="m2")]) == ()


def test_finding_is_frozen():
    finding = AnomalyFinding("latency_spike", "medium", "j1", "m1", "x")
    with pytest.raises(AttributeError):
        finding.rule = "other"


def test_latency_spike_strictly_greater_than_threshold():
    findings = detect_anomalies([ev("e1", duration_s=300.0), ev("e2", job_id="j2", duration_s=300.5)])
    assert len(findings) == 1
    finding = findings[0]
    assert (finding.rule, finding.severity, finding.job_id, finding.miner_id) == (
        "latency_spike",
        "medium",
        "j2",
        "m1",
    )
    assert "e2" in finding.detail


def test_latency_spike_custom_threshold_and_missing_duration():
    findings = detect_anomalies([ev("e1", duration_s=6.0), ev("e2", duration_s=None)], latency_spike_s=5)
    assert rules(findings) == ["latency_spike"]


def test_stale_lease_ttl_is_critical():
    findings = detect_anomalies(
        [ev("e1", lease_ttl_s=119.9), ev("e2", lease_ttl_s=120.0), ev("e3", lease_ttl_s=None)]
    )
    assert len(findings) == 1
    assert findings[0].rule == "stale_lease_ttl"
    assert findings[0].severity == "critical"
    assert "e1" in findings[0].detail


def test_stale_lease_ttl_custom_threshold():
    findings = detect_anomalies([ev("e1", lease_ttl_s=200.0)], min_lease_ttl_s=300.0)
    assert rules(findings) == ["stale_lease_ttl"]


def test_no_delivery_streak_reaching_threshold_is_high():
    events = [ev(f"e{i}", job_id=f"j{i}", status="no_delivery") for i in range(1, 4)]
    findings = detect_anomalies(events)
    assert len(findings) == 1
    finding = findings[0]
    assert (finding.rule, finding.severity, finding.job_id, finding.miner_id) == (
        "no_delivery_streak",
        "high",
        "j3",
        "m1",
    )
    assert "3 consecutive" in finding.detail
    assert "e1..e3" in finding.detail


def test_no_delivery_streak_below_threshold_not_reported():
    events = [ev(f"e{i}", status="no_delivery") for i in range(2)]
    assert detect_anomalies(events) == ()


def test_no_delivery_streak_reset_by_other_status():
    statuses = ["no_delivery", "no_delivery", "delivered", "no_delivery", "no_delivery"]
    events = [ev(f"e{i}", status=s) for i, s in enumerate(statuses)]
    assert detect_anomalies(events) == ()


def test_long_streak_reported_once_and_separate_streaks_each_reported():
    statuses = ["no_delivery"] * 4 + ["failed"] + ["no_delivery"] * 3
    events = [ev(f"e{i}", job_id=f"j{i}", status=s) for i, s in enumerate(statuses)]
    findings = detect_anomalies(events)
    assert rules(findings) == ["no_delivery_streak", "no_delivery_streak"]
    details = sorted(f.detail for f in findings)
    assert details[0].startswith("3 consecutive")
    assert details[1].startswith("4 consecutive")


def test_streaks_are_tracked_per_miner():
    events = [
        ev("e1", miner_id="m1", status="no_delivery"),
        ev("e2", miner_id="m2", status="delivered"),
        ev("e3", miner_id="m1", status="no_delivery"),
        ev("e4", miner_id="m2", status="no_delivery"),
        ev("e5", miner_id="m1", status="no_delivery"),
    ]
    findings = detect_anomalies(events)
    assert [(f.rule, f.miner_id) for f in findings] == [("no_delivery_streak", "m1")]


def test_custom_streak_threshold():
    events = [ev("e1", status="no_delivery")]
    assert rules(detect_anomalies(events, no_delivery_streak_threshold=1)) == ["no_delivery_streak"]


def test_attribute_based_events_supported():
    events = [
        SimpleNamespace(**ev("e1", duration_s=900.0, lease_ttl_s=30.0)),
        SimpleNamespace(**ev("e2", status="no_delivery")),
        SimpleNamespace(**ev("e3", status="no_delivery")),
        SimpleNamespace(**ev("e4", status="no_delivery")),
    ]
    assert rules(detect_anomalies(events)) == ["latency_spike", "no_delivery_streak", "stale_lease_ttl"]


def test_missing_fields_treated_as_none():
    findings = detect_anomalies([{"job_id": "j1", "duration_s": 301}])
    assert len(findings) == 1
    assert findings[0].miner_id == ""


def test_findings_sorted_deterministically():
    events = [
        ev("e1", job_id="j2", miner_id="m2", lease_ttl_s=1.0, duration_s=1000.0),
        ev("e2", job_id="j1", miner_id="m1", lease_ttl_s=1.0, duration_s=1000.0),
    ]
    findings = detect_anomalies(events)
    assert findings == tuple(sorted(findings))
    assert [(f.rule, f.job_id) for f in findings] == [
        ("latency_spike", "j1"),
        ("latency_spike", "j2"),
        ("stale_lease_ttl", "j1"),
        ("stale_lease_ttl", "j2"),
    ]
    assert detect_anomalies(list(reversed(events))) == findings


def test_accepts_generator_input():
    findings = detect_anomalies(ev(f"e{i}", status="no_delivery") for i in range(3))
    assert rules(findings) == ["no_delivery_streak"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"latency_spike_s": 0},
        {"latency_spike_s": -1.0},
        {"latency_spike_s": float("nan")},
        {"min_lease_ttl_s": 0.0},
        {"min_lease_ttl_s": float("inf")},
        {"no_delivery_streak_threshold": 0},
        {"no_delivery_streak_threshold": -2},
    ],
)
def test_non_positive_thresholds_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        detect_anomalies([], **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"latency_spike_s": "300"},
        {"min_lease_ttl_s": True},
        {"no_delivery_streak_threshold": 2.5},
        {"no_delivery_streak_threshold": True},
    ],
)
def test_wrong_threshold_types_raise_type_error(kwargs):
    with pytest.raises(TypeError):
        detect_anomalies([], **kwargs)
