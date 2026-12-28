import dataclasses

import pytest

from subnet_replay.swarm_eval.anomaly_rules import AnomalyFinding, detect_anomalies


def ev(job, miner, *, duration=10.0, status="delivered", lease=None, event_id="e"):
    return {
        "event_id": event_id,
        "job_id": job,
        "miner_id": miner,
        "duration_s": duration,
        "status": status,
        "lease_ttl_s": lease,
    }


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def obj_ev(job, miner, *, duration=10.0, status="delivered", lease=None):
    return Obj(
        event_id="e",
        job_id=job,
        miner_id=miner,
        duration_s=duration,
        status=status,
        lease_ttl_s=lease,
    )


# --- dataclass ---

def test_finding_is_frozen_with_fields():
    f = AnomalyFinding("latency_spike", "medium", "j1", "m1", "d")
    assert (f.rule, f.severity, f.job_id, f.miner_id, f.detail) == (
        "latency_spike", "medium", "j1", "m1", "d",
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        f.rule = "x"


# --- empty / clean input ---

def test_empty_events_return_empty_tuple():
    assert detect_anomalies([]) == ()


def test_clean_events_produce_no_findings():
    events = [ev("j1", "m1", duration=5, lease=500, status="delivered")]
    assert detect_anomalies(events) == ()


# --- latency_spike ---

def test_latency_spike_detected_above_threshold():
    out = detect_anomalies([ev("j1", "m1", duration=301)])
    assert out == (
        AnomalyFinding("latency_spike", "medium", "j1", "m1", out[0].detail),
    )
    assert "301" in out[0].detail


def test_latency_spike_boundary_is_strict():
    assert detect_anomalies([ev("j1", "m1", duration=300.0)]) == ()


def test_latency_spike_custom_threshold():
    out = detect_anomalies([ev("j1", "m1", duration=50)], latency_spike_s=40)
    assert [f.rule for f in out] == ["latency_spike"]


# --- stale_lease_ttl ---

def test_stale_lease_ttl_is_critical():
    out = detect_anomalies([ev("j1", "m1", lease=119.9)])
    assert len(out) == 1
    assert out[0].rule == "stale_lease_ttl"
    assert out[0].severity == "critical"
    assert (out[0].job_id, out[0].miner_id) == ("j1", "m1")


def test_lease_boundary_not_flagged():
    assert detect_anomalies([ev("j1", "m1", lease=120.0)]) == ()


def test_lease_none_not_flagged():
    assert detect_anomalies([ev("j1", "m1", lease=None)]) == ()


def test_lease_zero_flagged():
    out = detect_anomalies([ev("j1", "m1", lease=0)])
    assert [f.rule for f in out] == ["stale_lease_ttl"]


def test_custom_min_lease():
    assert detect_anomalies([ev("j1", "m1", lease=50)], min_lease_ttl_s=60)[0].rule == (
        "stale_lease_ttl"
    )


# --- no_delivery_streak ---

def test_streak_of_three_triggers_high_finding_once():
    events = [ev(f"j{i}", "m1", status="no_delivery") for i in range(1, 5)]
    out = detect_anomalies(events)
    streaks = [f for f in out if f.rule == "no_delivery_streak"]
    assert len(streaks) == 1
    assert streaks[0].severity == "high"
    assert streaks[0].job_id == "j3"
    assert streaks[0].miner_id == "m1"


def test_streak_below_threshold_not_flagged():
    events = [ev("j1", "m1", status="no_delivery"), ev("j2", "m1", status="no_delivery")]
    assert detect_anomalies(events) == ()


def test_streak_reset_by_other_status():
    events = [
        ev("j1", "m1", status="no_delivery"),
        ev("j2", "m1", status="no_delivery"),
        ev("j3", "m1", status="delivered"),
        ev("j4", "m1", status="no_delivery"),
        ev("j5", "m1", status="no_delivery"),
    ]
    assert detect_anomalies(events) == ()


def test_streaks_are_per_miner():
    events = [
        ev("j1", "m1", status="no_delivery"),
        ev("j2", "m2", status="no_delivery"),
        ev("j3", "m1", status="no_delivery"),
        ev("j4", "m2", status="no_delivery"),
    ]
    assert detect_anomalies(events) == ()


def test_streak_threshold_custom_and_one_per_streak():
    events = [ev(f"j{i}", "m1", status="no_delivery") for i in range(1, 4)]
    out = detect_anomalies(events, no_delivery_streak_threshold=1)
    assert [f.job_id for f in out] == ["j1"]


def test_second_streak_after_reset_is_reported_again():
    events = [ev(f"a{i}", "m1", status="no_delivery") for i in range(3)]
    events.append(ev("x", "m1", status="ok"))
    events += [ev(f"b{i}", "m1", status="no_delivery") for i in range(3)]
    out = detect_anomalies(events)
    assert [f.job_id for f in out if f.rule == "no_delivery_streak"] == ["a2", "b2"]


# --- ordering ---

def test_findings_sorted_deterministically():
    events = [
        ev("j2", "m1", lease=1),
        ev("j1", "m2", duration=999),
        ev("j1", "m1", lease=1),
    ]
    out = detect_anomalies(events)
    keys = [(f.job_id, f.miner_id, f.rule) for f in out]
    assert keys == sorted(keys)
    assert isinstance(out, tuple)


def test_same_input_same_output():
    events = [ev("j1", "m1", duration=999, lease=1)]
    assert detect_anomalies(events) == detect_anomalies(events)


# --- object records ---

def test_latency_spike_and_stale_lease_on_same_event_both_reported():
    out = detect_anomalies([ev("j1", "m1", duration=400, lease=10)])
    rules = sorted((f.rule, f.severity) for f in out)
    assert rules == [("latency_spike", "medium"), ("stale_lease_ttl", "critical")]
    assert all(f.job_id == "j1" and f.miner_id == "m1" for f in out)


def test_all_three_rules_fire_for_one_miner():
    events = [
        ev("j1", "m1", status="no_delivery", duration=400, lease=10),
        ev("j2", "m1", status="no_delivery"),
        ev("j3", "m1", status="no_delivery"),
    ]
    out = detect_anomalies(events)
    assert sorted(f.rule for f in out) == [
        "latency_spike",
        "no_delivery_streak",
        "stale_lease_ttl",
    ]
    streak = [f for f in out if f.rule == "no_delivery_streak"][0]
    assert streak.job_id == "j3" and streak.severity == "high"


def test_object_records_supported():
    out = detect_anomalies([obj_ev("j1", "m1", duration=400, lease=10)])
    assert [f.rule for f in out] == ["latency_spike", "stale_lease_ttl"]


def test_mixed_dict_and_object_records():
    out = detect_anomalies([ev("j1", "m1", duration=400), obj_ev("j2", "m2", lease=1)])
    assert [(f.rule, f.job_id) for f in out] == [
        ("latency_spike", "j1"),
        ("stale_lease_ttl", "j2"),
    ]


def test_object_missing_field_raises_type_error():
    bad = Obj(event_id="e", job_id="j", miner_id="m", duration_s=1, status="delivered")
    with pytest.raises(TypeError):
        detect_anomalies([bad])


def test_mapping_missing_field_raises_value_error():
    bad = ev("j1", "m1")
    del bad["status"]
    with pytest.raises(ValueError):
        detect_anomalies([bad])


# --- validation ---

@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "300"])
def test_invalid_latency_spike_rejected(value):
    with pytest.raises(ValueError):
        detect_anomalies([], latency_spike_s=value)


@pytest.mark.parametrize("value", [0, -5.0, float("nan"), True])
def test_invalid_min_lease_rejected(value):
    with pytest.raises(ValueError):
        detect_anomalies([], min_lease_ttl_s=value)


@pytest.mark.parametrize("value", [0, -1, 2.0, True, "3"])
def test_invalid_streak_threshold_rejected(value):
    with pytest.raises(ValueError):
        detect_anomalies([], no_delivery_streak_threshold=value)


def test_events_must_be_iterable_not_string_or_mapping():
    with pytest.raises(TypeError):
        detect_anomalies("abc")
    with pytest.raises(TypeError):
        detect_anomalies({"job_id": "j"})
    with pytest.raises(TypeError):
        detect_anomalies(None)


@pytest.mark.parametrize("field", ["job_id", "miner_id", "status"])
def test_blank_string_fields_rejected(field):
    bad = ev("j1", "m1")
    bad[field] = "   "
    with pytest.raises(ValueError):
        detect_anomalies([bad])


def test_non_numeric_duration_rejected():
    bad = ev("j1", "m1")
    bad["duration_s"] = "fast"
    with pytest.raises(TypeError):
        detect_anomalies([bad])


def test_non_finite_duration_rejected():
    bad = ev("j1", "m1", duration=float("nan"))
    with pytest.raises(ValueError):
        detect_anomalies([bad])
