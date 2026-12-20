import math
from types import SimpleNamespace

import pytest

from subnet_replay.sla_breach_root_cause_summarizer import (
    LATENCY_CLASSES,
    RootCauseSummary,
    summarizeSlaBreachRootCauses,
)


def _event(stage, latency_ms, sla_ms=100):
    return {"stage": stage, "latency_ms": latency_ms, "sla_ms": sla_ms}


def test_empty_input_returns_empty_list():
    assert summarizeSlaBreachRootCauses([]) == []


def test_events_within_sla_are_ignored():
    events = [_event("timeout", 50), _event("timeout", 100)]
    assert summarizeSlaBreachRootCauses(events) == []


def test_groups_by_stage_and_latency_class():
    events = [
        _event("timeout", 110),
        _event("timeout", 120),
        _event("timeout", 300),
        _event("infra_transient", 150),
    ]
    result = summarizeSlaBreachRootCauses(events)
    assert [(s.stage, s.latency_class, s.breach_count) for s in result] == [
        ("timeout", "marginal", 2),
        ("timeout", "severe", 1),
        ("infra_transient", "moderate", 1),
    ]
    marginal = result[0]
    assert marginal == RootCauseSummary(
        stage="timeout",
        latency_class="marginal",
        breach_count=2,
        share=0.5,
        total_overshoot_ms=30.0,
        mean_overshoot_ms=15.0,
        max_overshoot_ms=20.0,
    )
    assert math.isclose(sum(s.share for s in result), 1.0)


@pytest.mark.parametrize(
    ("latency_ms", "expected"),
    [
        (100.001, "marginal"),
        (125, "marginal"),
        (125.001, "moderate"),
        (200, "moderate"),
        (200.001, "severe"),
        (10_000, "severe"),
    ],
)
def test_latency_class_boundaries(latency_ms, expected):
    (summary,) = summarizeSlaBreachRootCauses([_event("timeout", latency_ms)])
    assert summary.latency_class == expected


def test_order_ties_broken_by_overshoot_then_stage_then_severity():
    events = [
        _event("b_stage", 110),
        _event("a_stage", 110),
        _event("a_stage", 300),
        _event("c_stage", 190),
    ]
    result = summarizeSlaBreachRootCauses(events)
    assert [(s.stage, s.latency_class) for s in result] == [
        ("a_stage", "severe"),
        ("c_stage", "moderate"),
        ("a_stage", "marginal"),
        ("b_stage", "marginal"),
    ]


def test_same_overshoot_and_stage_orders_by_severity():
    # 20ms over a 10ms SLA is severe; 20ms over a 100ms SLA is marginal.
    events = [_event("timeout", 120, 100), _event("timeout", 30, 10)]
    result = summarizeSlaBreachRootCauses(events)
    assert [s.latency_class for s in result] == ["severe", "marginal"]
    assert LATENCY_CLASSES == ("severe", "moderate", "marginal")


def test_result_is_independent_of_input_order():
    events = [
        _event("timeout", 100.1),
        _event("timeout", 100.2),
        _event("timeout", 100.3),
        _event("scope_violation", 500),
        _event("dependency_missing", 180),
    ]
    forward = summarizeSlaBreachRootCauses(events)
    backward = summarizeSlaBreachRootCauses(list(reversed(events)))
    assert forward == backward


def test_stage_is_normalized():
    events = [_event("Timeout", 110), _event("  timeout ", 115)]
    (summary,) = summarizeSlaBreachRootCauses(events)
    assert summary.stage == "timeout"
    assert summary.breach_count == 2


def test_accepts_objects_and_generators():
    events = (
        SimpleNamespace(stage="timeout", latency_ms=lat, sla_ms=100) for lat in (150, 160)
    )
    (summary,) = summarizeSlaBreachRootCauses(events)
    assert summary.latency_class == "moderate"
    assert summary.max_overshoot_ms == 60.0


def test_to_dict_round_trips_fields():
    (summary,) = summarizeSlaBreachRootCauses([_event("timeout", 150)])
    assert summary.to_dict() == {
        "stage": "timeout",
        "latency_class": "moderate",
        "breach_count": 1,
        "share": 1.0,
        "total_overshoot_ms": 50.0,
        "mean_overshoot_ms": 50.0,
        "max_overshoot_ms": 50.0,
    }


@pytest.mark.parametrize("events", [None, "timeout", {"stage": "timeout"}])
def test_rejects_non_iterable_input(events):
    with pytest.raises(TypeError):
        summarizeSlaBreachRootCauses(events)


def test_rejects_none_event():
    with pytest.raises(TypeError):
        summarizeSlaBreachRootCauses([None])


@pytest.mark.parametrize(
    "event",
    [
        {"latency_ms": 150, "sla_ms": 100},
        {"stage": "timeout", "sla_ms": 100},
        {"stage": "timeout", "latency_ms": 150},
        _event("", 150),
        _event("   ", 150),
        _event(7, 150),
        _event("timeout", "150"),
        _event("timeout", True),
        _event("timeout", float("nan")),
        _event("timeout", float("inf")),
        _event("timeout", -1),
        _event("timeout", 150, 0),
        _event("timeout", 150, -10),
        _event("timeout", 150, None),
    ],
)
def test_rejects_malformed_events(event):
    with pytest.raises(ValueError):
        summarizeSlaBreachRootCauses([event])
