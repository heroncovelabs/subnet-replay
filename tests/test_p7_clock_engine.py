import dataclasses
import math

import pytest

from subnet_replay.swarm_eval.clock_engine import ReplaySchedule, order_replay_events


@dataclasses.dataclass(frozen=True)
class Event:
    event_id: str
    timestamp_s: float
    job_id: str = "job-1"


def _ev(event_id, timestamp_s, job_id="job-1"):
    return {"event_id": event_id, "timestamp_s": timestamp_s, "job_id": job_id}


def test_empty_input():
    schedule = order_replay_events([])
    assert schedule == ReplaySchedule(ordered_ids=(), watermark_s=0.0, late_event_ids=(), max_skew_s=0.0)


def test_in_order_events_have_no_lateness_or_skew():
    schedule = order_replay_events([_ev("a", 1.0), _ev("b", 2.0), _ev("c", 3.5)])
    assert schedule.ordered_ids == ("a", "b", "c")
    assert schedule.watermark_s == 3.5
    assert schedule.late_event_ids == ()
    assert schedule.max_skew_s == 0.0


def test_out_of_order_event_is_late_and_skewed():
    schedule = order_replay_events([_ev("a", 10.0), _ev("b", 4.0), _ev("c", 12.0)])
    assert schedule.ordered_ids == ("b", "a", "c")
    assert schedule.watermark_s == 12.0
    assert schedule.late_event_ids == ("b",)
    assert schedule.max_skew_s == 6.0


def test_lateness_is_measured_against_running_watermark_not_final():
    # "b" arrives before the watermark reaches 20, so it is on time.
    schedule = order_replay_events([_ev("a", 5.0), _ev("b", 5.0), _ev("c", 20.0), _ev("d", 15.0)])
    assert schedule.late_event_ids == ("d",)
    assert schedule.max_skew_s == 5.0
    assert schedule.watermark_s == 20.0


def test_allowed_lateness_boundary_is_exclusive():
    events = [_ev("a", 10.0), _ev("b", 8.0), _ev("c", 7.5)]
    schedule = order_replay_events(events, allowed_lateness_s=2.0)
    # b is exactly at the boundary (8.0 == 10.0 - 2.0) and therefore not late.
    assert schedule.late_event_ids == ("c",)
    assert schedule.max_skew_s == 2.5


def test_allowed_lateness_suppresses_flags_but_not_skew():
    schedule = order_replay_events([_ev("a", 10.0), _ev("b", 7.0)], allowed_lateness_s=5.0)
    assert schedule.late_event_ids == ()
    assert schedule.max_skew_s == 3.0


def test_late_ids_preserve_arrival_order():
    events = [_ev("z", 100.0), _ev("y", 50.0), _ev("x", 60.0), _ev("w", 10.0)]
    schedule = order_replay_events(events)
    assert schedule.late_event_ids == ("y", "x", "w")
    assert schedule.ordered_ids == ("w", "y", "x", "z")
    assert schedule.max_skew_s == 90.0


def test_equal_timestamps_tie_break_on_event_id():
    events = [_ev("c", 1.0), _ev("a", 1.0), _ev("b", 1.0), _ev("d", 0.5)]
    schedule = order_replay_events(events)
    assert schedule.ordered_ids == ("d", "a", "b", "c")
    assert schedule.late_event_ids == ("d",)


def test_equal_timestamp_to_watermark_is_not_late():
    schedule = order_replay_events([_ev("a", 3.0), _ev("b", 3.0)])
    assert schedule.late_event_ids == ()
    assert schedule.max_skew_s == 0.0


def test_ordering_is_independent_of_arrival_order():
    events = [_ev("e1", 3.0), _ev("e2", 1.0), _ev("e3", 2.0), _ev("e0", 2.0)]
    forward = order_replay_events(events)
    backward = order_replay_events(list(reversed(events)))
    assert forward.ordered_ids == backward.ordered_ids == ("e2", "e0", "e3", "e1")
    assert forward.watermark_s == backward.watermark_s == 3.0


def test_dataclass_events_supported():
    events = [Event("a", 2.0), Event("b", 1.0, job_id="job-2")]
    schedule = order_replay_events(events)
    assert schedule.ordered_ids == ("b", "a")
    assert schedule.late_event_ids == ("b",)
    assert schedule.max_skew_s == 1.0


def test_mixed_dicts_and_objects_and_generators():
    events = (e for e in [Event("a", 1.0), _ev("b", 2), Event("c", 0)])
    schedule = order_replay_events(events)
    assert schedule.ordered_ids == ("c", "a", "b")
    assert schedule.watermark_s == 2.0
    assert isinstance(schedule.watermark_s, float)
    assert schedule.late_event_ids == ("c",)


def test_negative_timestamps():
    schedule = order_replay_events([_ev("a", -1.0), _ev("b", -5.0)])
    assert schedule.watermark_s == -1.0
    assert schedule.late_event_ids == ("b",)
    assert schedule.max_skew_s == 4.0


def test_schedule_is_frozen():
    schedule = order_replay_events([_ev("a", 1.0)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        schedule.watermark_s = 2.0


@pytest.mark.parametrize("bad", [-0.1, -1, math.inf, math.nan])
def test_rejects_invalid_allowed_lateness(bad):
    with pytest.raises(ValueError):
        order_replay_events([_ev("a", 1.0)], allowed_lateness_s=bad)


@pytest.mark.parametrize("bad", ["1", None, True])
def test_rejects_non_numeric_allowed_lateness(bad):
    with pytest.raises(TypeError):
        order_replay_events([], allowed_lateness_s=bad)


def test_allowed_lateness_is_keyword_only():
    with pytest.raises(TypeError):
        order_replay_events([], 1.0)


@pytest.mark.parametrize("event", [{"timestamp_s": 1.0}, {"event_id": "a"}, object()])
def test_rejects_missing_fields(event):
    with pytest.raises(ValueError):
        order_replay_events([event])


@pytest.mark.parametrize(
    "event, exc",
    [
        (_ev(1, 1.0), TypeError),
        (_ev("a", "1.0"), TypeError),
        (_ev("a", True), TypeError),
        (_ev("a", math.nan), ValueError),
        (_ev("a", math.inf), ValueError),
    ],
)
def test_rejects_invalid_field_values(event, exc):
    with pytest.raises(exc):
        order_replay_events([event])
