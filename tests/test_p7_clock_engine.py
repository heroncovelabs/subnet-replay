import dataclasses

import pytest

from subnet_replay.swarm_eval.clock_engine import ReplaySchedule, order_replay_events


@dataclasses.dataclass(frozen=True)
class Ev:
    event_id: str
    timestamp_s: float
    job_id: str = "job"


def test_in_order_events_no_late_no_skew():
    events = [{"event_id": "a", "timestamp_s": 1.0}, {"event_id": "b", "timestamp_s": 2.0}]
    sched = order_replay_events(events)
    assert sched == ReplaySchedule(("a", "b"), 2.0, (), 0.0)


def test_late_event_flagged_and_skew_tracked():
    events = [
        {"event_id": "a", "timestamp_s": 10.0},
        {"event_id": "b", "timestamp_s": 4.0},
        {"event_id": "c", "timestamp_s": 12.0},
    ]
    sched = order_replay_events(events)
    assert sched.ordered_ids == ("b", "a", "c")
    assert sched.watermark_s == 12.0
    assert sched.late_event_ids == ("b",)
    assert sched.max_skew_s == 6.0


def test_allowed_lateness_suppresses_late_flag():
    events = [
        {"event_id": "a", "timestamp_s": 10.0},
        {"event_id": "b", "timestamp_s": 7.0},
        {"event_id": "c", "timestamp_s": 5.0},
    ]
    sched = order_replay_events(events, allowed_lateness_s=3.0)
    # b: 7 < 10 - 3 is False -> not late; c: 5 < 10 - 3 is True -> late
    assert sched.late_event_ids == ("c",)
    assert sched.max_skew_s == 5.0


def test_boundary_equal_to_threshold_is_not_late():
    events = [{"event_id": "a", "timestamp_s": 10.0}, {"event_id": "b", "timestamp_s": 8.0}]
    sched = order_replay_events(events, allowed_lateness_s=2.0)
    assert sched.late_event_ids == ()
    sched2 = order_replay_events(events, allowed_lateness_s=1.5)
    assert sched2.late_event_ids == ("b",)


def test_ties_broken_by_event_id():
    events = [
        {"event_id": "z", "timestamp_s": 1.0},
        {"event_id": "m", "timestamp_s": 1.0},
        {"event_id": "a", "timestamp_s": 1.0},
    ]
    sched = order_replay_events(events)
    assert sched.ordered_ids == ("a", "m", "z")
    assert sched.late_event_ids == ()
    assert sched.max_skew_s == 0.0


def test_ordering_is_by_timestamp_then_id_regardless_of_input():
    events = [
        {"event_id": "c", "timestamp_s": 3.0},
        {"event_id": "b", "timestamp_s": 1.0},
        {"event_id": "a", "timestamp_s": 3.0},
    ]
    sched = order_replay_events(events)
    assert sched.ordered_ids == ("b", "a", "c")
    assert sched.watermark_s == 3.0


def test_equal_timestamp_after_watermark_not_late():
    events = [{"event_id": "a", "timestamp_s": 5.0}, {"event_id": "b", "timestamp_s": 5.0}]
    sched = order_replay_events(events)
    assert sched.late_event_ids == ()
    assert sched.max_skew_s == 0.0


def test_dataclass_events_supported():
    events = [Ev("x", 2.0), Ev("y", 1.0, job_id="j2")]
    sched = order_replay_events(events)
    assert sched.ordered_ids == ("y", "x")
    assert sched.late_event_ids == ("y",)
    assert sched.max_skew_s == 1.0


def test_mixed_dict_and_dataclass_events():
    events = [Ev("x", 2.0), {"event_id": "y", "timestamp_s": 3.0}]
    sched = order_replay_events(events)
    assert sched.ordered_ids == ("x", "y")
    assert sched.late_event_ids == ()
    assert sched.watermark_s == 3.0


def test_empty_input():
    sched = order_replay_events([])
    assert sched == ReplaySchedule((), 0.0, (), 0.0)


def test_integer_timestamps_are_accepted_as_floats():
    sched = order_replay_events([{"event_id": "a", "timestamp_s": 4}])
    assert sched.watermark_s == 4.0
    assert isinstance(sched.watermark_s, float)


def test_schedule_is_frozen():
    sched = order_replay_events([{"event_id": "a", "timestamp_s": 1.0}])
    with pytest.raises(dataclasses.FrozenInstanceError):
        sched.watermark_s = 9.0


def test_negative_lateness_rejected():
    with pytest.raises(ValueError):
        order_replay_events([], allowed_lateness_s=-0.1)


def test_non_finite_lateness_rejected():
    with pytest.raises(ValueError):
        order_replay_events([], allowed_lateness_s=float("nan"))
    with pytest.raises(ValueError):
        order_replay_events([], allowed_lateness_s=float("inf"))


def test_non_numeric_lateness_rejected():
    with pytest.raises(TypeError):
        order_replay_events([], allowed_lateness_s="1")
    with pytest.raises(TypeError):
        order_replay_events([], allowed_lateness_s=True)


def test_empty_event_id_rejected():
    with pytest.raises(ValueError):
        order_replay_events([{"event_id": "", "timestamp_s": 1.0}])


def test_non_string_event_id_rejected():
    with pytest.raises(ValueError):
        order_replay_events([{"event_id": 7, "timestamp_s": 1.0}])


def test_missing_field_rejected():
    with pytest.raises(ValueError):
        order_replay_events([{"event_id": "a"}])
    with pytest.raises(ValueError):
        order_replay_events([{"timestamp_s": 1.0}])


def test_non_numeric_timestamp_rejected():
    with pytest.raises(TypeError):
        order_replay_events([{"event_id": "a", "timestamp_s": "1.0"}])
    with pytest.raises(TypeError):
        order_replay_events([{"event_id": "a", "timestamp_s": True}])


def test_non_finite_timestamp_rejected():
    with pytest.raises(ValueError):
        order_replay_events([{"event_id": "a", "timestamp_s": float("nan")}])
    with pytest.raises(ValueError):
        order_replay_events([{"event_id": "a", "timestamp_s": float("inf")}])


def test_unsupported_event_type_rejected():
    with pytest.raises(TypeError):
        order_replay_events([42])


def test_single_event_is_never_late():
    sched = order_replay_events([{"event_id": "only", "timestamp_s": 9.5}])
    assert sched == ReplaySchedule(("only",), 9.5, (), 0.0)


def test_first_event_is_never_late_even_with_zero_lateness():
    sched = order_replay_events([{"event_id": "a", "timestamp_s": -3.0}], allowed_lateness_s=0.0)
    assert sched.late_event_ids == ()
    assert sched.watermark_s == -3.0


def test_multiple_late_events_all_flagged_in_arrival_order():
    events = [
        {"event_id": "a", "timestamp_s": 20.0},
        {"event_id": "b", "timestamp_s": 5.0},
        {"event_id": "c", "timestamp_s": 15.0},
        {"event_id": "d", "timestamp_s": 25.0},
        {"event_id": "e", "timestamp_s": 1.0},
    ]
    sched = order_replay_events(events)
    assert sched.late_event_ids == ("b", "c", "e")
    assert sched.ordered_ids == ("e", "b", "c", "a", "d")
    assert sched.watermark_s == 25.0
    # e arrives after d raised the watermark to 25.0: skew 25.0 - 1.0 = 24.0
    assert sched.max_skew_s == 24.0


def test_generator_input_is_accepted():
    gen = ({"event_id": f"e{i}", "timestamp_s": float(i)} for i in (3, 1, 2))
    sched = order_replay_events(gen)
    assert sched.ordered_ids == ("e1", "e2", "e3")
    assert sched.late_event_ids == ("e1", "e2")


def test_objects_with_job_id_are_ordered_by_timestamp_and_id():
    events = [Ev("q", 2.0, job_id="j1"), Ev("p", 2.0, job_id="j2"), Ev("r", 0.5, job_id="j1")]
    sched = order_replay_events(events)
    assert sched.ordered_ids == ("r", "p", "q")
    assert sched.late_event_ids == ("r",)
    assert sched.max_skew_s == 1.5
