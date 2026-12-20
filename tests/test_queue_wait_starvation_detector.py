import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from subnet_replay.queue_wait_starvation_detector import (
    DEFAULT_CREDITS,
    EVENT_KINDS,
    StarvationRecord,
    detectQueueWaitStarvation,
)


def enqueue(job_id, timestamp, credits=None):
    event = {"job_id": job_id, "event": "enqueue", "timestamp": timestamp}
    if credits is not None:
        event["credits"] = credits
    return event


def claim(job_id, timestamp):
    return {"job_id": job_id, "event": "claim", "timestamp": timestamp}


# --- happy paths ---------------------------------------------------------


def test_empty_stream_returns_no_records():
    assert detectQueueWaitStarvation([]) == []
    assert detectQueueWaitStarvation([], {"credits": 10, "now": 100}) == []


def test_exports_are_declared():
    import subnet_replay.queue_wait_starvation_detector as mod

    assert "StarvationRecord" in mod.__all__
    assert "detectQueueWaitStarvation" in mod.__all__
    assert mod.DEFAULT_CREDITS == DEFAULT_CREDITS
    assert mod.EVENT_KINDS == EVENT_KINDS


def test_claimed_before_evaluation_is_never_reported():
    events = [
        enqueue("a", 0, credits=5),
        claim("a", 1),
        enqueue("b", 0, credits=5),
        claim("b", 500),
    ]
    assert detectQueueWaitStarvation(events, {"now": 1000}) == []


def test_wait_within_credit_threshold_is_not_reported():
    events = [enqueue("waiting", 90, credits=20), enqueue("fresh", 100, credits=1)]
    assert detectQueueWaitStarvation(events, {"now": 100}) == []


def test_starved_job_is_reported_with_full_record():
    events = [enqueue("a", 0, credits=10)]
    records = detectQueueWaitStarvation(events, {"now": 25})
    assert records == [
        StarvationRecord(
            job_id="a",
            wait_age=25.0,
            credits=10.0,
            enqueued_at=0.0,
            now=25.0,
            starvation_margin=15.0,
            rank=1,
            index=0,
        )
    ]


def test_wait_equal_to_credit_threshold_is_not_reported():
    assert detectQueueWaitStarvation([enqueue("a", 0, credits=10)], {"now": 10}) == []


def test_wait_one_unit_beyond_credit_threshold_is_reported():
    (record,) = detectQueueWaitStarvation([enqueue("a", 0, credits=10)], {"now": 11})
    assert (record.wait_age, record.credits, record.starvation_margin) == (11.0, 10.0, 1.0)


def test_wait_just_below_credit_threshold_is_not_reported():
    assert detectQueueWaitStarvation([enqueue("a", 0, credits=10)], {"now": 9.999}) == []


def test_default_now_is_latest_observed_timestamp_not_wall_clock():
    events = [
        enqueue("a", 0, credits=30),
        enqueue("c", 10, credits=30),
        enqueue("b", 20, credits=30),
        # A claim advances the observed clock even though it closes nothing here.
        claim("c", 70),
    ]
    records = detectQueueWaitStarvation(events)
    assert [(r.job_id, r.wait_age, r.credits, r.enqueued_at, r.now) for r in records] == [
        ("a", 70.0, 30.0, 0.0, 70.0),
        ("b", 50.0, 30.0, 20.0, 70.0),
    ]
    assert records == detectQueueWaitStarvation(events, {"now": 70})


def test_default_now_with_only_closed_jobs_reports_nothing():
    events = [enqueue("a", 0, credits=0), claim("a", 1), claim("b", 100)]
    events.insert(2, enqueue("b", 0, credits=0))
    assert detectQueueWaitStarvation(events) == []


def test_zero_credit_job_is_starved_once_it_waits_positive_time():
    events = [enqueue("a", 0, credits=0), enqueue("b", 5, credits=0)]
    records = detectQueueWaitStarvation(events, {"now": 5})
    assert [(r.job_id, r.wait_age, r.rank) for r in records] == [("a", 5.0, 1)]


def test_zero_credit_job_at_enqueue_instant_is_not_starved():
    assert detectQueueWaitStarvation([enqueue("a", 5, credits=0)], {"now": 5}) == []


def test_options_credit_default_applies_when_events_omit_credits():
    events = [enqueue("a", 0), enqueue("b", 0)]
    records = detectQueueWaitStarvation(events, {"now": 100, "credits": 20})
    assert [(r.job_id, r.credits) for r in records] == [("a", 20.0), ("b", 20.0)]


def test_default_credits_option_is_zero():
    assert DEFAULT_CREDITS == 0.0
    records = detectQueueWaitStarvation([enqueue("a", 0)], {"now": 1})
    assert [(r.job_id, r.credits) for r in records] == [("a", 0.0)]


def test_event_credits_take_precedence_over_option_default():
    records = detectQueueWaitStarvation(
        [enqueue("a", 0, credits=50), enqueue("b", 0)],
        {"now": 100, "credits": 10},
    )
    assert [(r.job_id, r.credits, r.wait_age) for r in records] == [
        ("a", 50.0, 100.0),
        ("b", 10.0, 100.0),
    ]


def test_credit_threshold_is_taken_from_first_credits_value_seen():
    events = [
        enqueue("a", 0),
        {"job_id": "a", "event": "heartbeat", "timestamp": 10, "credits": 40},
        {"job_id": "a", "event": "heartbeat", "timestamp": 20, "credits": 1000},
    ]
    records = detectQueueWaitStarvation(events, {"now": 50})
    assert [(r.job_id, r.credits) for r in records] == [("a", 40.0)]
    assert detectQueueWaitStarvation(events, {"now": 40}) == []
    assert len(detectQueueWaitStarvation(events, {"now": 40.001})) == 1


def test_credit_zero_in_event_is_honoured():
    records = detectQueueWaitStarvation(
        [enqueue("a", 0, credits=0), enqueue("b", 0, credits=30)],
        {"now": 10, "credits": 100},
    )
    assert [r.job_id for r in records] == ["a"]


# --- status transitions --------------------------------------------------


def test_job_claimed_after_evaluation_instant_is_judged_waiting():
    events = [enqueue("a", 0, credits=10), claim("a", 200)]
    records = detectQueueWaitStarvation(events, {"now": 100})
    assert [(r.job_id, r.wait_age) for r in records] == [("a", 100.0)]
    assert detectQueueWaitStarvation(events, {"now": 200}) == []


def test_job_completed_before_evaluation_is_not_reported():
    events = [
        enqueue("a", 0, credits=10),
        {"job_id": "a", "event": "complete", "timestamp": 5},
    ]
    assert detectQueueWaitStarvation(events, {"now": 100}) == []


def test_cancel_and_expire_close_the_job():
    for kind in ("cancel", "cancelled", "expired", "finished"):
        events = [enqueue("a", 0, credits=1), {"job_id": "a", "event": kind, "timestamp": 2}]
        assert detectQueueWaitStarvation(events, {"now": 100}) == []


def test_job_enqueued_after_evaluation_is_not_reported():
    assert detectQueueWaitStarvation([enqueue("future", 200, credits=0)], {"now": 100}) == []


def test_job_enqueued_at_evaluation_with_zero_credit_is_not_starved_yet():
    assert detectQueueWaitStarvation([enqueue("a", 100, credits=0)], {"now": 100}) == []


def test_observe_event_keeps_job_waiting_and_advances_clock():
    events = [
        enqueue("a", 0, credits=10),
        {"job_id": "a", "event": "heartbeat", "timestamp": 25},
    ]
    records = detectQueueWaitStarvation(events)
    assert [(r.job_id, r.wait_age, r.now) for r in records] == [("a", 25.0, 25.0)]


def test_observe_event_before_enqueue_is_rejected():
    with pytest.raises(ValueError):
        detectQueueWaitStarvation(
            [{"job_id": "a", "event": "heartbeat", "timestamp": 1}, enqueue("a", 5)]
        )


def test_interleaved_jobs_report_only_unfinished_starved_ones():
    events = [
        enqueue("done", 0, credits=10),
        claim("done", 15),
        enqueue("starved", 10, credits=10),
        enqueue("fresh", 95, credits=10),
        enqueue("also", 20, credits=5),
    ]
    records = detectQueueWaitStarvation(events, {"now": 100})
    assert [(r.job_id, r.rank, r.index) for r in records] == [("starved", 1, 2), ("also", 2, 4)]


# --- ordering ------------------------------------------------------------


def test_ranks_sorted_by_longest_wait_first():
    events = [
        enqueue("short", 80, credits=5),
        enqueue("long", 0, credits=5),
        enqueue("medium", 50, credits=5),
        enqueue("within", 96, credits=5),
    ]
    records = detectQueueWaitStarvation(events, {"now": 100})
    assert [(r.job_id, r.wait_age, r.rank, r.index) for r in records] == [
        ("long", 100.0, 1, 1),
        ("medium", 50.0, 2, 2),
        ("short", 20.0, 3, 0),
    ]


def test_ties_broken_by_enqueued_at_then_job_id_then_input_order():
    events = [
        enqueue("b", 0, credits=1),
        enqueue("a", 0, credits=1),
        enqueue("c", 0, credits=1),
    ]
    records = detectQueueWaitStarvation(events, {"now": 100})
    assert [(r.job_id, r.rank, r.index) for r in records] == [
        ("a", 1, 1),
        ("b", 2, 0),
        ("c", 3, 2),
    ]


def test_longer_wait_ranks_before_later_enqueue_even_with_later_job_id():
    events = [enqueue("late", 0.1, credits=1), enqueue("early", 0.0, credits=1)]
    records = detectQueueWaitStarvation(events, {"now": 100.0})
    assert [r.job_id for r in records] == ["early", "late"]
    assert [r.wait_age for r in records] == [100.0, 99.9]


def test_shuffled_input_order_breaks_ties_by_job_id_not_position():
    forward = detectQueueWaitStarvation(
        [enqueue("a", 0, credits=1), enqueue("b", 0, credits=1)], {"now": 100}
    )
    reverse = detectQueueWaitStarvation(
        [enqueue("b", 0, credits=1), enqueue("a", 0, credits=1)], {"now": 100}
    )
    assert [r.job_id for r in forward] == ["a", "b"]
    assert [r.job_id for r in reverse] == ["a", "b"]
    # index still reflects the input position of each job.
    assert [r.index for r in forward] == [0, 1]
    assert [r.index for r in reverse] == [1, 0]


def test_result_is_independent_of_input_position_for_unique_waits():
    events = [
        enqueue("a", 0, credits=5),
        enqueue("b", 25, credits=5),
        enqueue("c", 70, credits=5),
    ]
    first = detectQueueWaitStarvation(events, {"now": 100})
    second = detectQueueWaitStarvation(list(reversed(events)), {"now": 100})
    assert [r.job_id for r in first] == ["a", "b", "c"]
    assert [r.job_id for r in second] == ["a", "b", "c"]


def test_repeated_calls_return_equal_results():
    events = [
        enqueue("a", 0, credits=5),
        enqueue("b", 0, credits=5),
        enqueue("c", 25, credits=30),
        claim("c", 40),
        enqueue("e", 70, credits=1),
    ]
    first = detectQueueWaitStarvation(events, {"now": 100})
    second = detectQueueWaitStarvation(events, {"now": 100})
    assert first == second
    assert [r.job_id for r in first] == ["a", "b", "e"]


# --- input forms ---------------------------------------------------------


@pytest.mark.parametrize("kind", ["enqueue", "ENQUEUE", "  Enqueued  ", "enqueue_wait"])
def test_enqueue_kind_spellings_and_case_are_accepted(kind):
    events = [{"job_id": "a", "event": kind, "timestamp": 0, "credits": 1}]
    assert len(detectQueueWaitStarvation(events, {"now": 100})) == 1


@pytest.mark.parametrize("kind", ["claim", "Claimed", "start", "dequeue"])
def test_claim_kind_spellings_are_accepted(kind):
    events = [
        enqueue("a", 0, credits=1),
        {"job_id": "a", "event": kind, "timestamp": 5},
    ]
    assert detectQueueWaitStarvation(events, {"now": 100}) == []


def test_job_id_is_stripped_and_compared_after_stripping():
    events = [
        enqueue("  a  ", 0, credits=1),
        {"job_id": "a", "event": "claim", "timestamp": 5},
    ]
    assert detectQueueWaitStarvation(events, {"now": 100}) == []


def test_supports_object_events():

    @dataclasses.dataclass
    class Event:
        job_id: str
        event: str
        timestamp: float
        credits: float | None = None

    events = [
        Event("a", "enqueue", 0, 5),
        Event("b", "enqueue", 0, 5),
        Event("b", "claim", 10),
        Event("c", "enqueue", 96, 5),
    ]
    records = detectQueueWaitStarvation(events, {"now": 100})
    assert [(r.job_id, r.wait_age, r.rank, r.index) for r in records] == [("a", 100.0, 1, 0)]


def test_object_events_without_credits_attribute_use_option_default():
    class Event:
        def __init__(self, job_id, event, timestamp):
            self.job_id = job_id
            self.event = event
            self.timestamp = timestamp

    records = detectQueueWaitStarvation([Event("a", "enqueue", 0)], {"now": 10, "credits": 5})
    assert [(r.job_id, r.credits) for r in records] == [("a", 5.0)]


def test_accepts_arbitrary_iterables_and_generators():
    events = (enqueue("a", 0, credits=1) for _ in range(1))
    assert [r.job_id for r in detectQueueWaitStarvation(events, {"now": 10})] == ["a"]


def test_inputs_and_options_are_not_mutated():
    events = [enqueue("a", 0, credits=5), enqueue("b", 1, credits=5)]
    options = {"now": 100, "credits": 2}
    snapshot = ([dict(e) for e in events], dict(options))
    detectQueueWaitStarvation(events, options)
    assert ([dict(e) for e in events], options) == snapshot


def test_datetime_timestamps_are_treated_as_epoch_seconds():
    base = datetime(2020, 1, 1, tzinfo=timezone.utc)
    events = [
        {"job_id": "a", "event": "enqueue", "timestamp": base, "credits": 5},
        {"job_id": "a", "event": "claim", "timestamp": base + timedelta(seconds=10)},
    ]
    assert detectQueueWaitStarvation(events, {"now": base + timedelta(seconds=100)}) == []
    naive_events = [{"job_id": "a", "event": "enqueue", "timestamp": base.replace(tzinfo=None), "credits": 5}]
    records = detectQueueWaitStarvation(naive_events, {"now": base.timestamp() + 20})
    assert [r.job_id for r in records] == ["a"]
    assert records[0].wait_age == 20.0


def test_int_and_float_times_are_normalised_to_floats():
    records = detectQueueWaitStarvation([enqueue("1", 0)], {"now": 2, "credits": 1.5})
    assert [(r.job_id, r.wait_age, r.credits) for r in records] == [("1", 2.0, 1.5)]


def test_integer_valued_inputs_produce_float_fields():
    records = detectQueueWaitStarvation([enqueue("a", 0, credits=1)], {"now": 2})
    record = records[0]
    assert isinstance(record.wait_age, float)
    assert isinstance(record.credits, float)
    assert isinstance(record.enqueued_at, float)
    assert isinstance(record.now, float)
    assert isinstance(record.starvation_margin, float)


# --- record semantics ----------------------------------------------------


def test_records_are_frozen():
    records = detectQueueWaitStarvation([enqueue("a", 0, credits=0)], {"now": 1})
    with pytest.raises(dataclasses.FrozenInstanceError):
        records[0].wait_age = 5.0


def test_to_dict_round_trips_fields():
    record = detectQueueWaitStarvation([enqueue("a", 0, credits=5)], {"now": 12})[0]
    assert record.to_dict() == {
        "job_id": "a",
        "wait_age": 12.0,
        "credits": 5.0,
        "enqueued_at": 0.0,
        "now": 12.0,
        "starvation_margin": 7.0,
        "rank": 1,
        "index": 0,
    }


def test_index_points_at_first_enqueue_event():
    events = [
        enqueue("other", 0, credits=100),
        enqueue("a", 0, credits=1),
        enqueue("b", 0, credits=100),
    ]
    records = detectQueueWaitStarvation(events, {"now": 10})
    assert [(r.job_id, r.index) for r in records] == [("a", 1)]


def test_now_on_record_is_the_explicit_evaluation_instant():
    records = detectQueueWaitStarvation([enqueue("a", 0, credits=1)], {"now": 42})
    assert records[0].now == 42.0


# --- validation ----------------------------------------------------------


def test_negative_credits_option_raises():
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([], {"credits": -1})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "10", True, False, None])
def test_non_finite_or_non_numeric_credits_option_raises(bad):
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([], {"credits": bad})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "100", True, False])
def test_non_finite_or_non_numeric_now_option_raises(bad):
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([], {"now": bad})


@pytest.mark.parametrize("options", [{"windw": 1}, {"credits": 1, "extra": 2}])
def test_unknown_options_raise(options):
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([], options)


@pytest.mark.parametrize("options", [[("credits", 1)], "credits", 5])
def test_non_mapping_options_raise(options):
    with pytest.raises(TypeError):
        detectQueueWaitStarvation([], options)


def test_options_none_is_accepted():
    assert detectQueueWaitStarvation([], None) == []


@pytest.mark.parametrize("events", [None, "ab", b"ab", {"job_id": "a"}, 5])
def test_non_iterable_events_raise_type_error(events):
    with pytest.raises(TypeError):
        detectQueueWaitStarvation(events)


@pytest.mark.parametrize("bad_entry", ["hello", 5, None, True, [1, 2]])
def test_non_mapping_non_object_events_raise_type_error(bad_entry):
    with pytest.raises(TypeError):
        detectQueueWaitStarvation([bad_entry])


def test_missing_required_fields_raise():
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([{"event": "enqueue", "timestamp": 0}])
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([{"job_id": "a", "timestamp": 0}])
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([{"job_id": "a", "event": "enqueue"}])


@pytest.mark.parametrize("bad_id", ["", "   ", None, 1, True, 1.5, ["a"]])
def test_bad_job_id_raises(bad_id):
    with pytest.raises((ValueError, TypeError)):
        detectQueueWaitStarvation([{"job_id": bad_id, "event": "enqueue", "timestamp": 0}])


@pytest.mark.parametrize("bad_kind", ["", "  ", "bogus", 1, True, None])
def test_bad_event_kind_raises(bad_kind):
    with pytest.raises((ValueError, TypeError)):
        detectQueueWaitStarvation([{"job_id": "a", "event": bad_kind, "timestamp": 0}])


@pytest.mark.parametrize("bad_value", [None, "0", True, float("nan"), float("inf"), -1])
def test_bad_timestamp_raises(bad_value):
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([{"job_id": "a", "event": "enqueue", "timestamp": bad_value}])


@pytest.mark.parametrize("bad_value", ["5", True, float("nan"), float("inf"), -0.5])
def test_bad_event_credits_raises(bad_value):
    with pytest.raises(ValueError):
        detectQueueWaitStarvation(
            [{"job_id": "a", "event": "enqueue", "timestamp": 0, "credits": bad_value}]
        )


def test_event_credits_none_is_treated_as_absent():
    records = detectQueueWaitStarvation(
        [{"job_id": "a", "event": "enqueue", "timestamp": 0, "credits": None}],
        {"now": 15, "credits": 10},
    )
    assert [(r.job_id, r.credits) for r in records] == [("a", 10.0)]


def test_duplicate_enqueue_for_same_job_raises():
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([enqueue("a", 0), enqueue("a", 1)])


def test_claim_without_enqueue_raises():
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([claim("a", 5)])


def test_claim_before_enqueue_timestamp_raises():
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([enqueue("a", 5, credits=1), claim("a", 4)])


def test_claim_at_enqueue_timestamp_is_valid():
    assert detectQueueWaitStarvation([enqueue("a", 5, credits=1), claim("a", 5)], {"now": 100}) == []


def test_event_after_job_closed_raises():
    events = [
        enqueue("a", 0, credits=1),
        claim("a", 1),
        {"job_id": "a", "event": "heartbeat", "timestamp": 2},
    ]
    with pytest.raises(ValueError):
        detectQueueWaitStarvation(events, {"now": 10})


def test_generator_stream_validation_failure_raises():
    events = (item for item in [enqueue("a", 0, credits=1), {"job_id": "a", "event": "claim", "timestamp": -3}])
    with pytest.raises(ValueError):
        detectQueueWaitStarvation(events, {"now": 10})


# --- additional edge cases ------------------------------------------------


def test_fractional_credits_and_times_compare_exactly_at_threshold():
    events = [enqueue("a", 0.5, credits=1.5)]
    assert detectQueueWaitStarvation(events, {"now": 2.0}) == []
    (record,) = detectQueueWaitStarvation(events, {"now": 2.25})
    assert (record.wait_age, record.starvation_margin) == (1.75, 0.25)


def test_large_credit_threshold_never_starves_at_or_within_horizon():
    events = [enqueue("a", 0, credits=1_000_000)]
    assert detectQueueWaitStarvation(events, {"now": 999_999}) == []
    assert detectQueueWaitStarvation(events, {"now": 1_000_000}) == []
    assert len(detectQueueWaitStarvation(events, {"now": 1_000_001})) == 1


def test_multiple_observe_events_keep_job_waiting():
    events = [
        enqueue("a", 0, credits=5),
        {"job_id": "a", "event": "observe", "timestamp": 4},
        {"job_id": "a", "event": "tick", "timestamp": 8},
    ]
    records = detectQueueWaitStarvation(events)
    assert [(r.job_id, r.wait_age, r.now) for r in records] == [("a", 8.0, 8.0)]


def test_now_option_before_enqueue_suppresses_job():
    events = [enqueue("a", 50, credits=0)]
    assert detectQueueWaitStarvation(events, {"now": 40}) == []


def test_duplicate_claim_raises():
    events = [enqueue("a", 0, credits=1), claim("a", 1), claim("a", 2)]
    with pytest.raises(ValueError):
        detectQueueWaitStarvation(events, {"now": 10})


def test_claim_then_later_close_raises():
    events = [
        enqueue("a", 0, credits=1),
        claim("a", 1),
        {"job_id": "a", "event": "complete", "timestamp": 2},
    ]
    with pytest.raises(ValueError):
        detectQueueWaitStarvation(events, {"now": 10})


def test_observe_missing_timestamp_raises():
    with pytest.raises(ValueError):
        detectQueueWaitStarvation([enqueue("a", 0), {"job_id": "a", "event": "heartbeat"}])


def test_two_jobs_with_distinct_thresholds_ranked_by_wait_not_credits():
    events = [
        enqueue("low_threshold", 40, credits=1),
        enqueue("high_threshold", 0, credits=90),
    ]
    records = detectQueueWaitStarvation(events, {"now": 100})
    assert [(r.job_id, r.wait_age, r.credits, r.rank) for r in records] == [
        ("high_threshold", 100.0, 90.0, 1),
        ("low_threshold", 60.0, 1.0, 2),
    ]


def test_job_with_credits_only_on_later_event_still_gets_threshold():
    events = [
        enqueue("a", 0),
        {"job_id": "a", "event": "observe", "timestamp": 10, "credits": 10},
    ]
    assert detectQueueWaitStarvation(events, {"now": 10}) == []
    (record,) = detectQueueWaitStarvation(events, {"now": 10.5})
    assert (record.credits, record.wait_age) == (10.0, 10.5)


def test_returned_list_is_a_new_list_on_each_call():
    events = [enqueue("a", 0, credits=0)]
    first = detectQueueWaitStarvation(events, {"now": 1})
    second = detectQueueWaitStarvation(events, {"now": 1})
    assert first == second and first is not second
    first.clear()
    assert detectQueueWaitStarvation(events, {"now": 1}) == second


def test_later_evaluation_instant_drops_jobs_claimed_in_between():
    events = [
        enqueue("a", 0, credits=1),
        claim("a", 150),
        enqueue("b", 0, credits=1),
    ]
    at_100 = {r.job_id for r in detectQueueWaitStarvation(events, {"now": 100})}
    at_200 = {r.job_id for r in detectQueueWaitStarvation(events, {"now": 200})}
    assert at_100 == {"a", "b"}
    assert at_200 == {"b"}


def test_rank_is_contiguous_and_starts_at_one():
    events = [
        enqueue("a", 10, credits=0),
        enqueue("b", 0, credits=0),
        enqueue("c", 5, credits=0),
    ]
    records = detectQueueWaitStarvation(events, {"now": 50})
    assert [r.rank for r in records] == [1, 2, 3]
    assert [r.job_id for r in records] == ["b", "c", "a"]
