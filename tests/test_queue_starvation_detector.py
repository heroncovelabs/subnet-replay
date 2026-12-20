import dataclasses

import pytest

from subnet_replay.queue_starvation_detector import StarvationFinding, detectQueueStarvation


def entry(task_id, enqueued_at, claimed_at=None):
    return {"task_id": task_id, "enqueued_at": enqueued_at, "claimed_at": claimed_at}


def test_returns_empty_list_for_no_entries():
    assert detectQueueStarvation([], window=10) == []
    assert detectQueueStarvation([], window=10, now=100) == []


def test_claimed_tasks_are_never_reported():
    entries = [
        entry("a", 0, 1),
        entry("b", 0, 500),
        entry("c", 0, 0),
    ]
    assert detectQueueStarvation(entries, window=10, now=1000) == []


def test_unclaimed_task_within_window_is_not_reported():
    entries = [
        entry("a", 90),
        entry("b", 100),
    ]
    assert detectQueueStarvation(entries, window=10, now=100) == []


def test_wait_exactly_equal_to_window_is_not_reported():
    assert detectQueueStarvation([entry("a", 0)], window=10, now=10) == []


def test_wait_one_unit_beyond_window_is_reported():
    findings = detectQueueStarvation([entry("a", 0)], window=10, now=11)
    assert findings == [StarvationFinding(task_id="a", wait=11.0, rank=1, enqueued_at=0.0, index=0)]


def test_zero_window_reports_any_positive_wait():
    findings = detectQueueStarvation([entry("a", 0), entry("b", 5)], window=0, now=5)
    assert [(f.task_id, f.wait, f.rank) for f in findings] == [("a", 5.0, 1)]


def test_zero_window_at_enqueue_time_reports_nothing():
    assert detectQueueStarvation([entry("a", 5)], window=0, now=5) == []


def test_task_enqueued_after_now_is_not_reported():
    assert detectQueueStarvation([entry("future", 200)], window=10, now=100) == []


def test_ranks_sorted_by_longest_wait_first():
    entries = [
        entry("short", 80, None),
        entry("long", 0, None),
        entry("medium", 50, None),
        entry("within-window", 95, None),
    ]
    findings = detectQueueStarvation(entries, window=10, now=100)
    assert [(f.task_id, f.wait, f.rank, f.index) for f in findings] == [
        ("long", 100.0, 1, 1),
        ("medium", 50.0, 2, 2),
        ("short", 20.0, 3, 0),
    ]


def test_ties_broken_by_enqueued_at_then_input_order():
    # Same wait can only occur with different enqueue times when now is fixed;
    # equal enqueue times fall back to the original input order.
    entries = [
        entry("first", 0),
        entry("second", 0),
        entry("third", 0),
    ]
    findings = detectQueueStarvation(entries, window=1, now=100)
    assert [(f.task_id, f.rank, f.index) for f in findings] == [
        ("first", 1, 0),
        ("second", 2, 1),
        ("third", 3, 2),
    ]


def test_earlier_enqueue_first_when_waits_differ_slightly():
    entries = [entry("late", 0.1), entry("early", 0.0)]
    findings = detectQueueStarvation(entries, window=0, now=100.0)
    assert [f.task_id for f in findings] == ["early", "late"]


def test_claimed_tasks_interleaved_with_starved_tasks():
    entries = [
        entry("done", 0, 50),
        entry("starved", 10),
        entry("also-starved", 20),
    ]
    findings = detectQueueStarvation(entries, window=30, now=100)
    assert [(f.task_id, f.rank) for f in findings] == [("starved", 1), ("also-starved", 2)]
    assert [f.index for f in findings] == [1, 2]


def test_missing_claimed_at_key_treated_as_unclaimed():
    entries = [{"task_id": "a", "enqueued_at": 0}]
    findings = detectQueueStarvation(entries, window=5, now=10)
    assert len(findings) == 1
    assert findings[0].wait == 10.0


def test_claimed_at_absent_key_is_accepted():
    findings = detectQueueStarvation([{"task_id": "a", "enqueued_at": 0}], window=5, now=1)
    assert findings == []


def test_claimed_at_equal_to_enqueue_is_valid_claim():
    assert detectQueueStarvation([entry("a", 5, 5)], window=0, now=100) == []


def test_claimed_at_before_enqueued_raises():
    with pytest.raises(ValueError):
        detectQueueStarvation([entry("a", 5, 4)], window=1, now=10)


def test_default_now_uses_latest_observed_timestamp():
    entries = [
        entry("a", 0),
        entry("b", 50, 70),  # claimed, but its claim time still advances "now"
        entry("c", 10),
    ]
    findings = detectQueueStarvation(entries, window=30)
    assert [(f.task_id, f.wait, f.rank) for f in findings] == [
        ("a", 70.0, 1),
        ("c", 60.0, 2),
    ]


def test_default_now_with_only_claimed_entries_reports_nothing():
    entries = [entry("a", 0, 5), entry("b", 0, 50)]
    assert detectQueueStarvation(entries, window=0) == []


def test_default_now_uses_ts_ms_alias_when_present():
    entries = [
        {"task_id": "a", "enqueued_at": 0, "ts_ms": 100},
    ]
    findings = detectQueueStarvation(entries, window=10)
    assert [(f.task_id, f.wait) for f in findings] == [("a", 100.0)]


def test_default_now_uses_timestamp_alias_when_present():
    entries = [
        {"task_id": "a", "enqueued_at": 0, "timestamp": 40},
    ]
    findings = detectQueueStarvation(entries, window=10)
    assert [(f.task_id, f.wait) for f in findings] == [("a", 40.0)]


def test_default_now_with_single_entry_is_not_starved():
    assert detectQueueStarvation([entry("a", 5)], window=10) == []


def test_supports_object_entries():
    @dataclasses.dataclass
    class Job:
        task_id: str
        enqueued_at: float
        claimed_at: float | None = None

    entries = [Job("a", 0), Job("b", 0, 5), Job("c", 95)]
    findings = detectQueueStarvation(entries, window=10, now=100)
    assert [(f.task_id, f.wait, f.rank, f.index) for f in findings] == [("a", 100.0, 1, 0)]


def test_accepts_arbitrary_iterables():
    findings = detectQueueStarvation(iter([entry("a", 0)]), window=1, now=10)
    assert [f.task_id for f in findings] == ["a"]


def test_deterministic_across_repeated_calls_and_shuffles():
    entries = [
        entry("a", 0),
        entry("b", 0),
        entry("c", 25),
        entry("d", 10, 50),
        entry("e", 70),
        entry("f", 99),
    ]
    first = detectQueueStarvation(entries, window=20, now=100)
    second = detectQueueStarvation(list(entries), window=20, now=100)
    assert first == second
    assert [(f.task_id, f.wait, f.rank) for f in first] == [
        ("a", 100.0, 1),
        ("b", 100.0, 2),
        ("c", 75.0, 3),
        ("e", 30.0, 4),
    ]


def test_shuffled_input_order_breaks_ties_by_input_order():
    forward = detectQueueStarvation([entry("a", 0), entry("b", 0)], window=1, now=100)
    reverse = detectQueueStarvation([entry("b", 0), entry("a", 0)], window=1, now=100)
    assert [f.task_id for f in forward] == ["a", "b"]
    assert [f.task_id for f in reverse] == ["b", "a"]


def test_findings_are_frozen():
    findings = detectQueueStarvation([entry("a", 0)], window=0, now=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        findings[0].wait = 5.0


def test_to_dict_round_trips_fields():
    finding = detectQueueStarvation([entry("a", 0)], window=0, now=12)[0]
    assert finding.to_dict() == {
        "task_id": "a",
        "wait": 12.0,
        "rank": 1,
        "enqueued_at": 0.0,
        "index": 0,
    }


def test_accepts_int_and_float_times():
    entries = [entry(1, 0, None)]
    findings = detectQueueStarvation(entries, window=1.5, now=2.0)
    assert findings[0].wait == 2.0
    assert findings[0].task_id == 1


def test_negative_window_raises():
    with pytest.raises(ValueError):
        detectQueueStarvation([], window=-1)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "10", True, None])
def test_non_finite_or_non_numeric_window_raises(bad):
    with pytest.raises(ValueError):
        detectQueueStarvation([], window=bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "100", True])
def test_non_finite_or_non_numeric_now_raises(bad):
    with pytest.raises(ValueError):
        detectQueueStarvation([], window=1, now=bad)


def test_missing_required_fields_raise():
    with pytest.raises(ValueError):
        detectQueueStarvation([{"enqueued_at": 0}], window=1)
    with pytest.raises(ValueError):
        detectQueueStarvation([{"task_id": "a"}], window=1)


@pytest.mark.parametrize(
    "bad_value",
    [None, "0", True, float("nan"), float("inf")],
)
def test_bad_enqueued_at_raises(bad_value):
    with pytest.raises(ValueError):
        detectQueueStarvation([{"task_id": "a", "enqueued_at": bad_value}], window=1, now=10)


@pytest.mark.parametrize(
    "bad_value",
    ["0", True, float("nan"), float("inf")],
)
def test_bad_claimed_at_raises(bad_value):
    with pytest.raises(ValueError):
        detectQueueStarvation([{"task_id": "a", "enqueued_at": 0, "claimed_at": bad_value}], window=1, now=10)


def test_bad_alias_timestamp_raises():
    with pytest.raises(ValueError):
        detectQueueStarvation([{"task_id": "a", "enqueued_at": 0, "ts_ms": "soon"}], window=1)


def test_exports():
    import subnet_replay.queue_starvation_detector as mod

    assert "StarvationFinding" in mod.__all__
    assert "detectQueueStarvation" in mod.__all__
