import json
import math
from types import SimpleNamespace

import pytest

from subnet_replay.queue_wait_tail_analyzer import (
    QueueWaitTailReport,
    StarvationPeriod,
    analyze_queue_wait_tail,
    nearest_rank_percentile,
    render_summary,
)


def task(task_id, enqueued_at, leased_at=None):
    return {"task_id": task_id, "enqueued_at": enqueued_at, "leased_at": leased_at}


def test_empty_input_yields_zero_report():
    report = analyze_queue_wait_tail([], sla=5)
    assert report == QueueWaitTailReport(5.0, None, 0, 0, 0, 0, 0.0, None, None, None, None, ())
    assert report.total_starved_time == 0


def test_empty_input_keeps_explicit_now():
    assert analyze_queue_wait_tail([], sla=5, now=10).now == 10.0


def test_all_within_sla_has_no_periods():
    report = analyze_queue_wait_tail([task("a", 0, 3), task("b", 1, 6)], sla=5)
    assert report.breach_count == 0
    assert report.breach_ratio == 0.0
    assert report.periods == ()
    assert report.max_wait == 5.0


def test_wait_exactly_at_sla_is_compliant():
    report = analyze_queue_wait_tail([task("a", 0, 5)], sla=5)
    assert report.breach_count == 0 and report.periods == ()


def test_leased_breach_produces_closed_period():
    report = analyze_queue_wait_tail([task("a", 0, 8)], sla=5)
    assert report.periods == (StarvationPeriod(5.0, 8.0, ("a",), 8.0, False),)
    assert report.periods[0].duration == 3.0
    assert report.breach_ratio == 1.0


def test_pending_task_uses_latest_timestamp_as_now():
    report = analyze_queue_wait_tail([task("a", 0), task("b", 2, 12)], sla=5)
    assert report.now == 12.0
    assert report.pending_count == 1 and report.leased_count == 1
    assert report.periods == (StarvationPeriod(5.0, 12.0, ("a", "b"), 12.0, True),)


def test_explicit_now_extends_pending_wait():
    report = analyze_queue_wait_tail([task("a", 0)], sla=5, now=20)
    assert report.max_wait == 20.0
    assert report.periods == (StarvationPeriod(5.0, 20.0, ("a",), 20.0, True),)


def test_pending_task_within_sla_is_not_starving():
    report = analyze_queue_wait_tail([task("a", 0)], sla=5, now=4)
    assert report.pending_count == 1 and report.periods == ()


def test_disjoint_breaches_form_separate_periods_in_start_order():
    tasks = [task("late", 100, 110), task("early", 0, 9)]
    report = analyze_queue_wait_tail(tasks, sla=5)
    assert [(p.start, p.end, p.task_ids) for p in report.periods] == [
        (5.0, 9.0, ("early",)),
        (105.0, 110.0, ("late",)),
    ]
    assert report.total_starved_time == 9.0


def test_touching_intervals_merge():
    # "a" starves over [5, 10]; "b" starves over [10, 16].
    report = analyze_queue_wait_tail([task("a", 0, 10), task("b", 5, 16)], sla=5)
    assert report.periods == (StarvationPeriod(5.0, 16.0, ("a", "b"), 11.0, False),)


def test_contained_interval_keeps_outer_end():
    report = analyze_queue_wait_tail([task("outer", 0, 30), task("inner", 2, 10)], sla=5)
    assert report.periods == (StarvationPeriod(5.0, 30.0, ("inner", "outer"), 30.0, False),)


def test_zero_sla_flags_any_positive_wait():
    report = analyze_queue_wait_tail([task("a", 3, 3), task("b", 3, 4)], sla=0)
    assert report.breach_count == 1
    assert report.periods == (StarvationPeriod(3.0, 4.0, ("b",), 1.0, False),)


def test_tail_percentiles_nearest_rank():
    tasks = [task(f"t{i:03d}", 0, i) for i in range(1, 101)]
    report = analyze_queue_wait_tail(tasks, sla=1000)
    assert (report.p50, report.p90, report.p99, report.max_wait) == (50.0, 90.0, 99.0, 100.0)


def test_nearest_rank_percentile_small_samples():
    assert nearest_rank_percentile([7.0], 50) == 7.0
    assert nearest_rank_percentile([4, 1, 3, 2], 50) == 2
    assert nearest_rank_percentile([4, 1, 3, 2], 100) == 4


@pytest.mark.parametrize("q", [0, -1, 101, True, "50", math.nan])
def test_nearest_rank_percentile_rejects_bad_q(q):
    with pytest.raises(ValueError):
        nearest_rank_percentile([1.0], q)


def test_nearest_rank_percentile_rejects_empty():
    with pytest.raises(ValueError):
        nearest_rank_percentile([], 50)


def test_result_is_independent_of_input_order():
    tasks = [task("a", 0, 9), task("b", 3), task("c", 20, 40), task("d", 1, 2)]
    forward = analyze_queue_wait_tail(tasks, sla=5, now=50)
    backward = analyze_queue_wait_tail(list(reversed(tasks)), sla=5, now=50)
    assert forward == backward


def test_accepts_objects_and_generators_and_strips_ids():
    tasks = (SimpleNamespace(task_id="  a ", enqueued_at=0, leased_at=7) for _ in range(1))
    report = analyze_queue_wait_tail(tasks, sla=5)
    assert report.periods[0].task_ids == ("a",)


def test_missing_leased_at_key_means_pending():
    report = analyze_queue_wait_tail([{"task_id": "a", "enqueued_at": 0}], sla=1, now=3)
    assert report.pending_count == 1 and report.periods[0].open


def test_to_dict_is_json_serialisable():
    report = analyze_queue_wait_tail([task("a", 0, 8), task("b", 1)], sla=5, now=10)
    payload = report.to_dict()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["periods"][0]["task_ids"] == ["a", "b"]
    assert payload["total_starved_time"] == 5.0


def test_render_summary_is_deterministic_and_signed():
    report = analyze_queue_wait_tail([task("a", 0, 8), task("b", 1)], sla=5, now=10)
    text = render_summary(report)
    assert text == render_summary(report)
    assert text.splitlines()[-1] == "-- The Ormas team"
    assert "- [5, 10] open, peak wait 9, tasks: a, b" in text
    assert "SLA breaches: 2 (100.0%)" in text


def test_render_summary_empty_report():
    text = render_summary(analyze_queue_wait_tail([], sla=5))
    assert "p50 n/a" in text and "starvation periods: 0" in text


@pytest.mark.parametrize("tasks", [None, "abc", b"abc", {"task_id": "a"}, 42])
def test_rejects_non_iterable_tasks(tasks):
    with pytest.raises(TypeError):
        analyze_queue_wait_tail(tasks, sla=5)


@pytest.mark.parametrize("item", [None, "a", 3, ["a", 0]])
def test_rejects_bad_task_shape(item):
    with pytest.raises(TypeError):
        analyze_queue_wait_tail([item], sla=5)


@pytest.mark.parametrize(
    "item",
    [
        {"enqueued_at": 0},
        {"task_id": "", "enqueued_at": 0},
        {"task_id": "   ", "enqueued_at": 0},
        {"task_id": 7, "enqueued_at": 0},
        {"task_id": "a"},
        {"task_id": "a", "enqueued_at": None},
        {"task_id": "a", "enqueued_at": -1},
        {"task_id": "a", "enqueued_at": math.inf},
        {"task_id": "a", "enqueued_at": math.nan},
        {"task_id": "a", "enqueued_at": True},
        {"task_id": "a", "enqueued_at": "0"},
        {"task_id": "a", "enqueued_at": 5, "leased_at": 4},
        {"task_id": "a", "enqueued_at": 0, "leased_at": "1"},
    ],
)
def test_rejects_malformed_task_fields(item):
    with pytest.raises(ValueError):
        analyze_queue_wait_tail([item], sla=5)


def test_rejects_duplicate_task_id():
    with pytest.raises(ValueError, match="duplicate"):
        analyze_queue_wait_tail([task("a", 0, 1), task(" a", 2, 3)], sla=5)


@pytest.mark.parametrize("sla", [-1, math.inf, math.nan, None, False, "5"])
def test_rejects_bad_sla(sla):
    with pytest.raises(ValueError):
        analyze_queue_wait_tail([task("a", 0, 1)], sla=sla)


@pytest.mark.parametrize("now", [-1, math.inf, True, "10"])
def test_rejects_bad_now(now):
    with pytest.raises(ValueError):
        analyze_queue_wait_tail([task("a", 0, 1)], sla=5, now=now)


def test_rejects_now_before_latest_timestamp():
    with pytest.raises(ValueError, match="precedes"):
        analyze_queue_wait_tail([task("a", 0, 10)], sla=5, now=9)
