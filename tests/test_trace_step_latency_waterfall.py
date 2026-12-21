import math
from types import SimpleNamespace

import pytest

from subnet_replay.trace_step_latency_waterfall import (
    STAGES,
    aggregate_waterfalls,
    build_waterfall,
)


def task(task_id="t1", **over):
    d = {"task_id": task_id, "quote_s": 1, "offer_window_s": 2, "lease_s": 3,
         "execution_s": 10, "grading_s": 4, "disposition_s": 0}
    d.update(over)
    return d


def test_segments_are_contiguous():
    w = build_waterfall(task())
    assert [s.stage for s in w.segments] == list(STAGES)
    assert w.segments[0].start_s == 0
    for a, b in zip(w.segments, w.segments[1:]):
        assert a.end_s == b.start_s
    assert w.total_s == 20
    assert w.segments[-1].end_s == 20
    assert w.dominant_stage == "execution"
    assert math.isclose(sum(s.share for s in w.segments), 1.0)


def test_object_input():
    w = build_waterfall(SimpleNamespace(**task("obj")))
    assert w.task_id == "obj"


def test_zero_total():
    w = build_waterfall(task(quote_s=0, offer_window_s=0, lease_s=0,
                             execution_s=0, grading_s=0))
    assert w.total_s == 0 and w.dominant_stage is None
    assert all(s.share == 0.0 for s in w.segments)


def test_tie_goes_to_earlier_stage():
    w = build_waterfall(task(execution_s=3, grading_s=3, lease_s=3))
    assert w.dominant_stage == "lease"


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), "3", True, None])
def test_invalid_duration(bad):
    with pytest.raises(ValueError):
        build_waterfall(task(lease_s=bad))


def test_missing_field_and_bad_id():
    d = task()
    del d["grading_s"]
    with pytest.raises(ValueError):
        build_waterfall(d)
    with pytest.raises(ValueError):
        build_waterfall(task(task_id=""))
    with pytest.raises(ValueError):
        build_waterfall(task(task_id=5))


def test_aggregate():
    agg = aggregate_waterfalls([task("a"), task("b", execution_s=20)])
    assert agg["task_count"] == 2
    assert agg["stage_totals_s"]["execution"] == 30
    assert agg["total_s"] == 50
    assert agg["dominant_stage"] == "execution"
    assert math.isclose(sum(agg["stage_shares"].values()), 1.0)


def test_aggregate_empty_and_duplicate():
    agg = aggregate_waterfalls([])
    assert agg["task_count"] == 0 and agg["dominant_stage"] is None
    with pytest.raises(ValueError):
        aggregate_waterfalls([task("a"), task("a")])


def test_deterministic():
    assert build_waterfall(task()) == build_waterfall(task())
