import random
from dataclasses import FrozenInstanceError, dataclass

import pytest

from subnet_replay.acceptance_latency_histogram import (
    STAGES,
    bucketizeAcceptanceLatency,
)


def s(q, e, g, **extra):
    return {"queue_wait_ms": q, "execution_ms": e, "grading_ms": g, **extra}


def test_basic_split_and_buckets():
    r = bucketizeAcceptanceLatency([s(5, 100, 1), s(10, 250, 2), s(50, 900, 3)], [10, 100, 500])
    assert r.count == 3 and r.edges_ms == (10, 100, 500)
    q, e, g = r.stages
    assert [x.stage for x in r.stages] == list(STAGES)
    assert q.bucket_counts == (1, 2, 0, 0)
    assert e.bucket_counts == (0, 0, 2, 1)
    assert g.bucket_counts == (3, 0, 0, 0)
    assert (q.p50, q.p95, q.p99) == (10, 50, 50)
    assert g.total_ms == 6


def test_edge_value_goes_to_upper_bucket():
    r = bucketizeAcceptanceLatency([s(10, 0, 0)], [10])
    assert r.stages[0].bucket_counts == (0, 1)
    assert r.stages[1].bucket_counts == (1, 0)


def test_empty_samples():
    r = bucketizeAcceptanceLatency([], [1, 2])
    assert r.count == 0
    for st in r.stages:
        assert st.bucket_counts == (0, 0, 0)
        assert st.p50 is None and st.p99 is None and st.total_ms == 0


def test_nearest_rank():
    r = bucketizeAcceptanceLatency([s(i, 0, 0) for i in range(1, 101)], [50])
    q = r.stages[0]
    assert (q.p50, q.p95, q.p99) == (50, 95, 99)


def test_order_independent():
    data = [s(random.Random(i).random() * 100, i, i * 2) for i in range(50)]
    a = bucketizeAcceptanceLatency(data, [5, 20, 60])
    random.Random(1).shuffle(data)
    assert bucketizeAcceptanceLatency(data, [5, 20, 60]) == a


def test_object_samples_and_extra_keys():
    @dataclass
    class S:
        queue_wait_ms: float
        execution_ms: float
        grading_ms: float

    r = bucketizeAcceptanceLatency([S(1, 2, 3), s(1, 2, 3, note="x")], [10])
    assert r.count == 2 and r.stages[2].p50 == 3


def test_frozen():
    r = bucketizeAcceptanceLatency([], [1])
    with pytest.raises(FrozenInstanceError):
        r.count = 5


@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), True, "3", None])
def test_bad_values(bad):
    with pytest.raises(ValueError):
        bucketizeAcceptanceLatency([s(bad, 1, 1)], [1])


def test_missing_stage():
    with pytest.raises(ValueError, match="grading_ms"):
        bucketizeAcceptanceLatency([{"queue_wait_ms": 1, "execution_ms": 1}], [1])


@pytest.mark.parametrize("edges", [[], [2, 1], [1, 1], [-1, 2], [float("nan")]])
def test_bad_edges(edges):
    with pytest.raises(ValueError):
        bucketizeAcceptanceLatency([], edges)


def test_bad_shapes():
    with pytest.raises(TypeError):
        bucketizeAcceptanceLatency(5, [1])
    with pytest.raises(TypeError):
        bucketizeAcceptanceLatency("abc", [1])
    with pytest.raises(TypeError):
        bucketizeAcceptanceLatency([], 3)
