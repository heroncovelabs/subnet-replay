import math

import pytest

from subnet_replay.concurrency_sim import simulate_concurrency_queue


def rec(ts, lat):
    return {"ts_ms": ts, "latency_ms": lat}


def test_empty_input_returns_zeros():
    out = simulate_concurrency_queue([], max_workers=2)
    assert out == {
        "jobs": 0,
        "mean_wait_ms": 0.0,
        "max_wait_ms": 0.0,
        "peak_busy_workers": 0,
        "peak_utilization": 0.0,
        "makespan_ms": 0.0,
        "throughput_per_s": 0.0,
    }


def test_no_queueing_when_workers_sufficient():
    out = simulate_concurrency_queue([rec(0, 100), rec(0, 100)], max_workers=2)
    assert out["jobs"] == 2
    assert out["mean_wait_ms"] == 0.0
    assert out["max_wait_ms"] == 0.0
    assert out["peak_busy_workers"] == 2
    assert out["peak_utilization"] == 1.0
    assert out["makespan_ms"] == 100.0
    assert out["throughput_per_s"] == pytest.approx(2 / 0.1)


def test_single_worker_queues_fifo():
    out = simulate_concurrency_queue([rec(0, 100), rec(10, 100), rec(20, 100)], max_workers=1)
    # waits: 0, 90, 180
    assert out["mean_wait_ms"] == pytest.approx(90.0)
    assert out["max_wait_ms"] == pytest.approx(180.0)
    assert out["peak_busy_workers"] == 1
    assert out["peak_utilization"] == 1.0
    assert out["makespan_ms"] == pytest.approx(300.0)
    assert out["throughput_per_s"] == pytest.approx(3 / 0.3)


def test_peak_utilization_partial():
    # 4 workers, only 2 jobs ever overlap.
    out = simulate_concurrency_queue([rec(0, 50), rec(100, 50)], max_workers=4)
    assert out["peak_busy_workers"] == 1
    assert out["peak_utilization"] == pytest.approx(0.25)
    assert out["mean_wait_ms"] == 0.0


def test_back_to_back_jobs_do_not_overlap():
    # End at t=100 and start at t=100 must not count as concurrent.
    out = simulate_concurrency_queue([rec(0, 100), rec(100, 100)], max_workers=1)
    assert out["peak_busy_workers"] == 1
    assert out["mean_wait_ms"] == 0.0


def test_input_order_independent_and_ties_keep_input_order():
    a = [rec(5, 10), rec(0, 30), rec(0, 10)]
    b = [rec(0, 30), rec(0, 10), rec(5, 10)]
    assert simulate_concurrency_queue(a, max_workers=1) == simulate_concurrency_queue(b, max_workers=1)
    out = simulate_concurrency_queue([rec(0, 30), rec(0, 10)], max_workers=1)
    # first record (input order) runs first: second waits 30ms
    assert out["max_wait_ms"] == pytest.approx(30.0)


def test_zero_latency_jobs():
    out = simulate_concurrency_queue([rec(10, 0), rec(10, 0)], max_workers=1)
    assert out["jobs"] == 2
    assert out["makespan_ms"] == 0.0
    assert out["throughput_per_s"] == 0.0
    assert out["peak_busy_workers"] == 0
    assert out["peak_utilization"] == 0.0


def test_accepts_tuple_like_mapping_ignores_extra_keys():
    out = simulate_concurrency_queue([{"ts_ms": 0, "latency_ms": 5, "extra": "x"}], max_workers=3)
    assert out["jobs"] == 1
    assert out["makespan_ms"] == 5.0


def test_more_workers_reduce_wait():
    records = [rec(0, 100) for _ in range(4)]
    w1 = simulate_concurrency_queue(records, max_workers=1)
    w4 = simulate_concurrency_queue(records, max_workers=4)
    assert w1["mean_wait_ms"] > w4["mean_wait_ms"]
    assert w4["mean_wait_ms"] == 0.0
    assert w4["makespan_ms"] < w1["makespan_ms"]


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2", None])
def test_invalid_max_workers(bad):
    with pytest.raises(ValueError):
        simulate_concurrency_queue([rec(0, 1)], max_workers=bad)


def test_missing_timestamp_rejected():
    with pytest.raises(ValueError, match="ts_ms"):
        simulate_concurrency_queue([{"latency_ms": 1}], max_workers=1)


def test_missing_latency_rejected():
    with pytest.raises(ValueError, match="latency_ms"):
        simulate_concurrency_queue([{"ts_ms": 1}], max_workers=1)


def test_non_numeric_and_bool_rejected():
    with pytest.raises(ValueError):
        simulate_concurrency_queue([{"ts_ms": "0", "latency_ms": 1}], max_workers=1)
    with pytest.raises(ValueError):
        simulate_concurrency_queue([{"ts_ms": True, "latency_ms": 1}], max_workers=1)


def test_non_finite_rejected():
    with pytest.raises(ValueError):
        simulate_concurrency_queue([{"ts_ms": math.nan, "latency_ms": 1}], max_workers=1)
    with pytest.raises(ValueError):
        simulate_concurrency_queue([{"ts_ms": 0, "latency_ms": math.inf}], max_workers=1)


def test_negative_latency_rejected():
    with pytest.raises(ValueError, match="negative"):
        simulate_concurrency_queue([rec(0, -1)], max_workers=1)


def test_deterministic_repeat():
    records = [rec(i * 7 % 50, (i * 13) % 40) for i in range(30)]
    assert simulate_concurrency_queue(records, max_workers=3) == simulate_concurrency_queue(records, max_workers=3)
