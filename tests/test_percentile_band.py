import math
import random

import pytest

from subnet_replay import TraceRecord
from subnet_replay.percentile_band import compute_rolling_bands


def recs(latencies):
    return [{"latency_ms": latency} for latency in latencies]


def brute_force_bands(latencies, window_size):
    bands = []
    for index in range(len(latencies)):
        start = max(0, index - window_size + 1)
        ordered = sorted(float(v) for v in latencies[start : index + 1])
        n = len(ordered)
        bands.append(
            {
                "index": index,
                "window_start": start,
                "window_end": index,
                "count": n,
                "p50": ordered[math.ceil(0.5 * n) - 1],
                "p95": ordered[math.ceil(0.95 * n) - 1],
            }
        )
    return bands


def test_empty_records_yield_no_bands():
    assert compute_rolling_bands([]) == []
    assert compute_rolling_bands(iter(())) == []


def test_single_record_band():
    assert compute_rolling_bands(recs([42.5])) == [
        {"index": 0, "window_start": 0, "window_end": 0, "count": 1, "p50": 42.5, "p95": 42.5}
    ]


def test_warm_up_then_full_sliding_window():
    bands = compute_rolling_bands(recs([10, 30, 20, 40, 50]), window_size=3)
    assert [(b["window_start"], b["window_end"], b["count"]) for b in bands] == [
        (0, 0, 1),
        (0, 1, 2),
        (0, 2, 3),
        (1, 3, 3),
        (2, 4, 3),
    ]
    assert [b["p50"] for b in bands] == [10.0, 10.0, 20.0, 30.0, 40.0]
    assert [b["p95"] for b in bands] == [10.0, 30.0, 30.0, 40.0, 50.0]


def test_nearest_rank_on_full_default_window():
    bands = compute_rolling_bands(recs(range(1, 21)))
    last = bands[-1]
    assert last["count"] == 20
    assert last["p50"] == 10.0
    assert last["p95"] == 19.0


def test_default_window_size_is_twenty():
    bands = compute_rolling_bands(recs(range(25)))
    assert bands[19]["window_start"] == 0
    assert bands[20]["window_start"] == 1
    assert bands[24] == {"index": 24, "window_start": 5, "window_end": 24, "count": 20, "p50": 14.0, "p95": 23.0}


def test_window_size_one_tracks_each_record():
    latencies = [5, 1, 9, 3]
    bands = compute_rolling_bands(recs(latencies), window_size=1)
    assert [b["p50"] for b in bands] == [5.0, 1.0, 9.0, 3.0]
    assert [b["p95"] for b in bands] == [5.0, 1.0, 9.0, 3.0]
    assert all(b["count"] == 1 for b in bands)


def test_window_larger_than_records_never_slides():
    bands = compute_rolling_bands(recs([3, 1, 2]), window_size=100)
    assert all(b["window_start"] == 0 for b in bands)
    assert bands[-1]["count"] == 3


def test_duplicates_expire_correctly():
    bands = compute_rolling_bands(recs([7, 7, 7, 1, 1, 1]), window_size=3)
    assert [b["p50"] for b in bands] == [7.0, 7.0, 7.0, 7.0, 1.0, 1.0]
    assert [b["p95"] for b in bands] == [7.0, 7.0, 7.0, 7.0, 7.0, 1.0]


def test_input_order_is_preserved_not_sorted():
    forward = compute_rolling_bands(recs([1, 2, 100]), window_size=2)
    backward = compute_rolling_bands(recs([100, 2, 1]), window_size=2)
    assert [b["p95"] for b in forward] == [1.0, 2.0, 100.0]
    assert [b["p95"] for b in backward] == [100.0, 100.0, 2.0]


def test_matches_brute_force_on_seeded_data():
    rng = random.Random(1234)
    latencies = [round(rng.uniform(0, 500), 3) for _ in range(300)]
    for window_size in (1, 2, 7, 20, 64):
        assert compute_rolling_bands(recs(latencies), window_size=window_size) == brute_force_bands(
            latencies, window_size
        )


def test_results_are_deterministic_and_inputs_untouched():
    records = recs([12.0, 3.5, 99.0, 0.0, 41.25])
    snapshot = [dict(r) for r in records]
    first = compute_rolling_bands(records, window_size=2)
    second = compute_rolling_bands(records, window_size=2)
    assert first == second
    assert records == snapshot


def test_accepts_trace_records_and_generators():
    records = [TraceRecord(76, "quote", "d", 200, latency, 0.0) for latency in (8.0, 2.0, 5.0)]
    from_list = compute_rolling_bands(records, window_size=2)
    from_gen = compute_rolling_bands((r for r in records), window_size=2)
    assert from_list == from_gen
    assert [b["p50"] for b in from_list] == [8.0, 2.0, 2.0]


def test_int_latencies_are_returned_as_floats():
    band = compute_rolling_bands(recs([3]))[0]
    assert isinstance(band["p50"], float) and isinstance(band["p95"], float)


@pytest.mark.parametrize("window_size", [0, -1, 2.0, "20", None, True, False])
def test_invalid_window_size_rejected(window_size):
    with pytest.raises(ValueError, match="window_size"):
        compute_rolling_bands(recs([1]), window_size=window_size)


def test_window_size_validated_before_records_consumed():
    consumed = []

    def gen():
        consumed.append(True)
        yield {"latency_ms": 1}

    with pytest.raises(ValueError):
        compute_rolling_bands(gen(), window_size=0)
    assert consumed == []


@pytest.mark.parametrize("records", [None, "abc", b"abc", {"latency_ms": 1}])
def test_non_iterable_records_rejected(records):
    with pytest.raises(TypeError):
        compute_rolling_bands(records)


def test_missing_latency_rejected():
    with pytest.raises(ValueError, match="record 1: missing required field 'latency_ms'"):
        compute_rolling_bands([{"latency_ms": 1}, {"method": "x"}])
    with pytest.raises(ValueError, match="record 0"):
        compute_rolling_bands([object()])


@pytest.mark.parametrize("value", ["12", None, True, [1]])
def test_non_numeric_latency_rejected(value):
    with pytest.raises(TypeError, match="record 0: latency_ms"):
        compute_rolling_bands([{"latency_ms": value}])


@pytest.mark.parametrize("value", [-0.001, -5, math.nan, math.inf, -math.inf, 10**400])
def test_out_of_range_latency_rejected(value):
    with pytest.raises(ValueError, match="record 0: latency_ms must be finite and >= 0"):
        compute_rolling_bands([{"latency_ms": value}])


def test_zero_latency_allowed():
    assert compute_rolling_bands(recs([0, 0]))[-1]["p95"] == 0.0
