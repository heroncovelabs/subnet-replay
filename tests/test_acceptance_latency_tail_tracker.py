import math
import random
from dataclasses import FrozenInstanceError, dataclass

import pytest

from subnet_replay.acceptance_latency_tail_tracker import (
    TAIL_PERCENTILES,
    AcceptanceLatencyTailRecord,
    trackAcceptanceLatencyTail,
)


def sample(timestamp, latency_ms, **extra):
    return {"timestamp": timestamp, "latency_ms": latency_ms, **extra}


@dataclass
class Sample:
    timestamp: float
    latency_ms: float


def test_tail_percentiles_are_reported():
    assert TAIL_PERCENTILES == (95, 99)


def test_single_bucket_nearest_rank_and_exceedance():
    samples = [sample(10, latency) for latency in range(1, 101)]
    [record] = trackAcceptanceLatencyTail(samples, {"bucket_seconds": 60, "thresholds_ms": [50, 99, 100]})
    assert record == AcceptanceLatencyTailRecord(
        bucket_start=0.0,
        bucket_end=60.0,
        count=100,
        p95_ms=95.0,
        p99_ms=99.0,
        max_ms=100.0,
        exceedance_rates={50.0: 0.5, 99.0: 0.01, 100.0: 0.0},
    )
    assert not record.empty


def test_nearest_rank_small_bucket_never_interpolates():
    samples = [sample(0, 10), sample(1, 20), sample(2, 30)]
    [record] = trackAcceptanceLatencyTail(samples, {"bucket_seconds": 10})
    # ceil(0.95 * 3) == ceil(0.99 * 3) == 3, so both tails are the maximum.
    assert (record.p95_ms, record.p99_ms, record.max_ms) == (30.0, 30.0, 30.0)
    assert record.exceedance_rates == {}


def test_nearest_rank_rank_boundary():
    # ceil(0.95 * 20) == 19 and ceil(0.99 * 20) == 20.
    samples = [sample(0, latency) for latency in range(1, 21)]
    [record] = trackAcceptanceLatencyTail(samples, {"bucket_seconds": 1})
    assert record.p95_ms == 19.0
    assert record.p99_ms == 20.0


def test_multiple_buckets_with_empty_gap():
    samples = [sample(5, 100), sample(15, 300), sample(65, 200), sample(70, 400)]
    records = trackAcceptanceLatencyTail(samples, {"bucket_seconds": 30, "thresholds_ms": [250]})
    assert [(r.bucket_start, r.bucket_end, r.count) for r in records] == [
        (0.0, 30.0, 2),
        (30.0, 60.0, 0),
        (60.0, 90.0, 2),
    ]
    first, gap, last = records
    assert (first.p95_ms, first.p99_ms, first.max_ms) == (300.0, 300.0, 300.0)
    assert first.exceedance_rates == {250.0: 0.5}
    assert gap.empty
    assert (gap.p95_ms, gap.p99_ms, gap.max_ms) == (None, None, None)
    assert gap.exceedance_rates == {250.0: None}
    assert last.exceedance_rates == {250.0: 0.5}


def test_origin_aligns_buckets():
    samples = [sample(1_000, 5), sample(1_025, 7)]
    records = trackAcceptanceLatencyTail(samples, {"bucket_seconds": 10, "origin": 995})
    assert [(r.bucket_start, r.bucket_end, r.count) for r in records] == [
        (995.0, 1_005.0, 1),
        (1_005.0, 1_015.0, 0),
        (1_015.0, 1_025.0, 0),
        (1_025.0, 1_035.0, 1),
    ]


def test_bucket_boundaries_are_half_open():
    records = trackAcceptanceLatencyTail([sample(9.999, 1), sample(10, 2)], {"bucket_seconds": 10})
    assert [(r.bucket_start, r.count, r.max_ms) for r in records] == [(0.0, 1, 1.0), (10.0, 1, 2.0)]


def test_exceedance_is_strictly_greater_than_threshold():
    samples = [sample(0, 100), sample(0, 100), sample(0, 101), sample(0, 99)]
    [record] = trackAcceptanceLatencyTail(samples, {"bucket_seconds": 5, "thresholds_ms": [100]})
    assert record.exceedance_rates == {100.0: 0.25}


def test_thresholds_are_deduplicated_and_sorted():
    [record] = trackAcceptanceLatencyTail(
        [sample(0, 10)], {"bucket_seconds": 5, "thresholds_ms": (20, 5, 20.0, 0)}
    )
    assert list(record.exceedance_rates) == [0.0, 5.0, 20.0]
    assert record.exceedance_rates == {0.0: 1.0, 5.0: 1.0, 20.0: 0.0}


def test_objects_and_mappings_are_accepted_and_extra_keys_ignored():
    records = trackAcceptanceLatencyTail(
        [Sample(1, 4.5), sample(2, 3, miner="hotkey-123")], {"bucket_seconds": 10}
    )
    assert records[0].count == 2
    assert records[0].max_ms == 4.5
    assert "hotkey" not in repr(records)


def test_output_is_independent_of_input_order():
    rng = random.Random(1234)
    samples = [sample(rng.uniform(0, 600), rng.uniform(0, 5_000)) for _ in range(500)]
    options = {"bucket_seconds": 60, "thresholds_ms": [1_000, 4_000]}
    expected = trackAcceptanceLatencyTail(samples, options)
    shuffled = list(samples)
    rng.shuffle(shuffled)
    assert trackAcceptanceLatencyTail(shuffled, options) == expected
    assert trackAcceptanceLatencyTail(iter(reversed(samples)), options) == expected
    assert sum(r.count for r in expected) == 500
    for record in expected:
        assert record.p95_ms <= record.p99_ms <= record.max_ms


def test_empty_samples_yield_no_records():
    assert trackAcceptanceLatencyTail([], {"bucket_seconds": 60}) == []
    assert trackAcceptanceLatencyTail(iter(()), {"bucket_seconds": 60, "thresholds_ms": [1]}) == []


def test_float_bucket_width_and_signed_zero():
    [record] = trackAcceptanceLatencyTail([sample(0.0, -0.0), sample(0.25, 0)], {"bucket_seconds": 0.5})
    assert record.bucket_end == 0.5
    assert record.max_ms == 0.0 and math.copysign(1, record.max_ms) == 1


def test_record_is_frozen():
    [record] = trackAcceptanceLatencyTail([sample(0, 1)], {"bucket_seconds": 1})
    with pytest.raises(FrozenInstanceError):
        record.count = 5


@pytest.mark.parametrize("samples", [None, "abc", b"abc", {"timestamp": 0, "latency_ms": 1}, 42])
def test_rejects_non_iterable_samples(samples):
    with pytest.raises(TypeError, match="samples"):
        trackAcceptanceLatencyTail(samples, {"bucket_seconds": 1})


@pytest.mark.parametrize("bad", [None, 3, "row"])
def test_rejects_non_mapping_sample(bad):
    with pytest.raises(TypeError, match="sample 0"):
        trackAcceptanceLatencyTail([bad], {"bucket_seconds": 1})


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"latency_ms": 1}, "missing required field 'timestamp'"),
        ({"timestamp": 0}, "missing required field 'latency_ms'"),
        ({"timestamp": None, "latency_ms": 1}, "missing required field 'timestamp'"),
        ({"timestamp": True, "latency_ms": 1}, "timestamp must be a number"),
        ({"timestamp": "0", "latency_ms": 1}, "timestamp must be a number"),
        ({"timestamp": -1, "latency_ms": 1}, "timestamp must be finite and non-negative"),
        ({"timestamp": math.inf, "latency_ms": 1}, "timestamp must be finite and non-negative"),
        ({"timestamp": 0, "latency_ms": False}, "latency_ms must be a number"),
        ({"timestamp": 0, "latency_ms": -0.5}, "latency_ms must be finite and non-negative"),
        ({"timestamp": 0, "latency_ms": math.nan}, "latency_ms must be finite and non-negative"),
    ],
)
def test_rejects_malformed_samples(bad, message):
    with pytest.raises(ValueError, match=message):
        trackAcceptanceLatencyTail([sample(0, 1), bad], {"bucket_seconds": 1})


def test_rejects_sample_before_origin():
    with pytest.raises(ValueError, match="sample 0: timestamp precedes origin"):
        trackAcceptanceLatencyTail([sample(5, 1)], {"bucket_seconds": 1, "origin": 10})


@pytest.mark.parametrize("options", [None, [("bucket_seconds", 1)], 60])
def test_rejects_non_mapping_options(options):
    with pytest.raises(TypeError, match="options must be a mapping"):
        trackAcceptanceLatencyTail([], options)


@pytest.mark.parametrize(
    "options, message",
    [
        ({}, "missing required key 'bucket_seconds'"),
        ({"bucket_seconds": 0}, "bucket_seconds must be > 0"),
        ({"bucket_seconds": -1}, "bucket_seconds must be finite and non-negative"),
        ({"bucket_seconds": math.inf}, "bucket_seconds must be finite and non-negative"),
        ({"bucket_seconds": True}, "bucket_seconds must be a number"),
        ({"bucket_seconds": 1, "origin": -5}, "origin must be finite and non-negative"),
        ({"bucket_seconds": 1, "thresholds_ms": [1, -1]}, "thresholds_ms must be finite and non-negative"),
        ({"bucket_seconds": 1, "thresholds_ms": ["1"]}, "thresholds_ms must be a number"),
        ({"bucket_seconds": 1, "bucket_size": 2}, r"unknown keys \['bucket_size'\]"),
    ],
)
def test_rejects_invalid_option_values(options, message):
    with pytest.raises(ValueError, match=message):
        trackAcceptanceLatencyTail([sample(0, 1)], options)


@pytest.mark.parametrize("thresholds", [None, "100", 100, {"a": 1}])
def test_rejects_non_iterable_thresholds(thresholds):
    with pytest.raises(TypeError, match="thresholds_ms must be an iterable"):
        trackAcceptanceLatencyTail([], {"bucket_seconds": 1, "thresholds_ms": thresholds})


def test_options_validated_before_samples_consumed():
    consumed = []

    def generate():
        consumed.append(True)
        yield sample(0, 1)

    with pytest.raises(ValueError):
        trackAcceptanceLatencyTail(generate(), {"bucket_seconds": 0})
    assert consumed == []
