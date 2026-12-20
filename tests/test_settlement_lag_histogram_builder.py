import dataclasses
import math
import random
from types import SimpleNamespace

import pytest

from subnet_replay.settlement_lag_histogram_builder import (
    LAG_PERCENTILES,
    LagBucket,
    SettlementLagHistogram,
    buildSettlementLagHistogram,
)


def _event(lag, submitted=1_700_000_000):
    return {"submitted_at": submitted, "settled_at": submitted + lag}


def test_buckets_lags_into_contiguous_half_open_ranges():
    events = [_event(lag) for lag in (0, 4, 5, 9, 12, 27)]
    histogram = buildSettlementLagHistogram(events, 5)
    assert isinstance(histogram, SettlementLagHistogram)
    assert histogram.bucket_seconds == 5.0
    assert histogram.buckets == (
        LagBucket(0.0, 5.0, 2),
        LagBucket(5.0, 10.0, 2),
        LagBucket(10.0, 15.0, 1),
        LagBucket(15.0, 20.0, 0),
        LagBucket(20.0, 25.0, 0),
        LagBucket(25.0, 30.0, 1),
    )
    assert sum(bucket.count for bucket in histogram.buckets) == histogram.settled_count == 6


def test_percentiles_are_nearest_rank_observed_lags():
    histogram = buildSettlementLagHistogram([_event(lag) for lag in range(1, 101)], 10)
    assert LAG_PERCENTILES == (50, 90, 99)
    assert (histogram.p50_s, histogram.p90_s, histogram.p99_s) == (50.0, 90.0, 99.0)
    assert histogram.max_s == 100.0
    assert [bucket.count for bucket in histogram.buckets] == [9] + [10] * 9 + [1]


def test_small_sample_percentiles():
    histogram = buildSettlementLagHistogram([_event(3), _event(1), _event(2)], 1)
    assert (histogram.p50_s, histogram.p90_s, histogram.p99_s, histogram.max_s) == (
        2.0,
        3.0,
        3.0,
        3.0,
    )


def test_fractional_bucket_width_and_float_timestamps():
    events = [{"submitted_at": 10.0, "settled_at": 10.25}, {"submitted_at": 2.5, "settled_at": 3.75}]
    histogram = buildSettlementLagHistogram(events, 0.5)
    assert histogram.buckets == (
        LagBucket(0.0, 0.5, 1),
        LagBucket(0.5, 1.0, 0),
        LagBucket(1.0, 1.5, 1),
    )
    assert histogram.max_s == 1.25


def test_unsettled_events_are_counted_without_lag():
    events = [
        {"submitted_at": 100},
        {"submitted_at": 100, "settled_at": None},
        _event(7),
    ]
    histogram = buildSettlementLagHistogram(events, 5)
    assert histogram.settled_count == 1
    assert histogram.unsettled_count == 2
    assert histogram.event_count == 3
    assert histogram.buckets == (LagBucket(0.0, 5.0, 0), LagBucket(5.0, 10.0, 1))


def test_empty_and_all_unsettled_inputs():
    empty = buildSettlementLagHistogram([], 60)
    assert empty.buckets == ()
    assert empty.event_count == 0
    assert (empty.p50_s, empty.p90_s, empty.p99_s, empty.max_s) == (None, None, None, None)

    unsettled = buildSettlementLagHistogram(iter([{"submitted_at": 1}]), 60)
    assert unsettled.buckets == ()
    assert unsettled.unsettled_count == 1
    assert unsettled.max_s is None


def test_accepts_objects_and_generators_and_ignores_extra_fields():
    events = (
        SimpleNamespace(submitted_at=0, settled_at=lag, memo="ignored") for lag in (1, 2)
    )
    histogram = buildSettlementLagHistogram(events, 1)
    assert [bucket.count for bucket in histogram.buckets] == [0, 1, 1]
    assert "memo" not in str(histogram.to_dict())


def test_result_is_independent_of_event_order():
    rng = random.Random(1234)
    events = [_event(rng.randint(0, 500), submitted=rng.randint(0, 10_000)) for _ in range(200)]
    expected = buildSettlementLagHistogram(events, 25)
    for _ in range(5):
        rng.shuffle(events)
        assert buildSettlementLagHistogram(events, 25) == expected


def test_to_dict_has_fixed_key_order():
    payload = buildSettlementLagHistogram([_event(3), {"submitted_at": 0}], 2).to_dict()
    assert list(payload) == [
        "bucket_seconds",
        "event_count",
        "settled_count",
        "unsettled_count",
        "buckets",
        "p50_s",
        "p90_s",
        "p99_s",
        "max_s",
    ]
    assert payload["buckets"] == [
        {"lower_s": 0.0, "upper_s": 2.0, "count": 0},
        {"lower_s": 2.0, "upper_s": 4.0, "count": 1},
    ]


def test_histogram_is_frozen():
    histogram = buildSettlementLagHistogram([_event(1)], 1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        histogram.max_s = 0.0


@pytest.mark.parametrize("width", [0, -1, math.inf, math.nan, True, "5", None])
def test_rejects_invalid_bucket_seconds(width):
    with pytest.raises(ValueError, match="bucketSeconds"):
        buildSettlementLagHistogram([_event(1)], width)


@pytest.mark.parametrize("events", [None, "abc", b"abc", {"submitted_at": 1}, 42])
def test_rejects_non_iterable_events(events):
    with pytest.raises(TypeError, match="events must be"):
        buildSettlementLagHistogram(events, 1)


@pytest.mark.parametrize("event", [None, "event", 3, 1.5])
def test_rejects_scalar_events(event):
    with pytest.raises(TypeError, match="event 0 must be a mapping or object"):
        buildSettlementLagHistogram([event], 1)


@pytest.mark.parametrize(
    "event, message",
    [
        ({"settled_at": 5}, "missing required field 'submitted_at'"),
        ({"submitted_at": "1"}, "submitted_at must be epoch seconds"),
        ({"submitted_at": True}, "submitted_at must be epoch seconds"),
        ({"submitted_at": -1}, "submitted_at must be finite and non-negative"),
        ({"submitted_at": math.nan}, "submitted_at must be finite and non-negative"),
        ({"submitted_at": 1, "settled_at": math.inf}, "settled_at must be finite"),
        ({"submitted_at": 10, "settled_at": 9}, "settled_at precedes submitted_at"),
    ],
)
def test_rejects_malformed_events(event, message):
    with pytest.raises(ValueError, match=message):
        buildSettlementLagHistogram([_event(1), event], 1)
    with pytest.raises(ValueError, match="event 1"):
        buildSettlementLagHistogram([_event(1), event], 1)
