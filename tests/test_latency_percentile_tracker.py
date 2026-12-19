import math
import random
from dataclasses import FrozenInstanceError, dataclass
from datetime import datetime, timedelta, timezone

import pytest

from subnet_replay.latency_percentile_tracker import (
    PERCENTILES,
    LatencyTracker,
    PhaseWindowStats,
    track_latency_percentiles,
)


def sample(phase, timestamp, latency_ms):
    return {"phase": phase, "timestamp": timestamp, "latency_ms": latency_ms}


@dataclass
class Sample:
    phase: str
    timestamp: float
    latency_ms: float


def by_phase_window(rows):
    return {(row.phase, row.window_start, row.window_end): row for row in rows}


def test_happy_path_percentiles_for_one_phase_in_one_window():
    samples = [
        sample("setup", 1.0, 10.0),
        sample("setup", 2.0, 20.0),
        sample("setup", 3.0, 30.0),
        sample("setup", 4.0, 40.0),
    ]
    [row] = track_latency_percentiles(samples, windows=[(0, 10)])
    assert row == PhaseWindowStats(
        phase="setup",
        window_start=0.0,
        window_end=10.0,
        count=4,
        p50=20.0,
        p90=40.0,
        p95=40.0,
        p99=40.0,
        regression_flags={"p50": False, "p90": False, "p95": False, "p99": False},
        regression=False,
    )
    assert row.percentiles() == {"p50": 20.0, "p90": 40.0, "p95": 40.0, "p99": 40.0}
    assert not row.empty


def test_nearest_rank_is_an_observed_value_never_interpolated():
    # n=10: ranks ceil(0.5*10)=5, ceil(0.9*10)=9, ceil(0.95*10)=10, ceil(0.99*10)=10
    samples = [sample("p", float(t), float(v)) for t, v in enumerate(range(1, 11))]
    [row] = track_latency_percentiles(samples, windows=[(0, 100)])
    assert (row.p50, row.p90, row.p95, row.p99) == (5.0, 9.0, 10.0, 10.0)
    observed = {s["latency_ms"] for s in samples}
    assert {row.p50, row.p90, row.p95, row.p99} <= observed


@pytest.mark.parametrize(
    ("latencies", "expected"),
    [
        ([42.0], (42.0, 42.0, 42.0, 42.0)),
        ([1.0, 2.0], (1.0, 2.0, 2.0, 2.0)),
        ([1.0, 2.0, 3.0], (2.0, 3.0, 3.0, 3.0)),
        ([5.0, 1.0, 3.0, 2.0, 4.0], (3.0, 5.0, 5.0, 5.0)),
        (list(range(1, 101)), (50.0, 90.0, 95.0, 99.0)),
    ],
)
def test_nearest_rank_ranks(latencies, expected):
    samples = [sample("p", float(i), v) for i, v in enumerate(latencies)]
    [row] = track_latency_percentiles(samples, windows=[(0, 1000)])
    assert (row.p50, row.p90, row.p95, row.p99) == expected
    assert row.count == len(latencies)


def test_percentile_order_independent_within_window():
    latencies = [17.0, 3.0, 99.0, 42.0, 8.0, 55.0, 21.0]
    samples = [sample("p", float(i), v) for i, v in enumerate(latencies)]
    forward = track_latency_percentiles(samples, windows=[(0, 10)])
    backward = track_latency_percentiles(list(reversed(samples)), windows=[(0, 10)])
    assert forward == backward


def test_percentiles_tracked_independently_per_phase():
    samples = [
        sample("setup", 1.0, 10.0),
        sample("verify", 1.0, 100.0),
        sample("setup", 2.0, 20.0),
        sample("verify", 2.0, 200.0),
    ]
    rows = track_latency_percentiles(samples, windows=[(0, 10)])
    assert [r.phase for r in rows] == ["setup", "verify"]
    assert (rows[0].count, rows[0].p50, rows[0].p99) == (2, 10.0, 20.0)
    assert (rows[1].count, rows[1].p50, rows[1].p99) == (2, 100.0, 200.0)


def test_multiple_windows_are_ordered_and_isolated():
    samples = [
        sample("setup", 1.0, 10.0),
        sample("setup", 2.0, 20.0),
        sample("setup", 11.0, 30.0),
        sample("setup", 12.0, 40.0),
    ]
    rows = track_latency_percentiles(samples, windows=[(10, 20), (0, 10)])
    assert [(r.window_start, r.window_end) for r in rows] == [(0.0, 10.0), (10.0, 20.0)]
    first, second = rows
    assert (first.count, first.p50, first.p99) == (2, 10.0, 20.0)
    assert (second.count, second.p50, second.p99) == (2, 30.0, 40.0)


def test_window_bounds_are_half_open():
    samples = [
        sample("setup", 0.0, 1.0),
        sample("setup", 9.999, 2.0),
        sample("setup", 10.0, 3.0),
        sample("setup", 20.0, 4.0),
    ]
    rows = by_phase_window(track_latency_percentiles(samples, windows=[(0, 10), (10, 20)]))
    assert rows[("setup", 0.0, 10.0)].count == 2
    # 10.0 belongs to the second window, 20.0 belongs to neither.
    assert rows[("setup", 10.0, 20.0)].count == 1
    assert rows[("setup", 10.0, 20.0)].p50 == 3.0
    assert rows[("setup", 10.0, 20.0)].p99 == 3.0


def test_sample_outside_all_windows_is_ignored():
    samples = [sample("setup", 50.0, 5.0)]
    rows = track_latency_percentiles(samples, windows=[(0, 10)])
    [row] = rows
    assert row.count == 0 and row.empty
    assert row.p50 is None and row.p90 is None and row.p95 is None and row.p99 is None
    assert row.percentiles() == {"p50": None, "p90": None, "p95": None, "p99": None}


def test_empty_window_has_no_percentiles_and_no_regression():
    samples = [sample("setup", 1.0, 10.0), sample("setup", 15.0, 20.0)]
    rows = by_phase_window(track_latency_percentiles(samples, windows=[(0, 10), (10, 12), (12, 20)]))
    empty = rows[("setup", 10.0, 12.0)]
    assert empty == PhaseWindowStats(
        phase="setup",
        window_start=10.0,
        window_end=12.0,
        count=0,
        p50=None,
        p90=None,
        p95=None,
        p99=None,
        regression_flags={"p50": False, "p90": False, "p95": False, "p99": False},
        regression=False,
    )
    assert empty.empty
    # Later windows still compare against the last non-empty window.
    later = rows[("setup", 12.0, 20.0)]
    assert later.regression is True
    assert later.regression_flags == {"p50": True, "p90": True, "p95": True, "p99": True}


def test_phase_with_no_samples_in_any_window_still_emits_empty_windows():
    samples = [sample("setup", 100.0, 10.0)]
    rows = track_latency_percentiles(samples, windows=[(0, 10), (10, 20)])
    assert [(r.phase, r.count) for r in rows] == [("setup", 0), ("setup", 0)]


def test_empty_samples_yield_no_rows():
    assert track_latency_percentiles([], windows=[(0, 10)]) == []
    assert track_latency_percentiles(iter(()), windows=[(0, 10)]) == []


def test_regression_flag_true_when_any_percentile_rises():
    samples = [
        sample("setup", 1.0, 10.0),
        sample("setup", 2.0, 10.0),
        sample("setup", 11.0, 10.0),
        sample("setup", 12.0, 30.0),
    ]
    rows = track_latency_percentiles(samples, windows=[(0, 10), (10, 20)])
    first, second = rows
    assert first.regression is False and first.regression_flags == {
        "p50": False,
        "p90": False,
        "p95": False,
        "p99": False,
    }
    # p50 stays 10.0 while the upper percentiles jump to 30.0.
    assert second.regression_flags == {"p50": False, "p90": True, "p95": True, "p99": True}
    assert second.regression is True


def test_regression_flag_false_on_improvement_and_on_equal_values():
    samples = [
        sample("setup", 1.0, 50.0),
        sample("setup", 2.0, 50.0),
        sample("setup", 11.0, 50.0),
        sample("setup", 12.0, 50.0),
        sample("setup", 21.0, 5.0),
        sample("setup", 22.0, 5.0),
    ]
    rows = track_latency_percentiles(samples, windows=[(0, 10), (10, 20), (20, 30)])
    assert [(r.regression, r.regression_flags) for r in rows] == [
        (False, {"p50": False, "p90": False, "p95": False, "p99": False}),
        (False, {"p50": False, "p90": False, "p95": False, "p99": False}),
        (False, {"p50": False, "p90": False, "p95": False, "p99": False}),
    ]


def test_regression_is_per_phase_and_compared_to_previous_window_only():
    samples = [
        sample("a", 1.0, 10.0),
        sample("b", 1.0, 10.0),
        sample("a", 11.0, 100.0),
        sample("b", 11.0, 5.0),
        sample("a", 21.0, 50.0),
        sample("b", 21.0, 5.0),
    ]
    rows = by_phase_window(track_latency_percentiles(samples, windows=[(0, 10), (10, 20), (20, 30)]))
    assert rows[("a", 10.0, 20.0)].regression is True
    assert rows[("b", 10.0, 20.0)].regression is False
    # 50 < 100, so the third window is an improvement versus the second.
    assert rows[("a", 20.0, 30.0)].regression is False
    assert rows[("b", 20.0, 30.0)].regression is False


def test_regression_flag_partial_percentile_rise():
    # n=20: ranks are ceil(0.5*20)=10, ceil(0.9*20)=18, ceil(0.95*20)=19,
    # ceil(0.99*20)=20, so only p99 observes the outlier.
    first_window = list(range(1, 20)) + [20]
    second_window = list(range(1, 20)) + [100]
    samples = [sample("p", 100.0 + 0.1 * t, float(v)) for t, v in enumerate(first_window)]
    samples += [sample("p", 110.0 + 0.1 * t, float(v)) for t, v in enumerate(second_window)]
    rows = track_latency_percentiles(samples, windows=[(100, 110), (110, 120)])
    first, second = rows
    assert (first.p50, first.p90, first.p95, first.p99) == (10.0, 18.0, 19.0, 20.0)
    assert (second.p50, second.p90, second.p95, second.p99) == (10.0, 18.0, 19.0, 100.0)
    assert second.regression_flags == {"p50": False, "p90": False, "p95": False, "p99": True}
    assert second.regression is True


def test_deterministic_for_any_sample_order():
    rng = random.Random(1234)
    samples = [
        sample(f"phase-{i % 3}", float(i % 17), float(rng.randint(0, 500)))
        for i in range(60)
    ]
    windows = [(0, 10), (10, 20), (20, 30)]
    expected = track_latency_percentiles(samples, windows=windows)
    for _ in range(5):
        shuffled = list(samples)
        rng.shuffle(shuffled)
        assert track_latency_percentiles(shuffled, windows=windows) == expected
    assert track_latency_percentiles(samples, windows=list(reversed(windows))) == expected


def test_window_order_is_normalized_to_ascending_start():
    samples = [sample("setup", 1.0, 10.0), sample("setup", 11.0, 20.0)]
    rows = track_latency_percentiles(samples, windows=[(10, 20), (0, 10)])
    assert [(r.window_start, r.window_end) for r in rows] == [(0.0, 10.0), (10.0, 20.0)]
    assert rows[1].regression is True


def test_width_window_cuts_span_into_consecutive_buckets():
    samples = [
        sample("setup", 100.0, 1.0),
        sample("setup", 105.0, 2.0),
        sample("setup", 110.0, 3.0),
        sample("setup", 125.0, 4.0),
    ]
    rows = track_latency_percentiles(samples, windows=[10])
    assert [(r.window_start, r.window_end, r.count) for r in rows] == [
        (100.0, 110.0, 2),
        (110.0, 120.0, 1),
        (120.0, 130.0, 1),
    ]
    assert rows[0].p50 == 1.0
    assert rows[1].p50 == 3.0
    assert rows[2].p50 == 4.0


def test_single_width_equal_to_timedelta():
    samples = [sample("setup", 0.0, 1.0), sample("setup", 60.0, 2.0)]
    by_num = track_latency_percentiles(samples, windows=[60.0])
    by_delta = track_latency_percentiles(samples, windows=[timedelta(minutes=1)])
    assert by_num == by_delta
    assert [(r.window_start, r.window_end) for r in by_num] == [(0.0, 60.0), (60.0, 120.0)]


def test_width_window_with_empty_samples():
    assert track_latency_percentiles([], windows=[10]) == []


def test_accepts_objects_and_datetimes():
    samples = [
        Sample("setup", 1.0, 10.0),
        Sample("setup", 2.0, 20.0),
    ]
    rows = track_latency_percentiles(samples, windows=[(0, 10)])
    assert rows[0].count == 2 and rows[0].p50 == 10.0
    naive = datetime(2026, 1, 1, 0, 5, 0)
    aware = datetime(2026, 1, 1, 0, 5, 0, tzinfo=timezone.utc)
    start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(2026, 1, 1, 0, 10, 0, tzinfo=timezone.utc)
    rows_a = track_latency_percentiles([sample("p", naive, 5.0)], windows=[(start, end)])
    rows_b = track_latency_percentiles([sample("p", aware, 5.0)], windows=[(start.timestamp(), end.timestamp())])
    assert rows_a == rows_b
    assert rows_a[0].count == 1


def test_accepts_int_latencies_and_timestamps():
    [row] = track_latency_percentiles([sample("p", 2, 7)], windows=[(0, 10)])
    assert row.count == 1
    assert row.p50 == 7.0 and isinstance(row.p50, float)


def test_accepts_generator_inputs():
    samples = (sample("p", float(i), float(i)) for i in range(3))
    [row] = track_latency_percentiles(samples, windows=((0, 10),))
    assert row.count == 3


def test_zero_latency_is_valid():
    samples = [sample("p", 1.0, 0.0), sample("p", 2.0, 0.0)]
    [row] = track_latency_percentiles(samples, windows=[(0, 10)])
    assert row.p50 == 0.0 and row.p99 == 0.0


def test_phase_window_stats_is_frozen():
    [row] = track_latency_percentiles([sample("p", 1.0, 1.0)], windows=[(0, 10)])
    with pytest.raises(FrozenInstanceError):
        row.p50 = 5.0


def test_tracker_accumulates_and_snapshots():
    tracker = LatencyTracker(windows=[(0, 10), (10, 20)])
    tracker.add(sample("setup", 1.0, 10.0))
    tracker.add(sample("verify", 2.0, 20.0))
    tracker.add(sample("setup", 11.0, 30.0))
    assert tracker.phases() == ("setup", "verify")
    rows = tracker.snapshot()
    assert [(r.phase, r.window_start, r.window_end) for r in rows] == [
        ("setup", 0.0, 10.0),
        ("verify", 0.0, 10.0),
        ("setup", 10.0, 20.0),
        ("verify", 10.0, 20.0),
    ]
    assert rows[2].count == 1 and rows[2].p50 == 30.0 and rows[2].regression is True
    assert rows[3].count == 0 and rows[3].p50 is None
    # snapshot() does not mutate state
    assert tracker.snapshot() == rows


def test_tracker_extend_matches_function():
    samples = [sample("p", 1.0, 10.0), sample("p", 11.0, 20.0)]
    tracker = LatencyTracker(windows=[(0, 10), (10, 20)])
    assert tracker.extend(samples) is tracker
    assert tracker.snapshot() == track_latency_percentiles(samples, windows=[(0, 10), (10, 20)])


def test_tracker_with_width_computes_effective_windows():
    tracker = LatencyTracker(windows=[20])
    assert tracker.windows == ()
    tracker.extend([sample("p", 5.0, 1.0), sample("p", 21.0, 2.0)])
    assert tracker.windows == ((5.0, 25.0),)
    # 21.0 lies in the first bucket [5, 25)
    assert [r.count for r in tracker.snapshot()] == [2]
    tracker.add(sample("p", 25.0, 3.0))
    assert tracker.windows == ((5.0, 25.0), (25.0, 45.0))
    assert [r.count for r in tracker.snapshot()] == [2, 1]


def test_tracker_empty_snapshot():
    tracker = LatencyTracker(windows=[(0, 10)])
    assert tracker.snapshot() == []
    assert tracker.phases() == ()
    assert tracker.windows == ((0.0, 10.0),)


def test_tracker_add_does_not_retain_sample_mapping():
    original = sample("p", 1.0, 10.0)
    tracker = LatencyTracker(windows=[(0, 10)])
    tracker.add(original)
    original["latency_ms"] = 999.0
    [row] = tracker.snapshot()
    assert row.p50 == 10.0


def test_tracker_add_validates_and_indexes_errors():
    tracker = LatencyTracker(windows=[(0, 10)])
    tracker.add(sample("p", 1.0, 10.0))
    with pytest.raises(ValueError, match="sample 1"):
        tracker.add(sample("p", 2.0, -1.0))


def test_sample_extra_fields_are_ignored():
    extra = sample("p", 1.0, 5.0)
    extra["contact"] = "secret@example.com"
    [row] = track_latency_percentiles([extra], windows=[(0, 10)])
    assert row.p50 == 5.0


@pytest.mark.parametrize("samples", [None, "abc", b"abc", {"phase": "p"}])
def test_rejects_non_iterable_samples(samples):
    with pytest.raises(TypeError):
        track_latency_percentiles(samples, windows=[(0, 10)])


@pytest.mark.parametrize("phase", ["", "   ", 7, None])
def test_rejects_invalid_phase(phase):
    with pytest.raises(ValueError, match="sample 0"):
        track_latency_percentiles([sample(phase, 1.0, 1.0)], windows=[(0, 10)])


@pytest.mark.parametrize("field", ["phase", "timestamp", "latency_ms"])
def test_rejects_missing_field(field):
    item = sample("p", 1.0, 1.0)
    del item[field]
    with pytest.raises(ValueError, match=f"sample 1: missing required field '{field}'"):
        track_latency_percentiles([sample("p", 1.0, 1.0), item], windows=[(0, 10)])


@pytest.mark.parametrize("value", [None, "1.0", True])
def test_rejects_invalid_latency_type(value):
    with pytest.raises(ValueError, match="latency_ms"):
        track_latency_percentiles([sample("p", 1.0, value)], windows=[(0, 10)])


@pytest.mark.parametrize("value", [-0.5, math.nan, math.inf, -math.inf])
def test_rejects_invalid_latency_value(value):
    with pytest.raises(ValueError, match="latency_ms"):
        track_latency_percentiles([sample("p", 1.0, value)], windows=[(0, 10)])


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf, True, "1.0"])
def test_rejects_invalid_timestamp(value):
    with pytest.raises(ValueError, match="timestamp"):
        track_latency_percentiles([sample("p", value, 1.0)], windows=[(0, 10)])


def test_rejects_non_mapping_sample():
    with pytest.raises(ValueError, match="sample 0: missing required field 'phase'"):
        track_latency_percentiles([42], windows=[(0, 10)])


def test_rejects_samples_not_mappings_or_objects_for_windows_tuple():
    class Bare:
        pass

    with pytest.raises(ValueError, match="missing required field"):
        track_latency_percentiles([Bare()], windows=[(0, 10)])


@pytest.mark.parametrize("windows", [None, "abc", b"abc", {"0": "10"}])
def test_rejects_non_iterable_windows(windows):
    with pytest.raises(TypeError):
        track_latency_percentiles([], windows=windows)


@pytest.mark.parametrize("width", [0, -1, 0.0, math.nan, math.inf, -math.inf])
def test_rejects_invalid_width(width):
    with pytest.raises(ValueError, match="width"):
        track_latency_percentiles([], windows=[width])


@pytest.mark.parametrize("width", [True, False, "10", None])
def test_rejects_non_numeric_width(width):
    with pytest.raises(TypeError, match="window 0"):
        track_latency_percentiles([], windows=[width])


def test_rejects_non_positive_timedelta_width():
    with pytest.raises(ValueError, match="width"):
        track_latency_percentiles([], windows=[timedelta(0)])


def test_rejects_multiple_width_definitions():
    with pytest.raises(ValueError, match="single width"):
        track_latency_percentiles([], windows=[10, 20])


def test_rejects_mixed_width_and_bounds():
    with pytest.raises(ValueError, match="width"):
        track_latency_percentiles([], windows=[10, (0, 10)])


@pytest.mark.parametrize("window", [(5, 5), (10, 5)])
def test_rejects_empty_or_reversed_bounds(window):
    with pytest.raises(ValueError, match="end must be > start"):
        track_latency_percentiles([], windows=[window])


@pytest.mark.parametrize("window", [(0,), (0, 1, 2), "ab"])
def test_rejects_bad_window_shape(window):
    with pytest.raises(TypeError, match="window 0"):
        track_latency_percentiles([], windows=[window])


def test_bare_number_window_is_treated_as_width():
    samples = [sample("p", 0.0, 1.0), sample("p", 5.0, 2.0)]
    rows = track_latency_percentiles(samples, windows=[42])
    assert [(r.window_start, r.window_end) for r in rows] == [(0.0, 42.0)]


@pytest.mark.parametrize("window", [(-1, 10), (0, math.inf), (0, math.nan)])
def test_rejects_invalid_window_bounds(window):
    with pytest.raises(ValueError, match="window 0"):
        track_latency_percentiles([], windows=[window])


def test_validates_windows_before_consuming_samples():
    def explode():
        raise AssertionError("samples must not be consumed")
        yield  # pragma: no cover

    generator = explode()
    with pytest.raises(ValueError, match="window 0"):
        track_latency_percentiles(generator, windows=[(10, 5)])


def test_regression_flags_are_real_bools():
    samples = [sample("p", 1.0, 1.0), sample("p", 11.0, 2.0)]
    rows = track_latency_percentiles(samples, windows=[(0, 10), (10, 20)])
    for row in rows:
        assert all(type(flag) is bool for flag in row.regression_flags.values())
        assert type(row.regression) is bool


def test_percentiles_constant_order():
    assert PERCENTILES == (50, 90, 95, 99)


def test_windows_accept_lists_as_bounds():
    samples = [sample("p", 1.0, 1.0)]
    rows = track_latency_percentiles(samples, windows=[[0, 10]])
    assert rows[0].count == 1
