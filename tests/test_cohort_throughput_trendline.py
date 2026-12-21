"""Tests for the accepted-delivery throughput trendline."""

import pytest

from subnet_replay.cohort_throughput_trendline import (
    DAILY,
    HOURLY,
    TIER_PRIVATE,
    TIER_PUBLIC,
    compute_throughput_trendline,
)

H = 3600
D = 86400


def rec(ts, tier=TIER_PUBLIC, accepted=1):
    return {"timestamp": ts, "tier": tier, "accepted": accepted}


def hourly(tier, counts):
    return [rec(i * H, tier, c) for i, c in enumerate(counts) if c]


def test_empty_input():
    out = compute_throughput_trendline([])
    assert set(out) == {TIER_PUBLIC, TIER_PRIVATE}
    assert out[TIER_PUBLIC].points == ()
    assert out[TIER_PUBLIC].slope is None
    assert out[TIER_PUBLIC].drops == ()


def test_bucketing_and_zero_fill():
    out = compute_throughput_trendline([rec(10), rec(20), rec(3 * H + 5, TIER_PRIVATE, 4)])
    pub = out[TIER_PUBLIC]
    assert [p.accepted for p in pub.points] == [2, 0, 0, 0]
    assert [p.bucket_start for p in pub.points] == [0, H, 2 * H, 3 * H]
    assert [p.accepted for p in out[TIER_PRIVATE].points] == [0, 0, 0, 4]


def test_daily_granularity():
    out = compute_throughput_trendline([rec(5), rec(D - 1), rec(D + 1)], granularity=DAILY)
    assert [p.accepted for p in out[TIER_PUBLIC].points] == [2, 1]


def test_slope():
    out = compute_throughput_trendline(hourly(TIER_PUBLIC, [1, 2, 3, 4]))
    assert out[TIER_PUBLIC].slope == pytest.approx(1.0)
    assert out[TIER_PRIVATE].slope == pytest.approx(0.0)


def test_sustained_drop_detected_for_one_tier_only():
    records = hourly(TIER_PUBLIC, [10, 10, 10, 2, 1, 10, 10]) + hourly(TIER_PRIVATE, [5] * 7)
    out = compute_throughput_trendline(records)
    drops = out[TIER_PUBLIC].drops
    assert len(drops) == 1
    d = drops[0]
    assert (d.start, d.end, d.length) == (3 * H, 4 * H, 2)
    assert d.baseline == 10
    assert d.mean_accepted == 1.5
    assert out[TIER_PRIVATE].drops == ()


def test_single_bucket_dip_not_sustained():
    out = compute_throughput_trendline(hourly(TIER_PUBLIC, [10, 10, 10, 1, 10, 10]))
    assert out[TIER_PUBLIC].drops == ()


def test_min_run_one_flags_dip():
    out = compute_throughput_trendline(hourly(TIER_PUBLIC, [10, 10, 10, 1, 10, 10]), min_run=1)
    assert len(out[TIER_PUBLIC].drops) == 1


def test_drop_to_zero_and_trailing_run():
    records = hourly(TIER_PRIVATE, [6, 6, 6]) + [rec(5 * H, TIER_PUBLIC, 1)]
    out = compute_throughput_trendline(records)
    drop = out[TIER_PRIVATE].drops[0]
    assert drop.length == 3 and drop.mean_accepted == 0 and drop.start == 3 * H


def test_not_enough_baseline():
    out = compute_throughput_trendline(hourly(TIER_PUBLIC, [10, 1, 1]))
    assert out[TIER_PUBLIC].drops == ()


def test_deterministic_and_input_order_independent():
    records = hourly(TIER_PUBLIC, [10, 10, 10, 2, 1])
    a = compute_throughput_trendline(records)
    b = compute_throughput_trendline(list(reversed(records)))
    assert a == b


def test_object_records_and_default_accepted():
    class R:
        timestamp = 0
        tier = TIER_PRIVATE

    out = compute_throughput_trendline([R()])
    assert out[TIER_PRIVATE].points[0].accepted == 1


@pytest.mark.parametrize(
    "bad, exc",
    [
        ({"tier": TIER_PUBLIC}, ValueError),
        ({"timestamp": 0}, ValueError),
        (rec(-1), ValueError),
        (rec(float("nan")), ValueError),
        (rec(True), TypeError),
        (rec("0"), TypeError),
        (rec(0, "other"), ValueError),
        (rec(0, accepted=-1), ValueError),
        (rec(0, accepted=True), TypeError),
        (rec(0, accepted=1.5), TypeError),
    ],
)
def test_invalid_records(bad, exc):
    with pytest.raises(exc):
        compute_throughput_trendline([bad])


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        ({"granularity": "weekly"}, ValueError),
        ({"baseline_window": 0}, ValueError),
        ({"baseline_window": 1.5}, TypeError),
        ({"min_run": 0}, ValueError),
        ({"drop_fraction": 0}, ValueError),
        ({"drop_fraction": 1.5}, ValueError),
        ({"drop_fraction": "x"}, TypeError),
    ],
)
def test_invalid_parameters(kwargs, exc):
    with pytest.raises(exc):
        compute_throughput_trendline([], **kwargs)


@pytest.mark.parametrize("bad", [None, "abc", b"x", {"a": 1}, 5])
def test_invalid_records_container(bad):
    with pytest.raises(TypeError):
        compute_throughput_trendline(bad)


def test_hourly_default_constant():
    assert HOURLY == "hourly"
