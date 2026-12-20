from decimal import Decimal, localcontext

import pytest

from subnet_replay.bid_dispersion_quantile_tracker import (
    NARROWING,
    STABLE,
    WIDENING,
    DispersionQuantile,
    trackBidDispersion,
)


def test_quantiles_use_linear_interpolation():
    [record] = trackBidDispersion({"w1": [1, 2, 3, 4, 5]})
    assert record == DispersionQuantile(
        window_id="w1",
        bid_count=5,
        p10=Decimal("1.4"),
        p25=Decimal(2),
        median=Decimal(3),
        p75=Decimal(4),
        p90=Decimal("4.6"),
        iqr=Decimal(2),
        iqr_change=None,
        trend=None,
    )


def test_even_count_median_interpolates_between_middle_bids():
    [record] = trackBidDispersion({"w1": [10, 20, 30, 40]})
    assert record.median == Decimal(25)
    assert record.p25 == Decimal("17.5")
    assert record.p75 == Decimal("32.5")
    assert record.iqr == Decimal(15)


def test_flags_widening_narrowing_and_stable_spreads():
    records = trackBidDispersion(
        {
            "w1": [10, 11, 12, 13, 14],
            "w2": [5, 10, 15, 20, 25],
            "w3": [15, 16, 17, 18, 19],
            "w4": [100, 101, 102, 103, 104],
        }
    )
    assert [r.window_id for r in records] == ["w1", "w2", "w3", "w4"]
    assert [r.iqr for r in records] == [Decimal(2), Decimal(10), Decimal(2), Decimal(2)]
    assert [r.iqr_change for r in records] == [None, Decimal(8), Decimal(-8), Decimal(0)]
    assert [r.trend for r in records] == [None, WIDENING, NARROWING, STABLE]


def test_tolerance_absorbs_small_changes():
    windows = {"a": [0, 4, 8], "b": [0, 5, 10], "c": [0, 2, 4]}
    strict = trackBidDispersion(windows)
    tolerant = trackBidDispersion(windows, tolerance=Decimal("1.5"))
    assert [r.trend for r in strict] == [None, WIDENING, NARROWING]
    assert [r.trend for r in tolerant] == [None, STABLE, NARROWING]


def test_change_equal_to_tolerance_is_stable():
    records = trackBidDispersion({"a": [0, 4], "b": [0, 6]}, tolerance=1)
    assert records[1].iqr_change == Decimal(1)
    assert records[1].trend == STABLE


def test_accepts_sequence_of_pairs_in_order():
    records = trackBidDispersion([("late", [1, 3]), ("early", [1, 9])])
    assert [r.window_id for r in records] == ["late", "early"]
    assert records[1].trend == WIDENING


def test_result_is_independent_of_bid_order():
    forward = trackBidDispersion({"w": [3, 1, 4, 1, 5, 9, 2, 6]})
    backward = trackBidDispersion({"w": [6, 2, 9, 5, 1, 4, 1, 3]})
    assert forward == backward


def test_single_bid_window_has_zero_spread():
    [record] = trackBidDispersion({"w": [7]})
    assert record.bid_count == 1
    assert record.p10 == record.median == record.p90 == Decimal(7)
    assert record.iqr == Decimal(0)


def test_empty_window_has_no_quantiles_and_breaks_the_trend():
    records = trackBidDispersion({"a": [1, 2, 3], "b": [], "c": [1, 5, 9]})
    empty = records[1]
    assert empty.bid_count == 0
    assert empty.p10 is empty.median is empty.p90 is empty.iqr is None
    assert empty.trend is None and empty.iqr_change is None
    assert records[2].trend is None and records[2].iqr_change is None


def test_empty_input_yields_empty_list():
    assert trackBidDispersion({}) == []
    assert trackBidDispersion([]) == []


def test_floats_are_converted_exactly_and_signed_zero_normalized():
    [record] = trackBidDispersion({"w": [0.1, 0.2, -0.0]})
    assert record.p25 == Decimal("0.05")
    assert record.median == Decimal("0.1")
    assert str(record.p10) == "0.02"


def test_results_ignore_global_decimal_context():
    windows = {"w": [Decimal("1.000000001"), Decimal("2.000000003"), Decimal(3)]}
    expected = trackBidDispersion(windows)
    with localcontext() as ctx:
        ctx.prec = 3
        assert trackBidDispersion(windows) == expected
    assert expected[0].p25 == Decimal("1.5000000020")


def test_accepts_generators_for_bids():
    [record] = trackBidDispersion({"w": (n for n in range(11))})
    assert record.p10 == Decimal(1)
    assert record.p90 == Decimal(9)


@pytest.mark.parametrize("source", [None, "abc", b"abc", 42])
def test_rejects_invalid_container(source):
    with pytest.raises(TypeError):
        trackBidDispersion(source)


@pytest.mark.parametrize(
    "pairs",
    [
        [("w",)],
        [["w", [1]]],
        [("w", [1], "extra")],
    ],
)
def test_rejects_malformed_pairs(pairs):
    with pytest.raises(ValueError, match="pair"):
        trackBidDispersion(pairs)


def test_rejects_non_string_window_id():
    with pytest.raises(TypeError, match="window_id"):
        trackBidDispersion([(1, [1])])


def test_rejects_blank_window_id():
    with pytest.raises(ValueError, match="non-empty"):
        trackBidDispersion({"  ": [1]})


def test_rejects_duplicate_window_id():
    with pytest.raises(ValueError, match="duplicate"):
        trackBidDispersion([("w", [1]), ("w", [2])])


@pytest.mark.parametrize("bids", ["123", {"a": 1}, 5, None])
def test_rejects_non_iterable_bids(bids):
    with pytest.raises(TypeError, match="bids"):
        trackBidDispersion({"w": bids})


@pytest.mark.parametrize("bid", [True, "1", None, 1j])
def test_rejects_non_numeric_bid(bid):
    with pytest.raises(TypeError, match="number"):
        trackBidDispersion({"w": [1, bid]})


@pytest.mark.parametrize(
    "bid", [-1, -0.5, float("nan"), float("inf"), Decimal("NaN"), Decimal("-Infinity")]
)
def test_rejects_negative_or_non_finite_bid(bid):
    with pytest.raises(ValueError):
        trackBidDispersion({"w": [bid]})


@pytest.mark.parametrize("tolerance", [-1, float("nan"), Decimal("Infinity")])
def test_rejects_invalid_tolerance(tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        trackBidDispersion({"w": [1]}, tolerance=tolerance)


def test_rejects_non_numeric_tolerance():
    with pytest.raises(TypeError, match="tolerance"):
        trackBidDispersion({"w": [1]}, tolerance="1")
