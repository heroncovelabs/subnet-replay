"""Tests for the price-per-accepted-unit trendline (pure Decimal stdlib)."""

import dataclasses
import decimal
import math
import random
from decimal import Decimal
from types import SimpleNamespace

import pytest

from subnet_replay.price_per_accepted_unit_trendline import (
    DEFAULT_TITLE,
    DIVISION_PRECISION,
    PRICE_DECIMAL_PLACES,
    SLOPE_DECIMAL_PLACES,
    SLOPE_PRECISION,
    SPARK_LEVELS,
    TREND_DECREASING,
    TREND_FLAT,
    TREND_INCREASING,
    TREND_UNKNOWN,
    PriceTrendline,
    TracePoint,
    TrendPoint,
    compute_price_per_accepted_trendline,
    render_trendline,
)


def point(period, spend, accepted, **extra):
    return {"period": period, "spend_usd": spend, "accepted_units": accepted, **extra}


POINTS = [
    point("2026-01", 10, 10),  # 1.00
    point("2026-02", 12, 8),  # 1.50
    point("2026-03", 15, 12),  # 1.25
    point("2026-04", 4, 0),  # no accepted units
]


# ---------------------------------------------------------------- happy path


def test_happy_path_prices_and_least_squares_slope():
    rows = compute_price_per_accepted_trendline(POINTS)
    assert [row.period for row in rows] == ["2026-01", "2026-02", "2026-03", "2026-04"]
    assert [row.price_per_accepted_unit for row in rows] == [
        Decimal(1),
        Decimal("1.5"),
        Decimal("1.25"),
        None,
    ]
    # Priced positions are x=0,1,2 (the zero-accepted period is skipped), so
    # x_mean=1, y_mean=1.25, Sxx=2, Sxy=0.25 and the slope is exactly 0.125.
    assert [row.trend_slope for row in rows] == [Decimal("0.125")] * 4
    assert [row.trend_value for row in rows] == [
        Decimal("1.125"),
        Decimal("1.25"),
        Decimal("1.375"),
        Decimal("1.5"),
    ]
    assert [row.index for row in rows] == [0, 1, 2, 3]
    assert rows.trend_slope == Decimal("0.125")
    assert rows.trend_direction == TREND_INCREASING
    assert rows.priced_count == 3
    assert rows.priced_prices == (Decimal(1), Decimal("1.5"), Decimal("1.25"))


def test_spend_and_accepted_units_are_carried_through_as_decimals():
    rows = compute_price_per_accepted_trendline(POINTS)
    assert rows[0] == TrendPoint(
        period="2026-01",
        spend_usd=Decimal(10),
        accepted_units=10,
        price_per_accepted_unit=Decimal(1),
        trend_slope=Decimal("0.125"),
        label=None,
        index=0,
        trend_value=Decimal("1.125"),
    )
    assert rows[3].spend_usd == Decimal(4)
    assert rows[3].accepted_units == 0
    assert rows[3].zero_accepted and not rows[3].priced
    assert rows[0].zero_accepted is False and rows[0].priced is True
    assert rows[0].display_label == "2026-01"


def test_result_behaves_like_a_tuple_of_immutable_points():
    rows = compute_price_per_accepted_trendline(POINTS)
    assert isinstance(rows, PriceTrendline)
    assert isinstance(rows, tuple) is False
    assert len(rows) == 4 and rows[1] is rows.points[1]
    assert tuple(rows) == rows.points
    assert list(reversed(rows)) == [rows[3], rows[2], rows[1], rows[0]]
    assert rows == compute_price_per_accepted_trendline(POINTS)
    assert rows == rows.points
    assert rows != tuple(reversed(rows.points))
    with pytest.raises(dataclasses.FrozenInstanceError):
        rows[0].period = "changed"  # type: ignore[misc]


def test_empty_input_returns_empty_trendline():
    for empty in ([], (), iter(()), (p for p in [])):
        rows = compute_price_per_accepted_trendline(empty)
        assert rows == () and len(rows) == 0
        assert rows.trend_slope is None
        assert rows.trend_direction == TREND_UNKNOWN
        assert rows.priced_count == 0
        assert rows.priced_prices == ()


def test_accepts_tracepoints_mappings_and_attribute_objects_alike():
    records = [
        TracePoint("a", Decimal("2"), 2),
        point("b", 3, 1),
        SimpleNamespace(period="c", spend_usd=Decimal("6"), accepted_units=3, label="third"),
    ]
    rows = compute_price_per_accepted_trendline(records)
    assert [row.period for row in rows] == ["a", "b", "c"]
    assert [row.price_per_accepted_unit for row in rows] == [Decimal(1), Decimal(3), Decimal(2)]
    # x=0,1,2; y=1,3,2 -> slope 0.5
    assert rows.trend_slope == Decimal("0.5")
    assert [row.display_label for row in rows] == ["a", "b", "third"]
    assert rows[0].label is None and rows[2].label == "third"


def test_generators_are_consumed_and_input_records_are_not_mutated():
    records = [dict(item) for item in POINTS]
    snapshot = [dict(item) for item in records]
    rows = compute_price_per_accepted_trendline(record for record in records)
    assert records == snapshot
    assert len(rows) == len(POINTS)
    assert compute_price_per_accepted_trendline(iter(POINTS)) == rows


def test_repeated_calls_and_input_types_give_identical_results():
    first = compute_price_per_accepted_trendline(POINTS)
    second = compute_price_per_accepted_trendline(tuple(POINTS))
    assert first == second
    assert render_trendline(first) == render_trendline(second)


# ----------------------------------------------------------- decimal arithmetic


def test_division_uses_local_precision_and_ignores_global_context():
    records = [point("w1", Decimal("0.1"), 3), point("w2", Decimal("2"), 3)]
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_DOWN
        small = compute_price_per_accepted_trendline(records)
    assert small[0].price_per_accepted_unit == Decimal("0.03333333333333333333333333333")
    assert small[1].price_per_accepted_unit == Decimal("0.6666666666666666666666666667")
    assert len(small[0].price_per_accepted_unit.as_tuple().digits) == DIVISION_PRECISION
    plain = compute_price_per_accepted_trendline(records)
    assert small == plain
    assert small.trend_slope == Decimal("0.6333333333333333333333333333")
    # The caller's context is restored untouched.
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_DOWN
        compute_price_per_accepted_trendline(records)
        assert ctx.prec == 3 and ctx.rounding == decimal.ROUND_DOWN


def test_constants_match_the_documented_contract():
    assert DIVISION_PRECISION == 28
    assert SLOPE_PRECISION == 28
    assert PRICE_DECIMAL_PLACES == 4
    assert SLOPE_DECIMAL_PLACES == 4
    assert SPARK_LEVELS[0] != SPARK_LEVELS[-1] and len(set(SPARK_LEVELS)) == len(SPARK_LEVELS)
    assert DEFAULT_TITLE == "Price per accepted unit trendline"
    assert {TREND_INCREASING, TREND_DECREASING, TREND_FLAT, TREND_UNKNOWN} == {
        "increasing",
        "decreasing",
        "flat",
        "unknown",
    }


def test_float_spend_is_converted_through_shortest_repr():
    rows = compute_price_per_accepted_trendline([point("w1", 0.1, 1), point("w2", 0.1 + 0.2, 1)])
    assert rows[0].spend_usd == Decimal("0.1")
    assert rows[1].spend_usd == Decimal("0.30000000000000004")
    assert rows[0].price_per_accepted_unit == Decimal("0.1")
    assert rows[1].price_per_accepted_unit == Decimal("0.30000000000000004")
    assert rows.trend_slope == Decimal("0.20000000000000004")


def test_decimal_spend_keeps_scale_and_int_spend_is_exact():
    rows = compute_price_per_accepted_trendline(
        [point("w1", Decimal("2.50"), 2), point("w2", 7, 2), point("w3", Decimal("0.00"), 2)]
    )
    assert rows[0].spend_usd == Decimal("2.50")
    assert rows[1].spend_usd == Decimal(7)
    assert [row.price_per_accepted_unit for row in rows] == [Decimal("1.25"), Decimal("3.5"), Decimal("0")]
    assert rows[2].price_per_accepted_unit == 0 and not rows[2].price_per_accepted_unit.is_signed()


def test_zero_spend_counts_as_a_zero_price_and_participates_in_the_fit():
    rows = compute_price_per_accepted_trendline([point("w1", 0, 4), point("w2", 8, 4)])
    assert rows[0].price_per_accepted_unit == Decimal(0)
    assert rows[0].priced and not rows[0].zero_accepted
    assert rows[1].price_per_accepted_unit == Decimal(2)
    assert rows.trend_slope == Decimal(2)
    assert rows.trend_direction == TREND_INCREASING
    assert [row.trend_value for row in rows] == [Decimal(0), Decimal(2)]


def test_huge_and_tiny_values_do_not_overflow_default_precision():
    huge = [point("w1", Decimal("1e30"), 1), point("w2", Decimal("2e30"), 1)]
    rows = compute_price_per_accepted_trendline(huge)
    assert rows[0].price_per_accepted_unit == Decimal("1e30")
    assert rows.trend_slope == Decimal("1e30")
    assert rows.trend_direction == TREND_INCREASING
    tiny = [point("w1", Decimal("1e-30"), 1), point("w2", Decimal("3e-30"), 1)]
    rows = compute_price_per_accepted_trendline(tiny)
    assert rows[0].price_per_accepted_unit == Decimal("1e-30")
    assert rows[1].price_per_accepted_unit == Decimal("3e-30")
    assert rows.trend_slope == Decimal("2e-30")
    text = render_trendline(rows)
    assert "e-" not in text.lower() and "+0.000000" in text

    with decimal.localcontext() as ctx:
        ctx.prec = 1
        assert compute_price_per_accepted_trendline(huge).trend_slope == Decimal("1e30")


def test_trend_rounding_is_half_even_at_slope_precision():
    # Exact price difference 1/3: the slope is rounded once to 28 digits.
    rows = compute_price_per_accepted_trendline([point("w1", 0, 1), point("w2", 1, 3)])
    third = Decimal("0.3333333333333333333333333333")
    assert rows[0].price_per_accepted_unit == 0
    assert rows[1].price_per_accepted_unit == third
    assert rows.trend_slope == third
    # 2/3 rounds up, 1/3 rounds down.
    rows = compute_price_per_accepted_trendline([point("w1", 0, 1), point("w2", 2, 3)])
    assert rows.trend_slope == Decimal("0.6666666666666666666666666667")
    # A tiny repeat also rounds half-even: 1e-29 * 5 / 10 = 5e-30 ends in an
    # even digit and stays, while 1.5e-29 ends up at 2e-29.
    tiny = compute_price_per_accepted_trendline([point("w1", 0, 1), point("w2", Decimal("1.5e-28"), 1)])
    assert tiny.trend_slope == Decimal("1.5e-28")


# ----------------------------------------------------------------- edge cases


def test_single_priced_point_has_no_slope():
    rows = compute_price_per_accepted_trendline([point("only", 5, 2)])
    assert rows[0].price_per_accepted_unit == Decimal("2.5")
    assert rows[0].trend_slope is None
    assert rows[0].trend_value is None
    assert rows.trend_slope is None and rows.trend_direction == TREND_UNKNOWN
    assert rows.priced_count == 1
    text = render_trendline(rows)
    assert "direction: unknown | slope: n/a" in text
    assert text.splitlines()[-1].split()[3:] == ["2.5000", "n/a", "-", "@" * 12]


def test_only_zero_accepted_points_never_divide_by_zero():
    records = [point("w1", 0.1 + 0.2, 0), point("w2", 0, 0)]
    rows = compute_price_per_accepted_trendline(records)
    assert [row.price_per_accepted_unit for row in rows] == [None, None]
    assert [row.spend_usd for row in rows] == [Decimal("0.30000000000000004"), Decimal(0)]
    assert rows.trend_slope is None
    assert [row.accepted_units for row in rows] == [0, 0]
    assert rows.trend_slope is None
    assert rows.priced_count == 0 and rows.priced_prices == ()
    text = render_trendline(rows)
    lines = text.splitlines()
    assert lines[1] == "direction: unknown | slope: n/a"
    assert lines[-2].split()[1:4] == ["0.30", "0", "n/a"]
    assert lines[-1].split()[1:4] == ["0.00", "0", "n/a"]
    assert lines[-1].split()[4:] == ["n/a", "-"]
    assert lines[-2].split()[4:] == ["n/a", "-"]
    assert lines[-1].rstrip().endswith("-")


def test_zero_accepted_points_are_skipped_by_the_fit_but_keep_their_index():
    records = [point("w1", 0, 0), point("w2", 2, 1), point("w3", 1, 0), point("w4", 6, 1)]
    rows = compute_price_per_accepted_trendline(records)
    # Priced points sit at x=1 and x=3 with prices 2 and 6, so slope is 2;
    # unpriced periods still carry the fitted value as a forecast.
    assert rows.trend_slope == Decimal(2)
    assert [row.trend_value for row in rows] == [Decimal(0), Decimal(2), Decimal(4), Decimal(6)]
    assert [row.index for row in rows] == [0, 1, 2, 3]
    assert [row.price_per_accepted_unit for row in rows] == [None, Decimal(2), None, Decimal(6)]


def test_flat_series_has_exact_zero_slope():
    rows = compute_price_per_accepted_trendline([point("w1", 3, 3), point("w2", 6, 6), point("w3", 0, 0)])
    assert rows.trend_slope == Decimal(0)
    assert rows.trend_direction == TREND_FLAT
    assert rows[2].price_per_accepted_unit is None
    assert [row.trend_value for row in rows] == [Decimal(1)] * 3
    flat = compute_price_per_accepted_trendline([point("a", 0.1, 1), point("b", 0.1, 1)])
    assert "direction: flat | slope: +0.0000" in render_trendline(flat)
    # A hand-built TracePoint carries no computed slope.
    assert "direction: unknown | slope: n/a" in render_trendline(
        [TracePoint("a", Decimal("0.1"), 1), TracePoint("b", Decimal("0.1"), 1)]
    )


def test_decreasing_series_reports_negative_slope():
    rows = compute_price_per_accepted_trendline([point("w1", 8, 1), point("w2", 4, 2), point("w3", 0, 1)])
    assert [row.price_per_accepted_unit for row in rows] == [Decimal(8), Decimal(2), Decimal(0)]
    assert rows.trend_slope == Decimal(-4)
    assert rows.trend_direction == TREND_DECREASING
    assert [row.trend_value for row in rows] == [
        Decimal("7.333333333333333333333333333"),
        Decimal("3.333333333333333333333333333"),
        Decimal("-0.6666666666666666666666666667"),
    ]
    text = render_trendline(rows)
    assert "direction: decreasing | slope: -4.0000" in text
    cells = [line.split() for line in text.splitlines()[4:]]
    assert [cell[-2] for cell in cells] == ["v", "v", "v"]


def test_least_squares_factorises_the_exact_price_fraction():
    # Prices 1/3, 2/3, 4/3 at x=0,1,2: slope = (sum (x-1)(y-ymean)) / 2.
    records = [point("w1", 1, 3), point("w2", 2, 3), point("w3", 4, 3)]
    rows = compute_price_per_accepted_trendline(records)
    assert rows[0].price_per_accepted_unit == Decimal("0.3333333333333333333333333333")
    assert rows[1].price_per_accepted_unit == Decimal("0.6666666666666666666666666667")
    assert rows[2].price_per_accepted_unit == Decimal("1.333333333333333333333333333")
    # Exact prices are 1/3, 2/3, 4/3; mean 7/9; Sxy = 0 + 1*(2/3-7/9) + 2*(4/3-7/9)
    # = -1/9 + 10/9 = 1; Sxx = 2; slope = 1/2 exactly.
    assert rows.trend_slope == Decimal("0.5")


def test_unsorted_periods_and_duplicate_period_names_keep_input_order():
    records = [point("2026-03", 30, 10), point("2026-01", 10, 10), point("2026-02", 20, 10)]
    rows = compute_price_per_accepted_trendline(records)
    assert [row.period for row in rows] == ["2026-03", "2026-01", "2026-02"]
    assert [row.price_per_accepted_unit for row in rows] == [Decimal(3), Decimal(1), Decimal(2)]
    assert [row.index for row in rows] == [0, 1, 2]
    assert rows.trend_slope == Decimal("-0.5")
    duplicate = compute_price_per_accepted_trendline([point("same", 1, 1), point("same", 3, 1)])
    assert [row.period for row in duplicate] == ["same", "same"]
    assert duplicate.trend_slope == Decimal(2)


def test_labels_override_the_period_in_display_but_not_in_identity():
    rows = compute_price_per_accepted_trendline(
        [point("2026-01", 1, 1, label="January"), point("2026-02", 3, 1, label=None)]
    )
    assert [row.period for row in rows] == ["2026-01", "2026-02"]
    assert [row.display_label for row in rows] == ["January", "2026-02"]
    assert rows[0].label == "January" and rows[1].label is None
    text = render_trendline(rows)
    assert "January" in text and "2026-01" not in text


def test_extra_private_fields_never_leak_into_results_or_rendered_text():
    secret = "reserve-" + "hunter2"
    records = [
        point("w1", 1, 1, reserve_formula=f"{secret}*1.37", margin_pct=42),
        point("w2", 2, 1, private_bid="0.0042"),
    ]
    rows = compute_price_per_accepted_trendline(records)
    text = repr(rows) + render_trendline(rows)
    for forbidden in (secret, "reserve_formula", "margin_pct", "private_bid", "1.37", "0.0042"):
        assert forbidden not in text
    assert "42" not in repr(rows)


def test_tracepoint_validation_and_read_only_fields():
    tp = TracePoint("w1", 3, 2)
    assert tp.spend_usd == Decimal(3) and tp.accepted_units == 2
    assert tp.price_per_accepted_unit == Decimal("1.5")
    assert tp.trend_slope is None and tp.label is None and tp.display_label == "w1"
    assert TracePoint("w1", Decimal("2.50"), 2).spend_usd == Decimal("2.50")
    assert TracePoint("w1", 0.5, 2).spend_usd == Decimal("0.5")
    assert TracePoint("w1", 5, 0).price_per_accepted_unit is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        tp.period = "w2"  # type: ignore[misc]
    assert TracePoint(period="  w 1  ", spend_usd=0, accepted_units=0).period == "w 1"


def test_tracepoint_with_an_existing_slope_is_accepted_and_ignored_by_compute():
    tp = TracePoint("w1", 10, 10, trend_slope=Decimal("99"), label="first")
    rows = compute_price_per_accepted_trendline([tp, point("w2", 20, 10)])
    assert rows.trend_slope == Decimal(1)
    assert rows[0].label == "first" and rows[0].spend_usd == Decimal(10)
    assert render_trendline([tp]) is not None  # direct rendering without recomputation


def test_results_do_not_depend_on_the_caller_locale_or_cwd(tmp_path, monkeypatch):
    first = compute_price_per_accepted_trendline(POINTS)
    monkeypatch.chdir(tmp_path)
    assert compute_price_per_accepted_trendline(POINTS) == first
    assert render_trendline(first) == render_trendline(compute_price_per_accepted_trendline(POINTS))


# ------------------------------------------------------------ render_trendline


def test_render_happy_path_is_exact_and_ends_with_a_newline():
    rows = compute_price_per_accepted_trendline(POINTS)
    expected = (
        "Price per accepted unit trendline\n"
        "direction: increasing | slope: +0.1250 USD per accepted unit per period\n"
        "period   spend USD  accepted  price USD  trend  dir           bar\n"
        "-------  ---------  --------  ---------  -----  ---  ------------\n"
        "2026-01      10.00        10     1.0000   1.12   ^              .\n"
        "2026-02      12.00         8     1.5000   1.25   ^   @@@@@@@@@@@@\n"
        "2026-03      15.00        12     1.2500   1.38   ^         ======\n"
        "2026-04       4.00         0        n/a   1.50   ^\n"
    )
    assert render_trendline(rows) == expected
    assert render_trendline(rows).endswith("\n")
    assert rows.render() == expected


def test_render_title_is_used_verbatim_and_custom_title_is_supported():
    rows = compute_price_per_accepted_trendline(POINTS[:2])
    text = render_trendline(rows, title="Nightly replay")
    assert text.splitlines()[0] == "Nightly replay"
    assert rows.render(title="Nightly replay") == text
    assert render_trendline(rows).splitlines()[0] == DEFAULT_TITLE


def test_render_empty_trendline():
    text = render_trendline(compute_price_per_accepted_trendline([]))
    assert text == "Price per accepted unit trendline\ndirection: unknown | slope: n/a\nno data\n"
    assert render_trendline([]) == text


def test_render_each_row_has_the_same_number_of_cells():
    rows = compute_price_per_accepted_trendline(
        [point("a" * 30, 1234567, 1), point("b", 0.125, 4), point("c", 1, 0), point("d", 2, 1)]
    )
    lines = render_trendline(rows).splitlines()
    assert len(lines) == 4 + len(rows)
    body = lines[4:]
    assert len(body) == len(rows)
    for line in body:
        assert line.rstrip() == line
    assert body[1].split()[0] == "b"
    assert "0.0312" in body[1] and "0.031?" not in body[1]


def test_render_formats_tiny_slopes_with_more_digits_and_never_scientific():
    rows = compute_price_per_accepted_trendline(
        [point("w1", Decimal("1.000000"), 1), point("w2", Decimal("1.000001"), 1)]
    )
    assert rows.trend_slope == Decimal("0.000001")
    text = render_trendline(rows)
    assert "slope: +0.000001 USD per accepted unit per period" in text
    assert "0.0000" in text  # the 4-digit price column is unaffected
    assert "e-" not in text.lower() and "E-" not in text


def test_render_huge_values_are_plain_fixed_point():
    rows = compute_price_per_accepted_trendline(
        [point("w1", Decimal("1e25"), 1), point("w2", Decimal("1.5e25"), 1)]
    )
    text = render_trendline(rows)
    assert "e+" not in text.lower() and "e-" not in text.lower()
    assert "slope: +" + "5" + "0" * 24 + ".0000" in text
    assert "n/a" not in text


def test_render_zero_price_and_zero_spend_with_accepted_units():
    rows = compute_price_per_accepted_trendline([point("free", 0, 5), point("paid", 10, 5)])
    text = render_trendline(rows)
    body = text.splitlines()[4:]
    assert "0.0000" in body[0] and "2.0000" in body[1]
    assert body[0].rstrip().endswith(".")
    assert body[1].rstrip().endswith("@" * 12)


def test_render_single_priced_point_fills_its_bar_and_marks_no_slope():
    rows = compute_price_per_accepted_trendline([point("only", 3, 2)])
    lines = render_trendline(rows).splitlines()
    assert lines[1] == "direction: unknown | slope: n/a"
    row = lines[-1].split()
    assert row[0] == "only" and row[1] == "3.00" and row[2] == "2" and row[3] == "1.5000"
    assert row[4:] == ["n/a", "-", "@" * 12]


def test_render_flat_prices_and_equal_spend_use_a_mid_level_bar():
    rows = compute_price_per_accepted_trendline(
        [point("w1", 2, 2), point("w2", 4, 4), point("w3", 1, 1), point("w4", 5, 0)]
    )
    lines = render_trendline(rows).splitlines()
    assert lines[1].startswith("direction: flat | slope: +0.0000")
    mid = SPARK_LEVELS[len(SPARK_LEVELS) // 2] * 12
    assert lines[4].endswith(mid) and lines[5].endswith(mid) and lines[6].endswith(mid)
    assert lines[7].rstrip().endswith("=")  # zero-accepted row keeps the arrow, no bar


def test_render_bars_grow_with_price_and_are_never_empty_for_priced_rows():
    records = [point(f"w{i}", i * 10, 10) for i in range(1, 7)]
    rows = compute_price_per_accepted_trendline(records)
    lines = render_trendline(rows).splitlines()[4:]
    bars = [line.split()[-1] for line in lines]
    assert [len(bar) for bar in bars] == sorted(len(bar) for bar in bars)
    assert len(bars[0]) == 1 and len(bars[-1]) == 12
    assert all(0 < len(bar) <= 12 for bar in bars)
    assert all(set(bar) <= set(SPARK_LEVELS) for bar in bars)


def test_render_period_labels_with_spaces_and_control_characters_are_sanitised():
    records = [
        point("evil\x00row\nnext", 1, 1, label="line1\nline2\x1b[31mred"),
        point("  padded\tperiod  ", 2, 1),
    ]
    rows = compute_price_per_accepted_trendline(records)
    assert rows[0].display_label == "line1 line2 [31mred"
    assert rows[1].period == "padded period"
    text = render_trendline(rows, title="head\nline")
    assert text.splitlines()[0] == "head line"
    assert len(text.splitlines()) == 6
    assert "\x1b" not in text and "\x00" not in text and "\r" not in text
    assert "padded period" in text


def test_render_after_reordering_points_changes_only_the_numbers_that_depend_on_order():
    rows = compute_price_per_accepted_trendline(POINTS)
    reversed_rows = compute_price_per_accepted_trendline(list(reversed(POINTS)))
    # Reversing priced points keeps the magnitude of a balanced least-squares
    # slope but flips its sign; the zero-accepted point stays unpriced.
    assert rows.trend_slope == Decimal("0.125")
    assert reversed_rows.trend_slope == Decimal("-0.125")
    assert "direction: decreasing | slope: -0.1250" in render_trendline(reversed_rows)
    assert [row.period for row in reversed_rows] == [item["period"] for item in reversed(POINTS)]


# -------------------------------------------------------------- validation: compute


@pytest.mark.parametrize("bad", [None, "abc", b"abc", {"period": "w1"}, 7, 1.5, object()])
def test_points_must_be_an_iterable_of_records(bad):
    with pytest.raises(TypeError, match="points must be an iterable"):
        compute_price_per_accepted_trendline(bad)


@pytest.mark.parametrize(
    "record, error, message",
    [
        ({}, ValueError, "missing required field 'period'"),
        ({"spend_usd": 1, "accepted_units": 1}, ValueError, "missing required field 'period'"),
        ({"period": "w1", "accepted_units": 1}, ValueError, "missing required field 'spend_usd'"),
        ({"period": "w1", "spend_usd": 1}, ValueError, "missing required field 'accepted_units'"),
        (point("", 1, 1), ValueError, "period"),
        (point("   ", 1, 1), ValueError, "period"),
        (point(7, 1, 1), ValueError, "period"),
        (point(None, 1, 1), ValueError, "period"),
        (point("w1", "1", 1), TypeError, "spend_usd"),
        (point("w1", True, 1), TypeError, "spend_usd"),
        (point("w1", None, 1), TypeError, "spend_usd"),
        (point("w1", -0.01, 1), ValueError, "non-negative"),
        (point("w1", Decimal("-1"), 1), ValueError, "non-negative"),
        (point("w1", float("nan"), 1), ValueError, "finite"),
        (point("w1", float("inf"), 1), ValueError, "finite"),
        (point("w1", float("-inf"), 1), ValueError, "finite"),
        (point("w1", Decimal("NaN"), 1), ValueError, "finite"),
        (point("w1", Decimal("-Infinity"), 1), ValueError, "finite"),
        (point("w1", Decimal("sNaN"), 1), ValueError, "finite"),
        (point("w1", 1, True), TypeError, "accepted_units"),
        (point("w1", 1, 1.0), TypeError, "accepted_units"),
        (point("w1", 1, "1"), TypeError, "accepted_units"),
        (point("w1", 1, None), TypeError, "accepted_units"),
        (point("w1", 1, -1), ValueError, "non-negative"),
        (point("w1", 1, 1, label=7), TypeError, "label"),
    ],
)
def test_malformed_points_raise_with_their_index(record, error, message):
    records = [point("ok", 1, 1), record]
    with pytest.raises(error, match=message) as excinfo:
        compute_price_per_accepted_trendline(records)
    assert "point 1" in str(excinfo.value)


def test_the_offending_index_is_reported_and_later_records_are_not_read():
    class Exploding(dict):
        def get(self, *args, **kwargs):
            raise AssertionError("must not be read after a failure")

    with pytest.raises(ValueError, match="point 2"):
        compute_price_per_accepted_trendline([point("a", 1, 1), point("b", 1, 0), point("c", -1, 1)])
    with pytest.raises(ValueError, match="point 1"):
        compute_price_per_accepted_trendline([point("a", 1, 1), point("b", -1, 1), Exploding()])


def test_attribute_objects_supply_the_same_validation():
    class Record:
        def __init__(self, **fields):
            self.__dict__.update(fields)

    rows = compute_price_per_accepted_trendline(
        [Record(period="w1", spend_usd=2, accepted_units=2), Record(period="w2", spend_usd=4, accepted_units=2)]
    )
    assert [row.price_per_accepted_unit for row in rows] == [Decimal(1), Decimal(2)]
    assert rows.trend_slope == Decimal(1)
    with pytest.raises(ValueError, match="missing required field 'accepted_units'"):
        compute_price_per_accepted_trendline([Record(period="w1", spend_usd=2)])
    with pytest.raises(TypeError, match="spend_usd"):
        compute_price_per_accepted_trendline([Record(period="w1", spend_usd="2", accepted_units=1)])


# ------------------------------------------------------------- validation: dataclasses


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"period": "", "spend_usd": 1, "accepted_units": 1}, ValueError),
        ({"period": " ", "spend_usd": 1, "accepted_units": 1}, ValueError),
        ({"period": 3, "spend_usd": 1, "accepted_units": 1}, ValueError),
        ({"period": "w1", "spend_usd": "1", "accepted_units": 1}, TypeError),
        ({"period": "w1", "spend_usd": True, "accepted_units": 1}, TypeError),
        ({"period": "w1", "spend_usd": -1, "accepted_units": 1}, ValueError),
        ({"period": "w1", "spend_usd": float("nan"), "accepted_units": 1}, ValueError),
        ({"period": "w1", "spend_usd": Decimal("Infinity"), "accepted_units": 1}, ValueError),
        ({"period": "w1", "spend_usd": 1, "accepted_units": True}, TypeError),
        ({"period": "w1", "spend_usd": 1, "accepted_units": 2.0}, TypeError),
        ({"period": "w1", "spend_usd": 1, "accepted_units": -2}, ValueError),
        ({"period": "w1", "spend_usd": 1, "accepted_units": 1, "trend_slope": "0.5"}, TypeError),
        ({"period": "w1", "spend_usd": 1, "accepted_units": 1, "trend_slope": float("inf")}, ValueError),
        ({"period": "w1", "spend_usd": 1, "accepted_units": 1, "trend_slope": True}, TypeError),
        ({"period": "w1", "spend_usd": 1, "accepted_units": 1, "label": 5}, TypeError),
    ],
)
def test_tracepoint_rejects_invalid_values(kwargs, error):
    with pytest.raises(error):
        TracePoint(**kwargs)


def test_tracepoint_slope_accepts_negative_values_and_zero():
    assert TracePoint("w1", 1, 1, trend_slope=-1).trend_slope == Decimal(-1)
    assert TracePoint("w1", 1, 1, trend_slope=0).trend_slope == Decimal(0)
    assert TracePoint("w1", 1, 1, trend_slope=0.5).trend_slope == Decimal("0.5")


@pytest.mark.parametrize(
    "bad, name",
    [
        (None, "title"),
        (b"title", "title"),
        ("points", "points"),
        (b"points", "points"),
        ({"period": "w1"}, "points"),
        (7, "points"),
        ([point("w1", 1, 1)], "point 0"),
        (["not a point"], "point 0"),
        (list(compute_price_per_accepted_trendline(POINTS)) + [{"period": "x"}], "point 4"),
    ],
)
def test_render_rejects_bad_arguments(bad, name):
    with pytest.raises(TypeError, match=name):
        if name == "title":
            render_trendline(POINTS, title=bad)
        else:
            render_trendline(bad)


def test_render_accepts_hand_built_points_and_generators():
    points = [TracePoint("a", Decimal(1), 1, trend_slope=Decimal("0.25")), TracePoint("b", Decimal(2), 1, trend_slope=Decimal("0.25"))]
    text = render_trendline(point_ for point_ in points)
    assert "direction: increasing | slope: +0.2500" in text
    lines = text.splitlines()
    assert [line.split()[:4] for line in lines[-2:]] == [["a", "1.00", "1", "1.0000"], ["b", "2.00", "1", "2.0000"]]
    assert lines[-2].split()[4:] == ["n/a", "^", "."]
    assert lines[-1].split()[4:] == ["n/a", "^", "@" * 12]
    assert render_trendline(points) == text


def test_output_is_deterministic_and_independent_of_dict_insertion_order():
    first = compute_price_per_accepted_trendline(POINTS)
    reordered = [
        {key: item[key] for key in reversed(list(item))} for item in POINTS
    ]
    second = compute_price_per_accepted_trendline(reordered)
    assert first == second
    assert render_trendline(first) == render_trendline(second)
    assert math.isfinite(float(first.trend_slope))


# ------------------------------------------------------- randomised properties


def _reference_slope(prices):
    """Naive float least squares for comparison against the exact Fraction fit."""
    xs = [i for i, value in enumerate(prices) if value is not None]
    if len(xs) < 2:
        return None
    n = len(xs)
    sx = sum(xs)
    sy = sum(float(prices[i]) for i in xs)
    sxx = sum(x * x for x in xs)
    sxy = sum(i * float(prices[i]) for i in xs)
    return (n * sxy - sx * sy) / (n * sxx - sx * sx)


def test_randomised_series_match_a_naive_reference_and_round_trip():
    rng = random.Random(20261219)
    for _ in range(40):
        count = rng.randint(0, 9)
        records = [
            point(
                f"p{index}",
                Decimal(rng.choice(["0", "0.1", "1.25", "3", "7.5", "12.0001"])),
                rng.choice([0, 1, 2, 3, 5, 8]),
            )
            for index in range(count)
        ]
        rows = compute_price_per_accepted_trendline(records)
        assert len(rows) == count
        assert rows == compute_price_per_accepted_trendline(iter(records))
        assert render_trendline(rows) == render_trendline(rows)
        for record, row in zip(records, rows):
            assert row.period == record["period"]
            assert row.spend_usd == Decimal(record["spend_usd"])
            assert row.accepted_units == record["accepted_units"]
            if row.accepted_units == 0:
                assert row.price_per_accepted_unit is None
            else:
                assert row.price_per_accepted_unit == (
                    Decimal(record["spend_usd"]) / Decimal(record["accepted_units"])
                )
            if row.trend_value is not None:
                assert row.trend_value.is_finite()
        expected = _reference_slope([row.price_per_accepted_unit for row in rows])
        if expected is None:
            assert rows.trend_slope is None
        else:
            assert math.isclose(float(rows.trend_slope), expected, rel_tol=1e-9, abs_tol=1e-9)
        # Every rendered data row is present and each line has no trailing spaces.
        assert all(not line.startswith(" ") for line in render_trendline(rows).splitlines()[2:])
