import dataclasses
import decimal
import inspect
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest

from subnet_replay import multi_window_price_compression_comparator as module
from subnet_replay.multi_window_price_compression_comparator import (
    DIVISION_PRECISION,
    PERCENT_PRECISION,
    ROUNDING,
    MultiWindowCompressionReport,
    WindowCompression,
    compare_multi_window_price_compression,
    compareMultiWindowPriceCompression,
)


def window(window_id, reference_price, settled_price, **extra):
    return {
        "window_id": window_id,
        "reference_price": reference_price,
        "settled_price": settled_price,
        **extra,
    }


class WindowRecord:
    """Object-form window, mirroring how TraceRecord-style inputs look."""

    def __init__(self, window_id, reference_price, settled_price, extra=None):
        self.window_id = window_id
        self.reference_price = reference_price
        self.settled_price = settled_price
        if extra:
            self.__dict__.update(extra)


WINDOWS = [
    window("2026-01", 100, 80),  # 20 % compressed
    window("2026-02", 100, 50),  # 50 % compressed
    window("2026-03", 200, 140),  # 30 % compressed
]


# --------------------------------------------------------------- happy path


def test_happy_path_reports_per_window_and_overall_compression():
    report = compareMultiWindowPriceCompression(WINDOWS)
    assert isinstance(report, MultiWindowCompressionReport)
    assert [row.window_id for row in report] == ["2026-01", "2026-02", "2026-03"]
    assert all(isinstance(row, WindowCompression) for row in report)
    assert [row.compression_ratio for row in report] == [
        Decimal("0.2"),
        Decimal("0.5"),
        Decimal("0.3"),
    ]
    assert [row.compression_pct for row in report] == [
        Decimal("20.000000"),
        Decimal("50.000000"),
        Decimal("30.000000"),
    ]
    # Overall ratio is the reference-price-weighted mean:
    # (20 + 50 + 60) / (100 + 100 + 200) = 130 / 400 = 0.325.
    assert report.overall_compression_ratio == Decimal("0.325")
    assert report.overall_compression_pct == Decimal("32.500000")
    assert report.overall_price_delta == Decimal(130)
    assert report.total_reference_price == Decimal(400)
    assert report.total_settled_price == Decimal(270)
    assert report.window_count == 3


def test_happy_path_per_window_deltas_against_overall():
    report = compareMultiWindowPriceCompression(WINDOWS)
    first, second, third = report.windows
    assert first.delta == Decimal("0.2") - Decimal("0.325")
    assert second.delta == Decimal("0.5") - Decimal("0.325")
    assert third.delta == Decimal("0.3") - Decimal("0.325")
    assert [row.delta_pct for row in report] == [
        Decimal("-12.500000"),
        Decimal("17.500000"),
        Decimal("-2.500000"),
    ]
    # Positive delta means the window compressed more than the cohort overall.
    assert first.delta < 0 and second.delta > 0 and third.delta < 0
    assert sum(row.delta for row in report) == sum(
        row.compression_ratio for row in report
    ) - Decimal("3") * report.overall_compression_ratio


def test_sequential_deltas_compare_each_window_with_its_predecessor():
    report = compareMultiWindowPriceCompression(WINDOWS)
    first, second, third = report.windows
    assert first.delta_vs_previous_ratio == 0
    assert first.delta_vs_previous_pct == 0
    assert second.delta_vs_previous_ratio == Decimal("0.3")
    assert second.delta_vs_previous_pct == Decimal("30.000000")
    assert third.delta_vs_previous_ratio == Decimal("-0.2")
    assert third.delta_vs_previous_pct == Decimal("-20.000000")
    # The sequential deltas telescope to last minus first.
    assert second.delta_vs_previous_ratio + third.delta_vs_previous_ratio == (
        third.compression_ratio - first.compression_ratio
    )


def test_max_and_min_windows_default_to_first_on_ties():
    report = compareMultiWindowPriceCompression(WINDOWS)
    assert report.max_compression is report.windows[1]
    assert report.min_compression is report.windows[0]
    assert report.max_delta_window == "2026-02"
    assert report.min_delta_window == "2026-01"

    tied = compareMultiWindowPriceCompression(
        [window("a", 100, 25), window("b", 200, 50), window("c", 100, 100)]
    )
    assert tied.max_delta_window == "a"
    assert tied.min_delta_window == "c"
    assert tied.by_window()["a"].compression_ratio == tied.by_window()["b"].compression_ratio


def test_report_behaves_like_a_tuple_of_frozen_rows():
    report = compareMultiWindowPriceCompression(WINDOWS)
    assert tuple(report) == report.windows
    assert list(reversed(report)) == list(reversed(report.windows))
    assert len(report) == 3
    assert report[0] is report.windows[0]
    assert report[-1].window_id == "2026-03"
    assert report == compareMultiWindowPriceCompression(WINDOWS)
    assert report == report.windows
    assert report != tuple(reversed(report.windows))
    assert report != object()
    assert report != "not a report"
    assert hash(report) == hash(report.windows)
    assert list(report.by_window()) == ["2026-01", "2026-02", "2026-03"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.window_count = 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.windows[0].compression_ratio = Decimal(0)


def test_empty_windows_yield_empty_report_with_none_overall_ratios():
    for empty in ([], (), iter(()), (item for item in [])):
        report = compareMultiWindowPriceCompression(empty)
        assert report.windows == ()
        assert report.window_count == 0
        assert report.overall_compression_ratio is None
        assert report.overall_compression_pct is None
        assert report.overall_price_delta == 0
        assert report.total_reference_price == 0
        assert report.total_settled_price == 0
        assert report.max_delta_window is None
        assert report.min_delta_window is None
        assert report.max_compression is None
        assert report.min_compression is None
        assert report.by_window() == {}
        assert report.window_delta_pcts == ()
        assert len(report) == 0 and list(report) == []


def test_single_window_has_zero_deltas_and_overall_equals_that_window():
    report = compareMultiWindowPriceCompression([window("only", 80, 60)])
    [row] = report.windows
    assert row.compression_ratio == Decimal("0.25")
    assert report.overall_compression_ratio == row.compression_ratio
    assert report.overall_compression_pct == row.compression_pct == Decimal("25.000000")
    assert row.delta == 0 and row.delta_pct == 0
    assert row.delta_vs_previous_ratio == 0 and row.delta_vs_previous_pct == 0
    assert report.max_delta_window == report.min_delta_window == "only"


def test_equal_ratios_everywhere_yield_zero_deltas_at_any_reference_scale():
    report = compareMultiWindowPriceCompression(
        [window("a", 10, 8), window("b", 1000, 800), window("c", 0.5, 0.4)]
    )
    assert report.overall_compression_ratio == Decimal("0.2")
    assert all(row.delta == 0 for row in report.windows)
    assert all(row.delta_pct == 0 for row in report.windows)
    assert all(row.delta_vs_previous_ratio == 0 for row in report.windows)
    assert all(row.delta_vs_previous_pct == 0 for row in report.windows)


# ------------------------------------------------------ metric definitions


def test_zero_settlement_is_full_compression_and_equal_prices_are_zero():
    report = compareMultiWindowPriceCompression(
        [window("none", 50, 50), window("all", 50, 0), window("half", 50, 25)]
    )
    by_id = report.by_window()
    none_row = by_id["none"]
    assert none_row.price_delta == 0
    assert none_row.compression_ratio == 0
    assert none_row.compression_pct == Decimal("0.000000")
    assert none_row.compressed is False
    assert by_id["all"].price_delta == 50
    assert by_id["all"].compression_ratio == Decimal(1)
    assert by_id["all"].compression_pct == Decimal("100.000000")
    assert by_id["all"].compressed is True
    assert by_id["half"].compression_ratio == Decimal("0.5")
    assert by_id["half"].compression_pct == Decimal("50.000000")


def test_settled_price_above_reference_is_negative_compression():
    report = compareMultiWindowPriceCompression(
        [window("over", 50, 60), window("under", 100, 40)]
    )
    over, under = report.windows
    assert over.price_delta == Decimal(-10)
    assert over.compression_ratio == Decimal("-0.2")
    assert over.compression_pct == Decimal("-20.000000")
    assert over.compressed is False
    assert under.compression_ratio == Decimal("0.6")
    # Overall = (50 - 60 + 100 - 40) / 150 = 50 / 150 = 1/3.
    assert report.overall_compression_ratio == Decimal("0.3333333333333333333333333333")
    assert len(report.overall_compression_ratio.as_tuple().digits) == DIVISION_PRECISION
    assert report.overall_price_delta == Decimal(50)
    assert report.total_reference_price == Decimal(150)
    assert report.total_settled_price == Decimal(100)
    assert report.overall_compression_pct == Decimal("33.333333")
    assert report.max_delta_window == "under" and report.min_delta_window == "over"
    # The overall ratio lies between the smallest and largest window ratio.
    assert over.compression_ratio < report.overall_compression_ratio < under.compression_ratio


def test_overall_ratio_lies_within_the_window_range_and_weights_by_reference():
    report = compareMultiWindowPriceCompression(
        [window("big", 900, 810), window("small", 100, 0)]
    )
    ratios = [row.compression_ratio for row in report.windows]
    assert min(ratios) <= report.overall_compression_ratio <= max(ratios)
    # Weighted: (90 + 100) / 1000 = 0.19, not the unweighted mean 0.5.
    assert report.overall_compression_ratio == Decimal("0.19")
    assert report.overall_compression_pct == Decimal("19.000000")


def test_overall_ratio_is_exactly_ratio_of_totals():
    report = compareMultiWindowPriceCompression(
        [window("a", 3, 1), window("b", 7, 5), window("c", 9, 4)]
    )
    # (2 + 2 + 5) / (3 + 7 + 9) = 9 / 19 rounded once to 28 significant digits.
    assert report.overall_compression_ratio == Decimal("0.4736842105263157894736842105")
    assert report.overall_price_delta == Decimal(9)
    assert report.total_reference_price == Decimal(19)
    assert report.total_settled_price == Decimal(10)
    # Deltas against the overall ratio are signed and sum to zero only when
    # every window carries the same reference price.
    assert [row.delta for row in report.windows] == [
        row.compression_ratio - report.overall_compression_ratio for row in report.windows
    ]


# ----------------------------------------------------- floats and precision


def test_float_inputs_convert_through_shortest_repr():
    [row] = compareMultiWindowPriceCompression([window("a", 0.3, 0.1)]).windows
    assert row.reference_price == Decimal("0.3")
    assert row.settled_price == Decimal("0.1")
    assert row.price_delta == Decimal("0.2")
    # 0.2 / 0.3 = 0.6666... rounded half up to 28 significant digits.
    assert row.compression_ratio == Decimal("0.6666666666666666666666666667")
    assert len(row.compression_ratio.as_tuple().digits) == DIVISION_PRECISION
    assert row.compression_pct == Decimal("66.666667")

    [row] = compareMultiWindowPriceCompression([window("b", 1e2, 2.5e1)]).windows
    assert (row.reference_price, row.settled_price) == (Decimal("100"), Decimal("25"))
    assert row.compression_ratio == Decimal("0.75")


def test_percentage_rounds_half_up_to_configured_precision():
    assert ROUNDING is decimal.ROUND_HALF_UP
    assert PERCENT_PRECISION == 6
    report = compareMultiWindowPriceCompression(
        [
            window("exact", 8, 7),  # 12.5 %
            window("third", 3, 2),  # 33.333333... %
            window("twothirds", 6, 2),  # 66.666666... %
            window("tiny", 2_000_000, 1_999_999),  # 0.00005 %
        ]
    )
    assert [row.compression_pct for row in report.windows] == [
        Decimal("12.500000"),
        Decimal("33.333333"),
        Decimal("66.666667"),
        Decimal("0.000050"),
    ]


def test_half_up_tie_at_the_seventh_decimal_rounds_away_from_zero():
    # 1 / 20_000_000 = 0.000005 % and 3 / 20_000_000 = 0.000015 %.
    rows = compareMultiWindowPriceCompression(
        [window("a", 20_000_000, 20_000_000 - 1), window("b", 20_000_000, 20_000_000 - 3)]
    )
    assert [row.compression_pct for row in rows] == [
        Decimal("0.000005"),
        Decimal("0.000015"),
    ]
    # 0.0000005 % = 1 / 200_000_000: a seventh-decimal tie rounds up.
    [row] = compareMultiWindowPriceCompression(
        [window("tie", 200_000_000, 200_000_000 - 1)]
    ).windows
    assert row.compression_pct == Decimal("0.000001")
    # 0.0000004 % stays below the tie.
    [row] = compareMultiWindowPriceCompression(
        [window("below", 250_000_000, 250_000_000 - 1)]
    ).windows
    assert row.compression_pct == Decimal("0.000000")


def test_negative_compression_pct_rounds_half_up_away_from_zero():
    # settling above the reference by 1e-7 of the reference: -0.00001 %.
    [row] = compareMultiWindowPriceCompression(
        [window("over", 100_000_000, 100_000_000 + 10)]
    ).windows
    assert row.compression_ratio == Decimal("-0.0000001")
    assert row.compression_pct == Decimal("-0.000010")
    # 0.5 / 100_000_000 = 5e-9 -> -0.0000005 %: a seventh-decimal tie that
    # rounds away from zero to -0.000001 %.
    [row] = compareMultiWindowPriceCompression(
        [window("tie", 100_000_000, Decimal("100000000.5"))]
    ).windows
    assert row.compression_pct == Decimal("-0.000001")


def test_repeating_ratio_is_bounded_to_division_precision():
    [row] = compareMultiWindowPriceCompression([window("t", 3, 2)]).windows
    assert len(row.compression_ratio.as_tuple().digits) == DIVISION_PRECISION
    assert row.compression_ratio == Decimal("0.3333333333333333333333333333")
    assert row.compression_pct == Decimal("33.333333")
    # An exact ratio keeps its exact digits.
    [row] = compareMultiWindowPriceCompression([window("e", 8, 6)]).windows
    assert row.compression_ratio == Decimal("0.25")
    assert row.compression_pct == Decimal("25.000000")


def test_decimal_precision_is_unaffected_by_global_context():
    rows = [window("big", Decimal("12345678901234567890"), Decimal("1")), window("half", 100, 50)]
    expected = compareMultiWindowPriceCompression(rows)
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_DOWN
        ctx.Emax = 9
        ctx.Emin = -9
        got = compareMultiWindowPriceCompression(
            window(item["window_id"], item["reference_price"], item["settled_price"])
            for item in rows
        )
    assert got == expected
    first = got.windows[0]
    assert first.price_delta == Decimal("12345678901234567889")
    assert first.compression_ratio == Decimal("0.9999999999999999999189999993")
    assert len(first.compression_ratio.as_tuple().digits) == DIVISION_PRECISION
    assert first.compression_pct == Decimal("100.000000")
    assert got.windows[1].compression_ratio == Decimal("0.5")
    assert got.overall_price_delta == Decimal("12345678901234567939")
    assert got.overall_compression_ratio == Decimal("0.9999999999999999958689999628")
    assert got.overall_compression_pct == Decimal("100.000000")
    # A settled price far above the reference quantizes without error: the
    # percentage context has two dozen digits beyond the ratio precision.
    [over] = compareMultiWindowPriceCompression(
        [window("over", 1, Decimal(10) ** 10)]
    ).windows
    assert over.compression_pct == Decimal("-999999999900.000000")
    # A repeating ratio keeps full DIVISION_PRECISION digits under a hostile context.
    [row] = compareMultiWindowPriceCompression([window("t", 3, 2)]).windows
    assert row.compression_ratio == Decimal("0.3333333333333333333333333333")


def test_huge_integers_are_supported_exactly():
    reference = 10**400
    report = compareMultiWindowPriceCompression([window("huge", reference, reference - 10**399)])
    [row] = report.windows
    assert row.reference_price == reference
    assert row.price_delta == 10**399
    assert row.compression_ratio == Decimal("0.1")
    assert row.compression_pct == Decimal("10.000000")
    assert report.total_reference_price == reference
    assert report.total_settled_price == reference - 10**399
    assert report.overall_compression_ratio == Decimal("0.1")


def test_negative_zero_prices_are_normalized():
    [row] = compareMultiWindowPriceCompression([window("a", 100, Decimal("-0.0"))]).windows
    assert row.settled_price == 0
    assert row.settled_price.is_signed() is False
    assert row.compression_ratio == 1


# ------------------------------------------------------- input record forms


def test_accepts_window_compressions_mappings_and_attribute_objects():
    records = [
        WindowCompression("a", Decimal("100"), Decimal("80")),
        window("b", 200, 140, note="ignored"),
        SimpleNamespace(window_id="c", reference_price=Decimal("50"), settled_price=Decimal("30")),
        WindowRecord("d", 0.5, Decimal("0.4"), extra={"secret": "token"}),
    ]
    report = compareMultiWindowPriceCompression(records)
    assert [row.window_id for row in report] == ["a", "b", "c", "d"]
    assert [row.compression_ratio for row in report] == [
        Decimal("0.2"),
        Decimal("0.3"),
        Decimal("0.4"),
        Decimal("0.2"),
    ]
    # Overall = (20 + 60 + 20 + 0.1) / (100 + 200 + 50 + 0.5) = 100.1 / 350.5.
    assert report.overall_compression_ratio == Decimal("0.2855920114122681883024251070")
    assert report.overall_price_delta == Decimal("100.1")
    assert report.overall_compression_pct == Decimal("28.559201")
    # Extra fields never reach the result objects.
    assert not hasattr(report.windows[1], "note")
    assert not hasattr(report.windows[3], "secret")


def test_input_window_instances_are_not_mutated_and_keep_deltas_none():
    original = WindowCompression("a", Decimal("100"), Decimal("80"))
    assert original.delta is None and original.delta_pct is None
    assert original.delta_vs_previous_ratio == 0
    report = compareMultiWindowPriceCompression([original, window("b", 100, 50)])
    assert original.delta is None and original.delta_pct is None
    assert report.windows[0].delta is not None
    assert report.windows[0] is not original
    assert report.windows[0].compression_ratio == original.compression_ratio
    # Input records are never mutated either.
    record = window("c", 100, 80)
    compareMultiWindowPriceCompression([record])
    assert record == window("c", 100, 80)


def test_input_order_is_preserved_and_generators_are_consumed_once():
    records = [window(f"w{i}", 100, 100 - i) for i in range(4)]
    report = compareMultiWindowPriceCompression(item for item in records)
    assert [row.window_id for row in report] == ["w0", "w1", "w2", "w3"]
    assert [row.compression_pct for row in report] == [
        Decimal("0.000000"),
        Decimal("1.000000"),
        Decimal("2.000000"),
        Decimal("3.000000"),
    ]
    # A tuple gives the same report.
    assert report == compareMultiWindowPriceCompression(tuple(records))
    # Reordering the input reorders the rows and the sequential deltas.
    reversed_report = compareMultiWindowPriceCompression(reversed(records))
    assert [row.window_id for row in reversed_report] == ["w3", "w2", "w1", "w0"]
    assert reversed_report.windows[0].delta_vs_previous_ratio == 0
    assert reversed_report.windows[1].delta_vs_previous_pct == Decimal("-1.000000")
    # ... while the overall ratio does not depend on order.
    assert reversed_report.overall_compression_ratio == report.overall_compression_ratio


def test_duplicate_window_ids_are_allowed_and_keep_each_row():
    report = compareMultiWindowPriceCompression(
        [window("same", 100, 80), window("same", 100, 50)]
    )
    assert [row.window_id for row in report] == ["same", "same"]
    assert [row.compression_ratio for row in report] == [Decimal("0.2"), Decimal("0.5")]
    # The mapping keeps the last row for a repeated identifier.
    assert report.by_window()["same"] is report.windows[1]


def test_mixed_numeric_types_are_accepted():
    report = compareMultiWindowPriceCompression(
        [
            window("a", 100, Decimal("25")),
            window("b", Decimal("50.0"), 10.0),
            window("c", 1, Decimal("0")),
        ]
    )
    assert [row.compression_ratio for row in report.windows] == [
        Decimal("0.75"),
        Decimal("0.8"),
        Decimal("1"),
    ]
    with pytest.raises(TypeError):
        compareMultiWindowPriceCompression([window("a", "100", 50)])
    with pytest.raises(TypeError):
        compareMultiWindowPriceCompression([window("a", 100, "50")])


# ------------------------------------------------------------ construction


def test_window_compression_derives_metrics_on_construction():
    row = WindowCompression("w", Decimal("100"), Decimal("80"))
    assert row.price_delta == Decimal("20")
    assert row.compression_ratio == Decimal("0.2")
    assert row.compression_pct == Decimal("20.000000")
    assert row.delta is None and row.delta_pct is None
    assert row.delta_vs_previous_ratio == 0 and row.delta_vs_previous_pct == 0
    # Derived fields passed by the caller are recomputed, never trusted.
    spoofed = WindowCompression(
        "w", 100, 80, Decimal(999), Decimal(999), Decimal(999), delta=Decimal(5)
    )
    assert spoofed.price_delta == Decimal(20)
    assert spoofed.compression_ratio == Decimal("0.2")
    assert spoofed.compression_pct == Decimal("20.000000")
    assert spoofed.delta == Decimal(5)
    # Values are validated and normalized into Decimals.
    assert WindowCompression("w", 100, 80).reference_price == Decimal(100)
    assert isinstance(WindowCompression("w", 0.3, 0.1).reference_price, Decimal)


def test_window_compression_round_trip_and_to_dict():
    report = compareMultiWindowPriceCompression(WINDOWS)
    row = report.windows[0]
    rebuilt = WindowCompression(row.window_id, row.reference_price, row.settled_price)
    assert rebuilt.compression_ratio == row.compression_ratio
    assert rebuilt.delta is None
    data = row.to_dict()
    assert data == {
        "window_id": "2026-01",
        "reference_price": "100",
        "settled_price": "80",
        "price_delta": "20",
        "compression_ratio": "0.2",
        "compression_pct": "20.000000",
        "delta": "-0.125",
        "delta_pct": "-12.500000",
        "delta_vs_previous_ratio": "0",
        "delta_vs_previous_pct": "0",
    }
    json.dumps(data)  # JSON-friendly: only strings and None.
    report_data = report.to_dict()
    json.dumps(report_data, sort_keys=True)
    assert report_data["window_count"] == 3
    assert report_data["overall_compression_ratio"] == "0.325"
    assert report_data["overall_compression_pct"] == "32.500000"
    assert report_data["windows"][1] == report.windows[1].to_dict()
    # An input row renders its unset deltas as null.
    assert WindowCompression("w", 100, 80).to_dict()["delta"] is None


def test_window_compression_validation():
    with pytest.raises(ValueError, match="window_id"):
        WindowCompression("", 100, 80)
    with pytest.raises(ValueError, match="window_id"):
        WindowCompression("   ", 100, 80)
    with pytest.raises(TypeError, match="window_id"):
        WindowCompression(7, 100, 80)
    with pytest.raises(ValueError, match="reference_price"):
        WindowCompression("w", 0, 0)
    with pytest.raises(ValueError, match="reference_price"):
        WindowCompression("w", Decimal("-0.0"), 0)
    for bad in (-1, -0.01, Decimal("-1"), float("nan"), float("inf"), Decimal("NaN")):
        with pytest.raises((TypeError, ValueError)):
            WindowCompression("w", bad, 0)
        with pytest.raises((TypeError, ValueError)):
            WindowCompression("w", 100, bad)
    for bad in (True, "100", None, [1], complex(1, 0)):
        with pytest.raises(TypeError):
            WindowCompression("w", bad, 0)
        with pytest.raises(TypeError):
            WindowCompression("w", 100, bad)


def test_window_compression_derived_fields_are_validated_when_given():
    with pytest.raises(TypeError):
        WindowCompression("w", 100, 80, delta="x")
    with pytest.raises(ValueError):
        WindowCompression("w", 100, 80, delta_pct=float("nan"))
    with pytest.raises(TypeError):
        WindowCompression("w", 100, 80, delta_vs_previous_ratio=None)
    with pytest.raises(ValueError):
        WindowCompression("w", 100, 80, delta_vs_previous_pct=Decimal("Infinity"))


def test_report_equality_and_inequality():
    report = compareMultiWindowPriceCompression(WINDOWS)
    other = compareMultiWindowPriceCompression(WINDOWS)
    assert report == other
    assert report == report.windows
    assert report != compareMultiWindowPriceCompression(WINDOWS[:2])
    assert report != tuple(report.windows[:-1])
    assert report != 42
    assert dataclasses.is_dataclass(WindowCompression)
    assert dataclasses.is_dataclass(MultiWindowCompressionReport)


# ---------------------------------------------------------- input validation


@pytest.mark.parametrize(
    "bad", [None, 42, "not-a-list", b"bytes", bytearray(b"x"), {"window_id": "a"}, 3.5, object()]
)
def test_non_iterable_or_mapping_windows_are_type_errors(bad):
    with pytest.raises(TypeError, match="iterable of windows"):
        compareMultiWindowPriceCompression(bad)


@pytest.mark.parametrize("item", [None, 7, "text", 3.5, Decimal(1), True, b"bytes", [1], (1,), {1}])
def test_window_item_that_is_not_mapping_or_object_is_type_error(item):
    with pytest.raises(TypeError, match="must be a mapping or object"):
        compareMultiWindowPriceCompression([item])


def test_missing_fields_raise_value_error():
    for record in (
        {"reference_price": 1, "settled_price": 1},
        {"window_id": "a", "settled_price": 1},
        {"window_id": "a", "reference_price": 1},
    ):
        with pytest.raises(ValueError, match="missing required field"):
            compareMultiWindowPriceCompression([record])
    with pytest.raises(ValueError, match="missing required field"):
        compareMultiWindowPriceCompression([object()])
    with pytest.raises(ValueError, match="window 0"):
        compareMultiWindowPriceCompression([{"window_id": "a", "reference_price": 1}])


@pytest.mark.parametrize("window_id", ["", "   ", "\t\n", 5, None, True, 1.5])
def test_invalid_window_ids_are_rejected(window_id):
    with pytest.raises((TypeError, ValueError), match="window 0"):
        compareMultiWindowPriceCompression([window(window_id, 1, 1)])


@pytest.mark.parametrize("field", ["reference_price", "settled_price"])
@pytest.mark.parametrize(
    "bad",
    [
        -1,
        -0.01,
        Decimal("-1"),
        "100",
        None,
        True,
        [1],
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("sNaN"),
    ],
)
def test_invalid_prices_are_rejected(field, bad):
    record = window("a", 100, 50)
    record[field] = bad
    with pytest.raises((TypeError, ValueError), match=f"window 0.*{field}"):
        compareMultiWindowPriceCompression([record])


def test_zero_reference_price_is_rejected_even_with_zero_settlement():
    with pytest.raises(ValueError, match="reference_price must be strictly positive"):
        compareMultiWindowPriceCompression([window("zero", 0, 0)])
    with pytest.raises(ValueError, match="reference_price must be strictly positive"):
        compareMultiWindowPriceCompression([window("ok", 100, 50), window("zero", Decimal("-0"), 0)])


def test_settled_price_above_reference_is_accepted_without_upper_bound():
    report = compareMultiWindowPriceCompression([window("over", 100, 1000)])
    [row] = report.windows
    assert row.compression_ratio == Decimal("-9")
    assert row.compression_pct == Decimal("-900.000000")
    assert row.compressed is False


def test_errors_name_the_offending_window_index():
    with pytest.raises(ValueError, match="window 1"):
        compareMultiWindowPriceCompression([window("ok", 100, 50), window("bad", -1, 0)])
    with pytest.raises(TypeError, match="window 2"):
        compareMultiWindowPriceCompression(
            [
                window("ok", 100, 50),
                WindowRecord("ok2", 100, 50),
                SimpleNamespace(window_id="bad", reference_price=1, settled_price="x"),
            ]
        )


# ----------------------------------------------------------------- aliases


def test_snake_case_alias_delegates_to_the_camel_case_function():
    assert compare_multi_window_price_compression is not compareMultiWindowPriceCompression
    assert compare_multi_window_price_compression(WINDOWS) == compareMultiWindowPriceCompression(WINDOWS)
    assert compare_multi_window_price_compression([]).windows == ()


def test_public_signature_and_exports():
    params = inspect.signature(compareMultiWindowPriceCompression).parameters
    assert list(params) == ["windows"]
    assert params["windows"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert list(inspect.signature(compare_multi_window_price_compression).parameters) == ["windows"]
    assert module.__all__ == [
        "DIVISION_PRECISION",
        "PERCENT_PRECISION",
        "ROUNDING",
        "WindowCompression",
        "MultiWindowCompressionReport",
        "compareMultiWindowPriceCompression",
        "compare_multi_window_price_compression",
    ]
    for name in module.__all__:
        assert hasattr(module, name)
    assert DIVISION_PRECISION == 28
    assert PERCENT_PRECISION == 6


def test_module_uses_only_standard_library():
    source = inspect.getsource(module)
    imports = {
        line.strip()
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) and "__future__" not in line
    }
    assert imports == {
        "import decimal",
        "import math",
        "from collections.abc import Iterable, Iterator, Mapping",
        "from dataclasses import dataclass",
        "from decimal import Decimal, ROUND_HALF_UP",
        "from typing import Any",
    }


def test_report_to_dict_is_deterministic_for_identical_inputs():
    assert (
        json.dumps(compareMultiWindowPriceCompression(WINDOWS).to_dict(), sort_keys=True)
        == json.dumps(compareMultiWindowPriceCompression(WINDOWS).to_dict(), sort_keys=True)
    )


def test_window_delta_pcts_exposes_per_window_deltas_in_order():
    report = compareMultiWindowPriceCompression(WINDOWS)
    assert report.window_delta_pcts == tuple(row.delta_pct for row in report)
    assert report.window_delta_pcts == (
        Decimal("-12.500000"),
        Decimal("17.500000"),
        Decimal("-2.500000"),
    )
    assert compareMultiWindowPriceCompression([]).window_delta_pcts == ()
