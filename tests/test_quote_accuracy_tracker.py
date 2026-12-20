import dataclasses
import decimal
import inspect
import math
import random
from decimal import Decimal, localcontext
from types import SimpleNamespace

import pytest

from subnet_replay.quote_accuracy_tracker import (
    ACCURATE_THRESHOLD_PCT,
    OUTLIER_MAD_MULTIPLIER,
    PERCENT_PRECISION,
    ROUNDING,
    QuoteAccuracyRecord,
    QuoteAccuracySummary,
    trackQuoteAccuracy,
)


def quote(job_id, amount):
    return {"job_id": job_id, "quoted_amount": amount}


def settle(job_id, amount):
    return {"job_id": job_id, "settled_amount": amount}


def run(rows, **kwargs):
    """Run the tracker on ``(quoted, settled)`` pairs and split records from summary."""
    quotes = [quote(job_id, quoted) for job_id, quoted, _ in rows if quoted is not None]
    settlements = [settle(job_id, settled) for job_id, _, settled in rows if settled is not None]
    return split(trackQuoteAccuracy(quotes, settlements, **kwargs))


def split(result):
    """Split a tracker result into its per-job records and trailing summary."""
    return result[:-1], result[-1]


class Quote:
    """Object-form quote record."""

    def __init__(self, job_id, quoted_amount):
        self.job_id = job_id
        self.quoted_amount = quoted_amount


class Settlement:
    """Object-form settlement record."""

    def __init__(self, job_id, settled_amount):
        self.job_id = job_id
        self.settled_amount = settled_amount


# --------------------------------------------------------------- happy path


def test_happy_path_reports_per_job_errors_flags_and_aggregates():
    quotes = [quote("exact", 100), quote("over", 200), quote("under", 50), quote("zero", 0)]
    settlements = [
        settle("exact", 100),
        settle("over", 220),   # +10 %, above the 5 % accuracy threshold
        settle("under", 45),   # -10 %, 10 % magnitude
        settle("zero", 0),     # zero quote has no percentage
    ]
    result = trackQuoteAccuracy(quotes, settlements)
    assert len(result) == 5
    records, summary = result[:-1], result[-1]
    assert [r.job_id for r in records] == ["exact", "over", "under", "zero"]
    assert all(isinstance(r, QuoteAccuracyRecord) for r in records)
    assert isinstance(summary, QuoteAccuracySummary)

    exact, over, under, zero = records
    assert exact == QuoteAccuracyRecord(
        job_id="exact",
        quoted_amount=Decimal(100),
        settled_amount=Decimal(100),
        difference=Decimal(0),
        absolute_error=Decimal(0),
        error_pct=Decimal("0.000000"),
        accurate=True,
        over_settled=False,
        under_settled=False,
        outlier=False,
    )
    assert (exact.matched, exact.quoted, exact.settled, exact.signed_error) == (True, True, True, Decimal(0))

    assert over.difference == Decimal(20) and over.signed_error == Decimal(20)
    assert over.absolute_error == Decimal(20)
    assert over.error_pct == Decimal("10.000000")
    assert over.accurate is False
    assert over.over_settled is True and over.under_settled is False

    assert under.difference == Decimal(-5)
    assert under.absolute_error == Decimal(5)
    assert under.error_pct == Decimal("10.000000")
    assert under.accurate is False
    assert under.under_settled is True and under.over_settled is False

    assert zero.difference == Decimal(0) and zero.absolute_error == Decimal(0)
    assert zero.error_pct is None and zero.accurate is False
    assert zero.matched is True

    assert summary.job_count == 4 and summary.record_count == 4
    assert summary.matched_count == 4
    assert summary.unmatched_quote_count == 0 and summary.unmatched_settlement_count == 0
    assert summary.unmatched_count == 0
    assert summary.exact_match_count == 2  # exact and zero settled at their quote
    assert summary.priced_count == 3
    assert summary.accurate_count == 1
    assert summary.outlier_count == 0
    assert summary.over_settled_count == 1 and summary.under_settled_count == 1
    assert summary.total_quoted_amount == Decimal(350)
    assert summary.total_settled_amount == Decimal(365)
    assert summary.total_absolute_error == Decimal(25)
    assert summary.total_signed_error == Decimal(15)
    assert summary.total_signed_error == summary.total_settled_amount - summary.total_quoted_amount
    assert summary.mean_absolute_error == Decimal("6.25")
    assert summary.mean_signed_error == Decimal("3.75")
    # (20 + 5) / 350 * 100 = 7.142857...
    assert summary.mean_absolute_error_pct == Decimal("7.142857")
    assert summary.max_absolute_error == Decimal(20)
    assert summary.max_absolute_error_pct == Decimal("10.000000")
    assert summary.median_absolute_error == Decimal("2.5")  # (0 + 5) / 2
    # Rounded percentages are 0, 10, 10, 10; the median of the four is 10.
    assert summary.median_absolute_error_pct == Decimal("10.000000")
    assert summary.median_error_pct == Decimal("10.000000")
    assert summary.overall_error_pct == summary.mean_absolute_error_pct


def test_result_is_unpackable_as_records_plus_summary():
    result = trackQuoteAccuracy([quote("a", 10)], [settle("a", 12)])
    *records, summary = result
    assert [r.job_id for r in records] == ["a"]
    assert summary.job_count == 1 and summary.total_absolute_error == Decimal(2)
    assert result[-1] is summary
    assert result[0] is records[0]


def test_exact_match_is_accurate_and_never_flagged():
    [record], summary = run([("a", 75, 75)])
    assert record.difference == 0 and record.absolute_error == 0
    assert record.error_pct == Decimal("0.000000")
    assert record.accurate is True
    assert record.over_settled is False and record.under_settled is False
    assert record.outlier is False
    assert summary.exact_match_count == 1
    assert summary.accurate_count == 1
    assert summary.median_absolute_error == 0
    assert summary.max_absolute_error == 0
    assert summary.median_absolute_error_pct == 0


def test_over_and_under_settlement_signs():
    records, summary = run([("up", 100, 101), ("down", 100, 99)])
    up, down = records
    assert up.difference == Decimal(1) and up.error_pct == Decimal("1.000000")
    assert up.over_settled is True and up.under_settled is False
    assert down.difference == Decimal(-1) and down.error_pct == Decimal("1.000000")
    assert down.over_settled is False and down.under_settled is True
    assert summary.over_settled_count == 1 and summary.under_settled_count == 1
    assert summary.total_signed_error == Decimal(0)
    assert summary.total_absolute_error == Decimal(2)
    assert summary.mean_signed_error == Decimal(0)
    assert summary.mean_absolute_error == Decimal(1)


def test_matched_jobs_do_not_cancel_each_other_in_the_signed_totals_only():
    records, summary = run([("over", 1000, 1100), ("under", 1000, 900)])
    assert [r.difference for r in records] == [Decimal(100), Decimal(-100)]
    assert summary.total_signed_error == 0
    assert summary.total_absolute_error == 200
    assert summary.mean_absolute_error == 100
    assert summary.total_quoted_amount == 2000
    assert summary.total_settled_amount == 2000
    assert summary.mean_absolute_error_pct == Decimal("10.000000")


# ------------------------------------------------------------ pairing rules


def test_quotes_and_settlements_pair_by_job_id_whatever_the_order():
    quotes = [quote("a", 100), quote("b", 200), quote("c", 300)]
    settlements = [settle("c", 315), settle("a", 90), settle("b", 200)]
    records, summary = split(trackQuoteAccuracy(quotes, settlements))
    assert [r.job_id for r in records] == ["a", "b", "c"]
    assert [r.difference for r in records] == [Decimal(-10), Decimal(0), Decimal(15)]
    assert summary.matched_count == 3


def test_unmatched_quote_and_settlement_are_reported_without_error_metrics():
    quotes = [quote("only-quote", 40), quote("both", 100)]
    settlements = [settle("only-settlement", 7), settle("both", 110)]
    records, summary = split(trackQuoteAccuracy(quotes, settlements))
    # Quote-only jobs appear first (in quote order), then settlement-only ones.
    assert [r.job_id for r in records] == ["only-quote", "both", "only-settlement"]
    lone_quote, both, lone_settlement = records

    assert lone_quote.quoted_amount == Decimal(40) and lone_quote.settled_amount is None
    assert (lone_quote.quoted, lone_quote.settled, lone_quote.matched) == (True, False, False)
    assert lone_quote.difference is None and lone_quote.signed_error is None
    assert lone_quote.absolute_error is None and lone_quote.error_pct is None
    assert lone_quote.accurate is lone_quote.over_settled is lone_quote.under_settled is False
    assert lone_quote.outlier is False

    assert lone_settlement.quoted_amount is None and lone_settlement.settled_amount == Decimal(7)
    assert (lone_settlement.quoted, lone_settlement.settled, lone_settlement.matched) == (False, True, False)
    assert lone_settlement.difference is None and lone_settlement.error_pct is None
    assert lone_settlement.accurate is lone_settlement.outlier is False

    assert both.difference == Decimal(10)

    assert summary.job_count == 3
    assert summary.matched_count == 1
    assert summary.unmatched_quote_count == 1
    assert summary.unmatched_settlement_count == 1
    assert summary.unmatched_count == 2
    assert summary.priced_count == 1
    # Aggregates cover the matched job only.
    assert summary.total_quoted_amount == Decimal(100)
    assert summary.total_settled_amount == Decimal(110)
    assert summary.total_absolute_error == Decimal(10)
    assert summary.total_signed_error == Decimal(10)
    assert summary.mean_absolute_error == Decimal(10)
    assert summary.mean_absolute_error_pct == Decimal("10.000000")
    assert summary.max_absolute_error == 10
    assert summary.median_absolute_error == 10


def test_no_matched_jobs_leaves_every_aggregate_error_none():
    records, summary = split(trackQuoteAccuracy([quote("q1", 5), quote("q2", 0)], [settle("s1", 9)]))
    assert [r.job_id for r in records] == ["q1", "q2", "s1"]
    assert all(not r.matched for r in records)
    assert all(
        r.difference is None
        and r.absolute_error is None
        and r.error_pct is None
        and not r.accurate
        and not r.outlier
        for r in records
    )
    assert summary.job_count == 3 and summary.matched_count == 0
    assert summary.unmatched_quote_count == 2 and summary.unmatched_settlement_count == 1
    assert summary.priced_count == 0
    assert summary.accurate_count == 0 and summary.outlier_count == 0
    assert summary.exact_match_count == 0
    assert summary.over_settled_count == 0 and summary.under_settled_count == 0
    assert summary.total_quoted_amount == 0 and summary.total_settled_amount == 0
    assert summary.total_absolute_error == 0 and summary.total_signed_error == 0
    assert summary.mean_absolute_error is None
    assert summary.mean_signed_error is None
    assert summary.mean_absolute_error_pct is None
    assert summary.max_absolute_error is None
    assert summary.max_absolute_error_pct is None
    assert summary.median_absolute_error is None
    assert summary.median_absolute_error_pct is None
    assert summary.median_error_pct is None


def test_empty_ledgers_yield_only_an_empty_summary():
    result = trackQuoteAccuracy([], [])
    assert len(result) == 1 and isinstance(result[0], QuoteAccuracySummary)
    summary = result[0]
    assert summary.job_count == 0 and summary.record_count == 0
    assert summary.matched_count == 0
    assert summary.unmatched_quote_count == 0 and summary.unmatched_settlement_count == 0
    assert summary.total_absolute_error == 0 and summary.total_signed_error == 0
    assert summary.mean_absolute_error is None
    assert summary.median_absolute_error is None
    assert summary.median_error_pct is None
    assert trackQuoteAccuracy(iter(()), iter(())) == [summary]


def test_generators_work_for_both_ledgers():
    quotes = (quote(f"j{i}", 100) for i in range(3))
    settlements = (settle(f"j{i}", 100 + i) for i in range(3))
    records, summary = split(trackQuoteAccuracy(quotes, settlements))
    assert [r.job_id for r in records] == ["j0", "j1", "j2"]
    assert [r.difference for r in records] == [Decimal(0), Decimal(1), Decimal(2)]
    assert summary.job_count == 3


def test_objects_and_mappings_mix_and_extra_fields_are_ignored():
    records, summary = split(trackQuoteAccuracy(
        [Quote("obj", 100), {"job_id": "map", "quoted_amount": 200, "secret": "do not leak"}],
        [Settlement("obj", 110), {"job_id": "map", "settled_amount": 190, "private_note": 1}],
    ))
    assert [r.job_id for r in records] == ["obj", "map"]
    assert [r.difference for r in records] == [Decimal(10), Decimal(-10)]
    assert "secret" not in repr(records) and "private_note" not in repr(records)
    assert all("secret" not in repr(r) for r in [summary])
    assert summary.matched_count == 2


def test_inputs_are_never_mutated():
    quotes = [quote("a", 100), {"job_id": "b", "quoted_amount": 50}]
    settlements = [settle("a", 120), {"job_id": "b", "settled_amount": 50}]
    quotes_before = [dict(row) for row in quotes]
    settlements_before = [dict(row) for row in settlements]
    trackQuoteAccuracy(quotes, settlements)
    assert quotes == quotes_before and settlements == settlements_before


# -------------------------------------------------------------- percentages


def test_floats_convert_through_shortest_repr():
    [record], summary = run([("a", 0.3, 0.1)])
    assert record.quoted_amount == Decimal("0.3")
    assert record.settled_amount == Decimal("0.1")
    assert record.difference == Decimal("-0.2")
    assert record.absolute_error == Decimal("0.2")
    # 0.2 / 0.3 * 100 = 66.666... rounds half up to six places.
    assert record.error_pct == Decimal("66.666667")
    [record], _ = run([("b", 1e2, 2.5e1)])
    assert (record.quoted_amount, record.settled_amount) == (Decimal("100"), Decimal("25"))
    assert record.error_pct == Decimal("75.000000")


def test_percentages_round_half_up_to_configured_precision():
    assert ROUNDING is decimal.ROUND_HALF_UP
    assert PERCENT_PRECISION == 6
    values = [
        ("exact", 8, 7),            # 12.5 exactly
        ("third", 3, 2),            # 33.333...
        ("twothirds", 6, 4),        # 33.333... below the quote
        ("tiny", 2_000_000, 1_999_999),  # 0.00005 exactly
    ]
    records, _ = run(values)
    assert [r.error_pct for r in records] == [
        Decimal("12.500000"),
        Decimal("33.333333"),
        Decimal("33.333333"),
        Decimal("0.000050"),
    ]


def test_half_up_tie_at_the_seventh_decimal_rounds_up():
    # 1 / 20_000_000 = 0.000005 % exactly; 3 / 20_000_000 = 0.000015 % exactly.
    records, summary = run(
        [
            ("a", 200_000_000, 200_000_001),
            ("b", 20_000_000, 20_000_003),
        ]
    )
    assert [r.error_pct for r in records] == [Decimal("0.000001"), Decimal("0.000015")]
    records, summary = run(
        [
            ("a", 20_000_000, 20_000_001),
            ("b", 20_000_000, 20_000_003),
        ]
    )
    assert [r.error_pct for r in records] == [Decimal("0.000005"), Decimal("0.000015")]
    # 0.0000005 % = 1 / 200_000_000 exactly; the seventh decimal is a tie -> up.
    [record], _ = run([("tie", 200_000_000, 200_000_000 + 1)])
    assert record.error_pct == Decimal("0.000001")
    # 0.0000004 % is not a tie and stays below the tie.
    [record], _ = run([("below", 250_000_000, 250_000_000 + 1)])
    assert record.error_pct == Decimal("0.000000")
    assert summary.median_error_pct == Decimal("0.000010")


def test_zero_quote_has_no_percentage_and_is_never_accurate():
    records, summary = run([("zero", 0, 0), ("other", 100, 100)])
    zero, other = records
    assert zero.error_pct is None
    assert zero.accurate is False
    assert zero.difference == 0 and zero.absolute_error == 0
    assert zero.over_settled is False and zero.under_settled is False
    # The zero quote is left out of the percentage median and the priced count.
    assert summary.priced_count == 1
    assert summary.median_error_pct == Decimal("0.000000")
    assert other.accurate is True


def test_zero_quote_that_over_settles_has_absolute_error_but_no_percentage():
    [record], summary = run([("zero", 0, 5)])
    assert record.difference == Decimal(5)
    assert record.over_settled is True
    assert record.error_pct is None and record.accurate is False
    assert summary.over_settled_count == 1
    assert summary.priced_count == 0
    assert summary.median_error_pct is None
    assert summary.mean_absolute_error_pct is None
    assert summary.total_absolute_error == 5


def test_zero_quote_mixed_with_priced_jobs_keeps_exact_amount_error():
    records, summary = run([("zero", 0, 0), ("a", 100, 90), ("b", 100, 120)])
    zero, a, b = records
    assert zero.error_pct is None
    assert a.error_pct == Decimal("10.000000") and b.error_pct == Decimal("20.000000")
    assert summary.priced_count == 2
    assert summary.mean_absolute_error == Decimal("10")
    assert summary.total_quoted_amount == Decimal(200)
    # 30 / 200 * 100 = 15 % by quoted amount.
    assert summary.mean_absolute_error_pct == Decimal("15.000000")


def test_all_zero_quotes_leave_percentage_aggregates_none():
    records, summary = run([("a", 0, 0), ("b", 0, 2)])
    assert [r.error_pct for r in records] == [None, None]
    assert summary.priced_count == 0
    assert summary.median_error_pct is None
    assert summary.max_absolute_error_pct is None
    assert summary.median_absolute_error_pct is None
    assert summary.mean_absolute_error_pct is None
    assert summary.total_absolute_error == 2


def test_mean_absolute_error_pct_is_amount_weighted_not_a_mean_of_percentages():
    # A 1 % error on a 1000 quote and a 100 % error on a 1 quote:
    # unweighted mean would be 50.5 %, amount-weighted is 11 / 1001 * 100.
    records, summary = run([("big", 1000, 1010), ("small", 1, 2)])
    assert [r.error_pct for r in records] == [Decimal("1.000000"), Decimal("100.000000")]
    assert summary.mean_absolute_error_pct == Decimal("1.098901")
    assert summary.total_absolute_error == 11
    assert summary.total_quoted_amount == 1001
    assert summary.median_error_pct == Decimal("50.500000")
    assert summary.max_absolute_error_pct == Decimal("100.000000")


def test_percentage_math_is_exact_for_large_decimals():
    big = Decimal("12345678901234567890")
    records, summary = run([("big", big, Decimal(1)), ("half", 100, 50)])
    assert records[0].difference == Decimal(1) - big
    assert records[0].absolute_error == Decimal("12345678901234567889")
    assert records[0].error_pct == Decimal("100.000000")
    assert records[1].difference == Decimal(-50)
    assert records[1].error_pct == Decimal("50.000000")
    assert summary.total_quoted_amount == big + 100
    assert summary.total_absolute_error == Decimal("12345678901234567939")
    assert summary.total_signed_error == summary.total_settled_amount - summary.total_quoted_amount


def test_extreme_percentage_ratios_round_without_overflowing():
    # A tiny quote against a huge settlement produces a percentage with more
    # integer digits than the bounded division context keeps; it still rounds.
    # (10**30 - 1) * 100 is rounded to the 28 significant digits of the
    # bounded division, i.e. 1E+32, and then quantized to six places.
    [record], summary = run([("huge", 1, 10**30)])
    assert record.absolute_error == 10**30 - 1
    assert record.error_pct == Decimal("100000000000000000000000000000000.000000")
    assert summary.max_absolute_error_pct == record.error_pct
    assert summary.mean_absolute_error_pct == record.error_pct
    # Tiny percentages underflow to zero rather than raise.
    [record], _ = run([("tiny", 10**30, 1)])
    assert record.error_pct == Decimal("100.000000")
    [record], _ = run([("round-to-zero", 10**30, 10**30 + 1)])
    assert record.error_pct == Decimal("0.000000")
    assert record.accurate is True


def test_results_ignore_the_global_decimal_context():
    quotes = [quote("a", Decimal("100")), quote("b", 3), quote("c", 7)]
    settlements = [settle("a", Decimal("33")), settle("b", 2), settle("c", 9)]
    expected = trackQuoteAccuracy(quotes, settlements)
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = decimal.ROUND_DOWN
        ctx.Emax = 9
        ctx.Emin = -9
        assert trackQuoteAccuracy(quotes, settlements) == expected
    assert expected[0].error_pct == Decimal("67.000000")


def test_negative_zero_amounts_are_normalized():
    [record], summary = run([("a", Decimal("-0"), Decimal("-0.0"))])
    assert record.quoted_amount == 0 and record.settled_amount == 0
    assert record.quoted_amount.is_signed() is False
    assert record.settled_amount.is_signed() is False
    assert record.difference == 0 and record.error_pct is None
    assert summary.total_quoted_amount == 0


def test_mixed_numeric_types_compare_exactly():
    records, summary = run(
        [
            ("int-decimal", 1, Decimal("1.5")),
            ("float-int", 0.1, Decimal("0.3")),
            ("decimal-int", Decimal("2.5"), 2),
        ]
    )
    assert [r.difference for r in records] == [
        Decimal("0.5"),
        Decimal("0.2"),
        Decimal("-0.5"),
    ]
    assert records[0].error_pct == Decimal("50.000000")
    assert records[1].error_pct == Decimal("200.000000")
    assert records[2].error_pct == Decimal("20.000000")
    assert summary.total_absolute_error == Decimal("1.2")


# ---------------------------------------------------------- accuracy flag


def test_accuracy_threshold_is_inclusive():
    assert ACCURATE_THRESHOLD_PCT == Decimal("5")
    records, summary = run(
        [
            ("below", 100, 104),      # 4 %
            ("at", 100, 105),         # exactly 5 % -> accurate
            ("above", 100, 106),      # 6 %
            ("under-at", 100, 95),    # exactly 5 % under -> accurate
        ]
    )
    assert [r.error_pct for r in records] == [
        Decimal("4.000000"),
        Decimal("5.000000"),
        Decimal("6.000000"),
        Decimal("5.000000"),
    ]
    assert [r.accurate for r in records] == [True, True, False, True]
    assert summary.accurate_count == 3


def test_accuracy_threshold_is_configurable_and_validated():
    rows = [("a", 100, 110), ("b", 100, 120)]
    records, summary = run(rows, accurate_threshold_pct=20)
    assert [r.accurate for r in records] == [True, True]
    assert summary.accurate_count == 2
    records, summary = run(rows, accurate_threshold_pct=9.999)
    assert [r.accurate for r in records] == [False, False]
    assert summary.accurate_count == 0
    records, _ = run(rows, accurate_threshold_pct=0)
    assert [r.accurate for r in records] == [False, False]
    records, _ = run([("exact", 100, 100)], accurate_threshold_pct=0)
    assert records[0].accurate is True
    # A Decimal threshold compares exactly with the rounded percentages.
    records, _ = run([("a", 100, 110), ("b", 100, 115)], accurate_threshold_pct=Decimal("15"))
    assert [r.accurate for r in records] == [True, True]
    # A threshold that accepts every finite percentage leaves unmatched jobs
    # and zero-quote jobs as the only ones not marked accurate.
    records, _ = run([("a", 100, 110), ("b", 0, 0)], accurate_threshold_pct=Decimal("1E+9"))
    assert [r.accurate for r in records] == [True, False]
    records, _ = split(trackQuoteAccuracy([quote("a", 100), quote("lonely", 5)], [settle("a", 110)], accurate_threshold_pct=Decimal("1E+9")))
    assert [r.accurate for r in records] == [True, False]


@pytest.mark.parametrize(
    "threshold",
    [-1, -0.5, Decimal("-0.1"), float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity")],
)
def test_invalid_threshold_values_raise_value_error(threshold):
    with pytest.raises(ValueError, match="accurate_threshold_pct"):
        trackQuoteAccuracy([quote("a", 100)], [settle("a", 90)], accurate_threshold_pct=threshold)


@pytest.mark.parametrize("threshold", ["5", None, True, [1], object()])
def test_non_numeric_threshold_raises_type_error(threshold):
    with pytest.raises(TypeError, match="accurate_threshold_pct"):
        trackQuoteAccuracy([quote("a", 100)], [settle("a", 90)], accurate_threshold_pct=threshold)


def test_threshold_is_validated_before_ledgers_are_consumed():
    consumed = []

    def generate():
        consumed.append(True)
        yield quote("a", 100)

    with pytest.raises(ValueError):
        trackQuoteAccuracy(generate(), [], accurate_threshold_pct=-1)
    assert consumed == []


# ----------------------------------------------------------- outlier flags


def test_outlier_flags_mark_distant_percentages_strictly_beyond_the_mad_band():
    assert OUTLIER_MAD_MULTIPLIER == Decimal("3.5")
    # Percentages 1, 2, 3, 4, 5, 6, 50: median 4, deviations
    # 3, 2, 1, 0, 1, 2, 46 -> MAD 2, band 4 +/- 7 = [-3, 11].
    rows = [
        ("p1", 100, 101),
        ("p2", 100, 102),
        ("p3", 100, 103),
        ("p4", 100, 104),
        ("p5", 100, 105),
        ("p6", 100, 106),
        ("p50", 100, 50),
    ]
    records, summary = run(rows)
    by_id = {r.job_id: r for r in records}
    assert by_id["p50"].outlier is True
    assert by_id["p50"].error_pct == Decimal("50.000000")
    assert all(by_id[job_id].outlier is False for job_id in ("p1", "p2", "p3", "p4", "p5", "p6"))
    assert summary.median_error_pct == Decimal("4.000000")
    assert summary.outlier_count == 1


def test_outlier_exactly_at_the_mad_band_edge_is_not_flagged():
    # Percentages 3, 4, 6, 9, 23, 25, 34, 41, 82.5: median 23, deviations
    # 20, 19, 17, 14, 0, 2, 11, 18, 59.5 -> sorted 0, 2, 11, 14, 17, 18, 19,
    # 20, 59.5 -> MAD 17, band 23 +/- 3.5 * 17 = [23 - 59.5, 23 + 59.5].
    # 82.5 sits exactly on the upper edge and stays inside the band.
    edges = [3, 4, 6, 9, 23, 25, 34, 41, 82.5]
    base = [(f"p{i}", 200, 200 + 2 * value) for i, value in enumerate(edges[:-1])]
    records, summary = run(base + [("edge", 200, 200 + 2 * 82.5)])
    assert summary.median_error_pct == Decimal("23.000000")
    assert records[-1].error_pct == Decimal("82.500000")
    assert records[-1].outlier is False
    assert summary.outlier_count == 0
    # A hair beyond the edge is flagged.
    records, summary = run(base + [("edge", 200, 200 + 2 * 82.6)])
    assert records[-1].error_pct == Decimal("82.600000")
    assert records[-1].outlier is True
    assert summary.outlier_count == 1
    # A hair below the edge is not.
    records, summary = run(base + [("edge", 200, 200 + 2 * 82.4)])
    assert records[-1].error_pct == Decimal("82.400000")
    assert records[-1].outlier is False
    assert summary.outlier_count == 0


def test_both_tails_can_be_flagged_as_outliers():
    # 0, 49, 50, 50, 50, 50, 51, 100: median 50, deviations
    # 50, 1, 0, 0, 0, 0, 1, 50 -> sorted 0, 0, 0, 0, 1, 1, 50, 50 -> MAD 0.5,
    # band 50 +/- 1.75: 0 and 100 are outliers on both tails.
    rows = [
        ("low", 100, 100),
        ("m49", 100, 149),
        ("m50a", 100, 150),
        ("m50b", 100, 150),
        ("m50c", 100, 150),
        ("m50d", 100, 150),
        ("m51", 100, 151),
        ("high", 100, 200),
    ]
    records, summary = run(rows)
    by_id = {r.job_id: r for r in records}
    assert by_id["low"].error_pct == Decimal("0.000000")
    assert by_id["low"].outlier is True and by_id["high"].outlier is True
    assert all(by_id[j].outlier is False for j in ("m49", "m50a", "m50b", "m50c", "m50d", "m51"))
    assert summary.median_error_pct == Decimal("50.000000")
    assert summary.outlier_count == 2


def test_core_jobs_just_inside_the_band_are_not_flagged():
    # Percentages 20, 21, 22, 23, 24, 25, 28: median 23, deviations
    # 3, 2, 1, 0, 1, 2, 5 -> sorted 0, 1, 1, 2, 2, 3, 5 -> MAD 2,
    # band 23 +/- 7 = [16, 30]; the 28 % job is 5 away and stays inside.
    rows = [
        ("a", 100, 120),
        ("b", 100, 121),
        ("c", 100, 122),
        ("d", 100, 123),
        ("e", 100, 124),
        ("f", 100, 125),
        ("g", 100, 128),
    ]
    records, summary = run(rows)
    assert all(r.outlier is False for r in records)
    assert summary.median_error_pct == Decimal("23.000000")
    # Pushing the last job to 35 %: 20, 21, 22, 23, 24, 25, 35 -> median 23,
    # deviations 3, 2, 1, 0, 1, 2, 12 -> sorted 0, 1, 1, 2, 2, 3, 12 -> MAD 2,
    # band 23 +/- 7 = [16, 30]: 35 is beyond the band, the other six inside.
    records, summary = run(rows[:-1] + [("g", 100, 135)])
    by_id = {r.job_id: r for r in records}
    assert summary.median_error_pct == Decimal("23.000000")
    assert by_id["g"].outlier is True
    assert all(by_id[j].outlier is False for j in ("a", "b", "c", "d", "e", "f"))


def test_zero_mad_never_flags_any_record():
    # Majority tied at 20 %, tails far away: MAD is zero, so the band collapses.
    rows = [
        ("low", 100, 100),    # 0 %
        ("a", 100, 120),
        ("b", 100, 120),
        ("c", 100, 120),
        ("d", 100, 120),
        ("e", 100, 120),
        ("high", 100, 300),   # 200 %
    ]
    records, summary = run(rows)
    assert all(r.outlier is False for r in records)
    assert summary.outlier_count == 0
    assert summary.median_error_pct == Decimal("20.000000")
    # A single job is its own median with a zero MAD.
    [only], _ = run([("only", 100, 300)])
    assert only.outlier is False
    # Two jobs have a positive MAD but their deviations are equal, so both sit
    # inside the band (band 25 +/- 3.5 * 15 = [-27.5, 77.5]).
    pair, _ = run([("x", 100, 110), ("y", 100, 140)])
    assert [r.outlier for r in pair] == [False, False]


def test_jobs_without_a_percentage_contribute_to_neither_median_nor_mad():
    # Priced percentages 10, 20, 30 -> median 20, MAD 10; zero-quote jobs are
    # ignored even though their absolute errors are large.
    rows = [
        ("zero", 0, 1000),
        ("lo", 100, 110),
        ("mid", 100, 120),
        ("hi", 100, 130),
    ]
    records, summary = run(rows)
    zero, lo, mid, hi = records
    assert zero.error_pct is None and zero.outlier is False
    assert summary.median_error_pct == Decimal("20.000000")
    assert summary.priced_count == 3
    assert all(not r.outlier for r in (lo, mid, hi))
    assert summary.outlier_count == 0


def test_outlier_uses_rounded_percentages_for_median_and_mad():
    # 0.000100, 0.000200, 0.000300, 0.000600 -> rounded percentages;
    # median 0.000250, deviations 0.000150, 0.000050, 0.000050, 0.000350
    # -> MAD 0.000100, band 0.000250 +/- 0.000350 = [-0.000100, 0.000600].
    # Everything sits inside or on the edge.
    rows = [
        ("a", 1_000_000, 1_000_001),
        ("b", 1_000_000, 1_000_002),
        ("c", 1_000_000, 1_000_003),
        ("d", 1_000_000, 1_000_006),
    ]
    records, summary = run(rows)
    assert summary.median_error_pct == Decimal("0.000250")
    assert all(r.outlier is False for r in records)
    # A fifth job 5x further away than any other moves the band past the edge.
    rows.append(("far", 1_000_000, 1_000_050))
    records, summary = run(rows)
    by_id = {r.job_id: r for r in records}
    assert by_id["far"].error_pct == Decimal("0.005000")
    assert summary.median_error_pct == Decimal("0.000300")
    assert by_id["far"].outlier is True
    assert all(by_id[j].outlier is False for j in ("a", "b", "c", "d"))


# ------------------------------------------------------------ aggregate stats


def test_median_absolute_error_handles_odd_and_even_counts_exactly():
    # Odd: 0, 1, 10 -> median 1.
    _, summary = run([("a", 100, 100), ("b", 100, 101), ("c", 100, 110)])
    assert summary.median_absolute_error == Decimal(1)
    # Even: 0, 1 -> exact mean 0.5; 0, 1, 2, 7 -> (1 + 2) / 2 = 1.5.
    _, summary = run([("a", 100, 100), ("b", 100, 101)])
    assert summary.median_absolute_error == Decimal("0.5")
    _, summary = run(
        [("a", 100, 100), ("b", 100, 101), ("c", 100, 102), ("d", 100, 107)]
    )
    assert summary.median_absolute_error == Decimal("1.5")
    assert summary.max_absolute_error == Decimal(7)


def test_median_percentage_can_have_more_precision_than_a_rounded_percentage():
    # Percentages 0.000000 and 0.000001 round to six places; the median of
    # the two rounded values may keep a seventh decimal digit.
    rows = [("a", 100_000_000, 100_000_000), ("b", 100_000_000, 100_000_001)]
    _, summary = run(rows)
    # 0 and 0.000001 % -> 0.0000005 exact.
    assert summary.median_error_pct == Decimal("0.0000005")
    assert summary.median_absolute_error_pct == Decimal("0.0000005")


def test_max_absolute_error_and_max_percentage_track_different_jobs():
    # Large quote with small percentage vs tiny quote with large percentage.
    records, summary = run([("big", 1_000_000, 1_000_100), ("small", 10, 11)])
    assert [r.absolute_error for r in records] == [Decimal(100), Decimal(1)]
    assert [r.error_pct for r in records] == [Decimal("0.010000"), Decimal("10.000000")]
    assert summary.max_absolute_error == Decimal(100)
    assert summary.max_absolute_error_pct == Decimal("10.000000")


def test_means_divide_exactly_when_the_quotient_terminates():
    _, summary = run([("a", 100, 105), ("b", 100, 95), ("c", 100, 100), ("d", 100, 110)])
    # absolute errors 5, 5, 0, 10 -> mean 5; signed errors 5, -5, 0, 10 -> 2.5.
    assert summary.mean_absolute_error == Decimal(5)
    assert summary.mean_signed_error == Decimal("2.5")
    assert summary.mean_absolute_error.is_signed() is False


def test_means_are_bounded_precision_deterministic_decimals():
    _, summary = run([("a", 100, 110), ("b", 100, 120), ("c", 100, 130)])
    # 60 / 3 = 20 exactly; 60 / 3 = 20 exactly.
    assert summary.mean_absolute_error == Decimal(20)
    assert summary.mean_signed_error == Decimal(20)
    _, summary = run([("a", 100, 105), ("b", 100, 115)])
    assert summary.mean_absolute_error == Decimal(10)
    _, summary = run([("a", 100, 100), ("b", 100, 110)])
    assert summary.mean_absolute_error == Decimal(5)
    _, summary = run([("a", 100, 110), ("b", 100, 111), ("c", 100, 110)])
    # 31 / 3 = 10.333... in the bounded local context.
    assert summary.mean_absolute_error == Decimal("10.33333333333333333333333333")
    _, summary = run([("a", 0, 1), ("b", 0, 0), ("c", 0, 0)])
    # 1 / 3 = 0.333... in the bounded local context.
    assert summary.mean_absolute_error == Decimal("0.3333333333333333333333333333")
    assert summary.mean_absolute_error_pct is None


# ---------------------------------------------------------------- stability


def test_aggregate_and_records_are_independent_of_input_order():
    rng = random.Random(20261220)
    rows = []
    for i in range(60):
        quoted = rng.randint(0, 5_000)
        settled = max(0, quoted + rng.randint(-500, 500))
        rows.append((f"job-{i}", quoted, settled))
    records, summary = run(rows)
    for _ in range(5):
        shuffled = list(rows)
        rng.shuffle(shuffled)
        other_records, other_summary = run(shuffled)
        assert other_summary == summary
        assert {r.job_id: r for r in other_records} == {r.job_id: r for r in records}


def test_rows_follow_first_seen_order_across_quotes_then_settlements():
    quotes = [quote("q1", 100), quote("q2", 50), quote("both", 200)]
    settlements = [settle("s1", 10), settle("both", 190), settle("s2", 5)]
    records, _ = split(trackQuoteAccuracy(quotes, settlements))
    # All quotes come first in quote order; settlement-only jobs follow in
    # settlement order.
    assert [r.job_id for r in records] == ["q1", "q2", "both", "s1", "s2"]


def test_deterministic_across_repeated_calls():
    quotes = [quote("a", 100), quote("b", 250), quote("c", 0)]
    settlements = [settle("a", 97), settle("b", 300), settle("c", 0)]
    first = trackQuoteAccuracy(quotes, settlements)
    for _ in range(3):
        assert trackQuoteAccuracy(quotes, settlements) == first


def test_large_integers_are_supported_exactly():
    quoted = 10**400
    settled = quoted - 10**399
    [record], summary = run([("huge", quoted, settled)])
    assert record.difference == -(10**399)
    assert record.absolute_error == 10**399
    assert record.error_pct == Decimal("10.000000")
    assert summary.total_absolute_error == 10**399
    assert summary.total_quoted_amount == quoted
    assert summary.total_settled_amount == settled


# ------------------------------------------------------------ record classes


def test_records_and_summary_are_frozen_dataclasses():
    records, summary = run([("a", 100, 110)])
    assert dataclasses.is_dataclass(records[0]) and dataclasses.is_dataclass(summary)
    with pytest.raises(dataclasses.FrozenInstanceError):
        records[0].outlier = True
    with pytest.raises(dataclasses.FrozenInstanceError):
        summary.job_count = 99
    assert QuoteAccuracyRecord(
        "a", Decimal(1), Decimal(1), Decimal(0), Decimal(0), Decimal(0), True, False, False, False
    ).outlier is False
    assert QuoteAccuracySummary(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        Decimal(0), Decimal(0), Decimal(0), Decimal(0),
        None, None, None, None, None, None, None, None,
    ).job_count == 0


def test_record_defaults_match_the_generated_rows():
    assert QuoteAccuracyRecord("a", Decimal(1), Decimal(1), Decimal(0), Decimal(0), None, False, False, False, False).error_pct is None
    [row] = run([("a", 0, 0)])[0]
    assert row == QuoteAccuracyRecord(
        job_id="a",
        quoted_amount=Decimal(0),
        settled_amount=Decimal(0),
        difference=Decimal(0),
        absolute_error=Decimal(0),
        error_pct=None,
        accurate=False,
        over_settled=False,
        under_settled=False,
        outlier=False,
    )


def test_public_signature_and_exports():
    params = inspect.signature(trackQuoteAccuracy).parameters
    assert list(params) == ["quotes", "settlements", "accurate_threshold_pct"]
    assert params["accurate_threshold_pct"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["accurate_threshold_pct"].default == ACCURATE_THRESHOLD_PCT
    assert ACCURATE_THRESHOLD_PCT == Decimal("5")
    from subnet_replay import quote_accuracy_tracker as module

    assert module.__all__ == [
        "ACCURATE_THRESHOLD_PCT",
        "OUTLIER_MAD_MULTIPLIER",
        "PERCENT_PRECISION",
        "ROUNDING",
        "QuoteAccuracyRecord",
        "QuoteAccuracySummary",
        "trackQuoteAccuracy",
    ]
    assert module.trackQuoteAccuracy is trackQuoteAccuracy
    for name in module.__all__:
        assert hasattr(module, name)
    assert PERCENT_PRECISION == 6


def test_module_uses_only_the_standard_library():
    from subnet_replay import quote_accuracy_tracker as module

    source = inspect.getsource(module)
    imports = {
        line.strip()
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) and "__future__" not in line
    }
    assert imports == {
        "import decimal",
        "import math",
        "from collections.abc import Iterable, Mapping",
        "from dataclasses import dataclass",
        "from decimal import Decimal, ROUND_HALF_UP",
        "from typing import Any",
    }


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize("ledger", [None, 42, "not-a-list", b"bytes", bytearray(b"x"), {"job_id": "a"}])
@pytest.mark.parametrize("which", ["quotes", "settlements"])
def test_non_iterable_or_mapping_ledgers_are_type_errors(which, ledger):
    kwargs = {"quotes": [], "settlements": []}
    kwargs[which] = ledger
    with pytest.raises(TypeError, match=which):
        trackQuoteAccuracy(**kwargs)


@pytest.mark.parametrize("record", [None, 7, "text", 3.5, Decimal(1), True, b"bytes"])
def test_record_that_is_not_mapping_or_object_is_type_error(record):
    with pytest.raises(TypeError, match="quote 0"):
        trackQuoteAccuracy([record], [])
    with pytest.raises(TypeError, match="settlement 0"):
        trackQuoteAccuracy([], [record])


def test_missing_fields_raise_value_error():
    with pytest.raises(ValueError, match="quote 0: missing required field 'job_id'"):
        trackQuoteAccuracy([{"quoted_amount": 1}], [])
    with pytest.raises(ValueError, match="quote 0: missing required field 'quoted_amount'"):
        trackQuoteAccuracy([{"job_id": "a"}], [])
    with pytest.raises(ValueError, match="settlement 0: missing required field 'job_id'"):
        trackQuoteAccuracy([], [{"settled_amount": 1}])
    with pytest.raises(ValueError, match="settlement 0: missing required field 'settled_amount'"):
        trackQuoteAccuracy([], [{"job_id": "a"}])
    with pytest.raises(ValueError, match="missing required field"):
        trackQuoteAccuracy([object()], [])
    with pytest.raises(ValueError, match="missing required field"):
        trackQuoteAccuracy([], [object()])


@pytest.mark.parametrize("job_id", ["", "   ", "\t\n"])
def test_blank_job_ids_are_value_errors(job_id):
    with pytest.raises(ValueError, match="non-empty string"):
        trackQuoteAccuracy([quote(job_id, 1)], [])
    with pytest.raises(ValueError, match="non-empty string"):
        trackQuoteAccuracy([], [settle(job_id, 1)])


@pytest.mark.parametrize("job_id", [5, None, True, 1.5, Decimal("1")])
def test_non_string_job_ids_are_type_errors(job_id):
    with pytest.raises(TypeError, match="job_id must be a string"):
        trackQuoteAccuracy([quote(job_id, 1)], [])
    with pytest.raises(TypeError, match="job_id must be a string"):
        trackQuoteAccuracy([], [settle(job_id, 1)])


def test_duplicate_job_ids_in_one_ledger_raise_value_error():
    with pytest.raises(ValueError, match="duplicate job_id"):
        trackQuoteAccuracy([quote("a", 100), quote("a", 200)], [])
    with pytest.raises(ValueError, match="duplicate job_id"):
        trackQuoteAccuracy([], [settle("a", 100), settle("a", 100)])
    # Duplicates are detected before any later record is evaluated for values.
    with pytest.raises(ValueError, match="duplicate job_id"):
        trackQuoteAccuracy([quote("a", 1), quote("a", -5)], [])
    # The same job_id in both ledgers is the normal matched case.
    records, _ = run([("a", 100, 100)])
    assert records[0].matched is True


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
def test_invalid_quoted_amounts_are_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        trackQuoteAccuracy([{"job_id": "a", "quoted_amount": bad}], [])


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
def test_invalid_settled_amounts_are_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        trackQuoteAccuracy([], [{"job_id": "a", "settled_amount": bad}])


def test_settlement_may_exceed_the_quote_arbitrarily():
    [record], summary = run([("a", 1, 1000)])
    assert record.difference == Decimal(999)
    assert record.over_settled is True
    assert record.error_pct == Decimal("99900.000000")
    assert summary.over_settled_count == 1


def test_errors_name_the_offending_ledger_and_index():
    with pytest.raises(ValueError, match="quote 1"):
        trackQuoteAccuracy([quote("ok", 1), quote("bad", -1)], [])
    with pytest.raises(TypeError, match="settlement 2"):
        trackQuoteAccuracy(
            [],
            [
                settle("ok", 1),
                SimpleNamespace(job_id="ok2", settled_amount=1),
                SimpleNamespace(job_id="bad", settled_amount="x"),
            ],
        )


def test_errors_do_not_leak_ignored_fields_and_messages_are_stable():
    record = {"job_id": "a", "quoted_amount": -1, "secret": "hunter2"}
    with pytest.raises(ValueError) as excinfo:
        trackQuoteAccuracy([record], [])
    assert "secret" not in str(excinfo.value)
    assert "hunter2" not in str(excinfo.value)
    with pytest.raises(TypeError, match="quote 0: quoted_amount must be a number"):
        trackQuoteAccuracy([quote("a", "100")], [])
    with pytest.raises(ValueError, match="quote 0: quoted_amount must be non-negative"):
        trackQuoteAccuracy([quote("a", -1)], [])
    with pytest.raises(ValueError, match="quote 0: quoted_amount must be finite"):
        trackQuoteAccuracy([quote("a", math.inf)], [])
    with pytest.raises(TypeError, match="settlement 0: settled_amount must be a number"):
        trackQuoteAccuracy([], [settle("a", "1")])
    with pytest.raises(ValueError, match="settlement 0: settled_amount must be non-negative"):
        trackQuoteAccuracy([], [settle("a", -1)])
