from dataclasses import dataclass
from decimal import Decimal, localcontext

import pytest

from subnet_replay.bid_spread_convergence_analyzer import (
    DEFAULT_SPIKE_FACTOR,
    DIVISION_PRECISION,
    ROUNDING,
    SPIKE_WINDOW,
    BidSpreadConvergenceRecord,
    ConvergenceAnalysis,
    analyze_bid_spread_convergence,
    analyzeBidSpreadConvergence,
    convergenceAnalysis,
)


def spreads(*values, start=0):
    """Rounds whose bid spread is exactly ``value`` (bids ``[100, 100 + value]``)."""
    return [
        {"round_index": start + offset, "bids": [100, 100 + value]}
        for offset, value in enumerate(values)
    ]


@dataclass
class Round:
    round_index: int
    bids: object


def test_single_round_reports_spread_and_midpoint_without_reference():
    [record] = analyzeBidSpreadConvergence([{"round_index": 3, "bids": [10, 14, 12]}])
    assert record == BidSpreadConvergenceRecord(
        round_index=3,
        bid_count=3,
        min_bid=Decimal(10),
        max_bid=Decimal(14),
        midpoint=Decimal(12),
        spread=Decimal(4),
        is_spike=False,
        reference_spread=None,
        convergence=None,
        half_life_rounds=None,
    )
    assert record.converged is False
    assert record.has_half_life is False


def test_two_rounds_have_exact_even_median_and_anchor_convergence_none():
    records = analyzeBidSpreadConvergence(spreads(10, 14))
    assert [record.spread for record in records] == [Decimal(10), Decimal(14)]
    assert [record.reference_spread for record in records] == [Decimal(12), Decimal(12)]
    assert [record.convergence for record in records] == [None, Decimal(2)]
    assert [record.converged for record in records] == [False, True]
    assert [record.half_life_rounds for record in records] == [None, None]


def test_odd_pool_uses_middle_spread_as_reference():
    records = analyzeBidSpreadConvergence(spreads(4, 8, 10))
    assert [record.spread for record in records] == [Decimal(4), Decimal(8), Decimal(10)]
    assert {record.reference_spread for record in records} == {Decimal(8)}
    assert [record.convergence for record in records] == [None, Decimal(0), Decimal(2)]


def test_even_pool_reference_is_mean_of_middle_spreads():
    records = analyzeBidSpreadConvergence(spreads(2, 4, 6, 12))
    # Sorted spreads 2, 4, 6, 12 -> reference (4 + 6) / 2 = 5.
    assert {record.reference_spread for record in records} == {Decimal(5)}
    assert [record.convergence for record in records] == [None, Decimal(1), Decimal(1), Decimal(7)]


def test_happy_path_half_life_is_the_first_round_reaching_half_the_anchor_convergence():
    records = analyzeBidSpreadConvergence(spreads(10, 11, 12, 50, 20, 21, 22, 23))
    assert [record.spread for record in records] == [
        Decimal(10),
        Decimal(11),
        Decimal(12),
        Decimal(50),
        Decimal(20),
        Decimal(21),
        Decimal(22),
        Decimal(23),
    ]
    assert [record.is_spike for record in records] == [False, False, False, True, False, False, False, False]
    assert [record.reference_spread for record in records] == [
        Decimal(20),
        Decimal(20),
        Decimal(20),
        None,
        Decimal(20),
        Decimal(20),
        Decimal(20),
        Decimal(20),
    ]
    assert [record.convergence for record in records] == [
        None,
        Decimal(9),
        Decimal(8),
        None,
        Decimal(0),
        Decimal(1),
        Decimal(2),
        Decimal(3),
    ]
    # The anchor convergence is 9 (round 1); 0 <= 4.5 arrives three rounds later.
    analysis = convergenceAnalysis(spreads(10, 11, 12, 50, 20, 21, 22, 23))
    assert analysis == ConvergenceAnalysis(
        first_round=1,
        half_life_rounds=3,
        half_life_from_round=1,
        half_life_to_round=4,
        converged=True,
        reference_spread=Decimal(20),
        spike_rounds=(3,),
    )
    assert [record.half_life_rounds for record in records] == [None, None, None, None, 3, None, None, None]
    assert records[4].has_half_life is True


def test_first_halving_round_counts_one_round_from_the_anchor():
    # Pool spreads 0, 12, 4, 9 -> reference (4 + 9) / 2 = 6.5.
    # Anchor (round 1) convergence 5.5; round 2 converges to 2.5 <= 2.75.
    records = analyzeBidSpreadConvergence(spreads(0, 12, 4, 9))
    assert [record.spread for record in records] == [Decimal(0), Decimal(12), Decimal(4), Decimal(9)]
    assert [record.reference_spread for record in records] == [Decimal("6.5")] * 4
    assert [record.convergence for record in records] == [
        None,
        Decimal("5.5"),
        Decimal("2.5"),
        Decimal("2.5"),
    ]
    analysis = convergenceAnalysis(spreads(0, 12, 4, 9))
    assert analysis == ConvergenceAnalysis(
        first_round=1,
        half_life_rounds=1,
        half_life_from_round=1,
        half_life_to_round=2,
        converged=True,
        reference_spread=Decimal("6.5"),
        spike_rounds=(),
    )
    assert records[2].half_life_rounds == 1
    assert [record.has_half_life for record in records] == [False, False, True, False]


def test_half_life_rounds_can_exceed_one_when_the_anchor_is_larger():
    # Pool spreads 0, 10, 5, 7, 8 -> reference 7; anchor |10 - 7| = 3 at
    # round 1; round 2 converges to 2 (> 1.5), round 3 converges to 0.
    # The halving arrives two rounds after the anchor.
    records = analyzeBidSpreadConvergence(spreads(0, 10, 5, 7, 8))
    assert [record.convergence for record in records] == [
        None,
        Decimal(3),
        Decimal(2),
        Decimal(0),
        Decimal(1),
    ]
    analysis = convergenceAnalysis(spreads(0, 10, 5, 7, 8))
    assert analysis.first_round == 1
    assert analysis.half_life_from_round == 1
    assert analysis.half_life_to_round == 3
    assert analysis.half_life_rounds == 2
    assert records[3].half_life_rounds == 2


def test_later_convergence_larger_than_anchor_still_halves_the_anchor():
    # Pool spreads 10, 8, 11, 9, 12 -> reference 10; anchor convergence 2 at
    # round 1; round 2 converges to 1, which is at most 2 / 2 and smaller
    # than the anchor, so the half-life is counted from the anchor.
    records = analyzeBidSpreadConvergence(spreads(10, 8, 11, 9, 12))
    assert [record.convergence for record in records] == [
        None,
        Decimal(2),
        Decimal(1),
        Decimal(1),
        Decimal(2),
    ]
    analysis = convergenceAnalysis(spreads(10, 8, 11, 9, 12))
    assert analysis.first_round == 1
    assert analysis.half_life_from_round == 1
    assert analysis.half_life_to_round == 2
    assert analysis.half_life_rounds == 1

    # Repeated near-convergence without reaching half of the anchor:
    # spreads 10, 12, 8, 14 -> reference 11; anchor 1, then 3, then 3.
    records = analyzeBidSpreadConvergence(spreads(10, 12, 8, 14))
    assert [record.convergence for record in records] == [None, Decimal(1), Decimal(3), Decimal(3)]
    analysis = convergenceAnalysis(spreads(10, 12, 8, 14))
    assert analysis.converged is False
    assert analysis.half_life_rounds is None

    # The first qualifying round can be several rounds after the anchor:
    # spreads 0, 20, 8, 19, 13 -> sorted 0, 8, 13, 19, 20 -> reference 13;
    # anchor |20 - 13| = 7 at round 1; round 2 converges to 5 (> 3.5),
    # round 3 to 6 (> 3.5), round 4 to 0 (<= 3.5).
    records = analyzeBidSpreadConvergence(spreads(0, 20, 8, 19, 13))
    assert [record.convergence for record in records] == [
        None,
        Decimal(7),
        Decimal(5),
        Decimal(6),
        Decimal(0),
    ]
    analysis = convergenceAnalysis(spreads(0, 20, 8, 19, 13))
    assert analysis.first_round == 1
    assert analysis.half_life_from_round == 1
    assert analysis.half_life_to_round == 4
    assert analysis.half_life_rounds == 3


def test_exact_halving_boundary_counts_as_converged():
    # Sorted spreads 0, 3, 10 -> reference 3; anchor |10 - 3| = 7 at round 1.
    records = analyzeBidSpreadConvergence(spreads(0, 10, 3))
    assert [record.convergence for record in records] == [None, Decimal(7), Decimal(0)]
    analysis = convergenceAnalysis(spreads(0, 10, 3))
    assert analysis.first_round == 1
    assert analysis.half_life_from_round == 1
    assert analysis.half_life_to_round == 2
    assert analysis.half_life_rounds == 1

    # Sorted 2, 8, 13, 18 -> reference 10.5; anchor 7.5; next 2.5 <= 3.75.
    records = analyzeBidSpreadConvergence(spreads(2, 18, 8, 13))
    assert [record.convergence for record in records] == [
        None,
        Decimal("7.5"),
        Decimal("2.5"),
        Decimal("2.5"),
    ]
    analysis = convergenceAnalysis(spreads(2, 18, 8, 13))
    assert analysis.half_life_from_round == 1
    assert analysis.half_life_to_round == 2
    assert analysis.half_life_rounds == 1

    # Sorted 0, 1, 3, 6 -> reference 2; anchor 4 at round 1; round 2
    # converges to 1, which is exactly half of 4.
    records = analyzeBidSpreadConvergence(spreads(0, 6, 1, 3))
    assert [record.convergence for record in records] == [None, Decimal(4), Decimal(1), Decimal(1)]
    analysis = convergenceAnalysis(spreads(0, 6, 1, 3))
    assert analysis.first_round == 1
    assert analysis.half_life_from_round == 1
    assert analysis.half_life_to_round == 2
    assert analysis.half_life_rounds == 1

    # Sorted 0, 1, 2, 3, 8 -> reference 2; anchor |8 - 2| = 6 at round 1;
    # round 2 converges to 1, which is at most 3.
    records = analyzeBidSpreadConvergence(spreads(0, 8, 1, 3, 2))
    assert [record.convergence for record in records] == [
        None,
        Decimal(6),
        Decimal(1),
        Decimal(1),
        Decimal(0),
    ]
    analysis = convergenceAnalysis(spreads(0, 8, 1, 3, 2))
    assert analysis.half_life_from_round == 1
    assert analysis.half_life_to_round == 2
    assert analysis.half_life_rounds == 1

    # Sorted 0, 3, 4, 5 -> reference 3.5; anchor |3 - 3.5| = 0.5 at round 1;
    # round 2 converges to 0.5 (> 0.25), round 3 to 1.5: no halving.
    records = analyzeBidSpreadConvergence(spreads(0, 3, 4, 5))
    assert [record.convergence for record in records] == [
        None,
        Decimal("0.5"),
        Decimal("0.5"),
        Decimal("1.5"),
    ]
    assert convergenceAnalysis(spreads(0, 3, 4, 5)).converged is False


def test_first_convergence_zero_never_triggers_half_life():
    # Pool spreads 10, 11, 12 -> reference 11; anchor convergence 0 at round 1,
    # then 1: nothing halves zero.
    records = analyzeBidSpreadConvergence(spreads(10, 11, 12))
    assert [record.convergence for record in records] == [None, Decimal(0), Decimal(1)]
    analysis = convergenceAnalysis(spreads(10, 11, 12))
    assert analysis.reference_spread == Decimal(11)
    assert analysis.converged is False
    assert analysis.half_life_rounds is None
    assert analysis.first_round is None
    assert analysis.half_life_from_round is None
    assert analysis.half_life_to_round is None
    assert [record.half_life_rounds for record in records] == [None, None, None]

    # Sorted 8, 8, 8, 12 -> reference 8; anchor convergence 0; then 0, then 4.
    records = analyzeBidSpreadConvergence(spreads(8, 8, 8, 12))
    assert [record.convergence for record in records] == [None, Decimal(0), Decimal(0), Decimal(4)]
    analysis = convergenceAnalysis(spreads(8, 8, 8, 12))
    assert analysis.converged is False
    assert analysis.reference_spread == Decimal(8)
    assert [record.half_life_rounds for record in records] == [None, None, None, None]

    # Spreads 6 and 8: reference 7, anchor 1 at round 1; no later round.
    records = analyzeBidSpreadConvergence(spreads(6, 8))
    assert [record.convergence for record in records] == [None, Decimal(1)]
    assert convergenceAnalysis(spreads(6, 8)).converged is False


def test_zero_anchor_convergence_blocks_even_a_zero_later_convergence():
    records = analyzeBidSpreadConvergence(spreads(4, 4, 4, 10, 1))
    # Sorted 1, 4, 4, 4, 10 -> reference 4; anchor convergence 0 (round 1);
    # round 4 has convergence 3, not a halving of 0.
    assert records[1].convergence == Decimal(0)
    assert convergenceAnalysis(spreads(4, 4, 4, 10, 1)).half_life_rounds is None


def test_widening_convergence_has_no_half_life():
    # Pool spreads 0, 5, 5, 5, 10 -> reference 5; anchor convergence 0 at
    # round 1, then 0, 0, 5.  A zero anchor never halves, so the widening
    # convergence cannot produce a half-life.
    records = analyzeBidSpreadConvergence(spreads(0, 5, 5, 5, 10))
    assert [record.convergence for record in records] == [
        None,
        Decimal(0),
        Decimal(0),
        Decimal(0),
        Decimal(5),
    ]
    assert [record.is_spike for record in records] == [False] * 5
    analysis = convergenceAnalysis(spreads(0, 5, 5, 5, 10))
    assert analysis.reference_spread == Decimal(5)
    assert analysis.converged is False
    assert analysis.half_life_rounds is None

    # Pool spreads 10, 12, 11, 13 -> reference 11.5; anchor 0.5 at round 1,
    # round 2 converges to 0.5, round 3 converges to 1.5.  Every later
    # convergence is above half of the anchor, so nothing halves.
    records = analyzeBidSpreadConvergence(spreads(10, 12, 11, 13))
    assert [record.convergence for record in records] == [
        None,
        Decimal("0.5"),
        Decimal("0.5"),
        Decimal("1.5"),
    ]
    assert convergenceAnalysis(spreads(10, 12, 11, 13)).converged is False
    assert convergenceAnalysis(spreads(10, 12, 11, 13)).half_life_rounds is None

    # Pool spreads 0, 10, 12, 14 -> reference 11; anchor at round 1 is
    # |10 - 11| = 1, round 2 converges to 1, round 3 converges to 3.
    records = analyzeBidSpreadConvergence(spreads(0, 10, 12, 14))
    assert [record.convergence for record in records] == [
        None,
        Decimal(1),
        Decimal(1),
        Decimal(3),
    ]
    assert convergenceAnalysis(spreads(0, 10, 12, 14)).converged is False


def test_non_converging_duplicate_spreads_report_no_half_life():
    records = analyzeBidSpreadConvergence(spreads(10, 10, 10))
    assert [record.convergence for record in records] == [None, Decimal(0), Decimal(0)]
    analysis = convergenceAnalysis(spreads(10, 10, 10))
    assert analysis.reference_spread == Decimal(10)
    assert analysis.converged is False
    assert analysis.half_life_rounds is None
    assert analysis.spike_rounds == ()


def test_empty_round_reports_none_and_is_left_out_of_the_pool():
    records = analyzeBidSpreadConvergence(
        [
            {"round_index": 0, "bids": [5, 15]},
            {"round_index": 1, "bids": []},
            {"round_index": 2, "bids": [5, 9]},
            {"round_index": 3, "bids": [5, 7]},
        ]
    )
    assert [record.bid_count for record in records] == [2, 0, 2, 2]
    empty = records[1]
    assert empty.min_bid is None and empty.max_bid is None and empty.midpoint is None
    assert empty.spread is None and empty.reference_spread is None and empty.convergence is None
    assert empty.is_spike is False and empty.converged is False and empty.has_half_life is False
    # Pool is 10, 4, 2 -> reference 4; anchor is round 0's 10 (first pool member).
    assert [record.spread for record in records] == [Decimal(10), None, Decimal(4), Decimal(2)]
    assert [record.reference_spread for record in records] == [Decimal(4), None, Decimal(4), Decimal(4)]
    assert [record.convergence for record in records] == [None, None, Decimal(0), Decimal(2)]


def test_only_empty_rounds_yield_no_reference():
    records = analyzeBidSpreadConvergence(
        [{"round_index": 0, "bids": []}, {"round_index": 1, "bids": iter(())}]
    )
    assert [record.spread for record in records] == [None, None]
    analysis = convergenceAnalysis([{"round_index": 0, "bids": []}])
    assert analysis == ConvergenceAnalysis(
        first_round=None,
        half_life_rounds=None,
        half_life_from_round=None,
        half_life_to_round=None,
        converged=False,
        reference_spread=None,
        spike_rounds=(),
    )


def test_single_bid_and_identical_bids_have_zero_spread():
    records = analyzeBidSpreadConvergence(
        [
            {"round_index": 0, "bids": [7]},
            {"round_index": 1, "bids": [3, 3, 3]},
            {"round_index": 2, "bids": [0]},
        ]
    )
    assert [record.bid_count for record in records] == [1, 3, 1]
    assert [record.spread for record in records] == [Decimal(0), Decimal(0), Decimal(0)]
    assert [record.min_bid for record in records] == [Decimal(7), Decimal(3), Decimal(0)]
    assert [record.midpoint for record in records] == [Decimal(7), Decimal(3), Decimal(0)]
    assert [record.reference_spread for record in records] == [Decimal(0), Decimal(0), Decimal(0)]
    assert [record.convergence for record in records] == [None, Decimal(0), Decimal(0)]
    assert [record.is_spike for record in records] == [False, False, False]


def test_single_bid_and_empty_rounds_form_zero_spread_pool():
    records = analyzeBidSpreadConvergence(
        [{"round_index": 0, "bids": [7]}, {"round_index": 1, "bids": [7]}]
    )
    assert [record.spread for record in records] == [Decimal(0), Decimal(0)]
    assert [record.convergence for record in records] == [None, Decimal(0)]
    analysis = convergenceAnalysis(
        [{"round_index": 0, "bids": [7]}, {"round_index": 1, "bids": [7]}]
    )
    assert analysis.reference_spread == Decimal(0)
    assert analysis.converged is False


def test_midpoint_is_half_of_extreme_bids_and_ignores_bids_between():
    cases = [
        ([0, 1], "0.5"),
        ([10, 10.1], "10.05"),
        ([0, 1, 2], "1"),
        ([Decimal("0"), Decimal("1")], "0.5"),
        ([1, 2, 4], "2.5"),
        ([9, 100, 1], "50.5"),
    ]
    for bids, expected in cases:
        [record] = analyzeBidSpreadConvergence([{"round_index": 0, "bids": bids}])
        assert record.midpoint == Decimal(expected)
        assert record.midpoint == (record.min_bid + record.max_bid) / 2


def test_midpoint_rounds_repeating_division_in_a_local_context():
    # 1 / 3 style midpoints never appear for decimal inputs, but the division
    # still runs in a local context independent of the caller's precision.
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = "ROUND_DOWN"
        [record] = analyzeBidSpreadConvergence([{"round_index": 0, "bids": [1, 2, 4]}])
    assert record.midpoint == Decimal("2.5")
    with localcontext() as ctx:
        ctx.prec = 1
        [record] = analyzeBidSpreadConvergence([{"round_index": 0, "bids": [0, 1]}])
    assert record.midpoint == Decimal("0.5")
    assert DIVISION_PRECISION == 28


def test_midpoint_is_rounded_to_division_precision_when_it_is_not_terminating():
    # max + min spans 29 significant digits, so dividing by two in the local
    # 28-digit context rounds half-up at the last kept digit.
    low = Decimal("0.0000000000000000000000000001")
    high = Decimal("0.3000000000000000000000000001")
    [record] = analyzeBidSpreadConvergence([{"round_index": 0, "bids": [low, high]}])
    expected = Decimal("0.1500000000000000000000000001")
    assert record.midpoint == expected
    assert record.midpoint == _rounded_half_up((low + high) / 2)
    assert record.spread == Decimal("0.3")


def _rounded_half_up(value: Decimal) -> Decimal:
    import decimal as _decimal

    with _decimal.localcontext() as ctx:
        ctx.prec = DIVISION_PRECISION
        ctx.rounding = ROUNDING
        return +value


def test_float_bids_are_converted_through_repr_exactly():
    records = analyzeBidSpreadConvergence(
        [
            {"round_index": 0, "bids": [0.1, 0.3]},
            {"round_index": 1, "bids": [0.1, 0.2]},
            {"round_index": 2, "bids": [-0.0, 0.15]},
        ]
    )
    assert [record.spread for record in records] == [
        Decimal("0.2"),
        Decimal("0.1"),
        Decimal("0.15"),
    ]
    assert records[0].min_bid == Decimal("0.1")
    assert records[0].max_bid == Decimal("0.3")
    assert records[2].min_bid == Decimal(0)
    assert str(records[2].min_bid) == "0"


def test_signed_zero_is_normalized_to_zero():
    records = analyzeBidSpreadConvergence(
        [
            {"round_index": 0, "bids": [Decimal("-0"), 0, -0.0]},
            {"round_index": 1, "bids": [Decimal("0"), 0.0]},
        ]
    )
    for record in records:
        assert record.min_bid == 0
        assert str(record.min_bid) == "0"
        assert str(record.max_bid) == "0"
        assert record.midpoint == 0
        assert record.spread == 0


def test_bids_of_mixed_numeric_types_compare_exactly():
    records = analyzeBidSpreadConvergence(
        [
            {"round_index": 0, "bids": [1, Decimal("2.5"), 2.5, 0.5]},
            {"round_index": 1, "bids": [Decimal("0.1"), 0.2, 0.3]},
        ]
    )
    assert records[0].spread == Decimal("2.0")
    assert records[0].midpoint == Decimal("1.5")
    assert records[0].min_bid == Decimal("0.5")
    assert records[1].spread == Decimal("0.2")


def test_results_are_independent_of_round_and_bid_order():
    forward = analyzeBidSpreadConvergence(
        [
            {"round_index": 0, "bids": [1, 10, 5]},
            {"round_index": 1, "bids": [0, 6]},
            {"round_index": 2, "bids": [4, 4, 2]},
            {"round_index": 3, "bids": [3, 9, 7]},
        ]
    )
    backward = analyzeBidSpreadConvergence(
        [
            {"round_index": 3, "bids": [7, 9, 3]},
            {"round_index": 1, "bids": [6, 0]},
            {"round_index": 2, "bids": [2, 4, 4]},
            {"round_index": 0, "bids": [5, 10, 1]},
        ]
    )
    assert forward == backward
    assert [record.round_index for record in forward] == [0, 1, 2, 3]


def test_records_are_reported_in_ascending_round_index_order():
    records = analyzeBidSpreadConvergence(
        [
            {"round_index": 10, "bids": [0, 2]},
            {"round_index": 4, "bids": [0, 30]},
            {"round_index": 7, "bids": [0, 8]},
        ]
    )
    assert [record.round_index for record in records] == [4, 7, 10]
    assert [record.spread for record in records] == [Decimal(30), Decimal(8), Decimal(2)]


def test_round_indices_need_not_be_contiguous_and_spacing_drives_the_half_life():
    records = analyzeBidSpreadConvergence(
        [
            {"round_index": 0, "bids": [0, 10]},
            {"round_index": 2, "bids": [0, 12]},
            {"round_index": 8, "bids": [0, 14]},
        ]
    )
    # Sorted spreads 10, 12, 14 -> reference 12; anchor |10 - 12| = 2;
    # round 8 convergence 2; no halving of 2.
    assert [record.convergence for record in records] == [None, Decimal(0), Decimal(2)]
    assert convergenceAnalysis(
        [
            {"round_index": 0, "bids": [0, 10]},
            {"round_index": 2, "bids": [0, 12]},
            {"round_index": 8, "bids": [0, 14]},
        ]
    ).half_life_rounds is None

    spaced = [
        {"round_index": 0, "bids": [0, 10]},
        {"round_index": 5, "bids": [0, 8]},
        {"round_index": 10, "bids": [0, 14]},
        {"round_index": 15, "bids": [0, 9]},
        {"round_index": 20, "bids": [0, 11]},
        {"round_index": 25, "bids": [0, 16]},
        {"round_index": 30, "bids": [0, 12]},
    ]
    # Pool spreads 10, 8, 14, 9, 11, 16, 12 -> sorted 8, 9, 10, 11, 12, 14, 16
    # -> reference 11; anchor |8 - 11| = 3 at round 5; round 20 converges to 0.
    analysis = convergenceAnalysis(spaced)
    assert analysis.first_round == 5
    assert analysis.half_life_from_round == 5
    assert analysis.half_life_to_round == 20
    assert analysis.half_life_rounds == 20 - 5
    records = analyzeBidSpreadConvergence(spaced)
    assert [record.round_index for record in records] == [0, 5, 10, 15, 20, 25, 30]
    assert [record.convergence for record in records] == [
        None,
        Decimal(3),
        Decimal(3),
        Decimal(2),
        Decimal(0),
        Decimal(5),
        Decimal(1),
    ]
    assert [record.half_life_rounds for record in records] == [None, None, None, None, 15, None, None]


def test_input_may_be_a_generator_and_bids_may_be_generators():
    rounds = (
        {"round_index": index, "bids": (bid for bid in [0, spread])}
        for index, spread in enumerate([10, 8, 6])
    )
    records = analyzeBidSpreadConvergence(rounds)
    assert [record.spread for record in records] == [Decimal(10), Decimal(8), Decimal(6)]
    assert [record.reference_spread for record in records] == [Decimal(8), Decimal(8), Decimal(8)]


def test_records_may_be_objects_instead_of_mappings():
    records = analyzeBidSpreadConvergence([Round(0, [0, 10]), Round(1, [0, 12]), Round(2, [0, 14])])
    assert [record.round_index for record in records] == [0, 1, 2]
    assert [record.spread for record in records] == [Decimal(10), Decimal(12), Decimal(14)]
    assert records[0].reference_spread == Decimal(12)


def test_other_keys_are_ignored_and_never_reach_results():
    records = analyzeBidSpreadConvergence(
        [
            {"round_index": 0, "bids": [1, 3], "secret": "token-123", "requester": "alice"},
            {"round_index": 1, "bids": [1, 5], "notes": "private"},
        ]
    )
    text = repr(records)
    assert "token-123" not in text and "alice" not in text and "private" not in text
    assert all(
        not hasattr(record, "secret") and not hasattr(record, "notes") for record in records
    )


def test_empty_input_yields_empty_list_and_inconclusive_analysis():
    assert analyzeBidSpreadConvergence([]) == []
    assert analyzeBidSpreadConvergence(iter(())) == []
    assert convergenceAnalysis([]) == ConvergenceAnalysis(
        first_round=None,
        half_life_rounds=None,
        half_life_from_round=None,
        half_life_to_round=None,
        converged=False,
        reference_spread=None,
        spike_rounds=(),
    )


def test_snake_case_alias_is_the_same_function():
    assert analyze_bid_spread_convergence is analyzeBidSpreadConvergence
    rounds = spreads(10, 12, 14)
    assert analyze_bid_spread_convergence(rounds) == analyzeBidSpreadConvergence(rounds)


def test_default_spike_factor_and_window_constants():
    assert Decimal(DEFAULT_SPIKE_FACTOR) == 3
    assert SPIKE_WINDOW == 2
    assert isinstance(DEFAULT_SPIKE_FACTOR, Decimal)
    # No spike is flagged before SPIKE_WINDOW earlier pool rounds exist: two
    # pool rounds are needed before a later round can be flagged, and a
    # flagged round is only confirmed by a following round.
    records = analyzeBidSpreadConvergence(spreads(1, 1, 1000))
    assert [record.is_spike for record in records] == [False, False, True]
    records = analyzeBidSpreadConvergence(spreads(1, 1000, 1))
    assert [record.is_spike for record in records] == [False, False, False]
    records = analyzeBidSpreadConvergence(spreads(1, 1, 1, 1000, 1))
    assert [record.is_spike for record in records] == [False, False, False, True, False]
    records = analyzeBidSpreadConvergence(spreads(1, 1, 1000, 1001))
    # 1000 is held back; the final 1001 is the only round left and is still
    # above the running limit when it is judged against the window without
    # 1000, so it is flagged and 1000 is released into the pool unflagged.
    assert [record.is_spike for record in records] == [False, False, False, True]
    records = analyzeBidSpreadConvergence(spreads(1, 1, 1000, 1))
    # 1000 is held back and the ordinary 1 confirms it as a spike.
    assert [record.is_spike for record in records] == [False, False, True, False]


def test_spike_at_exact_multiple_of_running_median_is_not_flagged():
    # Pool spreads 2, 4 -> running median 3; 3 * 3 = 9 exactly is not above.
    records = analyzeBidSpreadConvergence(spreads(2, 4, 9, 5))
    assert [record.is_spike for record in records] == [False, False, False, False]
    # One step above the limit is a spike when the next round is ordinary.
    records = analyzeBidSpreadConvergence(spreads(2, 4, Decimal("9.000001"), 5))
    assert [record.is_spike for record in records] == [False, False, True, False]


def test_spike_is_flagged_only_once_the_next_round_is_ordinary():
    records = analyzeBidSpreadConvergence(spreads(1, 1, 1, 100))
    assert [record.is_spike for record in records] == [False, False, False, True]
    assert records[3].reference_spread is None and records[3].convergence is None
    assert records[3].converged is False and records[3].has_half_life is False
    assert convergenceAnalysis(spreads(1, 1, 1, 100)).spike_rounds == (3,)


def test_spike_does_not_move_the_running_reference():
    # Running reference after 2, 4, 6 is 4; 50 is flagged and ignored; 5 is
    # compared with the pool median 4 (not with 50).
    records = analyzeBidSpreadConvergence(spreads(2, 4, 6, 50, 5, 5, 5, 6))
    assert records[3].is_spike is True
    assert [record.is_spike for record in records] == [
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    analysis = convergenceAnalysis(spreads(2, 4, 6, 50, 5, 5, 5, 6))
    assert analysis.spike_rounds == (3,)
    assert analysis.reference_spread == Decimal(5)


def test_spike_never_sits_before_another_above_limit_round():
    # 50 is followed by 51 above the limit: the pair is a regime shift and
    # neither is flagged.  The trailing 52 then sits above the new running
    # median and, with no round left to confirm it, is held back and then
    # flagged; the pooled median of 10, 11, 12, 50, 51 is 12.
    records = analyzeBidSpreadConvergence(spreads(10, 11, 12, 50, 51, 52))
    assert [record.is_spike for record in records] == [False, False, False, False, False, True]
    analysis = convergenceAnalysis(spreads(10, 11, 12, 50, 51, 52))
    assert analysis.spike_rounds == (5,)
    assert analysis.reference_spread == Decimal(12)
    assert [record.reference_spread for record in records] == [Decimal(12)] * 5 + [None]


def test_regime_shift_is_confirmed_by_second_large_round_even_without_halving():
    records = analyzeBidSpreadConvergence(spreads(10, 11, 12, 50, 51, 52, 53))
    assert [record.is_spike for record in records] == [False] * 7
    analysis = convergenceAnalysis(spreads(10, 11, 12, 50, 51, 52, 53))
    # Reference 50; the anchor at round 1 has convergence |11 - 50| = 39 and
    # the round 3 spread 50 converges exactly (0 <= 19.5), two rounds later.
    assert analysis.reference_spread == Decimal(50)
    assert analysis.spike_rounds == ()
    assert analysis.half_life_from_round == 1
    assert analysis.half_life_to_round == 3
    assert analysis.half_life_rounds == 2


def test_isolated_spikes_are_reported_in_analysis_in_round_order():
    rounds = [
        {"round_index": 9, "bids": [0, 100]},
        {"round_index": 1, "bids": [0, 1]},
        {"round_index": 2, "bids": [0, 1]},
        {"round_index": 3, "bids": [0, 1]},
        {"round_index": 4, "bids": [0, 1]},
    ]
    records = analyzeBidSpreadConvergence(rounds)
    assert [record.round_index for record in records] == [1, 2, 3, 4, 9]
    assert [record.is_spike for record in records] == [False, False, False, False, True]
    assert convergenceAnalysis(rounds).spike_rounds == (9,)


def test_spike_factor_is_configurable_and_validated():
    # Pool spreads 2, 4 -> running median 3; 10 is above 3 * 3 = 9 and the
    # following 5 is ordinary, so the 10 is flagged.
    rounds = spreads(2, 4, 10, 5)
    assert analyzeBidSpreadConvergence(rounds)[2].is_spike is True
    assert analyzeBidSpreadConvergence(rounds, spike_factor=4)[2].is_spike is False
    assert analyzeBidSpreadConvergence(rounds, spike_factor=Decimal("4.0"))[2].is_spike is False
    assert analyzeBidSpreadConvergence(rounds, spike_factor=1.5)[2].is_spike is False
    # Factor 1.5 on a median of 3 is a limit of 4.5: the 5 is above it but
    # is the last round; with an ordinary 4 after it the 5 is flagged.
    assert analyzeBidSpreadConvergence(spreads(2, 4, 5, 4), spike_factor=1.5)[2].is_spike is True
    assert analyzeBidSpreadConvergence(spreads(2, 4, 5, 4), spike_factor=2)[2].is_spike is False
    # spike_factor=0 flags anything strictly above the running median: the
    # 2 is held back, then confirmed by the ordinary 1 after it.
    records = analyzeBidSpreadConvergence(spreads(1, 1, 1, 2, 1), spike_factor=0)
    assert [record.is_spike for record in records] == [False, False, False, False, True]
    # A zero spike_factor still never flags a zero spread.
    records = analyzeBidSpreadConvergence(spreads(1, 2, 0, 3), spike_factor=0)
    assert records[2].is_spike is False
    analysis = convergenceAnalysis(rounds, spike_factor=4)
    assert analysis.spike_rounds == ()
    assert convergenceAnalysis(rounds).spike_rounds == (2,)


def test_spike_factor_of_zero_with_zero_running_median_flags_positive_spreads():
    records = analyzeBidSpreadConvergence(
        [{"round_index": 0, "bids": [5]}, {"round_index": 1, "bids": [5]}, {"round_index": 2, "bids": [0, 1]}],
        spike_factor=0,
    )
    assert records[2].is_spike is True
    assert convergenceAnalysis(
        [{"round_index": 0, "bids": [5]}, {"round_index": 1, "bids": [5]}, {"round_index": 2, "bids": [0, 1]}],
        spike_factor=0,
    ).spike_rounds == (2,)


def test_zero_spread_rounds_join_the_pool_and_set_a_zero_running_reference():
    records = analyzeBidSpreadConvergence(
        [{"round_index": 0, "bids": [5]}, {"round_index": 1, "bids": [5]}, {"round_index": 2, "bids": [0, 1]}, {"round_index": 3, "bids": [5]}]
    )
    assert [record.spread for record in records] == [Decimal(0), Decimal(0), Decimal(1), Decimal(0)]
    assert records[2].is_spike is True
    assert records[2].reference_spread is None
    assert [record.is_spike for record in records] == [False, False, True, False]
    assert convergenceAnalysis(
        [{"round_index": 0, "bids": [5]}, {"round_index": 1, "bids": [5]}, {"round_index": 2, "bids": [0, 1]}, {"round_index": 3, "bids": [5]}]
    ).spike_rounds == (2,)


def test_empty_round_breaks_a_waiting_spike_suspicion():
    rounds = [
        {"round_index": 0, "bids": [0, 1]},
        {"round_index": 1, "bids": [0, 1]},
        {"round_index": 2, "bids": [0, 50]},
        {"round_index": 3, "bids": []},
        {"round_index": 4, "bids": [0, 2]},
    ]
    records = analyzeBidSpreadConvergence(rounds)
    assert [record.spread for record in records] == [Decimal(1), Decimal(1), Decimal(50), None, Decimal(2)]
    assert [record.is_spike for record in records] == [False, False, True, False, False]
    assert convergenceAnalysis(rounds).spike_rounds == (2,)


def test_a_round_after_an_empty_round_is_judged_on_its_own_merits():
    rounds = [
        {"round_index": 0, "bids": [0, 1]},
        {"round_index": 1, "bids": [0, 1]},
        {"round_index": 2, "bids": []},
        {"round_index": 3, "bids": [0, 50]},
        {"round_index": 4, "bids": [0, 2]},
    ]
    records = analyzeBidSpreadConvergence(rounds)
    assert [record.is_spike for record in records] == [False, False, False, True, False]

    # Large rounds after the gap are judged one at a time: the 50 is held
    # back because it is above the running median of the pool rounds before
    # it (1); the 52 is itself above that reference, so the 50 joins the pool
    # unflagged and the 52 is held back.  With the replay ending there, the
    # 52 is still flagged as the spike.
    rounds = [
        {"round_index": 0, "bids": [0, 1]},
        {"round_index": 1, "bids": [0, 1]},
        {"round_index": 2, "bids": []},
        {"round_index": 3, "bids": [0, 50]},
        {"round_index": 4, "bids": [0, 52]},
    ]
    records = analyzeBidSpreadConvergence(rounds)
    assert [record.is_spike for record in records] == [False, False, False, False, True]

    # A round that dips below the reference after the gap is never a spike.
    rounds[4] = {"round_index": 4, "bids": [0, 0]}
    records = analyzeBidSpreadConvergence(rounds)
    assert [record.is_spike for record in records] == [False, False, False, True, False]


def test_ancillary_rounds_do_not_change_pool_medians_when_spikes_are_removed():
    base = spreads(10, 11, 12, 20, 21, 22)
    records = analyzeBidSpreadConvergence(spreads(10, 11, 12, 50, 20, 21, 22))
    without_spike = [record for record in records if not record.is_spike]
    assert [record.spread for record in without_spike] == [record.spread for record in analyzeBidSpreadConvergence(base)]
    # Pool spreads 10, 11, 12, 20, 21, 22 -> sorted 10, 11, 12, 20, 21, 22 ->
    # reference (12 + 20) / 2 = 16.
    assert without_spike[0].reference_spread == Decimal(16)
    assert without_spike[0].reference_spread == analyzeBidSpreadConvergence(base)[0].reference_spread


def test_results_ignore_global_decimal_context_precision_and_rounding():
    rounds = [
        {"round_index": 0, "bids": [Decimal("1.000000001"), Decimal("2.000000003")]},
        {"round_index": 1, "bids": [Decimal("1.000000001"), Decimal("1.500000002")]},
        {"round_index": 2, "bids": [Decimal("1.000000001"), Decimal("1.2500000025")]},
    ]
    expected = analyzeBidSpreadConvergence(rounds)
    expected_analysis = convergenceAnalysis(rounds)
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUNDING
        assert analyzeBidSpreadConvergence(rounds) == expected
        assert convergenceAnalysis(rounds) == expected_analysis
        ctx.prec = 1
        assert analyzeBidSpreadConvergence(rounds) == expected
    assert expected[0].spread == Decimal("1.000000002")
    assert expected[1].spread == Decimal("0.500000001")
    assert expected[2].spread == Decimal("0.2500000015")
    assert expected_analysis.reference_spread == Decimal("0.500000001")
    assert expected[1].convergence == Decimal(0)
    assert expected[2].convergence == Decimal("0.2499999995")
    assert expected_analysis.converged is False


def test_large_decimal_context_never_loses_exact_spread():
    rounds = [
        {"round_index": 0, "bids": [Decimal("100000000000000000000.0000000000000000001"), Decimal("100000000000000000000.0000000000000000009")]},
    ]
    [record] = analyzeBidSpreadConvergence(rounds)
    assert record.spread == Decimal("0.0000000000000000008")
    assert record.min_bid == Decimal("100000000000000000000.0000000000000000001")


def test_to_dict_has_stable_keys_and_plain_values():
    records = analyzeBidSpreadConvergence(spreads(10, 11, 12, 50, 20, 21, 22, 23))
    as_dict = records[4].to_dict()
    assert list(as_dict) == [
        "round_index",
        "bid_count",
        "min_bid",
        "max_bid",
        "midpoint",
        "spread",
        "is_spike",
        "reference_spread",
        "convergence",
        "converged",
        "half_life_rounds",
        "has_half_life",
    ]
    assert as_dict["round_index"] == 4
    assert as_dict["converged"] is True
    assert as_dict["half_life_rounds"] == 3
    assert as_dict["has_half_life"] is True
    assert as_dict["is_spike"] is False

    analysis = convergenceAnalysis(spreads(10, 11, 12, 50, 20, 21, 22, 23)).to_dict()
    assert list(analysis) == [
        "first_round",
        "half_life_rounds",
        "half_life_from_round",
        "half_life_to_round",
        "converged",
        "reference_spread",
        "spike_rounds",
    ]
    assert analysis["spike_rounds"] == [3]
    assert isinstance(analysis["spike_rounds"], list)


def test_records_and_analysis_are_frozen():
    [record] = analyzeBidSpreadConvergence(spreads(1))
    with pytest.raises(Exception):
        record.spread = Decimal(2)  # type: ignore[misc]
    analysis = convergenceAnalysis(spreads(1))
    with pytest.raises(Exception):
        analysis.converged = True  # type: ignore[misc]


def test_analysis_agrees_with_records_for_several_inputs():
    cases = [
        spreads(10, 11, 12, 50, 20, 21, 22, 23),
        spreads(10, 11, 12, 50, 51, 52, 53),
        spreads(0, 10, 5),
        spreads(10, 6, 2, 4),
        spreads(10, 10, 10),
        spreads(10, 11, 12, 50),
        [
            {"round_index": 0, "bids": []},
            {"round_index": 1, "bids": [0, 10]},
            {"round_index": 2, "bids": [0, 12]},
            {"round_index": 3, "bids": [0, 9]},
        ],
    ]
    for rounds in cases:
        records = analyzeBidSpreadConvergence(rounds)
        analysis = convergenceAnalysis(rounds)
        converged = [record for record in records if record.converged]
        assert [record.round_index for record in records if record.is_spike] == list(analysis.spike_rounds)
        assert all(
            record.reference_spread == analysis.reference_spread
            for record in records
            if record.spread is not None and not record.is_spike and analysis.reference_spread is not None
        )
        assert analysis.converged == (analysis.half_life_rounds is not None)
        assert (analysis.first_round is None) == (not analysis.converged)
        if analysis.converged:
            assert analysis.half_life_from_round == analysis.first_round
            assert (
                analysis.half_life_rounds
                == analysis.half_life_to_round - analysis.first_round
            )
            target = next(
                record for record in records if record.round_index == analysis.half_life_to_round
            )
            assert target.half_life_rounds == analysis.half_life_rounds
            assert [record.round_index for record in records if record.has_half_life] == [
                analysis.half_life_to_round
            ]
        else:
            assert analysis.half_life_from_round is None and analysis.half_life_to_round is None
            assert not any(record.has_half_life for record in records)
        assert len(converged) <= len(records)


def test_anchor_is_independent_of_where_the_spike_was_in_the_input():
    # Spikes are excluded from the pool, so the anchor is the first pool
    # round after the earliest one: spreads 10, 11, 12, 50, 12 -> pool
    # 10, 11, 12, 12 -> reference 11.5; anchor |11 - 11.5| = 0.5 at round 1.
    rounds = spreads(10, 11, 12, 50, 12)
    records = analyzeBidSpreadConvergence(rounds)
    assert [record.is_spike for record in records] == [False, False, False, True, False]
    assert [record.convergence for record in records] == [
        None,
        Decimal("0.5"),
        Decimal("0.5"),
        None,
        Decimal("0.5"),
    ]
    assert convergenceAnalysis(rounds).reference_spread == Decimal("11.5")


def test_multiple_spikes_can_be_flagged_when_separated_by_ordinary_rounds():
    rounds = spreads(10, 11, 12, 50, 11, 60, 12, 13)
    records = analyzeBidSpreadConvergence(rounds)
    assert [record.is_spike for record in records] == [
        False,
        False,
        False,
        True,
        False,
        True,
        False,
        False,
    ]
    analysis = convergenceAnalysis(rounds)
    assert analysis.spike_rounds == (3, 5)
    # 50 is above 3 * 11 (running median of 10, 11, 12) and followed by the
    # ordinary 11, so it is a spike; 60 is above 3 * 11 (running median of
    # 10, 11, 12, 11, 12) and followed by the ordinary 12, so it is too.
    # Pool spreads 10, 11, 12, 11, 12, 13 -> sorted 10, 11, 11, 12, 12, 13 ->
    # reference (11 + 12) / 2 = 11.5.
    assert analysis.reference_spread == Decimal("11.5")


def test_two_consecutive_large_rounds_after_a_spike_are_a_regime_shift():
    # 50 is held back; 51 is also above the running limit of 11 (median of
    # 10, 11, 12), so 50 joins the pool unflagged and 51 is held back in
    # turn.  The 52 that follows is above the running limit of 12 (median of
    # 10, 11, 12, 50), so 51 joins the pool unflagged and the 52 is held
    # back.  The ordinary 11 after it confirms the 52 as an isolated spike.
    rounds = spreads(10, 11, 12, 50, 51, 52, 11)
    records = analyzeBidSpreadConvergence(rounds)
    assert [record.is_spike for record in records] == [
        False,
        False,
        False,
        False,
        False,
        True,
        False,
    ]
    analysis = convergenceAnalysis(rounds)
    assert analysis.spike_rounds == (5,)
    # Pool spreads 10, 11, 12, 50, 51, 11 -> sorted 10, 11, 11, 12, 50, 51 ->
    # reference (11 + 12) / 2 = 11.5.
    assert analysis.reference_spread == Decimal("11.5")


def test_round_record_input_with_round_index_and_bid_list_attributes():
    @dataclass(frozen=True)
    class Book:
        round_index: int
        bids: tuple

    records = analyzeBidSpreadConvergence([Book(0, (3, 1)), Book(1, (4, 2))])
    assert [record.spread for record in records] == [Decimal(2), Decimal(2)]
    assert records[1].reference_spread == Decimal(2)
    assert records[1].convergence == Decimal(0)


@pytest.mark.parametrize("source", [None, "abc", b"abc", 42, Decimal(1), {"round_index": 0}])
def test_rejects_invalid_rounds_container(source):
    with pytest.raises(TypeError):
        analyzeBidSpreadConvergence(source)


@pytest.mark.parametrize(
    "rounds",
    [
        [None],
        ["x"],
        [42],
        [Decimal(1)],
        [["round_index", 0]],
        [(0, [1])],
    ],
)
def test_rejects_invalid_round_entries(rounds):
    with pytest.raises(TypeError):
        analyzeBidSpreadConvergence(rounds)


@pytest.mark.parametrize(
    "round_entry",
    [
        {"bids": [1, 2]},
        {"round_index": 0},
        {"round_index": None, "bids": []},
        {"round_index": True, "bids": []},
        {"round_index": 1.0, "bids": []},
        {"round_index": "0", "bids": []},
    ],
)
def test_rejects_missing_or_bad_fields(round_entry):
    with pytest.raises((TypeError, ValueError)):
        analyzeBidSpreadConvergence([round_entry])


def test_rejects_missing_attributes_on_objects():
    @dataclass
    class NoBids:
        round_index: int = 0

    @dataclass
    class NoIndex:
        bids: tuple = (1, 2)

    with pytest.raises(ValueError, match="bids"):
        analyzeBidSpreadConvergence([NoBids()])
    with pytest.raises(ValueError, match="round_index"):
        analyzeBidSpreadConvergence([NoIndex()])


@pytest.mark.parametrize("round_index", [-1, -5])
def test_rejects_negative_round_index(round_index):
    with pytest.raises(ValueError, match="round_index"):
        analyzeBidSpreadConvergence([{"round_index": round_index, "bids": []}])


def test_rejects_duplicate_round_index():
    with pytest.raises(ValueError, match="duplicate"):
        analyzeBidSpreadConvergence(
            [{"round_index": 1, "bids": [1, 2]}, {"round_index": 1, "bids": [3, 4]}]
        )


@pytest.mark.parametrize("bids", [None, "123", b"12", 12, Decimal(1), {"a": 1}])
def test_rejects_invalid_bids_containers(bids):
    with pytest.raises(TypeError):
        analyzeBidSpreadConvergence([{"round_index": 0, "bids": bids}])


@pytest.mark.parametrize("bid", [True, False, None, "1", b"1", complex(1, 2), [1]])
def test_rejects_non_numeric_bids(bid):
    with pytest.raises(TypeError):
        analyzeBidSpreadConvergence([{"round_index": 0, "bids": [bid]}])


@pytest.mark.parametrize("bid", [float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("-Infinity")])
def test_rejects_non_finite_bids(bid):
    with pytest.raises(ValueError):
        analyzeBidSpreadConvergence([{"round_index": 0, "bids": [Decimal(1), bid]}])


@pytest.mark.parametrize("bid", [-1, -0.001, Decimal("-0.5"), Decimal("-1000000000000000000000")])
def test_rejects_negative_bids(bid):
    with pytest.raises(ValueError, match="non-negative"):
        analyzeBidSpreadConvergence([{"round_index": 0, "bids": [Decimal(1), bid]}])


def test_errors_do_not_leak_ignored_fields():
    secret = "super-secret-value"
    with pytest.raises(TypeError) as caught:
        analyzeBidSpreadConvergence([{"round_index": 0, "bids": [secret], "token": secret}])
    assert secret not in str(caught.value)
    with pytest.raises(TypeError) as caught:
        analyzeBidSpreadConvergence([{"round_index": 0, "bids": [True], "token": secret}])
    assert secret not in str(caught.value)


@pytest.mark.parametrize("factor", [-1, -0.5, Decimal("-0.0001"), float("nan"), float("inf"), Decimal("Infinity"), Decimal("NaN")])
def test_rejects_invalid_spike_factor_values(factor):
    with pytest.raises(ValueError, match="spike_factor"):
        analyzeBidSpreadConvergence([], spike_factor=factor)
    with pytest.raises(ValueError, match="spike_factor"):
        convergenceAnalysis([], spike_factor=factor)


@pytest.mark.parametrize("factor", [True, False, None, "3", b"3", [3]])
def test_rejects_invalid_spike_factor_types(factor):
    with pytest.raises(TypeError, match="spike_factor"):
        analyzeBidSpreadConvergence([], spike_factor=factor)


def test_validation_runs_before_analysis_for_convergenceAnalysis():
    with pytest.raises(TypeError):
        convergenceAnalysis(None)
    with pytest.raises(ValueError):
        convergenceAnalysis([{"round_index": 0, "bids": [-1]}])


def test_deterministic_across_repeated_calls():
    rounds = spreads(10, 11, 12, 50, 20, 21, 22, 23)
    first = analyzeBidSpreadConvergence(rounds)
    for _ in range(5):
        assert analyzeBidSpreadConvergence(rounds) == first
    assert convergenceAnalysis(rounds) == convergenceAnalysis(list(reversed(rounds)))
