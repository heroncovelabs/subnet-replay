import dataclasses
import decimal
from decimal import Decimal

import pytest

from subnet_replay.cost_savings_calculator import (
    CohortCost,
    SavingsSummary,
    compute_cost_savings,
)


def trace(cost, wall, accepted, outcome_id=None, **extra):
    record = {"cost_usd": cost, "wall_time_ms": wall, "accepted": accepted, **extra}
    if outcome_id is not None:
        record["outcome_id"] = outcome_id
    return record


BASELINE = [
    trace("0.30", 100, False, "a"),
    trace("0.30", 120, True, "a"),
    trace("0.30", 90, True, "b"),
    trace("0.30", 200, False, "c"),
]
CANDIDATE = [
    trace("0.20", 80, True, "a"),
    trace("0.20", 60, True, "b"),
    trace("0.20", 70, True, "c"),
]


def as_decimals(traces):
    return [{**t, "cost_usd": Decimal(t["cost_usd"])} for t in traces]


def test_happy_path_compares_cost_per_accepted_outcome():
    summary = compute_cost_savings(as_decimals(BASELINE), as_decimals(CANDIDATE))

    assert isinstance(summary, SavingsSummary)
    assert summary.baseline == CohortCost(
        trace_count=4,
        outcome_count=3,
        accepted_count=2,
        rejected_attempt_count=2,
        retry_count=1,
        total_cost=Decimal("1.20"),
        wasted_cost=Decimal("0.60"),
        total_wall_time_ms=Decimal(510),
        wasted_wall_time_ms=Decimal(300),
        cost_per_accepted_outcome=Decimal("0.60"),
        wall_time_per_accepted_outcome_ms=Decimal(255),
    )
    assert summary.candidate.accepted_count == 3
    assert summary.candidate.retry_count == 0
    assert summary.candidate.cost_per_accepted_outcome == Decimal("0.2")
    assert summary.candidate.wall_time_per_accepted_outcome_ms == Decimal(70)
    assert summary.savings_per_accepted_outcome == Decimal("0.40")
    assert summary.savings_pct == Decimal("66.66666666666666666666666667")
    assert summary.wall_time_saved_per_accepted_outcome_ms == Decimal(185)
    assert summary.wasted_cost_saved == Decimal("0.60")
    assert summary.wasted_wall_time_saved_ms == Decimal(300)


def test_rejected_retries_raise_cost_per_accepted_outcome():
    clean = [trace(1, 10, True, "x")]
    retried = [trace(1, 10, False, "x"), trace(1, 10, False, "x"), trace(1, 10, True, "x")]
    summary = compute_cost_savings(retried, clean)

    assert summary.baseline.retry_count == 2
    assert summary.baseline.rejected_attempt_count == 2
    assert summary.baseline.accepted_count == 1
    assert summary.baseline.cost_per_accepted_outcome == Decimal(3)
    assert summary.baseline.wasted_wall_time_ms == Decimal(20)
    assert summary.savings_per_accepted_outcome == Decimal(2)
    assert summary.wall_time_saved_per_accepted_outcome_ms == Decimal(20)


def test_candidate_regression_yields_negative_savings():
    summary = compute_cost_savings([trace(1, 10, True)], [trace(3, 50, True)])

    assert summary.savings_per_accepted_outcome == Decimal(-2)
    assert summary.savings_pct == Decimal(-200)
    assert summary.wall_time_saved_per_accepted_outcome_ms == Decimal(-40)


def test_float_inputs_are_converted_exactly():
    summary = compute_cost_savings(
        [trace(0.1, 0.5, True), trace(0.2, 0.25, True)],
        [trace(0.1, 0.25, True), trace(0.1, 0.25, True)],
    )

    assert summary.baseline.total_cost == Decimal("0.3")
    assert summary.baseline.cost_per_accepted_outcome == Decimal("0.15")
    assert summary.savings_per_accepted_outcome == Decimal("0.05")
    assert summary.wall_time_saved_per_accepted_outcome_ms == Decimal("0.125")


def test_traces_without_outcome_id_are_separate_outcomes():
    summary = compute_cost_savings([trace(1, 1, True), trace(1, 1, True)], [])

    assert summary.baseline.outcome_count == 2
    assert summary.baseline.retry_count == 0
    assert summary.baseline.accepted_count == 2


def test_outcome_ids_are_scoped_per_cohort_and_accept_ints():
    summary = compute_cost_savings([trace(1, 1, True, 7)], [trace(1, 1, True, 7)])

    assert summary.baseline.retry_count == 0
    assert summary.candidate.retry_count == 0


def test_empty_cohorts_yield_none_ratios():
    summary = compute_cost_savings([], [])

    assert summary.baseline.trace_count == 0
    assert summary.baseline.total_cost == Decimal(0)
    assert summary.baseline.cost_per_accepted_outcome is None
    assert summary.savings_per_accepted_outcome is None
    assert summary.savings_pct is None
    assert summary.wall_time_saved_per_accepted_outcome_ms is None
    assert summary.wasted_cost_saved == Decimal(0)


def test_no_accepted_outcomes_counts_all_cost_as_waste():
    summary = compute_cost_savings([trace(2, 30, False, "a")], [trace(1, 10, True, "a")])

    assert summary.baseline.cost_per_accepted_outcome is None
    assert summary.baseline.wasted_cost == Decimal(2)
    assert summary.savings_per_accepted_outcome is None
    assert summary.savings_pct is None
    assert summary.wasted_cost_saved == Decimal(2)
    assert summary.wasted_wall_time_saved_ms == Decimal(30)


def test_zero_cost_baseline_has_no_percentage():
    summary = compute_cost_savings([trace(0, 5, True)], [trace(0, 5, True)])

    assert summary.savings_per_accepted_outcome == Decimal(0)
    assert summary.savings_pct is None


def test_accepts_generators():
    summary = compute_cost_savings(iter(as_decimals(BASELINE)), (t for t in as_decimals(CANDIDATE)))

    assert summary.baseline.trace_count == 4
    assert summary.candidate.trace_count == 3


def test_result_is_deterministic_and_independent_of_global_context():
    expected = compute_cost_savings(as_decimals(BASELINE), as_decimals(CANDIDATE))
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        again = compute_cost_savings(as_decimals(BASELINE), as_decimals(CANDIDATE))
    assert again == expected


def test_private_reserve_and_margin_fields_are_not_leaked():
    secret = {"reserve_formula": "cost * 1.37", "margin_pct": Decimal("42")}
    summary = compute_cost_savings(
        [trace(1, 1, True, **secret)], [trace(1, 1, True, **secret)]
    )
    field_names = {f.name for f in dataclasses.fields(SavingsSummary)}
    field_names |= {f.name for f in dataclasses.fields(CohortCost)}

    assert not any("reserve" in name or "margin" in name for name in field_names)
    text = repr(summary)
    assert "1.37" not in text and "42" not in text
    assert "reserve" not in text and "margin" not in text


def test_summary_is_immutable():
    summary = compute_cost_savings([], [])
    with pytest.raises(dataclasses.FrozenInstanceError):
        summary.savings_pct = Decimal(1)


@pytest.mark.parametrize(
    "bad, error",
    [
        ({"wall_time_ms": 1, "accepted": True}, ValueError),
        ({"cost_usd": 1, "accepted": True}, ValueError),
        ({"cost_usd": 1, "wall_time_ms": 1}, ValueError),
        (trace("1", 1, True), TypeError),
        (trace(True, 1, True), TypeError),
        (trace(1, None, True), TypeError),
        (trace(-1, 1, True), ValueError),
        (trace(1, -0.5, True), ValueError),
        (trace(float("nan"), 1, True), ValueError),
        (trace(1, float("inf"), True), ValueError),
        (trace(Decimal("Infinity"), 1, True), ValueError),
        (trace(Decimal("NaN"), 1, True), ValueError),
        (trace(1, 1, "yes"), TypeError),
        (trace(1, 1, 1), TypeError),
        (trace(1, 1, True, outcome_id=""), ValueError),
        (trace(1, 1, True, outcome_id=1.5), TypeError),
        (trace(1, 1, True, outcome_id=True), TypeError),
        (["not", "a", "mapping"], TypeError),
    ],
)
def test_malformed_traces_are_rejected(bad, error):
    with pytest.raises(error):
        compute_cost_savings([bad], [])
    with pytest.raises(error):
        compute_cost_savings([], [bad])


def test_error_message_names_cohort_and_index():
    with pytest.raises(ValueError, match=r"candidate trace 1"):
        compute_cost_savings([], [trace(1, 1, True), trace(-1, 1, True)])


@pytest.mark.parametrize("cohort", ["abc", b"abc", {"cost_usd": 1}])
def test_non_sequence_cohorts_are_rejected(cohort):
    with pytest.raises(TypeError):
        compute_cost_savings(cohort, [])
