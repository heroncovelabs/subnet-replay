import dataclasses
import decimal
import json
from decimal import Decimal

import pytest

from subnet_replay.cost_per_accepted_unit_analyzer import (
    DIVISION_PRECISION,
    UNWINDOWED,
    CohortCostSummary,
    CostPerAcceptedUnit,
    analyze_cost_per_accepted_unit,
    cohort_cost_summaries,
    marginal_cost_changes,
)


def spend(cohort, window, cost):
    return {"cohort": cohort, "window": window, "cost_usd": cost}


def outcome(cohort, window, accepted):
    return {"cohort": cohort, "window": window, "accepted_units": accepted}


LEDGER = {
    "spend_ledger": [
        spend("cohort-a", "w1", 10),
        spend("cohort-a", "w2", 12),
        spend("cohort-a", "w3", 15),
        spend("cohort-b", "w1", 4),
        spend("cohort-b", "w2", 6),
    ],
    "outcome_ledger": [
        outcome("cohort-a", "w1", 10),
        outcome("cohort-a", "w2", 8),
        outcome("cohort-a", "w3", 12),
        outcome("cohort-b", "w1", 0),
        outcome("cohort-b", "w2", 3),
    ],
}


def test_happy_path_reports_cost_per_accepted_unit_and_marginal_changes():
    rows = analyze_cost_per_accepted_unit(LEDGER)
    assert rows == [
        CostPerAcceptedUnit("cohort-a", "w1", Decimal(10), 10, Decimal(1), None, None),
        CostPerAcceptedUnit(
            "cohort-a", "w2", Decimal(12), 8, Decimal("1.5"), Decimal(1), Decimal("0.5")
        ),
        CostPerAcceptedUnit(
            "cohort-a", "w3", Decimal(15), 12, Decimal("1.25"), Decimal("1.5"), Decimal("-0.25")
        ),
        CostPerAcceptedUnit("cohort-b", "w1", Decimal(4), 0, None, None, None),
        CostPerAcceptedUnit("cohort-b", "w2", Decimal(6), 3, Decimal(2), None, None),
    ]
    b1 = rows[3]
    assert b1.zero_accepted is True
    assert b1.total_cost == Decimal(4)
    assert rows[2].zero_accepted is False


def test_marginal_cost_changes_filters_to_comparable_transitions():
    changes = marginal_cost_changes(LEDGER)
    assert [(c.cohort, c.window) for c in changes] == [("cohort-a", "w2"), ("cohort-a", "w3")]
    assert [c.marginal_cost_change for c in changes] == [Decimal("0.5"), Decimal("-0.25")]


def test_rows_are_frozen_and_use_decimal_arithmetic():
    [row] = analyze_cost_per_accepted_unit(
        {
            "spend_ledger": [spend("c", "w1", Decimal("0.1"))],
            "outcome_ledger": [outcome("c", "w1", 3)],
        }
    )
    assert row.total_cost == Decimal("0.1")
    assert row.cost_per_accepted_unit == Decimal("0.03333333333333333333333333333")
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.window = "w2"


def test_zero_accepted_handling_for_window_without_spend_or_outcome():
    ledger = {
        "spend_ledger": [spend("c", "w1", 5), spend("c", "w2", 7)],
        "outcome_ledger": [outcome("c", "w1", 0)],
    }
    rows = analyze_cost_per_accepted_unit(ledger)
    assert rows[0].cost_per_accepted_unit is None and rows[0].zero_accepted
    assert rows[1].accepted_units == 0 and rows[1].cost_per_accepted_unit is None
    assert rows[1].zero_accepted is True
    assert rows[1].marginal_cost_change is None


def test_outcome_only_window_adds_no_spend_and_keeps_ordering():
    ledger = {
        "spend_ledger": [spend("c", "w1", 5)],
        "outcome_ledger": [outcome("c", "w1", 2), outcome("c", "w2", 4)],
    }
    rows = analyze_cost_per_accepted_unit(ledger)
    assert rows[0].cost_per_accepted_unit == Decimal("2.5")
    assert rows[1].total_cost == 0
    assert rows[1].accepted_units == 4
    assert rows[1].cost_per_accepted_unit == Decimal(0)
    assert rows[1].marginal_cost_change == Decimal("-2.5")


def test_duplicate_rows_in_same_bucket_are_summed():
    ledger = {
        "spend_ledger": [spend("c", "w1", 1), spend("c", "w1", 0.5)],
        "outcome_ledger": [outcome("c", "w1", 1), outcome("c", "w1", 2)],
    }
    [row] = analyze_cost_per_accepted_unit(ledger)
    assert row.total_cost == Decimal("1.5")
    assert row.accepted_units == 3
    assert row.cost_per_accepted_unit == Decimal("0.5")


def test_windows_missing_are_unwindowed_and_int_windows_are_strings():
    ledger = {
        "spend_ledger": [{"cohort": "c", "cost_usd": 3}, spend("c", None, 1), spend("c", 2, 4)],
        "outcome_ledger": [{"cohort": "c", "accepted_units": 2}],
    }
    rows = analyze_cost_per_accepted_unit(ledger)
    assert [r.window for r in rows] == ["2", UNWINDOWED]
    assert rows[1].total_cost == Decimal(4)
    assert rows[1].accepted_units == 2
    assert rows[1].cost_per_accepted_unit == Decimal("2")


def test_cohorts_keep_first_seen_order_across_both_ledgers():
    ledger = {
        "spend_ledger": [spend("zeta", "w1", 1), spend("alpha", "w1", 2)],
        "outcome_ledger": [outcome("beta", "w1", 1), outcome("alpha", "w1", 1), outcome("zeta", "w1", 1)],
    }
    rows = analyze_cost_per_accepted_unit(ledger)
    assert [r.cohort for r in rows] == ["zeta", "alpha", "beta"]
    summaries = cohort_cost_summaries(ledger)
    assert [s.cohort for s in summaries] == ["zeta", "alpha", "beta"]
    assert summaries[2].windows[0].total_cost == Decimal(0)


def test_float_costs_are_exact_and_global_context_is_ignored():
    ledger = {
        "spend_ledger": [spend("c", "w1", 0.1 + 0.2)],
        "outcome_ledger": [outcome("c", "w1", 1)],
    }
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        row = analyze_cost_per_accepted_unit(ledger)[0]
    assert row.total_cost == Decimal("0.30000000000000004")
    assert row.cost_per_accepted_unit == Decimal("0.30000000000000004")
    assert DIVISION_PRECISION == 28


def test_marginal_change_uses_local_precision_context():
    ledger = {
        "spend_ledger": [spend("c", "w1", 1), spend("c", "w2", 2)],
        "outcome_ledger": [outcome("c", "w1", 3), outcome("c", "w2", 3)],
    }
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        rows = analyze_cost_per_accepted_unit(ledger)
    assert rows[1].cost_per_accepted_unit == Decimal("0.6666666666666666666666666667")
    assert rows[1].marginal_cost_change == Decimal("0.3333333333333333333333333334")


def test_empty_ledger_and_empty_ledgers_list():
    assert analyze_cost_per_accepted_unit({"spend_ledger": [], "outcome_ledger": []}) == []
    assert analyze_cost_per_accepted_unit({"spend_ledger": (), "outcome_ledger": ()}) == []
    assert cohort_cost_summaries({"spend_ledger": [], "outcome_ledger": []}) == []


def test_cohort_summary_properties():
    summaries = cohort_cost_summaries(LEDGER)
    a, b = summaries
    assert isinstance(a, CohortCostSummary)
    assert a.cohort == "cohort-a"
    assert a.total_cost == Decimal(37)
    assert a.accepted_units == 30
    assert a.zero_accepted_windows == ()
    assert a.max_marginal_cost_increase == Decimal("0.5")
    assert b.zero_accepted_windows == ("w1",)
    assert b.total_cost == Decimal(10)
    assert b.accepted_units == 3
    assert b.max_marginal_cost_increase is None


def test_zero_accepted_cohort_summary_reports_empty_windows():
    ledger = {
        "spend_ledger": [spend("c", "w1", 5)],
        "outcome_ledger": [outcome("c", "w1", 0)],
    }
    [summary] = cohort_cost_summaries(ledger)
    assert summary.total_cost == Decimal(5)
    assert summary.accepted_units == 0
    assert summary.zero_accepted_windows == ("w1",)
    assert summary.max_marginal_cost_increase is None


def test_generators_and_tuples_are_accepted():
    ledger = {
        "spend_ledger": (r for r in [spend("c", "w1", 1), spend("c", "w2", 2)]),
        "outcome_ledger": (r for r in [outcome("c", "w1", 1), outcome("c", "w2", 1)]),
    }
    rows = analyze_cost_per_accepted_unit(ledger)
    assert [r.cost_per_accepted_unit for r in rows] == [Decimal(1), Decimal(2)]
    assert analyze_cost_per_accepted_unit({"spend_ledger": (spend("c", "w1", 4),), "outcome_ledger": ()})


def test_input_records_are_not_mutated():
    records = [dict(r) for r in LEDGER["spend_ledger"]]
    outcomes = [dict(r) for r in LEDGER["outcome_ledger"]]
    analyze_cost_per_accepted_unit({"spend_ledger": records, "outcome_ledger": outcomes})
    assert records == LEDGER["spend_ledger"]
    assert outcomes == LEDGER["outcome_ledger"]


def test_extra_private_fields_never_leak_into_results():
    secret = "reserve-" + "hunter2"
    ledger = {
        "spend_ledger": [dict(spend("c", "w1", 1), reserve_formula=f"{secret}*1.37")],
        "outcome_ledger": [dict(outcome("c", "w1", 1), margin_pct=42)],
    }
    rows = analyze_cost_per_accepted_unit(ledger)
    text = repr(rows) + repr(cohort_cost_summaries(ledger))
    assert secret not in text and "1.37" not in text and "reserve_formula" not in text
    assert "margin_pct" not in text and "42" not in text


def test_result_is_deterministic_across_calls_and_row_order():
    first = analyze_cost_per_accepted_unit(LEDGER)
    second = analyze_cost_per_accepted_unit(LEDGER)
    assert first == second
    shuffled = {
        "spend_ledger": list(reversed(LEDGER["spend_ledger"])),
        "outcome_ledger": list(reversed(LEDGER["outcome_ledger"])),
    }
    reordered = analyze_cost_per_accepted_unit(shuffled)
    # Windows are sorted per cohort, so only cohort order can change.
    assert sorted(reordered, key=lambda r: (r.cohort, r.window)) == sorted(
        first, key=lambda r: (r.cohort, r.window)
    )


def test_json_round_trip_ledger_produces_same_rows():
    raw = json.dumps(LEDGER)
    assert analyze_cost_per_accepted_unit(json.loads(raw)) == analyze_cost_per_accepted_unit(LEDGER)


@pytest.mark.parametrize("ledger", [None, [], "ledger", 7])
def test_ledger_must_be_a_mapping(ledger):
    with pytest.raises(TypeError, match="ledger must be a mapping"):
        analyze_cost_per_accepted_unit(ledger)


def test_missing_ledger_sections_are_rejected():
    with pytest.raises(ValueError, match="spend_ledger"):
        analyze_cost_per_accepted_unit({"outcome_ledger": []})
    with pytest.raises(ValueError, match="outcome_ledger"):
        analyze_cost_per_accepted_unit({"spend_ledger": []})


@pytest.mark.parametrize("bad", [None, "abc", b"abc", {"cohort": "c"}, 3])
def test_ledger_sections_must_be_iterables(bad):
    with pytest.raises(TypeError, match="spend_ledger"):
        analyze_cost_per_accepted_unit({"spend_ledger": bad, "outcome_ledger": []})


def test_non_mapping_records_are_rejected():
    with pytest.raises(TypeError, match="spend record 0 must be a mapping"):
        analyze_cost_per_accepted_unit({"spend_ledger": [["c", "w1", 1]], "outcome_ledger": []})
    with pytest.raises(TypeError, match="outcome record 1 must be a mapping"):
        analyze_cost_per_accepted_unit(
            {"spend_ledger": [], "outcome_ledger": [outcome("c", "w1", 1), object()]}
        )


@pytest.mark.parametrize(
    "record, error, message",
    [
        ({"window": "w1", "accepted_units": 1}, ValueError, "cohort"),
        ({"cohort": "", "window": "w1", "accepted_units": 1}, ValueError, "cohort"),
        ({"cohort": "  ", "window": "w1", "accepted_units": 1}, ValueError, "cohort"),
        ({"cohort": 7, "window": "w1", "accepted_units": 1}, ValueError, "cohort"),
        ({"cohort": "c", "window": "  ", "accepted_units": 1}, ValueError, "window"),
        ({"cohort": "c", "window": True, "accepted_units": 1}, TypeError, "window"),
        ({"cohort": "c", "window": 1.5, "accepted_units": 1}, TypeError, "window"),
        ({"cohort": "c", "window": "w1"}, ValueError, "accepted_units"),
        ({"cohort": "c", "window": "w1", "accepted_units": True}, TypeError, "accepted_units"),
        ({"cohort": "c", "window": "w1", "accepted_units": 1.0}, TypeError, "accepted_units"),
        ({"cohort": "c", "window": "w1", "accepted_units": -1}, ValueError, "non-negative"),
        ({"cohort": "c", "window": "w1", "accepted_units": "1"}, TypeError, "accepted_units"),
    ],
)
def test_malformed_outcome_records_raise(record, error, message):
    ledger = {
        "spend_ledger": [spend("c", "w1", 1)],
        "outcome_ledger": [outcome("ok", "w1", 1), record],
    }
    with pytest.raises(error, match=message) as excinfo:
        analyze_cost_per_accepted_unit(ledger)
    assert "outcome record 1" in str(excinfo.value)


@pytest.mark.parametrize(
    "record, error, message",
    [
        ({"window": "w1", "cost_usd": 1}, ValueError, "cohort"),
        ({"cohort": "", "window": "w1", "cost_usd": 1}, ValueError, "cohort"),
        ({"cohort": "c", "window": "w1"}, ValueError, "cost_usd"),
        ({"cohort": "c", "window": "w1", "cost_usd": "1"}, TypeError, "cost_usd"),
        ({"cohort": "c", "window": "w1", "cost_usd": True}, TypeError, "cost_usd"),
        ({"cohort": "c", "window": "w1", "cost_usd": -0.01}, ValueError, "non-negative"),
        ({"cohort": "c", "window": "w1", "cost_usd": float("nan")}, ValueError, "finite"),
        ({"cohort": "c", "window": "w1", "cost_usd": float("inf")}, ValueError, "finite"),
        ({"cohort": "c", "window": "w1", "cost_usd": Decimal("Infinity")}, ValueError, "finite"),
        ({"cohort": "c", "window": "w1", "cost_usd": Decimal("NaN")}, ValueError, "finite"),
    ],
)
def test_malformed_spend_records_raise(record, error, message):
    ledger = {"spend_ledger": [spend("ok", "w1", 0), record], "outcome_ledger": []}
    with pytest.raises(error, match=message) as excinfo:
        analyze_cost_per_accepted_unit(ledger)
    assert "spend record 1" in str(excinfo.value)


def test_decimal_cost_is_accepted_and_string_decimal_is_rejected_as_non_number():
    ledger = {
        "spend_ledger": [spend("c", "w1", Decimal("2.50"))],
        "outcome_ledger": [outcome("c", "w1", 2)],
    }
    [row] = analyze_cost_per_accepted_unit(ledger)
    assert row.total_cost == Decimal("2.50")
    assert row.cost_per_accepted_unit == Decimal("1.25")
    with pytest.raises(TypeError, match="cost_usd"):
        analyze_cost_per_accepted_unit(
            {"spend_ledger": [spend("c", "w1", "2.50")], "outcome_ledger": []}
        )
