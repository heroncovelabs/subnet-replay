import decimal
from decimal import Decimal

import pytest

from subnet_replay import TraceRecord
from subnet_replay.budget_gate import check_replay_cost_budget


def rec(cost):
    return {"cost_usd": cost}


def test_within_budget_passes():
    out = check_replay_cost_budget([rec("0.10"), rec("0.20")], max_total_usd="1.00", max_per_call_usd="0.50")
    assert out == {
        "passed": True,
        "call_count": 2,
        "total_cost": Decimal("0.30"),
        "max_total_usd": Decimal("1.00"),
        "max_per_call_usd": Decimal("0.50"),
        "headroom_usd": Decimal("0.70"),
        "violations": [],
    }


def test_spending_exactly_the_budget_passes():
    out = check_replay_cost_budget([rec(0.1), rec(0.2)], max_total_usd=0.3, max_per_call_usd=0.2)
    assert out["passed"] is True
    assert out["total_cost"] == Decimal("0.3")
    assert out["headroom_usd"] == 0


def test_total_budget_exceeded():
    out = check_replay_cost_budget([rec("0.60"), rec("0.50")], max_total_usd="1")
    assert out["passed"] is False
    assert out["headroom_usd"] == Decimal("-0.10")
    assert out["violations"] == [{"check": "max_total_usd", "limit": Decimal("1"), "actual": Decimal("1.10")}]


def test_per_call_violations_in_record_order_then_total():
    out = check_replay_cost_budget(
        [rec("0.30"), rec("0.05"), rec("0.25")], max_total_usd="0.5", max_per_call_usd="0.2"
    )
    assert out["passed"] is False
    assert out["violations"] == [
        {"check": "max_per_call_usd", "index": 0, "limit": Decimal("0.2"), "actual": Decimal("0.30")},
        {"check": "max_per_call_usd", "index": 2, "limit": Decimal("0.2"), "actual": Decimal("0.25")},
        {"check": "max_total_usd", "limit": Decimal("0.5"), "actual": Decimal("0.60")},
    ]


def test_per_call_violation_alone_fails_gate():
    out = check_replay_cost_budget([rec(2)], max_total_usd=10, max_per_call_usd=1)
    assert out["passed"] is False
    assert [v["check"] for v in out["violations"]] == ["max_per_call_usd"]


def test_per_call_limit_is_optional():
    out = check_replay_cost_budget([rec(5)], max_total_usd=10)
    assert out["passed"] is True
    assert out["max_per_call_usd"] is None


def test_empty_records_pass_with_zero_total():
    out = check_replay_cost_budget(iter([]), max_total_usd=0)
    assert out["passed"] is True
    assert out["call_count"] == 0
    assert out["total_cost"] == Decimal(0)
    assert out["headroom_usd"] == Decimal(0)


def test_zero_budget_rejects_any_spend():
    out = check_replay_cost_budget([rec("0.000001")], max_total_usd=0)
    assert out["passed"] is False


def test_float_costs_do_not_drift():
    out = check_replay_cost_budget([rec(0.1)] * 10, max_total_usd=1.0)
    assert out["total_cost"] == Decimal("1.0")
    assert isinstance(out["total_cost"], Decimal)
    assert out["passed"] is True


def test_mixed_cost_types():
    out = check_replay_cost_budget(
        [rec(1), rec(0.5), rec("0.25"), rec(Decimal("0.125"))], max_total_usd=Decimal("1.875")
    )
    assert out["total_cost"] == Decimal("1.875")
    assert out["passed"] is True


def test_exact_under_low_global_precision():
    with decimal.localcontext() as ctx:
        ctx.prec = 5
        out = check_replay_cost_budget([rec("1e30"), rec("0.000001")], max_total_usd="1e30")
    assert out["total_cost"] == Decimal("1000000000000000000000000000000.000001")
    assert out["passed"] is False
    assert out["headroom_usd"] == Decimal("-0.000001")


def test_accepts_trace_records_and_generators():
    records = (TraceRecord(76, "quote", "k", 200, 1.0, cost) for cost in (0.25, 0.5))
    out = check_replay_cost_budget(records, max_total_usd="0.75")
    assert out["call_count"] == 2
    assert out["total_cost"] == Decimal("0.75")
    assert out["passed"] is True


def test_deterministic_for_same_input():
    records = [rec("0.3"), rec("0.4")]
    first = check_replay_cost_budget(records, max_total_usd="0.5", max_per_call_usd="0.35")
    second = check_replay_cost_budget(records, max_total_usd="0.5", max_per_call_usd="0.35")
    assert first == second


def test_limits_are_keyword_only():
    with pytest.raises(TypeError):
        check_replay_cost_budget([], 1)


@pytest.mark.parametrize("record", [{}, object(), {"cost": 1}])
def test_missing_cost_raises(record):
    with pytest.raises(ValueError, match="record 0 is missing 'cost_usd'"):
        check_replay_cost_budget([record], max_total_usd=1)


@pytest.mark.parametrize("cost", [None, True, [1], b"1"])
def test_non_numeric_cost_raises_type_error(cost):
    with pytest.raises(TypeError, match="record 0 cost_usd"):
        check_replay_cost_budget([rec(cost)], max_total_usd=1)


@pytest.mark.parametrize("cost", ["abc", "-0.01", -1, "NaN", "Infinity", float("inf"), float("nan")])
def test_invalid_cost_raises_value_error(cost):
    with pytest.raises(ValueError, match="record 1 cost_usd"):
        check_replay_cost_budget([rec(0), rec(cost)], max_total_usd=1)


@pytest.mark.parametrize("limit", [None, True, [1]])
def test_non_numeric_total_limit_raises_type_error(limit):
    with pytest.raises(TypeError, match="max_total_usd"):
        check_replay_cost_budget([], max_total_usd=limit)


@pytest.mark.parametrize("limit", ["-1", "nan", "inf", "x"])
def test_invalid_total_limit_raises_value_error(limit):
    with pytest.raises(ValueError, match="max_total_usd"):
        check_replay_cost_budget([], max_total_usd=limit)


@pytest.mark.parametrize("limit", [-0.5, "NaN", False])
def test_invalid_per_call_limit_raises(limit):
    with pytest.raises((TypeError, ValueError), match="max_per_call_usd"):
        check_replay_cost_budget([], max_total_usd=1, max_per_call_usd=limit)
