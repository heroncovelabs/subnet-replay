import decimal
from decimal import Decimal

import pytest

from subnet_replay import TraceRecord
from subnet_replay.cost_ledger import compare_cost_runs, summarize_trace_costs


def rec(netuid, cost, status=200):
    return {"netuid": netuid, "status_code": status, "cost_usd": cost}


def test_summary_happy_path():
    out = summarize_trace_costs([rec(1, "0.10"), rec(1, "0.20", 500), rec(3, "0.30")])
    assert out["call_count"] == 3
    assert out["success_count"] == 2
    assert out["total_cost"] == Decimal("0.60")
    assert out["avg_cost_per_success"] == Decimal("0.30")
    assert out["per_netuid"] == {
        1: {"call_count": 2, "success_count": 1, "total_cost": Decimal("0.30"), "avg_cost_per_success": Decimal("0.30")},
        3: {"call_count": 1, "success_count": 1, "total_cost": Decimal("0.30"), "avg_cost_per_success": Decimal("0.30")},
    }


def test_float_costs_do_not_drift():
    out = summarize_trace_costs([rec(1, 0.1)] * 10)
    assert out["total_cost"] == Decimal("1.0")
    assert isinstance(out["total_cost"], Decimal)
    assert summarize_trace_costs([rec(1, 0.1), rec(1, 0.2)])["total_cost"] == Decimal("0.3")


def test_mixed_cost_types():
    out = summarize_trace_costs([rec(1, 1), rec(1, 0.5), rec(1, "0.25"), rec(1, Decimal("0.125"))])
    assert out["total_cost"] == Decimal("1.875")


def test_large_sums_are_exact_under_low_global_precision():
    with decimal.localcontext() as ctx:
        ctx.prec = 5
        out = summarize_trace_costs([rec(1, "1e30"), rec(1, "0.000001")])
    assert out["total_cost"] == Decimal("1000000000000000000000000000000.000001")


def test_per_netuid_sorted_and_accepts_trace_records():
    records = [
        TraceRecord(76, "quote", "k", 200, 1.0, 0.25),
        TraceRecord(3, "quote", "k", 404, 1.0, 0.5),
        TraceRecord(76, "quote", "k", 201, 1.0, 0.25),
    ]
    out = summarize_trace_costs(records)
    assert list(out["per_netuid"]) == [3, 76]
    assert out["per_netuid"][3]["avg_cost_per_success"] is None
    assert out["per_netuid"][76]["total_cost"] == Decimal("0.5")
    assert out["avg_cost_per_success"] == Decimal("0.5")


def test_netuid_field_preferred_over_subnet_uid():
    out = summarize_trace_costs([{"netuid": 5, "subnet_uid": 9, "status_code": 200, "cost_usd": 1}])
    assert list(out["per_netuid"]) == [5]


def test_empty_records():
    out = summarize_trace_costs([])
    assert out == {
        "call_count": 0,
        "success_count": 0,
        "total_cost": Decimal(0),
        "avg_cost_per_success": None,
        "per_netuid": {},
    }


def test_no_successes_gives_none_average():
    out = summarize_trace_costs([rec(1, "1", 500), rec(1, "2", 199), rec(1, "3", 300)])
    assert out["success_count"] == 0
    assert out["total_cost"] == Decimal("6")
    assert out["avg_cost_per_success"] is None


def test_average_uses_fixed_precision_regardless_of_global_context():
    records = [rec(1, "1"), rec(1, "0"), rec(1, "0")]
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        out = summarize_trace_costs(records)
    assert out["avg_cost_per_success"] == Decimal(1) / Decimal(3)
    assert out["avg_cost_per_success"] == Decimal("0.3333333333333333333333333333")


def test_accepts_generator():
    assert summarize_trace_costs(rec(1, "1") for _ in range(3))["total_cost"] == Decimal("3")


@pytest.mark.parametrize("cost", [-0.01, "-1", float("nan"), float("inf"), "NaN", "Infinity", "abc"])
def test_rejects_invalid_cost_values(cost):
    with pytest.raises(ValueError):
        summarize_trace_costs([rec(1, cost)])


@pytest.mark.parametrize("cost", [None, True, [1]])
def test_rejects_invalid_cost_types(cost):
    with pytest.raises(TypeError):
        summarize_trace_costs([rec(1, cost)])


@pytest.mark.parametrize("netuid", [-1, "1", 1.0, True, None])
def test_rejects_invalid_netuid(netuid):
    with pytest.raises(ValueError):
        summarize_trace_costs([rec(netuid, "1")])


@pytest.mark.parametrize("status", ["200", 200.0, None, False])
def test_rejects_invalid_status(status):
    with pytest.raises(TypeError):
        summarize_trace_costs([rec(1, "1", status)])


@pytest.mark.parametrize("missing", ["netuid", "status_code", "cost_usd"])
def test_rejects_missing_fields(missing):
    record = rec(1, "1")
    del record[missing]
    with pytest.raises(ValueError, match="record 0"):
        summarize_trace_costs([record])


def test_compare_happy_path():
    baseline = [rec(1, "1.00"), rec(2, "3.00")]
    candidate = [rec(1, "1.50"), rec(2, "3.00")]
    out = compare_cost_runs(baseline, candidate)
    assert out["baseline"]["total_cost"] == Decimal("4.00")
    assert out["candidate"]["total_cost"] == Decimal("4.50")
    assert out["cost_delta"] == Decimal("0.50")
    assert out["cost_delta_pct"] == Decimal("12.5")
    assert out["per_netuid"][1] == {
        "baseline_cost": Decimal("1.00"),
        "candidate_cost": Decimal("1.50"),
        "cost_delta": Decimal("0.50"),
        "cost_delta_pct": Decimal("50"),
    }
    assert out["per_netuid"][2]["cost_delta"] == Decimal("0")
    assert out["per_netuid"][2]["cost_delta_pct"] == Decimal("0")


def test_compare_float_costs_exact_percentage():
    out = compare_cost_runs([rec(1, 0.1), rec(1, 0.2)], [rec(1, 0.3), rec(1, 0.3)])
    assert out["cost_delta"] == Decimal("0.3")
    assert out["cost_delta_pct"] == Decimal("100")


def test_compare_cost_decrease_is_negative():
    out = compare_cost_runs([rec(1, "2")], [rec(1, "0.5")])
    assert out["cost_delta"] == Decimal("-1.5")
    assert out["cost_delta_pct"] == Decimal("-75")


def test_compare_union_of_netuids():
    out = compare_cost_runs([rec(5, "1"), rec(2, "1")], [rec(9, "2"), rec(2, "1")])
    assert list(out["per_netuid"]) == [2, 5, 9]
    assert out["per_netuid"][5] == {
        "baseline_cost": Decimal("1"),
        "candidate_cost": Decimal(0),
        "cost_delta": Decimal("-1"),
        "cost_delta_pct": Decimal("-100"),
    }
    assert out["per_netuid"][9] == {
        "baseline_cost": Decimal(0),
        "candidate_cost": Decimal("2"),
        "cost_delta": Decimal("2"),
        "cost_delta_pct": None,
    }


def test_compare_zero_baseline():
    assert compare_cost_runs([], [])["cost_delta_pct"] == Decimal(0)
    assert compare_cost_runs([rec(1, "0")], [rec(1, "0")])["cost_delta_pct"] == Decimal(0)
    out = compare_cost_runs([rec(1, "0")], [rec(1, "1")])
    assert out["cost_delta"] == Decimal("1")
    assert out["cost_delta_pct"] is None


def test_compare_is_deterministic():
    baseline = [rec(3, "0.7"), rec(1, "0.1", 500)]
    candidate = [rec(1, "0.2"), rec(3, "0.7")]
    assert compare_cost_runs(baseline, candidate) == compare_cost_runs(list(baseline), list(candidate))
    assert compare_cost_runs(baseline, candidate)["cost_delta_pct"] == Decimal("12.5")


def test_compare_propagates_invalid_records():
    with pytest.raises(ValueError):
        compare_cost_runs([rec(1, "1")], [rec(1, "-1")])
