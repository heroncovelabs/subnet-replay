import decimal
import json
from decimal import Decimal

import pytest

from subnet_replay import TraceRecord
from subnet_replay.cost_attribution_table import build_cost_attribution, render_json, render_markdown


def rec(subnet, operation, cost, status=200, latency=10.0):
    return {"subnet_uid": subnet, "operation": operation, "status_code": status, "latency_ms": latency, "cost_usd": cost}


RECORDS = [
    TraceRecord(1, "quote", "d1", 200, 10.0, 0.1),
    TraceRecord(1, "sign", "d2", 500, 30.0, 0.2),
    TraceRecord(3, "quote", "d3", 429, 20.0, 0.3),
]


def test_overall_totals():
    table = build_cost_attribution(RECORDS)
    assert table["call_count"] == 3
    assert table["failure_count"] == 2
    assert table["total_cost"] == Decimal("0.6")
    assert table["failure_cost"] == Decimal("0.5")
    assert table["failure_cost_pct"] == Decimal("83.33")
    assert table["p50_latency_ms"] == 20.0
    assert table["p95_latency_ms"] == 30.0


def test_per_operation_rows_sorted_by_cost_desc():
    rows = build_cost_attribution(RECORDS)["per_operation"]
    assert rows == [
        {
            "operation": "quote",
            "call_count": 2,
            "failure_count": 1,
            "total_cost": Decimal("0.4"),
            "cost_share_pct": Decimal("66.67"),
            "p50_latency_ms": 10.0,
            "p95_latency_ms": 20.0,
            "failure_cost": Decimal("0.3"),
            "failure_cost_pct": Decimal("75.00"),
        },
        {
            "operation": "sign",
            "call_count": 1,
            "failure_count": 1,
            "total_cost": Decimal("0.2"),
            "cost_share_pct": Decimal("33.33"),
            "p50_latency_ms": 30.0,
            "p95_latency_ms": 30.0,
            "failure_cost": Decimal("0.2"),
            "failure_cost_pct": Decimal("100.00"),
        },
    ]


def test_per_subnet_ties_break_by_key():
    rows = build_cost_attribution(RECORDS)["per_subnet"]
    assert [row["subnet_uid"] for row in rows] == [1, 3]
    assert [row["total_cost"] for row in rows] == [Decimal("0.3"), Decimal("0.3")]
    assert [row["cost_share_pct"] for row in rows] == [Decimal("50.00"), Decimal("50.00")]
    assert rows[0]["failure_cost"] == Decimal("0.2")
    assert rows[0]["p50_latency_ms"] == 10.0 and rows[0]["p95_latency_ms"] == 30.0


def test_failures_by_status():
    assert build_cost_attribution(RECORDS)["failures_by_status"] == [
        {"status_code": 429, "failure_count": 1, "failure_cost": Decimal("0.3"), "failure_cost_share_pct": Decimal("60.00")},
        {"status_code": 500, "failure_count": 1, "failure_cost": Decimal("0.2"), "failure_cost_share_pct": Decimal("40.00")},
    ]


def test_non_2xx_statuses_are_failures():
    records = [rec(1, "a", "1", status) for status in (199, 200, 204, 299, 300, 404)]
    table = build_cost_attribution(records)
    assert table["failure_count"] == 3
    assert [row["status_code"] for row in table["failures_by_status"]] == [199, 300, 404]


def test_nearest_rank_percentiles():
    records = [rec(1, "a", "0", latency=float(ms)) for ms in range(100, 0, -1)]
    row = build_cost_attribution(records)["per_operation"][0]
    assert row["p50_latency_ms"] == 50.0
    assert row["p95_latency_ms"] == 95.0
    two = build_cost_attribution([rec(1, "a", "0", latency=5), rec(1, "a", "0", latency=7)])
    assert (two["p50_latency_ms"], two["p95_latency_ms"]) == (5.0, 7.0)


def test_netuid_alias_and_mixed_cost_types():
    records = [
        {"netuid": 7, "operation": "a", "status_code": 200, "latency_ms": 1, "cost_usd": 1},
        rec(7, "a", 0.5),
        rec(7, "a", "0.25"),
        rec(7, "a", Decimal("0.125")),
    ]
    table = build_cost_attribution(records)
    assert table["per_subnet"][0]["subnet_uid"] == 7
    assert table["total_cost"] == Decimal("1.875")


def test_float_costs_are_exact():
    table = build_cost_attribution([rec(1, "a", 0.1)] * 10)
    assert table["total_cost"] == Decimal("1.0")


def test_percentages_ignore_global_decimal_context():
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        table = build_cost_attribution([rec(1, "a", "1"), rec(1, "b", "2")])
    assert [row["cost_share_pct"] for row in table["per_operation"]] == [Decimal("66.67"), Decimal("33.33")]


def test_empty_input():
    table = build_cost_attribution([])
    assert table == {
        "call_count": 0,
        "failure_count": 0,
        "total_cost": Decimal(0),
        "failure_cost": Decimal(0),
        "failure_cost_pct": None,
        "p50_latency_ms": None,
        "p95_latency_ms": None,
        "per_operation": [],
        "per_subnet": [],
        "failures_by_status": [],
    }


def test_zero_total_cost_gives_none_shares():
    table = build_cost_attribution([rec(1, "a", 0), rec(2, "b", "0", status=500)])
    assert all(row["cost_share_pct"] is None for row in table["per_operation"])
    assert all(row["failure_cost_pct"] is None for row in table["per_subnet"])
    assert table["failures_by_status"][0]["failure_cost_share_pct"] is None


def test_accepts_generator():
    table = build_cost_attribution(r for r in RECORDS)
    assert table["call_count"] == 3


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"subnet_uid": -1}, ValueError),
        ({"subnet_uid": True}, ValueError),
        ({"operation": ""}, ValueError),
        ({"operation": 3}, ValueError),
        ({"status_code": "200"}, TypeError),
        ({"latency_ms": "1"}, TypeError),
        ({"latency_ms": -1.0}, ValueError),
        ({"latency_ms": float("nan")}, ValueError),
        ({"cost_usd": None}, TypeError),
        ({"cost_usd": "abc"}, ValueError),
        ({"cost_usd": "-0.1"}, ValueError),
        ({"cost_usd": float("inf")}, ValueError),
    ],
)
def test_invalid_records_raise(overrides, error):
    with pytest.raises(error, match="record 1"):
        build_cost_attribution([rec(1, "a", "1"), {**rec(1, "a", "1"), **overrides}])


def test_missing_field_raises():
    record = rec(1, "a", "1")
    del record["latency_ms"]
    with pytest.raises(ValueError, match="missing 'latency_ms'"):
        build_cost_attribution([record])


def test_render_markdown():
    text = render_markdown(build_cost_attribution(RECORDS))
    assert text.startswith("# Cost attribution\n")
    assert "- Calls: 3 (2 failed)" in text
    assert "- Failure cost (USD): 0.5 (83.33%)" in text
    assert "- Latency p50 / p95 (ms): 20.00 / 30.00" in text
    assert "| quote | 2 | 1 | 0.4 | 66.67% | 10.00 | 20.00 | 0.3 | 75.00% |" in text
    assert "| 3 | 1 | 1 | 0.3 | 50.00% | 20.00 | 20.00 | 0.3 | 100.00% |" in text
    assert "| 429 | 1 | 0.3 | 60.00% |" in text
    assert text.endswith("|\n")


def test_render_markdown_escapes_pipes_and_handles_empty():
    text = render_markdown(build_cost_attribution([rec(1, "a|b", "1")]))
    assert "| a\\|b | 1 |" in text
    empty = render_markdown(build_cost_attribution([]))
    assert "Failure cost (USD): 0 (n/a)" in empty
    assert "n/a / n/a" in empty
    assert empty.count("_None._") == 3


def test_render_json_is_exact_and_deterministic():
    table = build_cost_attribution(RECORDS)
    text = render_json(table)
    assert text == render_json(build_cost_attribution(list(RECORDS)))
    data = json.loads(text)
    assert data["total_cost"] == "0.6"
    assert data["per_operation"][0]["cost_share_pct"] == "66.67"
    assert data["per_subnet"][1]["subnet_uid"] == 3
    assert data["failures_by_status"][1] == {
        "status_code": 500,
        "failure_count": 1,
        "failure_cost": "0.2",
        "failure_cost_share_pct": "40.00",
    }
    assert json.loads(render_json(build_cost_attribution([])))["failure_cost_pct"] is None
