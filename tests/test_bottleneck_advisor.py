import decimal
from decimal import Decimal

import pytest

from subnet_replay import TraceRecord
from subnet_replay.bottleneck_advisor import rank_bottlenecks, render_advice


def rec(stage, latency, cost):
    return {"stage": stage, "latency_ms": latency, "cost_usd": cost}


RECORDS = [
    rec("fetch", 100.0, "0.01"),
    rec("score", 300.0, "0.50"),
    rec("fetch", 50.0, "0.04"),
    rec("sign", 40.0, "0.30"),
    rec("store", 10.0, "0.15"),
]


def test_latency_ranking_with_percentages():
    report = rank_bottlenecks(RECORDS)
    assert report["record_count"] == 5
    assert report["stage_count"] == 4
    assert report["total_latency_ms"] == Decimal("500.0")
    assert report["latency"] == [
        {"rank": 1, "stage": "score", "call_count": 1, "total": Decimal("300.0"), "pct": Decimal("60.00"), "cumulative_pct": Decimal("60.00")},
        {"rank": 2, "stage": "fetch", "call_count": 2, "total": Decimal("150.0"), "pct": Decimal("30.00"), "cumulative_pct": Decimal("90.00")},
        {"rank": 3, "stage": "sign", "call_count": 1, "total": Decimal("40.0"), "pct": Decimal("8.00"), "cumulative_pct": Decimal("98.00")},
    ]


def test_cost_ranking_with_percentages():
    report = rank_bottlenecks(RECORDS)
    assert report["total_cost_usd"] == Decimal("1.00")
    assert [(row["stage"], row["total"], row["pct"]) for row in report["cost"]] == [
        ("score", Decimal("0.50"), Decimal("50.00")),
        ("sign", Decimal("0.30"), Decimal("30.00")),
        ("store", Decimal("0.15"), Decimal("15.00")),
    ]
    assert report["cost"][-1]["cumulative_pct"] == Decimal("95.00")


def test_trace_records_fall_back_to_operation_and_float_costs_are_exact():
    records = [
        TraceRecord(1, "quote", "d1", 200, 10.0, 0.1),
        TraceRecord(1, "quote", "d2", 200, 10.0, 0.2),
        TraceRecord(2, "sign", "d3", 200, 20.0, 0.3),
    ]
    report = rank_bottlenecks(records)
    assert report["total_cost_usd"] == Decimal("0.6")
    assert [(row["stage"], row["total"], row["pct"]) for row in report["cost"]] == [
        ("quote", Decimal("0.3"), Decimal("50.00")),
        ("sign", Decimal("0.3"), Decimal("50.00")),
    ]
    assert [(row["stage"], row["pct"]) for row in report["latency"]] == [("quote", Decimal("50.00")), ("sign", Decimal("50.00"))]


def test_stage_field_takes_precedence_over_operation():
    report = rank_bottlenecks([{"stage": "s", "operation": "op", "latency_ms": 1, "cost_usd": 1}])
    assert report["latency"][0]["stage"] == "s"


def test_ties_are_broken_by_stage_name():
    records = [rec(name, 10, "1") for name in ("delta", "alpha", "charlie", "bravo")]
    report = rank_bottlenecks(records)
    assert [row["stage"] for row in report["latency"]] == ["alpha", "bravo", "charlie"]
    assert [row["pct"] for row in report["cost"]] == [Decimal("25.00")] * 3


def test_result_is_independent_of_record_order():
    assert rank_bottlenecks(RECORDS) == rank_bottlenecks(list(reversed(RECORDS)))


def test_percentages_round_half_even_regardless_of_context():
    records = [rec("a", 1, "1"), rec("b", 1, "1"), rec("c", 1, "1")]
    with decimal.localcontext(decimal.Context(prec=2)):
        report = rank_bottlenecks(records)
    assert [row["pct"] for row in report["latency"]] == [Decimal("33.33")] * 3
    assert report["latency"][-1]["cumulative_pct"] == Decimal("100.00")


def test_custom_top_n():
    report = rank_bottlenecks(RECORDS, top_n=1)
    assert [row["stage"] for row in report["latency"]] == ["score"]
    assert len(rank_bottlenecks(RECORDS, top_n=10)["latency"]) == 4


def test_zero_contribution_stages_are_not_bottlenecks():
    report = rank_bottlenecks([rec("free", 50, 0), rec("instant", 0, "2")])
    assert [row["stage"] for row in report["latency"]] == ["free"]
    assert [row["stage"] for row in report["cost"]] == ["instant"]
    assert report["latency"][0]["pct"] == Decimal("100.00")


def test_empty_and_all_zero_traces():
    empty = rank_bottlenecks([])
    assert empty == {
        "record_count": 0,
        "stage_count": 0,
        "total_latency_ms": Decimal(0),
        "total_cost_usd": Decimal(0),
        "latency": [],
        "cost": [],
    }
    zero = rank_bottlenecks([rec("a", 0, 0)])
    assert zero["stage_count"] == 1
    assert zero["latency"] == [] and zero["cost"] == []


def test_accepts_generators():
    report = rank_bottlenecks(record for record in RECORDS)
    assert report["record_count"] == 5


@pytest.mark.parametrize("top_n, error", [(0, ValueError), (-1, ValueError), (True, TypeError), (1.5, TypeError)])
def test_invalid_top_n(top_n, error):
    with pytest.raises(error):
        rank_bottlenecks(RECORDS, top_n=top_n)


@pytest.mark.parametrize(
    "record, error",
    [
        ({"latency_ms": 1, "cost_usd": 1}, ValueError),
        ({"stage": "", "latency_ms": 1, "cost_usd": 1}, ValueError),
        ({"stage": 7, "latency_ms": 1, "cost_usd": 1}, ValueError),
        ({"stage": "a", "cost_usd": 1}, ValueError),
        ({"stage": "a", "latency_ms": "1", "cost_usd": 1}, TypeError),
        ({"stage": "a", "latency_ms": True, "cost_usd": 1}, TypeError),
        ({"stage": "a", "latency_ms": -1, "cost_usd": 1}, ValueError),
        ({"stage": "a", "latency_ms": float("nan"), "cost_usd": 1}, ValueError),
        ({"stage": "a", "latency_ms": 1}, ValueError),
        ({"stage": "a", "latency_ms": 1, "cost_usd": None}, TypeError),
        ({"stage": "a", "latency_ms": 1, "cost_usd": "abc"}, ValueError),
        ({"stage": "a", "latency_ms": 1, "cost_usd": "-0.1"}, ValueError),
        ({"stage": "a", "latency_ms": 1, "cost_usd": float("inf")}, ValueError),
    ],
)
def test_malformed_records_raise(record, error):
    with pytest.raises(error, match="record 1"):
        rank_bottlenecks([rec("ok", 1, 1), record])


def test_render_advice():
    text = render_advice(rank_bottlenecks(RECORDS, top_n=2))
    assert text == (
        "Bottleneck advice (5 records, 4 stages)\n"
        "Latency (total 500.0 ms):\n"
        "  1. score: 60.00% of total latency (300.0 ms over 1 calls)\n"
        "  2. fetch: 30.00% of total latency (150.0 ms over 2 calls)\n"
        "Cost (total 1.00 USD):\n"
        "  1. score: 50.00% of total cost (0.50 USD over 1 calls)\n"
        "  2. sign: 30.00% of total cost (0.30 USD over 1 calls)\n"
    )


def test_render_advice_empty_trace():
    assert render_advice(rank_bottlenecks([])) == (
        "Bottleneck advice (0 records, 0 stages)\n"
        "Latency (total 0 ms):\n"
        "  no bottlenecks\n"
        "Cost (total 0 USD):\n"
        "  no bottlenecks\n"
    )
