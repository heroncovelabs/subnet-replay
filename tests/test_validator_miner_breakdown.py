import math
import random

import pytest

from subnet_replay.validator_miner_breakdown import (
    BUCKETS,
    compute_breakdown,
    format_breakdown_table,
)


def span(trace_id, kind, start, end):
    return {"trace_id": trace_id, "kind": kind, "start_ms": start, "end_ms": end}


def request(trace_id, total, send, miner_start, miner_end, receive):
    """A validator span enclosing request transit, miner execution and response transit."""
    return [
        span(trace_id, "validator", 0, total),
        span(trace_id, "network", send, miner_start),
        span(trace_id, "miner", miner_start, miner_end),
        span(trace_id, "network", miner_end, receive),
    ]


def test_single_request_is_split_by_precedence():
    result = compute_breakdown(request("t1", 100, 10, 30, 80, 90))
    assert result["traces"] == [
        {
            "trace_id": "t1",
            "validator_overhead": 20.0,
            "network_transit": 30.0,
            "miner_execution": 50.0,
            "total_ms": 100.0,
        }
    ]
    for bucket, value in (("validator_overhead", 20.0), ("network_transit", 30.0), ("miner_execution", 50.0)):
        assert result["percentiles"][bucket] == {"count": 1, "p50": value, "p95": value, "p99": value}


def test_overlapping_spans_are_not_double_counted():
    spans = [
        span("t", "miner", 10, 30),
        span("t", "miner", 20, 40),
        span("t", "network", 0, 50),
        span("t", "network", 5, 15),
        span("t", "validator", 0, 60),
        span("t", "validator", 55, 70),
    ]
    row = compute_breakdown(spans)["traces"][0]
    assert row["miner_execution"] == 30.0
    assert row["network_transit"] == 20.0
    assert row["validator_overhead"] == 20.0
    assert row["total_ms"] == 70.0


def test_gaps_between_spans_are_not_attributed():
    spans = [span("t", "validator", 0, 5), span("t", "network", 10, 12), span("t", "miner", 20, 25)]
    row = compute_breakdown(spans)["traces"][0]
    assert (row["validator_overhead"], row["network_transit"], row["miner_execution"]) == (5.0, 2.0, 5.0)


def test_missing_kinds_yield_zero_buckets():
    row = compute_breakdown([span("t", "miner", 1.5, 4)])["traces"][0]
    assert row == {
        "trace_id": "t",
        "validator_overhead": 0.0,
        "network_transit": 0.0,
        "miner_execution": 2.5,
        "total_ms": 2.5,
    }


def test_zero_length_spans_contribute_nothing():
    row = compute_breakdown([span("t", "validator", 3, 3), span("t", "miner", 3, 3)])["traces"][0]
    assert row["total_ms"] == 0.0


def test_traces_are_sorted_and_input_order_independent():
    spans = request("b", 10, 1, 2, 8, 9) + request("a", 20, 2, 5, 15, 18) + request("c", 5, 1, 2, 3, 4)
    shuffled = list(spans)
    random.Random(7).shuffle(shuffled)
    first = compute_breakdown(spans)
    assert [row["trace_id"] for row in first["traces"]] == ["a", "b", "c"]
    assert compute_breakdown(shuffled) == first
    assert compute_breakdown(iter(spans)) == first


def test_nearest_rank_percentiles_over_traces():
    spans = []
    for i in range(1, 101):
        spans.append(span(f"t{i:03d}", "miner", 0, i))
        spans.append(span(f"t{i:03d}", "network", i, i + 2 * i))
    percentiles = compute_breakdown(spans)["percentiles"]
    assert percentiles["miner_execution"] == {"count": 100, "p50": 50.0, "p95": 95.0, "p99": 99.0}
    assert percentiles["network_transit"] == {"count": 100, "p50": 100.0, "p95": 190.0, "p99": 198.0}
    assert percentiles["validator_overhead"] == {"count": 100, "p50": 0.0, "p95": 0.0, "p99": 0.0}


def test_percentiles_match_brute_force():
    rng = random.Random(1234)
    spans = []
    for t in range(37):
        for kind in ("validator", "network", "miner"):
            for _ in range(rng.randint(0, 3)):
                start = rng.randint(0, 100)
                spans.append(span(f"t{t}", kind, start, start + rng.randint(0, 50)))
    result = compute_breakdown(spans)
    for bucket in BUCKETS:
        ordered = sorted(row[bucket] for row in result["traces"])
        n = len(ordered)
        for p in (50, 95, 99):
            assert result["percentiles"][bucket][f"p{p}"] == ordered[math.ceil(p / 100 * n) - 1]
    for row in result["traces"]:
        assert row["total_ms"] == pytest.approx(sum(row[bucket] for bucket in BUCKETS))
        assert all(row[bucket] >= 0 for bucket in BUCKETS)


def test_empty_input():
    result = compute_breakdown([])
    assert result["traces"] == []
    for bucket in BUCKETS:
        assert result["percentiles"][bucket] == {"count": 0, "p50": None, "p95": None, "p99": None}


def test_format_table():
    table = format_breakdown_table(compute_breakdown(request("t1", 100, 10, 30, 80, 90)))
    assert table == (
        "| bucket | count | p50 (ms) | p95 (ms) | p99 (ms) |\n"
        "|---|---|---|---|---|\n"
        "| validator_overhead | 1 | 20.000 | 20.000 | 20.000 |\n"
        "| network_transit | 1 | 30.000 | 30.000 | 30.000 |\n"
        "| miner_execution | 1 | 50.000 | 50.000 | 50.000 |\n"
    )


def test_format_table_empty():
    lines = format_breakdown_table(compute_breakdown([])).splitlines()
    assert lines[2] == "| validator_overhead | 0 | - | - | - |"


@pytest.mark.parametrize("spans", [None, "abc", b"abc", {"trace_id": "t"}])
def test_rejects_non_iterable_of_mappings(spans):
    with pytest.raises(TypeError):
        compute_breakdown(spans)


def test_rejects_non_mapping_span():
    with pytest.raises(TypeError, match="span 1"):
        compute_breakdown([span("t", "miner", 0, 1), ("t", "miner", 0, 1)])


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"trace_id": ""}, "trace_id"),
        ({"trace_id": 5}, "trace_id"),
        ({"kind": "relay"}, "kind"),
        ({"kind": None}, "kind"),
        ({"kind": ["miner"]}, "kind"),
        ({"start_ms": None}, "start_ms"),
        ({"start_ms": True}, "start_ms"),
        ({"end_ms": "10"}, "end_ms"),
        ({"end_ms": math.inf}, "end_ms"),
        ({"start_ms": math.nan}, "start_ms"),
        ({"start_ms": 10, "end_ms": 5}, "end_ms must be >= start_ms"),
    ],
)
def test_rejects_malformed_span(bad, message):
    record = {**span("t", "miner", 0, 10), **bad}
    with pytest.raises(ValueError, match=message):
        compute_breakdown([record])
