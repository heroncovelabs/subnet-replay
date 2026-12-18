import math

import pytest

from subnet_replay.correlator import correlate_traces_by_request


def _span(span_id, start, end, *, cid="req-1", subnet=1, **extra):
    return {"correlation_id": cid, "span_id": span_id, "subnet_uid": subnet, "start_ms": start, "end_ms": end, **extra}


def test_groups_multi_subnet_spans_and_computes_wall_time():
    records = [
        _span("gw", 0, 100, subnet=1, operation="route"),
        _span("llm", 10, 80, subnet=19, operation="generate"),
        _span("embed", 15, 40, subnet=5, operation="embed"),
    ]
    result = correlate_traces_by_request(records)
    assert list(result) == ["req-1"]
    req = result["req-1"]
    assert req["correlation_id"] == "req-1"
    assert req["span_count"] == 3
    assert req["subnet_uids"] == [1, 5, 19]
    assert (req["start_ms"], req["end_ms"], req["wall_time_ms"]) == (0, 100, 100)
    assert req["entry_span"]["span_id"] == "gw"
    assert req["slowest_downstream_hop"] == {
        "span_id": "llm",
        "subnet_uid": 19,
        "operation": "generate",
        "start_ms": 10,
        "end_ms": 80,
        "duration_ms": 70,
    }


def test_wall_time_covers_hops_outliving_the_entry_span():
    records = [_span("a", 5, 20), _span("b", 10, 50, subnet=2)]
    req = correlate_traces_by_request(records)["req-1"]
    assert req["wall_time_ms"] == 45
    assert req["entry_span"]["span_id"] == "a"
    assert req["slowest_downstream_hop"]["span_id"] == "b"


def test_multiple_requests_are_keyed_in_sorted_order():
    records = [
        _span("x", 0, 10, cid="zeta"),
        _span("y", 0, 30, cid="alpha"),
        _span("z", 5, 15, cid="zeta", subnet=3),
    ]
    result = correlate_traces_by_request(records)
    assert list(result) == ["alpha", "zeta"]
    assert result["alpha"]["span_count"] == 1
    assert result["zeta"]["span_count"] == 2
    assert result["zeta"]["wall_time_ms"] == 15


def test_falls_back_to_trace_id_when_correlation_id_missing():
    records = [
        {"trace_id": "t1", "span_id": "a", "subnet_uid": 1, "start_ms": 0, "end_ms": 10},
        {"trace_id": "t1", "correlation_id": None, "span_id": "b", "subnet_uid": 2, "start_ms": 1, "end_ms": 5},
    ]
    result = correlate_traces_by_request(records)
    assert list(result) == ["t1"]
    assert result["t1"]["span_count"] == 2


def test_correlation_id_takes_precedence_over_trace_id():
    records = [
        _span("a", 0, 10, cid="req", trace_id="t1"),
        _span("b", 2, 6, cid="req", trace_id="t2", subnet=2),
    ]
    result = correlate_traces_by_request(records)
    assert list(result) == ["req"]
    assert result["req"]["subnet_uids"] == [1, 2]


def test_netuid_is_accepted_as_subnet_fallback():
    records = [{"correlation_id": "r", "span_id": "a", "netuid": 7, "start_ms": 0, "end_ms": 1}]
    assert correlate_traces_by_request(records)["r"]["subnet_uids"] == [7]


def test_single_span_request_has_no_downstream_hop():
    req = correlate_traces_by_request([_span("only", 3, 9)])["req-1"]
    assert req["entry_span"]["span_id"] == "only"
    assert req["entry_span"]["operation"] is None
    assert req["slowest_downstream_hop"] is None
    assert req["wall_time_ms"] == 6


def test_entry_span_tie_prefers_longest_then_smallest_span_id():
    records = [_span("b", 0, 10), _span("c", 0, 50), _span("a", 0, 50)]
    req = correlate_traces_by_request(records)["req-1"]
    assert req["entry_span"]["span_id"] == "a"
    assert req["slowest_downstream_hop"]["span_id"] == "c"


def test_slowest_hop_tie_prefers_earliest_start_then_smallest_span_id():
    records = [_span("root", 0, 100), _span("late", 20, 50), _span("y", 10, 40), _span("x", 10, 40)]
    req = correlate_traces_by_request(records)["req-1"]
    assert req["slowest_downstream_hop"]["span_id"] == "x"


def test_result_is_independent_of_input_order():
    records = [
        _span("gw", 0, 100, cid="r1"),
        _span("h1", 10, 40, cid="r1", subnet=2),
        _span("h2", 20, 50, cid="r1", subnet=3),
        _span("solo", 5, 6, cid="r2"),
    ]
    expected = correlate_traces_by_request(records)
    assert correlate_traces_by_request(list(reversed(records))) == expected
    assert correlate_traces_by_request(records[2:] + records[:2]) == expected
    assert expected["r1"]["slowest_downstream_hop"]["span_id"] == "h1"


def test_accepts_generators_and_float_times():
    records = (_span(f"s{i}", i * 0.5, i * 0.5 + 1.25) for i in range(3))
    req = correlate_traces_by_request(records)["req-1"]
    assert math.isclose(req["wall_time_ms"], 2.25)
    assert req["slowest_downstream_hop"]["span_id"] == "s1"


def test_zero_duration_spans_are_allowed():
    req = correlate_traces_by_request([_span("a", 5, 5), _span("b", 5, 5)])["req-1"]
    assert req["wall_time_ms"] == 0
    assert req["entry_span"]["span_id"] == "a"
    assert req["slowest_downstream_hop"]["span_id"] == "b"


def test_output_does_not_alias_inputs():
    record = _span("a", 0, 10)
    result = correlate_traces_by_request([record])
    result["req-1"]["entry_span"]["start_ms"] = 99
    assert record["start_ms"] == 0
    assert correlate_traces_by_request([record])["req-1"]["entry_span"]["start_ms"] == 0


def test_empty_input_returns_empty_dict():
    assert correlate_traces_by_request([]) == {}


@pytest.mark.parametrize("records", [None, "abc", b"abc", {"correlation_id": "r"}])
def test_rejects_non_iterable_of_records(records):
    with pytest.raises(ValueError):
        correlate_traces_by_request(records)


@pytest.mark.parametrize(
    "record",
    [
        "not a mapping",
        {"span_id": "a", "subnet_uid": 1, "start_ms": 0, "end_ms": 1},
        {"correlation_id": "", "span_id": "a", "subnet_uid": 1, "start_ms": 0, "end_ms": 1},
        {"correlation_id": 5, "span_id": "a", "subnet_uid": 1, "start_ms": 0, "end_ms": 1},
        {"trace_id": "", "span_id": "a", "subnet_uid": 1, "start_ms": 0, "end_ms": 1},
        {"correlation_id": "r", "subnet_uid": 1, "start_ms": 0, "end_ms": 1},
        {"correlation_id": "r", "span_id": "a", "start_ms": 0, "end_ms": 1},
        {"correlation_id": "r", "span_id": "a", "subnet_uid": True, "start_ms": 0, "end_ms": 1},
        {"correlation_id": "r", "span_id": "a", "subnet_uid": "1", "start_ms": 0, "end_ms": 1},
        {"correlation_id": "r", "span_id": "a", "subnet_uid": 1, "end_ms": 1},
        {"correlation_id": "r", "span_id": "a", "subnet_uid": 1, "start_ms": "0", "end_ms": 1},
        {"correlation_id": "r", "span_id": "a", "subnet_uid": 1, "start_ms": False, "end_ms": 1},
        {"correlation_id": "r", "span_id": "a", "subnet_uid": 1, "start_ms": 0, "end_ms": math.inf},
        {"correlation_id": "r", "span_id": "a", "subnet_uid": 1, "start_ms": math.nan, "end_ms": 1},
        {"correlation_id": "r", "span_id": "a", "subnet_uid": 1, "start_ms": 5, "end_ms": 4},
        {"correlation_id": "r", "span_id": "a", "subnet_uid": 1, "start_ms": 0, "end_ms": 1, "operation": 3},
    ],
)
def test_rejects_malformed_records(record):
    with pytest.raises(ValueError):
        correlate_traces_by_request([record])


def test_rejects_duplicate_span_id_within_request():
    with pytest.raises(ValueError, match="duplicate span_id 'a'"):
        correlate_traces_by_request([_span("a", 0, 1), _span("a", 2, 3)])


def test_same_span_id_allowed_across_requests():
    result = correlate_traces_by_request([_span("a", 0, 1, cid="r1"), _span("a", 0, 2, cid="r2")])
    assert [req["wall_time_ms"] for req in result.values()] == [1, 2]


def test_error_message_reports_record_index():
    records = [_span("a", 0, 1), _span("b", 3, 2)]
    with pytest.raises(ValueError, match="record 1: end_ms must be >= start_ms"):
        correlate_traces_by_request(records)
