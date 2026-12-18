from subnet_replay import TraceRecord
from subnet_replay.error_taxonomy import CATEGORIES, classify_error, classify_trace_errors, is_failed


def rec(status, op="quote", uid=1, **extra):
    return {"subnet_uid": uid, "operation": op, "status_code": status, **extra}


def test_empty_input_zero_filled():
    out = classify_trace_errors([])
    assert out["total_spans"] == 0
    assert out["failed_spans"] == 0
    assert out["counts"] == {c: 0 for c in CATEGORIES}
    assert out["top_failing_methods"] == []


def test_success_spans_not_counted():
    out = classify_trace_errors([rec(200), rec(204), rec(399)])
    assert out["total_spans"] == 3
    assert out["failed_spans"] == 0


def test_each_category():
    records = [
        rec(504),
        rec(429),
        rec(401),
        rec(403),
        rec(422),
        rec(502),
        rec(418),
    ]
    out = classify_trace_errors(records)
    assert out["counts"] == {
        "timeout": 1,
        "rate_limit": 1,
        "auth_error": 2,
        "schema_error": 1,
        "upstream_5xx": 1,
        "unknown": 1,
    }
    assert out["failed_spans"] == 7


def test_timeout_status_408():
    assert classify_error(rec(408)) == "timeout"


def test_text_markers_used_when_status_missing():
    assert classify_error({"operation": "x", "error": "Request timed out"}) == "timeout"
    assert classify_error({"operation": "x", "error": "rate limit exceeded"}) == "rate_limit"
    assert classify_error({"operation": "x", "error": "Unauthorized token"}) == "auth_error"
    assert classify_error({"operation": "x", "error": "schema mismatch"}) == "schema_error"
    assert classify_error({"operation": "x", "error": "boom"}) == "unknown"


def test_error_marker_without_status_counts_as_failed():
    assert is_failed({"operation": "x", "error": "boom"})
    assert not is_failed({"operation": "x"})


def test_timeout_takes_precedence_over_5xx():
    assert classify_error(rec(504, error="timeout")) == "timeout"


def test_status_as_string_and_bool_handling():
    assert classify_error({"status": "429"}) == "rate_limit"
    assert classify_error({"status_code": True, "error": "x"}) == "unknown"


def test_trace_record_objects_supported():
    recs = [
        TraceRecord(76, "quote", "d1", 429, 10.0, 0.0),
        TraceRecord(76, "quote", "d2", 200, 10.0, 0.0),
        TraceRecord(9, "weights", "d3", 500, 10.0, 0.0),
    ]
    out = classify_trace_errors(recs)
    assert out["total_spans"] == 3
    assert out["failed_spans"] == 2
    assert out["counts"]["rate_limit"] == 1
    assert out["counts"]["upstream_5xx"] == 1


def test_top_failing_methods_sorted_and_limited():
    records = []
    for op, n in [("b", 3), ("a", 3), ("c", 5), ("d", 1), ("e", 2), ("f", 4), ("g", 1)]:
        records += [rec(500, op=op)] * n
    out = classify_trace_errors(records)
    methods = [m["method"] for m in out["top_failing_methods"]]
    assert methods == ["c", "f", "a", "b", "e"]
    assert out["top_failing_methods"][0] == {"method": "c", "failed": 5}


def test_deterministic_output():
    records = [rec(429, op="x"), rec(500, op="y"), rec(401, op="x")]
    assert classify_trace_errors(records) == classify_trace_errors(list(records))
