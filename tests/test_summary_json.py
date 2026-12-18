import json
import math

import pytest

from subnet_replay import TraceRecord
from subnet_replay.summary_json import TOP_SLOW_METHODS, build_ci_summary_json


def _rec(method, latency, netuid=1, status=200, **extra):
    return {"method": method, "netuid": netuid, "latency_ms": latency, "status_code": status, **extra}


def test_happy_path_full_summary():
    records = [
        _rec("quote", 10.0, netuid=1),
        _rec("quote", 30.0, netuid=1, status=500),
        _rec("score", 50.0, netuid=2),
        _rec("score", 70.0, netuid=2, error="timeout"),
        _rec("ping", 5.0, netuid=1),
    ]
    summary = build_ci_summary_json(records, run_id="ci-42")
    assert summary == {
        "run_id": "ci-42",
        "total_spans": 5,
        "error_count": 2,
        "error_rate": 0.4,
        "latency_ms": {"p50": 30.0, "p95": 70.0, "p99": 70.0},
        "top_slow_methods": [
            {"method": "score", "count": 2, "p95_ms": 70.0, "max_ms": 70.0},
            {"method": "quote", "count": 2, "p95_ms": 30.0, "max_ms": 30.0},
            {"method": "ping", "count": 1, "p95_ms": 5.0, "max_ms": 5.0},
        ],
        "netuids": [
            {"netuid": 1, "spans": 3, "errors": 1, "error_rate": 1 / 3, "p95_ms": 30.0},
            {"netuid": 2, "spans": 2, "errors": 1, "error_rate": 0.5, "p95_ms": 70.0},
        ],
    }


def test_nearest_rank_percentiles_over_100_values():
    records = [_rec("m", float(v)) for v in range(100, 0, -1)]
    latency = build_ci_summary_json(records, run_id="r")["latency_ms"]
    assert latency == {"p50": 50.0, "p95": 95.0, "p99": 99.0}


def test_empty_records():
    summary = build_ci_summary_json([], run_id="empty")
    assert summary == {
        "run_id": "empty",
        "total_spans": 0,
        "error_count": 0,
        "error_rate": 0.0,
        "latency_ms": {"p50": None, "p95": None, "p99": None},
        "top_slow_methods": [],
        "netuids": [],
    }


def test_accepts_trace_records_and_aliases():
    records = [
        TraceRecord(76, "quote", "d1", 200, 42.5, 0.0),
        TraceRecord(3, "score", "d2", 404, 7, 0.0),
        {"operation": "quote", "subnet_uid": 76, "latency_ms": 1},
    ]
    summary = build_ci_summary_json(records, run_id="r")
    assert summary["total_spans"] == 3
    assert summary["error_count"] == 1
    assert [n["netuid"] for n in summary["netuids"]] == [3, 76]
    assert summary["netuids"][1]["spans"] == 2
    assert [m["method"] for m in summary["top_slow_methods"]] == ["quote", "score"]


def test_accepts_generator_input():
    summary = build_ci_summary_json((_rec("m", v) for v in (1, 2, 3)), run_id="gen")
    assert summary["total_spans"] == 3
    assert summary["latency_ms"]["p50"] == 2.0


def test_error_classification():
    records = [
        _rec("a", 1, status=399),
        _rec("a", 1, status=400),
        _rec("a", 1, status=None),
        _rec("a", 1, status=True),
        _rec("a", 1, error=False),
        _rec("a", 1, error="boom"),
        {"method": "a", "netuid": 1, "latency_ms": 1},
    ]
    summary = build_ci_summary_json(records, run_id="r")
    assert summary["error_count"] == 2
    assert summary["error_rate"] == 2 / 7


def test_top_slow_methods_truncated_and_tie_broken():
    records = [_rec(f"m{i}", 10.0) for i in range(TOP_SLOW_METHODS + 2)]
    records.append(_rec("z", 10.0))
    records.append(_rec("z", 5.0))
    top = build_ci_summary_json(records, run_id="r")["top_slow_methods"]
    assert len(top) == TOP_SLOW_METHODS
    assert [m["method"] for m in top] == ["m0", "m1", "m2", "m3", "m4"]


def test_top_slow_methods_tie_on_p95_uses_max():
    records = [_rec("z", 10.0)] * 20 + [_rec("z", 99.0)] + [_rec("a", 10.0)]
    top = build_ci_summary_json(records, run_id="r")["top_slow_methods"]
    assert [(m["method"], m["p95_ms"], m["max_ms"]) for m in top] == [("z", 10.0, 99.0), ("a", 10.0, 10.0)]


def test_custom_top_n():
    records = [_rec("a", 1), _rec("b", 2), _rec("c", 3)]
    assert [m["method"] for m in build_ci_summary_json(records, run_id="r", top_n=2)["top_slow_methods"]] == ["c", "b"]
    assert build_ci_summary_json(records, run_id="r", top_n=0)["top_slow_methods"] == []


def test_output_is_deterministic_and_json_serializable():
    records = [_rec("b", 3, netuid=2), _rec("a", 1, netuid=1, status=503), _rec("c", 2, netuid=3)]
    first = json.dumps(build_ci_summary_json(records, run_id="r"), sort_keys=True)
    second = json.dumps(build_ci_summary_json(list(reversed(records)), run_id="r"), sort_keys=True)
    assert first == second
    assert json.loads(first)["run_id"] == "r"


def test_integer_latencies_are_reported_as_floats():
    summary = build_ci_summary_json([_rec("m", 0), _rec("m", 4)], run_id="r")
    assert summary["latency_ms"] == {"p50": 0.0, "p95": 4.0, "p99": 4.0}
    assert all(isinstance(v, float) for v in summary["latency_ms"].values())


def test_does_not_mutate_input():
    records = [_rec("m", 1)]
    snapshot = [dict(r) for r in records]
    build_ci_summary_json(records, run_id="r")
    assert records == snapshot


@pytest.mark.parametrize("run_id", ["", "   ", None, 7])
def test_invalid_run_id(run_id):
    with pytest.raises(ValueError, match="run_id"):
        build_ci_summary_json([], run_id=run_id)


def test_run_id_is_keyword_only():
    with pytest.raises(TypeError):
        build_ci_summary_json([], "r")


@pytest.mark.parametrize("top_n", [-1, True, 1.5])
def test_invalid_top_n(top_n):
    with pytest.raises(ValueError, match="top_n"):
        build_ci_summary_json([], run_id="r", top_n=top_n)


@pytest.mark.parametrize("records", [None, "abc", b"abc", {"method": "m"}])
def test_invalid_records_container(records):
    with pytest.raises(TypeError, match="records"):
        build_ci_summary_json(records, run_id="r")


@pytest.mark.parametrize(
    "record, message",
    [
        ({"netuid": 1, "latency_ms": 1}, "'method'"),
        ({"method": "m", "latency_ms": 1}, "'netuid'"),
        ({"method": "m", "netuid": 1}, "'latency_ms'"),
        ({"method": " ", "netuid": 1, "latency_ms": 1}, "method"),
        ({"method": "m", "netuid": True, "latency_ms": 1}, "netuid"),
        ({"method": "m", "netuid": "1", "latency_ms": 1}, "netuid"),
        ({"method": "m", "netuid": 1, "latency_ms": "1"}, "latency_ms"),
        ({"method": "m", "netuid": 1, "latency_ms": False}, "latency_ms"),
        ({"method": "m", "netuid": 1, "latency_ms": -0.5}, "latency_ms"),
        ({"method": "m", "netuid": 1, "latency_ms": math.nan}, "latency_ms"),
        ({"method": "m", "netuid": 1, "latency_ms": math.inf}, "latency_ms"),
    ],
)
def test_invalid_record_fields(record, message):
    with pytest.raises(ValueError, match=message) as excinfo:
        build_ci_summary_json([_rec("ok", 1), record], run_id="r")
    assert "record 1" in str(excinfo.value)
