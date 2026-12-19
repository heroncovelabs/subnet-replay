import copy
import json
import math

import pytest

from subnet_replay import TraceRecord
from subnet_replay.anomaly_detector import detect_jsonl_anomalies, detect_trace_anomalies


def rec(netuid=1, latency_ms=100.0, cost_usd=0.01, status_code=200, **extra):
    row = {"netuid": netuid, "latency_ms": latency_ms, "cost_usd": cost_usd, "status_code": status_code}
    row.update(extra)
    return row


def steady(n, netuid=1):
    return [rec(netuid=netuid, latency_ms=100.0 + (i % 3), cost_usd=0.01) for i in range(n)]


def kinds(report):
    return [(a["kind"], a["index"]) for a in report["anomalies"]]


# --- happy paths ------------------------------------------------------------

def test_clean_trace_has_no_anomalies():
    report = detect_trace_anomalies(steady(30))
    assert report == {
        "anomalies": [],
        "anomaly_count": 0,
        "by_kind": {"latency_spike": 0, "cost_jump": 0, "error_burst": 0},
        "record_count": 30,
        "subnet_count": 1,
        "ok": True,
    }


def test_latency_spike_against_trailing_p99():
    records = steady(10) + [rec(latency_ms=500.0)]
    report = detect_trace_anomalies(records)
    assert report["anomalies"] == [
        {
            "kind": "latency_spike",
            "subnet": 1,
            "index": 10,
            "value": 500.0,
            "baseline": 102.0,
            "ratio": 500.0 / 102.0,
        }
    ]
    assert report["ok"] is False


def test_latency_at_exact_threshold_is_not_flagged():
    records = [rec(latency_ms=100.0) for _ in range(5)] + [rec(latency_ms=200.0), rec(latency_ms=200.01)]
    report = detect_trace_anomalies(records)
    assert kinds(report) == []
    report = detect_trace_anomalies([rec(latency_ms=100.0) for _ in range(5)] + [rec(latency_ms=200.01)])
    assert kinds(report) == [("latency_spike", 5)]


def test_p99_uses_nearest_rank_over_window_only():
    # The early outlier falls out of a window of 5, so the later 300 ms is a spike.
    records = [rec(latency_ms=1000.0)] + [rec(latency_ms=100.0) for _ in range(5)] + [rec(latency_ms=300.0)]
    report = detect_trace_anomalies(records, window=5)
    assert kinds(report) == [("latency_spike", 6)]
    assert report["anomalies"][0]["baseline"] == 100.0
    # With a larger window the outlier dominates the p99 and nothing is flagged.
    assert detect_trace_anomalies(records, window=10)["anomalies"] == []


def test_cost_jump_against_trailing_median():
    records = steady(6) + [rec(cost_usd=0.05)]
    report = detect_trace_anomalies(records)
    assert report["anomalies"] == [
        {"kind": "cost_jump", "subnet": 1, "index": 6, "value": 0.05, "baseline": 0.01, "ratio": 0.05 / 0.01}
    ]


def test_error_burst_reports_one_entry_per_run():
    records = steady(3) + [rec(status_code=503) for _ in range(4)] + steady(2)
    report = detect_trace_anomalies(records)
    assert report["anomalies"] == [
        {"kind": "error_burst", "subnet": 1, "index": 3, "error_code": 503, "count": 4}
    ]


def test_error_burst_at_end_of_trace_is_reported():
    records = steady(2) + [rec(status_code=429) for _ in range(3)]
    assert kinds(detect_trace_anomalies(records)) == [("error_burst", 2)]


def test_error_code_field_takes_precedence_over_status():
    records = [rec(status_code=200, error_code="timeout") for _ in range(3)]
    report = detect_trace_anomalies(records)
    assert report["anomalies"][0]["error_code"] == "timeout"
    assert report["anomalies"][0]["count"] == 3


def test_status_alias_and_distinct_codes_break_runs():
    records = [{"netuid": 1, "status": 500}, {"netuid": 1, "status": 500}, {"netuid": 1, "status": 502},
               {"netuid": 1, "status": 502}, {"netuid": 1, "status": 502}]
    report = detect_trace_anomalies(records)
    assert report["anomalies"] == [
        {"kind": "error_burst", "subnet": 1, "index": 2, "error_code": 502, "count": 3}
    ]


def test_subnets_are_tracked_independently_when_interleaved():
    records = []
    for i in range(6):
        records.append(rec(netuid=1, latency_ms=100.0))
        records.append(rec(netuid=2, latency_ms=1000.0, status_code=500))
    records.append(rec(netuid=1, latency_ms=900.0))
    report = detect_trace_anomalies(records)
    assert report["subnet_count"] == 2
    assert report["anomalies"] == [
        {"kind": "error_burst", "subnet": 2, "index": 1, "error_code": 500, "count": 6},
        {"kind": "latency_spike", "subnet": 1, "index": 12, "value": 900.0, "baseline": 100.0, "ratio": 9.0},
    ]


def test_anomalies_ordered_by_index_then_kind():
    records = steady(5) + [rec(latency_ms=1000.0, cost_usd=1.0, status_code=500)]
    records += [rec(status_code=500) for _ in range(2)]
    report = detect_trace_anomalies(records)
    assert kinds(report) == [("latency_spike", 5), ("cost_jump", 5), ("error_burst", 5)]
    assert report["by_kind"] == {"latency_spike": 1, "cost_jump": 1, "error_burst": 1}
    assert report["anomaly_count"] == 3


def test_accepts_trace_record_objects_and_subnet_uid():
    records = [TraceRecord(7, "quote", "d", 200, 50.0, 0.0) for _ in range(5)]
    records.append(TraceRecord(7, "quote", "d", 200, 200.0, 0.0))
    report = detect_trace_anomalies(records)
    assert kinds(report) == [("latency_spike", 5)]
    assert report["anomalies"][0]["subnet"] == 7


def test_duration_ms_alias():
    records = [{"netuid": 3, "duration_ms": 10} for _ in range(5)] + [{"netuid": 3, "duration_ms": 50}]
    assert kinds(detect_trace_anomalies(records)) == [("latency_spike", 5)]


def test_report_is_deterministic_and_input_not_mutated():
    records = steady(8) + [rec(latency_ms=999.0, status_code=500) for _ in range(3)]
    snapshot = copy.deepcopy(records)
    first = detect_trace_anomalies(records)
    second = detect_trace_anomalies(iter(records))
    assert first == second
    assert records == snapshot


def test_detect_jsonl_anomalies_across_multiple_logs(tmp_path):
    path = tmp_path / "sn1.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in steady(5)), encoding="utf-8")
    lines = [json.dumps(rec(latency_ms=400.0)), "", json.dumps(rec(netuid=9, error_code="E1"))]
    report = detect_jsonl_anomalies(path, lines, burst_min=2)
    assert report["record_count"] == 7
    assert kinds(report) == [("latency_spike", 5)]


def test_detect_jsonl_anomalies_lenient_skips_bad_lines():
    lines = ["not json", json.dumps(rec())]
    with pytest.raises(ValueError):
        detect_jsonl_anomalies(lines)
    assert detect_jsonl_anomalies(lines, strict=False)["record_count"] == 1


# --- edge cases ---------------------------------------------------------------

def test_empty_input():
    report = detect_trace_anomalies([])
    assert report["anomalies"] == [] and report["record_count"] == 0 and report["subnet_count"] == 0
    assert report["ok"] is True
    assert detect_jsonl_anomalies()["record_count"] == 0


def test_insufficient_history_never_flags():
    records = [rec(latency_ms=1.0, cost_usd=0.01) for _ in range(4)] + [rec(latency_ms=1000.0, cost_usd=10.0)]
    assert detect_trace_anomalies(records)["anomalies"] == []
    assert len(detect_trace_anomalies(records, min_history=4)["anomalies"]) == 2


def test_zero_baselines_never_flag():
    records = [rec(latency_ms=0, cost_usd=0) for _ in range(5)] + [rec(latency_ms=50.0, cost_usd=5.0)]
    assert detect_trace_anomalies(records)["anomalies"] == []


def test_missing_metrics_and_subnet_are_tolerated():
    records = [{"status_code": 500}, {"status_code": 500}, {"status_code": 500}, {"latency_ms": None}]
    report = detect_trace_anomalies(records)
    assert report["anomalies"] == [
        {"kind": "error_burst", "subnet": None, "index": 0, "error_code": 500, "count": 3}
    ]


def test_short_error_run_and_non_int_status_are_ignored():
    records = [rec(status_code=500), rec(status_code=500), rec(), rec(status_code="500"), rec(status_code=True)]
    assert detect_trace_anomalies(records)["anomalies"] == []


@pytest.mark.parametrize("bad", ["fast", True, [1]])
def test_non_numeric_metrics_raise_type_error(bad):
    with pytest.raises(TypeError, match="record 0: latency_ms"):
        detect_trace_anomalies([rec(latency_ms=bad)])


@pytest.mark.parametrize("bad", [-1, math.nan, math.inf, 10**400])
def test_invalid_metric_values_raise_value_error(bad):
    with pytest.raises(ValueError, match="record 1: cost_usd"):
        detect_trace_anomalies([rec(), rec(cost_usd=bad)])


@pytest.mark.parametrize("records", [None, "abc", b"abc", {"netuid": 1}, 5])
def test_rejects_non_iterable_records(records):
    with pytest.raises(TypeError):
        detect_trace_anomalies(records)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 0},
        {"window": True},
        {"window": 2.0},
        {"min_history": 0},
        {"window": 3, "min_history": 4},
        {"latency_factor": 0},
        {"latency_factor": math.inf},
        {"cost_factor": -1.0},
        {"cost_factor": "2"},
        {"burst_min": 1},
    ],
)
def test_invalid_parameters_raise_before_consuming_records(kwargs):
    def records():
        raise AssertionError("records consumed before validation")
        yield  # pragma: no cover

    with pytest.raises(ValueError):
        detect_trace_anomalies(records(), **kwargs)
