import math

import pytest

from subnet_replay import TraceRecord
from subnet_replay.partition import partition_traces


def rec(netuid, method="quote", status=200, latency=10.0, ts=0.0, **extra):
    return {"netuid": netuid, "method": method, "status_code": status, "latency_ms": latency, "timestamp": ts, **extra}


def summary(shard):
    return {k: v for k, v in shard.items() if k != "records"}


def test_partition_by_netuid_happy_path():
    records = [rec(3, latency=5.0), rec(1, status=500, latency=20.0), rec(1, latency=30.0)]
    out = partition_traces(records)
    assert out["by"] == "netuid"
    assert out["time_bucket_s"] is None
    assert out["record_count"] == 3
    assert out["error_count"] == 1
    assert out["error_rate"] == pytest.approx(1 / 3)
    assert out["total_duration_ms"] == 55.0
    assert [summary(s) for s in out["shards"]] == [
        {"key": 1, "bucket_start_s": None, "count": 2, "error_count": 1, "error_rate": 0.5, "total_duration_ms": 50.0},
        {"key": 3, "bucket_start_s": None, "count": 1, "error_count": 0, "error_rate": 0.0, "total_duration_ms": 5.0},
    ]
    assert out["shards"][0]["records"] == [records[1], records[2]]
    assert out["shards"][1]["records"] == [records[0]]


def test_partition_by_method_sorted_by_name():
    records = [rec(1, "weights"), rec(2, "axon"), rec(1, "quote"), rec(3, "axon")]
    out = partition_traces(records, by="method")
    assert [s["key"] for s in out["shards"]] == ["axon", "quote", "weights"]
    assert [s["count"] for s in out["shards"]] == [2, 1, 1]
    assert out["shards"][0]["records"] == [records[1], records[3]]


def test_time_buckets_split_shards_and_sort_by_key_then_bucket():
    records = [
        rec(2, ts=125.0),
        rec(1, ts=61.0, latency=1.0),
        rec(1, ts=0.0, latency=2.0),
        rec(1, ts=59.9, latency=3.0, status=404),
        rec(2, ts=120.0),
    ]
    out = partition_traces(records, time_bucket_s=60)
    assert out["time_bucket_s"] == 60
    assert [(s["key"], s["bucket_start_s"], s["count"]) for s in out["shards"]] == [
        (1, 0.0, 2),
        (1, 60.0, 1),
        (2, 120.0, 2),
    ]
    first = out["shards"][0]
    assert first["error_count"] == 1 and first["error_rate"] == 0.5
    assert first["total_duration_ms"] == 5.0
    assert first["records"] == [records[2], records[3]]


def test_time_bucket_boundaries_and_negative_timestamps():
    out = partition_traces([rec(1, ts=10), rec(1, ts=9.999), rec(1, ts=-0.5)], time_bucket_s=10)
    assert [(s["bucket_start_s"], s["count"]) for s in out["shards"]] == [(-10.0, 1), (0.0, 1), (10, 1)]


def test_fractional_time_bucket():
    out = partition_traces([rec(1, ts=0.1), rec(1, ts=0.3), rec(1, ts=0.7)], time_bucket_s=0.5)
    assert [(s["bucket_start_s"], s["count"]) for s in out["shards"]] == [(0.0, 2), (0.5, 1)]


def test_empty_input():
    out = partition_traces([])
    assert out == {
        "by": "netuid",
        "time_bucket_s": None,
        "record_count": 0,
        "error_count": 0,
        "error_rate": 0.0,
        "total_duration_ms": 0.0,
        "shards": [],
    }
    assert partition_traces(iter([]), by="method", time_bucket_s=5)["shards"] == []


def test_output_is_independent_of_input_order():
    records = [rec(n % 3, f"m{n % 2}", 500 if n % 4 == 0 else 200, n * 0.1, ts=n * 7.0) for n in range(20)]
    forward = partition_traces(records, time_bucket_s=30)
    backward = partition_traces(list(reversed(records)), time_bucket_s=30)
    assert [summary(s) for s in forward["shards"]] == [summary(s) for s in backward["shards"]]
    assert forward["total_duration_ms"] == backward["total_duration_ms"]
    assert partition_traces(records, time_bucket_s=30) == forward


def test_durations_summed_exactly():
    out = partition_traces([rec(1, latency=0.1)] * 10)
    assert out["shards"][0]["total_duration_ms"] == 1.0
    assert out["total_duration_ms"] == 1.0


def test_error_flag_and_status_codes():
    records = [
        rec(1, status=200, error="timeout"),
        rec(1, status=399),
        rec(1, status=400),
        rec(1, status=200, error=None),
        rec(1, status=200, error=False),
    ]
    shard = partition_traces(records)["shards"][0]
    assert shard["error_count"] == 2
    assert shard["error_rate"] == 0.4


def test_trace_record_objects_and_field_fallbacks():
    records = [
        TraceRecord(76, "quote", "d1", 200, 12.5, 0.0),
        TraceRecord(8, "axon", "d2", 503, 7.5, 0.0),
        {"subnet_uid": 76, "operation": "axon", "status_code": 200, "latency_ms": 1.0},
    ]
    by_netuid = partition_traces(records)
    assert [(s["key"], s["count"], s["error_count"]) for s in by_netuid["shards"]] == [(8, 1, 1), (76, 2, 0)]
    assert by_netuid["shards"][1]["total_duration_ms"] == 13.5
    by_method = partition_traces(records, by="method")
    assert [(s["key"], s["count"]) for s in by_method["shards"]] == [("axon", 2), ("quote", 1)]


def test_netuid_preferred_over_subnet_uid():
    out = partition_traces([{**rec(4), "subnet_uid": 9}])
    assert out["shards"][0]["key"] == 4


def test_input_records_not_mutated_and_returned_by_identity():
    original = rec(1)
    snapshot = dict(original)
    out = partition_traces([original])
    assert original == snapshot
    assert out["shards"][0]["records"][0] is original


@pytest.mark.parametrize("by", ["status", "", None, "NETUID"])
def test_invalid_by(by):
    with pytest.raises(ValueError, match="by must be one of"):
        partition_traces([rec(1)], by=by)


@pytest.mark.parametrize("bucket", [0, -1, math.inf, math.nan])
def test_invalid_time_bucket_value(bucket):
    with pytest.raises(ValueError, match="time_bucket_s"):
        partition_traces([rec(1)], time_bucket_s=bucket)


@pytest.mark.parametrize("bucket", [True, "60", [60]])
def test_invalid_time_bucket_type(bucket):
    with pytest.raises(TypeError, match="time_bucket_s"):
        partition_traces([rec(1)], time_bucket_s=bucket)


@pytest.mark.parametrize("records", ["abc", b"abc", {"netuid": 1}])
def test_records_must_be_iterable_of_records(records):
    with pytest.raises(TypeError, match="records must be"):
        partition_traces(records)


def test_missing_fields_are_reported_with_index():
    with pytest.raises(ValueError, match="record 1 is missing 'netuid'"):
        partition_traces([rec(1), {"status_code": 200, "latency_ms": 1.0}])
    with pytest.raises(ValueError, match="record 0 is missing 'method'"):
        partition_traces([{"netuid": 1, "status_code": 200, "latency_ms": 1.0}], by="method")
    with pytest.raises(ValueError, match="record 0 is missing 'status_code'"):
        partition_traces([{"netuid": 1, "latency_ms": 1.0}])
    with pytest.raises(ValueError, match="record 0 is missing 'latency_ms'"):
        partition_traces([{"netuid": 1, "status_code": 200}])


def test_timestamp_required_only_with_time_buckets():
    record = {"netuid": 1, "status_code": 200, "latency_ms": 1.0}
    assert partition_traces([record])["record_count"] == 1
    with pytest.raises(ValueError, match="record 0 is missing 'timestamp'"):
        partition_traces([record], time_bucket_s=60)


@pytest.mark.parametrize("netuid", [-1, True, 1.0, "1", None])
def test_invalid_netuid(netuid):
    with pytest.raises(ValueError, match="netuid must be a non-negative integer"):
        partition_traces([rec(netuid)])


@pytest.mark.parametrize("method", ["", 3, None])
def test_invalid_method(method):
    with pytest.raises(ValueError, match="method must be a non-empty string"):
        partition_traces([rec(1, method)], by="method")


@pytest.mark.parametrize("status", ["200", 200.0, True, None])
def test_invalid_status_code(status):
    with pytest.raises(TypeError, match="status_code must be an integer"):
        partition_traces([rec(1, status=status)])


@pytest.mark.parametrize(
    ("latency", "exc"),
    [(-0.1, ValueError), (math.nan, ValueError), (math.inf, ValueError), ("1", TypeError), (False, TypeError)],
)
def test_invalid_latency(latency, exc):
    with pytest.raises(exc, match="latency_ms"):
        partition_traces([rec(1, latency=latency)])


@pytest.mark.parametrize(("ts", "exc"), [(math.nan, ValueError), (-math.inf, ValueError), ("0", TypeError), (None, TypeError)])
def test_invalid_timestamp(ts, exc):
    with pytest.raises(exc, match="timestamp"):
        partition_traces([rec(1, ts=ts)], time_bucket_s=60)
