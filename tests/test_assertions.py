import copy
import hashlib
import json

import pytest

from subnet_replay import TraceRecord
from subnet_replay.assertions import POLICY_KEYS, evaluate_replay_assertions


def _record(digest="d1", status_code=200, latency_ms=10.0, output=None, **extra):
    row = {"request_digest": digest, "status_code": status_code, "latency_ms": latency_ms, "output": output}
    row.update(extra)
    return row


def _records():
    return [
        _record("d1", 200, 10.0, {"price": 1.5}),
        _record("d2", 200, 20.0, {"price": 2.5}),
        _record("d1", 200, 30.0, {"price": 1.5}),
        _record("d3", 500, 40.0, None),
    ]


FULL_POLICY = {
    "max_p95_latency_ms": 50.0,
    "max_error_rate": 0.5,
    "required_fields": ["request_digest", "status_code"],
    "deterministic_output_hash": True,
}


def _hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def test_all_checks_pass():
    report = evaluate_replay_assertions(_records(), FULL_POLICY)
    assert report == {
        "passed": True,
        "violations": [],
        "summary": {
            "record_count": 4,
            "error_count": 1,
            "error_rate": 0.25,
            "p95_latency_ms": 40.0,
            "checks": list(POLICY_KEYS),
            "violation_count": 0,
        },
    }


def test_empty_policy_passes_and_reports_summary():
    report = evaluate_replay_assertions(_records(), {})
    assert report["passed"] is True
    assert report["summary"]["checks"] == []
    assert report["summary"]["record_count"] == 4


def test_empty_records():
    report = evaluate_replay_assertions([], FULL_POLICY)
    assert report["passed"] is True
    assert report["summary"]["error_rate"] == 0.0
    assert report["summary"]["p95_latency_ms"] is None


def test_p95_latency_violation():
    report = evaluate_replay_assertions(_records(), {"max_p95_latency_ms": 35})
    assert report["passed"] is False
    assert report["violations"] == [{"check": "max_p95_latency_ms", "limit": 35.0, "actual": 40.0}]


def test_p95_uses_nearest_rank():
    records = [_record(latency_ms=float(ms)) for ms in range(1, 101)]
    report = evaluate_replay_assertions(list(reversed(records)), {})
    assert report["summary"]["p95_latency_ms"] == 95.0


def test_p95_at_limit_passes():
    report = evaluate_replay_assertions(_records(), {"max_p95_latency_ms": 40.0})
    assert report["passed"] is True


def test_p95_skips_records_without_latency():
    records = [_record(latency_ms=None), _record(latency_ms=5.0)]
    report = evaluate_replay_assertions(records, {"max_p95_latency_ms": 5.0})
    assert report["passed"] is True
    assert report["summary"]["p95_latency_ms"] == 5.0


def test_error_rate_violation():
    report = evaluate_replay_assertions(_records(), {"max_error_rate": 0.2})
    assert report["violations"] == [
        {"check": "max_error_rate", "limit": 0.2, "actual": 0.25, "error_count": 1}
    ]


def test_error_flag_counts_as_error():
    records = [_record(status_code=200, error="timeout"), _record(status_code=None), _record(status_code=404)]
    report = evaluate_replay_assertions(records, {"max_error_rate": 1.0})
    assert report["summary"]["error_count"] == 2
    assert report["passed"] is True


def test_zero_error_rate_policy():
    report = evaluate_replay_assertions(_records()[:3], {"max_error_rate": 0})
    assert report["passed"] is True


def test_required_fields_violation_per_record():
    records = [_record(), {"status_code": 200}, {}]
    report = evaluate_replay_assertions(records, {"required_fields": ["status_code", "request_digest"]})
    assert report["violations"] == [
        {"check": "required_fields", "record_index": 1, "missing": ["request_digest"]},
        {"check": "required_fields", "record_index": 2, "missing": ["request_digest", "status_code"]},
    ]


def test_deterministic_output_hash_violation():
    records = _records() + [_record("d2", 200, 5.0, {"price": 9.9}), _record("d2", 200, 5.0, {"price": 2.5})]
    report = evaluate_replay_assertions(records, {"deterministic_output_hash": True})
    assert report["violations"] == [
        {
            "check": "deterministic_output_hash",
            "request_digest": "d2",
            "output_hashes": dict(
                sorted({_hash({"price": 2.5}): [1, 5], _hash({"price": 9.9}): [4]}.items())
            ),
        }
    ]


def test_output_hash_ignores_key_order():
    records = [_record(output={"a": 1, "b": 2}), _record(output={"b": 2, "a": 1})]
    assert evaluate_replay_assertions(records, {"deterministic_output_hash": True})["passed"] is True


def test_output_hash_check_disabled_by_false():
    records = [_record(output=1), _record(output=2)]
    assert evaluate_replay_assertions(records, {"deterministic_output_hash": False})["passed"] is True


def test_output_hash_skips_records_without_digest():
    records = [{"output": 1}, {"output": 2}]
    assert evaluate_replay_assertions(records, {"deterministic_output_hash": True})["passed"] is True


def test_violations_ordered_by_check():
    records = [_record("d1", 500, 100.0, 1), _record("d1", 500, 100.0, 2), {"latency_ms": 1.0}]
    report = evaluate_replay_assertions(records, FULL_POLICY)
    assert [v["check"] for v in report["violations"]] == list(POLICY_KEYS)
    assert report["summary"]["violation_count"] == 4


def test_accepts_trace_records():
    records = [TraceRecord(76, "quote", "abc", 200, 42.5, 0.0), TraceRecord(76, "quote", "def", 503, 80.0, 0.0)]
    report = evaluate_replay_assertions(records, {"max_error_rate": 0.5, "required_fields": ["operation"]})
    assert report["passed"] is True
    assert report["summary"]["p95_latency_ms"] == 80.0


def test_is_deterministic_and_does_not_mutate_inputs():
    records = _records()
    policy = copy.deepcopy(FULL_POLICY)
    first = evaluate_replay_assertions(records, policy)
    assert evaluate_replay_assertions(records, policy) == first
    assert records == _records()
    assert policy == FULL_POLICY


def test_accepts_generator():
    report = evaluate_replay_assertions((r for r in _records()), {"max_error_rate": 0.25})
    assert report["passed"] is True


@pytest.mark.parametrize("records", [None, "abc", {"a": 1}, [1], [["x"]]])
def test_invalid_records_raise_type_error(records):
    with pytest.raises(TypeError):
        evaluate_replay_assertions(records, {})


@pytest.mark.parametrize("latency", [-1.0, float("nan"), float("inf"), "10", True])
def test_invalid_latency_raises(latency):
    with pytest.raises(ValueError, match="latency_ms"):
        evaluate_replay_assertions([_record(latency_ms=latency)], {})


@pytest.mark.parametrize(
    "policy, error",
    [
        ({"max_latency": 1}, ValueError),
        ({"max_p95_latency_ms": -1}, ValueError),
        ({"max_p95_latency_ms": float("nan")}, ValueError),
        ({"max_p95_latency_ms": True}, ValueError),
        ({"max_error_rate": 1.5}, ValueError),
        ({"max_error_rate": -0.1}, ValueError),
        ({"max_error_rate": "0.1"}, ValueError),
        ({"required_fields": "status_code"}, TypeError),
        ({"required_fields": [""]}, ValueError),
        ({"required_fields": [1]}, ValueError),
        ({"deterministic_output_hash": "yes"}, TypeError),
    ],
)
def test_invalid_policy_raises(policy, error):
    with pytest.raises(error):
        evaluate_replay_assertions(_records(), policy)


def test_policy_must_be_mapping():
    with pytest.raises(TypeError):
        evaluate_replay_assertions(_records(), [("max_error_rate", 0.1)])
