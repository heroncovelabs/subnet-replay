import json
import math

import pytest

from subnet_replay import TraceRecord
from subnet_replay.regression_gate import EXIT_FAIL, EXIT_PASS, evaluate_ci_replay_gate


def rec(digest, latency=10.0, **extra):
    return {"request_digest": digest, "latency_ms": latency, **extra}


def run(latencies, errors=0, prefix="r"):
    return [
        rec(f"{prefix}{i:03d}", latency, status_code=500 if i < errors else 200)
        for i, latency in enumerate(latencies)
    ]


def checks_by_name(report):
    return {check["check"]: check for check in report["checks"]}


def test_identical_runs_pass():
    records = run([10, 20, 30, 40])
    report = evaluate_ci_replay_gate(records, records)
    assert report == {
        "passed": True,
        "verdict": "pass",
        "exit_code": EXIT_PASS,
        "baseline": {"count": 4, "error_count": 0, "error_rate": 0.0, "p95_latency_ms": 40.0},
        "candidate": {"count": 4, "error_count": 0, "error_rate": 0.0, "p95_latency_ms": 40.0},
        "checks": [
            {"check": "max_error_delta", "limit": 0.01, "actual": 0.0, "passed": True},
            {"check": "max_p95_ratio", "limit": 1.2, "actual": 1.0, "passed": True},
            {"check": "zero_mismatches", "limit": 0, "actual": 0, "passed": True},
        ],
        "mismatches": [],
    }


def test_accepts_trace_record_objects():
    baseline = [TraceRecord(1, "quote", "d1", 200, 10.0, 0.0), TraceRecord(1, "quote", "d2", 200, 20.0, 0.0)]
    candidate = [TraceRecord(1, "quote", "d1", 200, 11.0, 0.0), TraceRecord(1, "quote", "d2", 503, 22.0, 0.0)]
    report = evaluate_ci_replay_gate(baseline, candidate, max_error_delta=0.5)
    assert report["passed"] is True
    assert report["candidate"]["error_count"] == 1
    assert checks_by_name(report)["max_p95_ratio"]["actual"] == pytest.approx(1.1)


def test_error_rate_regression_fails():
    baseline = run([10] * 4)
    candidate = run([10] * 4, errors=1)
    report = evaluate_ci_replay_gate(baseline, candidate)
    assert report["passed"] is False
    assert report["verdict"] == "fail"
    assert report["exit_code"] == EXIT_FAIL
    assert checks_by_name(report)["max_error_delta"] == {
        "check": "max_error_delta", "limit": 0.01, "actual": 0.25, "passed": False,
    }


def test_error_delta_exactly_at_limit_passes():
    report = evaluate_ci_replay_gate(run([10] * 4), run([10] * 4, errors=1), max_error_delta=0.25)
    assert checks_by_name(report)["max_error_delta"]["passed"] is True
    assert report["passed"] is True


def test_error_rate_improvement_passes_with_zero_tolerance():
    report = evaluate_ci_replay_gate(run([10] * 4, errors=2), run([10] * 4), max_error_delta=0)
    assert checks_by_name(report)["max_error_delta"]["actual"] == -0.5
    assert report["passed"] is True


def test_error_flag_counts_as_error():
    baseline = [rec("a"), rec("b")]
    candidate = [rec("a", error="timeout"), rec("b", error="")]
    report = evaluate_ci_replay_gate(baseline, candidate, max_error_delta=1)
    assert report["candidate"]["error_count"] == 1
    assert report["candidate"]["error_rate"] == 0.5


def test_p95_regression_fails():
    report = evaluate_ci_replay_gate(run([10, 20, 30, 100]), run([10, 20, 30, 130]))
    check = checks_by_name(report)["max_p95_ratio"]
    assert check["actual"] == pytest.approx(1.3)
    assert check["passed"] is False
    assert report["exit_code"] == EXIT_FAIL


def test_p95_ratio_exactly_at_limit_passes():
    report = evaluate_ci_replay_gate(run([50]), run([60]), max_p95_ratio=1.2)
    assert checks_by_name(report)["max_p95_ratio"]["actual"] == pytest.approx(1.2)
    assert report["passed"] is True


def test_p95_uses_nearest_rank():
    latencies = list(range(1, 21))
    report = evaluate_ci_replay_gate(run(latencies), run(latencies))
    assert report["baseline"]["p95_latency_ms"] == 19.0


def test_zero_baseline_p95():
    both_zero = evaluate_ci_replay_gate(run([0, 0]), run([0, 0]))
    assert checks_by_name(both_zero)["max_p95_ratio"]["actual"] == 1.0
    assert both_zero["passed"] is True

    regressed = evaluate_ci_replay_gate(run([0, 0]), run([0, 1]))
    assert checks_by_name(regressed)["max_p95_ratio"]["actual"] == math.inf
    assert regressed["passed"] is False


def test_missing_extra_and_output_mismatches_sorted():
    baseline = [rec("c", output={"v": 1}), rec("a"), rec("b", output=[1, 2])]
    candidate = [rec("b", output=[1, 3]), rec("d"), rec("c", output={"v": 1})]
    report = evaluate_ci_replay_gate(baseline, candidate)
    assert report["mismatches"] == [
        {"request_digest": "a", "kind": "missing"},
        {"request_digest": "b", "kind": "output"},
        {"request_digest": "d", "kind": "extra"},
    ]
    assert checks_by_name(report)["zero_mismatches"] == {
        "check": "zero_mismatches", "limit": 0, "actual": 3, "passed": False,
    }
    assert report["passed"] is False


def test_output_present_on_one_side_only_is_mismatch():
    report = evaluate_ci_replay_gate([rec("a", output=None)], [rec("a")])
    assert report["mismatches"] == [{"request_digest": "a", "kind": "output"}]


def test_mismatches_reported_but_not_enforced_when_not_required():
    report = evaluate_ci_replay_gate([rec("a")], [rec("b")], require_zero_mismatches=False)
    assert report["passed"] is True
    assert [check["check"] for check in report["checks"]] == ["max_error_delta", "max_p95_ratio"]
    assert len(report["mismatches"]) == 2


def test_all_failures_reported_together():
    baseline = run([10, 10])
    candidate = run([10, 50], errors=1) + [rec("extra")]
    report = evaluate_ci_replay_gate(baseline, candidate)
    assert [check["passed"] for check in report["checks"]] == [False, False, False]


def test_accepts_generators_and_is_deterministic():
    baseline = run([5, 15, 25])
    candidate = run([6, 14, 27])
    first = evaluate_ci_replay_gate(iter(baseline), (r for r in candidate))
    second = evaluate_ci_replay_gate(list(reversed(baseline)), list(reversed(candidate)))
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_inputs_are_not_mutated():
    baseline = [rec("a", output={"x": [1]})]
    candidate = [rec("a", output={"x": [1]})]
    snapshot = json.dumps([baseline, candidate], sort_keys=True)
    evaluate_ci_replay_gate(baseline, candidate)
    assert json.dumps([baseline, candidate], sort_keys=True) == snapshot


@pytest.mark.parametrize("label, args", [("baseline", ([], [rec("a")])), ("candidate", ([rec("a")], []))])
def test_empty_run_raises(label, args):
    with pytest.raises(ValueError, match=f"{label} records must not be empty"):
        evaluate_ci_replay_gate(*args)


@pytest.mark.parametrize("records", [None, "abc", b"abc", {"request_digest": "a", "latency_ms": 1}])
def test_non_iterable_records_rejected(records):
    with pytest.raises(TypeError):
        evaluate_ci_replay_gate(records, [rec("a")])


@pytest.mark.parametrize(
    "record, message",
    [
        ({"latency_ms": 1}, "request_digest"),
        (rec(""), "request_digest"),
        (rec(7), "request_digest"),
        ({"request_digest": "a"}, "latency_ms must be a number"),
        (rec("a", latency="5"), "latency_ms must be a number"),
        (rec("a", latency=True), "latency_ms must be a number"),
        (rec("a", latency=-1), "finite and non-negative"),
        (rec("a", latency=math.nan), "finite and non-negative"),
        (rec("a", latency=math.inf), "finite and non-negative"),
    ],
)
def test_malformed_record_rejected(record, message):
    with pytest.raises(ValueError, match=message):
        evaluate_ci_replay_gate([rec("ok")], [rec("ok"), record])


def test_duplicate_digest_rejected():
    with pytest.raises(ValueError, match="baseline record 1: duplicate request_digest 'a'"):
        evaluate_ci_replay_gate([rec("a"), rec("a")], [rec("a")])


@pytest.mark.parametrize("value", [-0.1, math.nan, math.inf])
def test_invalid_error_delta_rejected(value):
    with pytest.raises(ValueError, match="max_error_delta"):
        evaluate_ci_replay_gate([rec("a")], [rec("a")], max_error_delta=value)


@pytest.mark.parametrize("value", [0, -1.0, math.nan, math.inf])
def test_invalid_p95_ratio_rejected(value):
    with pytest.raises(ValueError, match="max_p95_ratio"):
        evaluate_ci_replay_gate([rec("a")], [rec("a")], max_p95_ratio=value)


@pytest.mark.parametrize("kwargs", [{"max_error_delta": "0.1"}, {"max_p95_ratio": True}, {"require_zero_mismatches": 1}])
def test_wrong_parameter_types_rejected(kwargs):
    with pytest.raises(TypeError):
        evaluate_ci_replay_gate([rec("a")], [rec("a")], **kwargs)
