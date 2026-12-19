import json
import math

import pytest

from subnet_replay.sla_compliance_checker import (
    EXIT_COMPLIANT,
    EXIT_USAGE,
    EXIT_VIOLATION,
    SlaCheck,
    SlaPolicy,
    check_sla_compliance,
    main,
)
from subnet_replay.trace import TraceRecord


def _rec(latency_ms=100.0, cost_usd=0.01, status_code=200, **extra):
    return {"latency_ms": latency_ms, "cost_usd": cost_usd, "status_code": status_code, **extra}


FULL_POLICY = SlaPolicy(max_p95_latency_ms=500.0, max_error_rate=0.05, max_unit_cost_usd=0.02)


def test_all_slos_met_is_compliant():
    records = [_rec(latency_ms=float(i)) for i in range(1, 21)]
    report = check_sla_compliance(records, FULL_POLICY)
    assert report.passed is True
    assert report.exit_code == EXIT_COMPLIANT
    assert report.count == 20
    assert report.error_count == 0
    assert report.p95_latency_ms == 19.0
    assert report.error_rate == 0.0
    assert report.unit_cost_usd == pytest.approx(0.01)
    assert [c.metric for c in report.checks] == ["p95_latency_ms", "error_rate", "unit_cost_usd"]
    assert all(c.passed for c in report.checks)


def test_p95_uses_nearest_rank_independent_of_order():
    latencies = [float(v) for v in range(100, 0, -1)]
    report = check_sla_compliance([_rec(latency_ms=v) for v in latencies], SlaPolicy(max_p95_latency_ms=95.0))
    assert report.p95_latency_ms == 95.0
    assert report.passed


def test_single_record_p95_is_that_record():
    report = check_sla_compliance([_rec(latency_ms=42.0)], SlaPolicy(max_p95_latency_ms=41.0))
    assert report.p95_latency_ms == 42.0
    assert report.checks == (SlaCheck("p95_latency_ms", 42.0, 41.0, False),)
    assert report.exit_code == EXIT_VIOLATION


def test_latency_violation():
    records = [_rec(latency_ms=100.0)] * 19 + [_rec(latency_ms=900.0)] * 2
    report = check_sla_compliance(records, FULL_POLICY)
    assert report.p95_latency_ms == 900.0
    assert not report.passed
    assert report.exit_code == EXIT_VIOLATION
    assert [c.metric for c in report.checks if not c.passed] == ["p95_latency_ms"]


def test_error_rate_counts_status_and_error_flag():
    records = [
        _rec(),
        _rec(status_code=404),
        _rec(status_code=503),
        _rec(error="timeout"),
        _rec(status_code=302, error=""),
    ]
    report = check_sla_compliance(records, SlaPolicy(max_error_rate=0.5))
    assert report.error_count == 3
    assert report.error_rate == pytest.approx(0.6)
    assert report.exit_code == EXIT_VIOLATION


def test_missing_or_non_int_status_is_not_an_error():
    records = [
        {"latency_ms": 1.0, "cost_usd": 0.0},
        _rec(status_code="500"),
        _rec(status_code=True),
    ]
    report = check_sla_compliance(records, SlaPolicy(max_error_rate=0.0))
    assert report.error_count == 0
    assert report.passed


def test_unit_cost_violation():
    records = [_rec(cost_usd=0.01), _rec(cost_usd=0.05)]
    report = check_sla_compliance(records, FULL_POLICY)
    assert report.unit_cost_usd == pytest.approx(0.03)
    assert [c.metric for c in report.checks if not c.passed] == ["unit_cost_usd"]
    assert report.exit_code == EXIT_VIOLATION


def test_limits_are_inclusive():
    records = [_rec(latency_ms=500.0, cost_usd=0.02)] * 19 + [_rec(latency_ms=1.0, cost_usd=0.02, status_code=500)]
    report = check_sla_compliance(records, FULL_POLICY)
    assert report.p95_latency_ms == 500.0
    assert report.error_rate == 0.05
    assert report.unit_cost_usd == pytest.approx(0.02)
    assert report.passed
    assert report.exit_code == EXIT_COMPLIANT


def test_multiple_violations_reported_in_fixed_order():
    records = [_rec(latency_ms=1000.0, cost_usd=1.0, status_code=500)] * 3
    report = check_sla_compliance(records, FULL_POLICY)
    assert [c.metric for c in report.checks if not c.passed] == ["p95_latency_ms", "error_rate", "unit_cost_usd"]
    assert report.exit_code == EXIT_VIOLATION


def test_disabled_limits_are_not_checked():
    records = [_rec(latency_ms=10_000.0, cost_usd=5.0, status_code=500)]
    report = check_sla_compliance(records, SlaPolicy(max_unit_cost_usd=10.0))
    assert [c.metric for c in report.checks] == ["unit_cost_usd"]
    assert report.passed
    assert report.error_rate == 1.0


def test_accepts_trace_records_and_generators():
    records = (TraceRecord(1, "op", "d", 200, float(i), 0.001) for i in range(10))
    report = check_sla_compliance(records, FULL_POLICY)
    assert report.count == 10
    assert report.p95_latency_ms == 9.0


def test_deterministic_repeat():
    records = [_rec(latency_ms=float(i % 7), cost_usd=0.001 * i, status_code=500 if i % 11 == 0 else 200) for i in range(50)]
    first = check_sla_compliance(records, FULL_POLICY)
    assert check_sla_compliance(list(records), FULL_POLICY) == first


def test_to_dict_is_json_serializable():
    report = check_sla_compliance([_rec()], SlaPolicy(max_error_rate=0.1))
    data = report.to_dict()
    assert data["checks"] == [{"metric": "error_rate", "actual": 0.0, "limit": 0.1, "passed": True}]
    assert json.loads(json.dumps(data)) == data


def test_empty_records_rejected():
    with pytest.raises(ValueError, match="empty"):
        check_sla_compliance([], FULL_POLICY)


@pytest.mark.parametrize(
    "record, exc",
    [
        ({"cost_usd": 0.0}, ValueError),
        ({"latency_ms": 1.0}, ValueError),
        ({"latency_ms": "1", "cost_usd": 0.0}, TypeError),
        ({"latency_ms": True, "cost_usd": 0.0}, TypeError),
        ({"latency_ms": -1.0, "cost_usd": 0.0}, ValueError),
        ({"latency_ms": math.nan, "cost_usd": 0.0}, ValueError),
        ({"latency_ms": 1.0, "cost_usd": math.inf}, ValueError),
    ],
)
def test_malformed_records_rejected(record, exc):
    with pytest.raises(exc):
        check_sla_compliance([record], FULL_POLICY)


def test_policy_type_required():
    with pytest.raises(TypeError):
        check_sla_compliance([_rec()], {"max_error_rate": 0.1})


@pytest.mark.parametrize(
    "kwargs, exc",
    [
        ({}, ValueError),
        ({"max_p95_latency_ms": -1.0}, ValueError),
        ({"max_p95_latency_ms": math.inf}, ValueError),
        ({"max_unit_cost_usd": math.nan}, ValueError),
        ({"max_error_rate": 1.5}, ValueError),
        ({"max_error_rate": "0.1"}, TypeError),
        ({"max_unit_cost_usd": False}, TypeError),
    ],
)
def test_invalid_policy_rejected(kwargs, exc):
    with pytest.raises(exc):
        SlaPolicy(**kwargs)


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return str(path)


def test_main_compliant(tmp_path, capsys):
    path = _write_jsonl(tmp_path / "t.jsonl", [_rec(), _rec(latency_ms=200.0)])
    code = main([path, "--max-p95-latency-ms", "250", "--max-error-rate", "0", "--max-unit-cost-usd", "0.01"])
    assert code == EXIT_COMPLIANT
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is True
    assert report["count"] == 2


def test_main_violation(tmp_path, capsys):
    path = _write_jsonl(tmp_path / "t.jsonl", [_rec(status_code=500)])
    assert main([path, "--max-error-rate", "0.1"]) == EXIT_VIOLATION
    assert json.loads(capsys.readouterr().out)["exit_code"] == EXIT_VIOLATION


def test_main_usage_errors(tmp_path, capsys):
    path = _write_jsonl(tmp_path / "t.jsonl", [_rec()])
    assert main([str(tmp_path / "missing.jsonl"), "--max-error-rate", "0.1"]) == EXIT_USAGE
    assert main([path]) == EXIT_USAGE
    assert main([_write_jsonl(tmp_path / "empty.jsonl", []), "--max-error-rate", "0.1"]) == EXIT_USAGE
    assert "sla-compliance-checker: error:" in capsys.readouterr().err
