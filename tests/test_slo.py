import math

import pytest

from subnet_replay import TraceRecord
from subnet_replay.slo import compute_latency_percentiles, evaluate_slo_budget


def rec(status, latency):
    return TraceRecord(76, "quote", "k", status, latency, 0.0)


def test_percentiles_nearest_rank():
    data = list(range(1, 101))  # 1..100
    out = compute_latency_percentiles(data)
    assert out["p50"] == 50
    assert out["p90"] == 90
    assert out["p95"] == 95
    assert out["p99"] == 99
    assert out["min"] == 1
    assert out["max"] == 100
    assert out["count"] == 100
    assert out["mean"] == pytest.approx(50.5)


def test_percentiles_order_independent():
    a = compute_latency_percentiles([5.0, 1.0, 3.0])
    b = compute_latency_percentiles([3.0, 5.0, 1.0])
    assert a == b


def test_percentiles_single_value():
    out = compute_latency_percentiles([7.5])
    assert out["p50"] == out["p99"] == out["min"] == out["max"] == 7.5
    assert out["mean"] == 7.5
    assert out["count"] == 1


def test_percentiles_empty():
    out = compute_latency_percentiles([])
    assert out["count"] == 0
    assert out["p50"] is None and out["mean"] is None and out["max"] is None


def test_percentiles_accepts_generator():
    assert compute_latency_percentiles(x for x in [2, 4])["count"] == 2


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_percentiles_rejects_invalid(bad):
    with pytest.raises(ValueError):
        compute_latency_percentiles([1.0, bad])


def test_slo_all_success_passes():
    recs = [rec(200, 100.0)] * 10
    out = evaluate_slo_budget(recs)
    assert out["status"] == "pass"
    assert out["success_rate"] == 1.0
    assert out["burn_rate"] == 0.0
    assert out["failures"] == 0


def test_slo_burn_rate_computed():
    # 2 failures out of 100 with 99% target -> error rate 0.02 / 0.01 = 2.0
    recs = [rec(200, 10.0)] * 98 + [rec(500, 10.0), rec(503, 10.0)]
    out = evaluate_slo_budget(recs)
    assert out["burn_rate"] == pytest.approx(2.0)
    assert out["budget_ok"] is False
    assert out["status"] == "fail"


def test_slo_exactly_on_budget_passes():
    # 1 failure in 100 with 99% target -> burn rate 1.0 (allowed)
    recs = [rec(200, 10.0)] * 99 + [rec(500, 10.0)]
    out = evaluate_slo_budget(recs)
    assert out["burn_rate"] == pytest.approx(1.0)
    assert out["status"] == "pass"


def test_slo_p95_limit_breach_fails():
    recs = [rec(200, 100.0)] * 90 + [rec(200, 900.0)] * 10
    out = evaluate_slo_budget(recs, p95_limit_ms=500.0)
    assert out["p95_ms"] == 900.0
    assert out["latency_ok"] is False
    assert out["status"] == "fail"


def test_slo_custom_target():
    recs = [rec(200, 1.0)] * 9 + [rec(500, 1.0)]  # 10% errors
    out = evaluate_slo_budget(recs, target_success_rate=0.9)
    assert out["burn_rate"] == pytest.approx(1.0)
    assert out["status"] == "pass"


def test_slo_zero_budget_with_failure_is_infinite_burn():
    recs = [rec(200, 1.0), rec(500, 1.0)]
    out = evaluate_slo_budget(recs, target_success_rate=1.0)
    assert math.isinf(out["burn_rate"])
    assert out["status"] == "fail"


def test_slo_zero_budget_no_failure_passes():
    out = evaluate_slo_budget([rec(200, 1.0)], target_success_rate=1.0)
    assert out["burn_rate"] == 0.0
    assert out["status"] == "pass"


def test_slo_accepts_mappings():
    recs = [{"status_code": 200, "latency_ms": 5.0}, {"status_code": 404, "latency_ms": 5.0}]
    out = evaluate_slo_budget(recs, target_success_rate=0.5)
    assert out["successes"] == 1 and out["failures"] == 1
    assert out["burn_rate"] == pytest.approx(1.0)


def test_slo_deterministic():
    recs = [rec(200, float(i)) for i in range(50)] + [rec(502, 3.0)]
    assert evaluate_slo_budget(recs) == evaluate_slo_budget(list(recs))


@pytest.mark.parametrize("kwargs", [
    {"target_success_rate": 0.0},
    {"target_success_rate": 1.5},
    {"p95_limit_ms": 0.0},
])
def test_slo_rejects_invalid_params(kwargs):
    with pytest.raises(ValueError):
        evaluate_slo_budget([rec(200, 1.0)], **kwargs)


def test_slo_rejects_empty():
    with pytest.raises(ValueError):
        evaluate_slo_budget([])
