from decimal import Decimal

import pytest

from subnet_replay.diff import diff_trace_runs
from subnet_replay.regression_gate import EXIT_FAIL, EXIT_PASS
from subnet_replay.workflow import POLICY_KEYS, run_replay_suite


def rec(span, latency=10.0, status=200, cost="0.01", netuid=1, output="ok", **extra):
    return {
        "trace_id": "t1",
        "span_id": span,
        "request_digest": f"d-{span}",
        "netuid": netuid,
        "status_code": status,
        "latency_ms": latency,
        "cost_usd": cost,
        "output": output,
        **extra,
    }


def run(latencies=(10.0, 20.0, 30.0)):
    return [rec(f"s{i}", latency) for i, latency in enumerate(latencies)]


def test_identical_runs_pass():
    records = run()
    result = run_replay_suite(records, records)
    assert set(result) == {
        "passed", "verdict", "exit_code", "diff", "slo", "costs", "gate", "report_markdown", "timeline_html",
    }
    assert result["passed"] is True
    assert result["verdict"] == "pass"
    assert result["exit_code"] == EXIT_PASS
    assert result["diff"]["ok"] is True
    assert result["slo"]["status"] == "pass"
    assert result["gate"]["passed"] is True
    assert "**Overall:** ✅ PASS" in result["report_markdown"]
    assert result["timeline_html"].startswith("<!DOCTYPE html>")
    assert "<title>Subnet Replay Timeline</title>" in result["timeline_html"]


def test_diff_matches_direct_call():
    baseline = run()
    candidate = run((10.0, 20.0, 31.0))
    assert run_replay_suite(baseline, candidate)["diff"] == diff_trace_runs(baseline, candidate)


def test_costs_summarize_each_run_exactly():
    baseline = [rec("a", cost="0.1"), rec("b", cost="0.2", netuid=3)]
    candidate = [rec("a", cost="0.1"), rec("b", cost="0.3", netuid=3)]
    costs = run_replay_suite(baseline, candidate)["costs"]
    assert costs["baseline"]["total_cost"] == Decimal("0.3")
    assert costs["candidate"]["total_cost"] == Decimal("0.4")
    assert list(costs["candidate"]["per_netuid"]) == [1, 3]


def test_latency_regression_fails_diff_and_gate():
    baseline = run((10.0, 10.0, 10.0))
    candidate = run((10.0, 10.0, 50.0))
    result = run_replay_suite(baseline, candidate)
    assert result["passed"] is False
    assert result["verdict"] == "fail"
    assert result["exit_code"] == EXIT_FAIL
    assert result["diff"]["counts"]["latency_regression"] == 1
    assert result["gate"]["passed"] is False
    assert "## Top latency regressions" in result["report_markdown"]
    assert "+400.00%" in result["report_markdown"]


def test_output_mismatch_fails_suite():
    baseline = run()
    candidate = run()
    candidate[1] = rec("s1", 20.0, output="changed")
    result = run_replay_suite(baseline, candidate)
    assert result["passed"] is False
    assert result["diff"]["counts"]["output_mismatch"] == 1
    assert result["gate"]["mismatches"] == [{"request_digest": "d-s1", "kind": "output"}]


def test_candidate_errors_fail_slo_only_report():
    baseline = run()
    candidate = run()
    candidate[0] = rec("s0", 10.0, status=500)
    result = run_replay_suite(baseline, candidate, policy={"max_error_delta": 1.0})
    assert result["diff"]["ok"] is True
    assert result["gate"]["passed"] is True
    assert result["slo"]["status"] == "fail"
    assert result["passed"] is False
    assert "**SLO:** ❌ FAIL" in result["report_markdown"]
    assert "bar error" in result["timeline_html"]


def test_policy_overrides_reach_each_check():
    baseline = run((10.0, 10.0, 10.0))
    candidate = run((10.0, 10.0, 14.0))
    policy = {
        "latency_regression_pct": 50.0,
        "target_success_rate": 0.9,
        "p95_limit_ms": 15.0,
        "max_error_delta": 0.0,
        "max_p95_ratio": 1.5,
        "require_zero_mismatches": False,
        "timeline_title": "Run <42>",
    }
    assert set(policy) == POLICY_KEYS
    result = run_replay_suite(baseline, candidate, policy=policy)
    assert result["passed"] is True
    assert result["diff"]["latency_regression_pct"] == 50.0
    assert result["slo"]["target_success_rate"] == 0.9
    assert result["slo"]["p95_limit_ms"] == 15.0
    assert [check["check"] for check in result["gate"]["checks"]] == ["max_error_delta", "max_p95_ratio"]
    assert "<title>Run &lt;42&gt;</title>" in result["timeline_html"]


def test_default_policy_is_strict_on_same_inputs():
    baseline = run((10.0, 10.0, 10.0))
    candidate = run((10.0, 10.0, 14.0))
    assert run_replay_suite(baseline, candidate)["passed"] is False


def test_accepts_one_shot_iterators():
    records = run()
    result = run_replay_suite(iter(records), (r for r in records))
    assert result["passed"] is True
    assert result["costs"]["candidate"]["call_count"] == 3


def test_output_is_deterministic():
    baseline = run((10.0, 20.0, 30.0))
    candidate = run((12.0, 40.0, 30.0))
    assert run_replay_suite(baseline, candidate) == run_replay_suite(list(baseline), list(candidate))


def test_unknown_policy_key_rejected():
    with pytest.raises(ValueError, match="unknown policy keys: bogus"):
        run_replay_suite(run(), run(), policy={"bogus": 1})


def test_non_mapping_policy_rejected():
    with pytest.raises(TypeError, match="policy must be a mapping"):
        run_replay_suite(run(), run(), policy=[("max_p95_ratio", 2.0)])


@pytest.mark.parametrize("bad", [None, "records", {"trace_id": "t1"}])
def test_non_iterable_records_rejected(bad):
    with pytest.raises(TypeError, match="baseline records"):
        run_replay_suite(bad, run())
    with pytest.raises(TypeError, match="candidate records"):
        run_replay_suite(run(), bad)


def test_empty_candidate_rejected():
    with pytest.raises(ValueError):
        run_replay_suite(run(), [])


def test_invalid_policy_value_propagates():
    with pytest.raises(ValueError):
        run_replay_suite(run(), run(), policy={"target_success_rate": 1.5})


def test_record_missing_fields_rejected():
    incomplete = [{"trace_id": "t1", "span_id": "s0", "status_code": 200, "latency_ms": 1.0}]
    with pytest.raises(ValueError):
        run_replay_suite(incomplete, incomplete)
