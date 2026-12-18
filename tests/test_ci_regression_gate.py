import json
import math

import pytest

from subnet_replay import TraceRecord
from subnet_replay.ci_regression_gate import (
    EXIT_PASS,
    EXIT_REGRESSION,
    EXIT_USAGE,
    GateThresholds,
    evaluate_regression_gate,
    main,
    render_markdown,
)

THRESHOLDS = GateThresholds(
    max_p95_latency_increase_pct=10.0,
    max_mean_cost_increase_pct=5.0,
    max_error_rate_increase_pp=1.0,
)


def _records(latencies, cost=0.5, errors=0):
    return [
        {"latency_ms": latency, "cost_usd": cost, "status_code": 500 if index < errors else 200}
        for index, latency in enumerate(latencies)
    ]


def _metric(result, name):
    return next(metric for metric in result.metrics if metric.metric == name)


def test_identical_runs_pass_with_zero_changes():
    runs = _records([10.0] * 20)
    result = evaluate_regression_gate(runs, runs, THRESHOLDS)
    assert result.passed and result.exit_code == EXIT_PASS
    assert (result.baseline_count, result.candidate_count) == (20, 20)
    assert [metric.metric for metric in result.metrics] == ["p95_latency_ms", "mean_cost_usd", "error_rate"]
    assert all(metric.change == 0.0 and metric.passed for metric in result.metrics)


def test_p95_uses_nearest_rank():
    baseline = _records([float(value) for value in range(1, 21)])
    result = evaluate_regression_gate(baseline, baseline, THRESHOLDS)
    assert _metric(result, "p95_latency_ms").baseline == 19.0


def test_latency_regression_fails_with_exit_code_one():
    result = evaluate_regression_gate(_records([100.0] * 10), _records([111.0] * 10), THRESHOLDS)
    latency = _metric(result, "p95_latency_ms")
    assert latency.change == pytest.approx(11.0) and not latency.passed
    assert not result.passed and result.exit_code == EXIT_REGRESSION


def test_limits_are_inclusive():
    thresholds = GateThresholds(10.0, 12.5, 1.0)
    baseline = _records([100.0] * 100, cost=1.0, errors=0)
    candidate = _records([110.0] * 100, cost=1.125, errors=1)
    result = evaluate_regression_gate(baseline, candidate, thresholds)
    assert [metric.change for metric in result.metrics] == [10.0, 12.5, 1.0]
    assert result.passed


def test_cost_regression_uses_mean_cost_per_record():
    baseline = _records([10.0] * 4, cost=1.0)
    candidate = _records([10.0] * 8, cost=1.0)
    candidate[0]["cost_usd"] = 9.0
    result = evaluate_regression_gate(baseline, candidate, THRESHOLDS)
    cost = _metric(result, "mean_cost_usd")
    assert cost.candidate == 2.0 and cost.change == 100.0 and not cost.passed
    assert _metric(result, "p95_latency_ms").passed


def test_error_rate_regression_in_percentage_points():
    result = evaluate_regression_gate(_records([10.0] * 10), _records([10.0] * 10, errors=1), THRESHOLDS)
    errors = _metric(result, "error_rate")
    assert (errors.baseline, errors.candidate, errors.change) == (0.0, 0.1, 10.0)
    assert not errors.passed and result.exit_code == EXIT_REGRESSION


def test_error_flag_counts_as_error_and_improvements_pass():
    baseline = [{"latency_ms": 50.0, "cost_usd": 1.0, "error": "timeout"}, {"latency_ms": 50.0, "cost_usd": 1.0}]
    candidate = [{"latency_ms": 10.0, "cost_usd": 0.1}, {"latency_ms": 10.0, "cost_usd": 0.1, "error": None}]
    result = evaluate_regression_gate(baseline, candidate, THRESHOLDS)
    assert _metric(result, "error_rate").change == -50.0
    assert all(metric.change < 0 for metric in result.metrics) and result.passed


def test_zero_baseline_relative_change():
    zero = _records([0.0] * 3, cost=0.0)
    assert evaluate_regression_gate(zero, zero, THRESHOLDS).passed
    result = evaluate_regression_gate(zero, _records([1.0] * 3, cost=0.0), THRESHOLDS)
    assert _metric(result, "p95_latency_ms").change == math.inf
    assert not result.passed


def test_warn_only_reports_failure_but_exits_zero():
    result = evaluate_regression_gate(_records([100.0]), _records([500.0]), THRESHOLDS, warn_only=True)
    assert not result.passed and result.exit_code == EXIT_PASS


def test_accepts_trace_record_objects_and_generators():
    baseline = [TraceRecord(76, "quote", "a", 200, 40.0, 0.01), TraceRecord(76, "quote", "b", 503, 60.0, 0.01)]
    result = evaluate_regression_gate(iter(baseline), (record for record in baseline), THRESHOLDS)
    assert _metric(result, "error_rate").baseline == 0.5 and result.passed


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"max_p95_latency_increase_pct": -1.0}, ValueError),
        ({"max_mean_cost_increase_pct": math.nan}, ValueError),
        ({"max_error_rate_increase_pp": math.inf}, ValueError),
        ({"max_error_rate_increase_pp": True}, TypeError),
        ({"max_p95_latency_increase_pct": "10"}, TypeError),
    ],
)
def test_invalid_thresholds_are_rejected(kwargs, error):
    values = {"max_p95_latency_increase_pct": 1.0, "max_mean_cost_increase_pct": 1.0, "max_error_rate_increase_pp": 1.0}
    with pytest.raises(error):
        GateThresholds(**{**values, **kwargs})


def test_zero_thresholds_are_allowed():
    strict = GateThresholds(0, 0, 0)
    runs = _records([10.0])
    assert evaluate_regression_gate(runs, runs, strict).passed


@pytest.mark.parametrize(
    "records, match",
    [
        ([], "baseline records must not be empty"),
        ([{"cost_usd": 1.0}], "latency_ms must be a number"),
        ([{"latency_ms": 1.0}], "cost_usd must be a number"),
        ([{"latency_ms": -1.0, "cost_usd": 1.0}], "latency_ms must be finite"),
        ([{"latency_ms": 1.0, "cost_usd": math.nan}], "cost_usd must be finite"),
        ([{"latency_ms": True, "cost_usd": 1.0}], "latency_ms must be a number"),
    ],
)
def test_malformed_records_raise_value_error(records, match):
    with pytest.raises(ValueError, match=match):
        evaluate_regression_gate(records, _records([1.0]), THRESHOLDS)


def test_non_iterable_inputs_and_thresholds_raise_type_error():
    with pytest.raises(TypeError):
        evaluate_regression_gate({"latency_ms": 1.0}, _records([1.0]), THRESHOLDS)
    with pytest.raises(TypeError):
        evaluate_regression_gate(_records([1.0]), _records([1.0]), {"max_p95_latency_increase_pct": 1.0})


def test_markdown_table_is_deterministic():
    baseline = _records([100.0] * 10, cost=0.25)
    candidate = _records([120.0] * 10, cost=0.25, errors=1)
    result = evaluate_regression_gate(baseline, candidate, THRESHOLDS)
    assert render_markdown(result) == (
        "### CI regression gate: FAIL\n"
        "\n"
        "Baseline records: 10 | Candidate records: 10\n"
        "\n"
        "| Metric | Baseline | Candidate | Change | Limit | Status |\n"
        "| --- | ---: | ---: | ---: | ---: | --- |\n"
        "| p95 latency (ms) | 100.00 | 120.00 | +20.00% | <= +10.00% | **FAIL** |\n"
        "| mean cost (USD) | $0.250000 | $0.250000 | +0.00% | <= +5.00% | pass |\n"
        "| error rate | 0.00% | 10.00% | +10.00 pp | <= +1.00 pp | **FAIL** |\n"
    )


def test_markdown_renders_infinite_change_and_pass_header():
    zero = _records([0.0], cost=0.0)
    assert render_markdown(evaluate_regression_gate(zero, zero, THRESHOLDS)).startswith("### CI regression gate: PASS")
    text = render_markdown(evaluate_regression_gate(zero, _records([5.0], cost=0.0), THRESHOLDS))
    assert "| p95 latency (ms) | 0.00 | 5.00 | +inf | <= +10.00% | **FAIL** |" in text


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return str(path)


def _cli_args(baseline, candidate, *extra):
    return [
        baseline,
        candidate,
        "--max-p95-latency-increase-pct",
        "10",
        "--max-mean-cost-increase-pct",
        "5",
        "--max-error-rate-increase-pp",
        "1",
        *extra,
    ]


def test_main_exit_codes(tmp_path, capsys):
    baseline = _write_jsonl(tmp_path / "baseline.jsonl", _records([100.0] * 5))
    same = _write_jsonl(tmp_path / "same.jsonl", _records([100.0] * 5))
    slow = _write_jsonl(tmp_path / "slow.jsonl", _records([200.0] * 5))

    assert main(_cli_args(baseline, same)) == EXIT_PASS
    assert "### CI regression gate: PASS" in capsys.readouterr().out
    assert main(_cli_args(baseline, slow)) == EXIT_REGRESSION
    assert "### CI regression gate: FAIL" in capsys.readouterr().out
    assert main(_cli_args(baseline, slow, "--warn-only")) == EXIT_PASS


def test_main_invalid_input_returns_usage_code(tmp_path, capsys):
    baseline = _write_jsonl(tmp_path / "baseline.jsonl", _records([1.0]))
    empty = _write_jsonl(tmp_path / "empty.jsonl", [])
    assert main(_cli_args(baseline, empty)) == EXIT_USAGE
    assert "candidate records must not be empty" in capsys.readouterr().err
    assert main(_cli_args(baseline, str(tmp_path / "missing.jsonl"))) == EXIT_USAGE
    assert main([baseline, baseline, "--max-p95-latency-increase-pct", "-1",
                 "--max-mean-cost-increase-pct", "0", "--max-error-rate-increase-pp", "0"]) == EXIT_USAGE


def test_main_requires_explicit_thresholds(tmp_path, capsys):
    baseline = _write_jsonl(tmp_path / "baseline.jsonl", _records([1.0]))
    with pytest.raises(SystemExit) as excinfo:
        main([baseline, baseline])
    assert excinfo.value.code == EXIT_USAGE
