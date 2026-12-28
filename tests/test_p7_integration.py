"""End-to-end integration tests for the swarm eval suite (ticket P7-09).

Each scenario drives a JSONL trace through loader -> clock -> anomalies ->
cost -> pipeline -> reporting -> CLI using only the package's public API.
"""
import importlib
import json

import pytest

import subnet_replay.swarm_eval as swarm_eval
from subnet_replay.swarm_eval import (
    AnomalyFinding,
    ComparisonResult,
    CostSummary,
    LoadResult,
    PipelineConfig,
    PipelineReport,
    ReplaySchedule,
    RunMetrics,
    TraceEvent,
    compare_runs,
    detect_anomalies,
    load_trace_jsonl,
    main,
    order_replay_events,
    render_json_report,
    render_markdown_report,
    run_swarm_eval,
    summarize_costs,
)

PUBLIC_API = {
    "TraceEvent": "trace_loader",
    "LoadResult": "trace_loader",
    "load_trace_jsonl": "trace_loader",
    "ReplaySchedule": "clock_engine",
    "order_replay_events": "clock_engine",
    "AnomalyFinding": "anomaly_rules",
    "detect_anomalies": "anomaly_rules",
    "CostSummary": "cost_ledger",
    "summarize_costs": "cost_ledger",
    "RunMetrics": "run_comparator",
    "ComparisonResult": "run_comparator",
    "compare_runs": "run_comparator",
    "PipelineConfig": "pipeline",
    "PipelineReport": "pipeline",
    "run_swarm_eval": "pipeline",
    "render_json_report": "reporting",
    "render_markdown_report": "reporting",
    "main": "cli",
}


def _row(event_id, timestamp_s, *, status="accepted", miner_id="m1", **extra):
    row = {
        "event_id": event_id,
        "job_id": f"job-{event_id}",
        "miner_id": miner_id,
        "phase": "solve",
        "timestamp_s": timestamp_s,
        "duration_s": 10.0,
        "status": status,
        "cost_usd": 0.25,
    }
    row.update(extra)
    return row


def _jsonl(*rows):
    return "\n".join(row if isinstance(row, str) else json.dumps(row) for row in rows)


def _report_view(report):
    """The reporting view of a ``PipelineReport``, as the CLI builds it."""
    return {
        "gate_passed": report.gate_passed,
        "counts": {
            "events": len(report.load_result.events),
            "quarantined_lines": len(report.load_result.quarantined),
            "late_events": len(report.schedule.late_event_ids),
            "anomalies": len(report.anomalies),
        },
        "costs": report.costs,
        "anomalies": report.anomalies,
        "quarantined": report.load_result.quarantined,
        "failure_reasons": report.failure_reasons,
    }


def _run_metrics(name, report):
    """Summarize a pipeline run as ``RunMetrics`` for the comparator."""
    events = report.load_result.events
    wall_clock_s = max(e.timestamp_s + e.duration_s for e in events) - min(e.timestamp_s for e in events)
    costs = report.costs
    total_cost_usd = None
    if costs.paid_micros is not None and costs.failed_micros is not None:
        total_cost_usd = (costs.paid_micros + costs.failed_micros) / 1_000_000
    return RunMetrics(
        name=name,
        total_jobs=costs.total_jobs,
        accepted_jobs=costs.accepted_jobs,
        wall_clock_s=wall_clock_s,
        total_cost_usd=total_cost_usd,
        unknown_cost_jobs=costs.unknown_cost_jobs,
    )


def _cli(tmp_path, capsys, text, *argv):
    path = tmp_path / "trace.jsonl"
    path.write_text(text, encoding="utf-8")
    code = main(["--input", str(path), *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


HEALTHY = _jsonl(
    _row("a1", 1.0, miner_id="m1"),
    _row("a2", 2.0, miner_id="m2", cost_usd=0.5),
    _row("f1", 3.0, miner_id="m1", status="failed"),
    _row("n1", 4.0, miner_id="m2", status="no_delivery"),
    _row("a3", 5.0, miner_id="m2", cost_usd=0.75),
)

STALE_LEASE = _jsonl(
    _row("a1", 1.0, miner_id="m1"),
    _row("a2", 2.0, miner_id="m2", lease_ttl_s=30.0),
    _row("a3", 3.0, miner_id="m1"),
)

# Non-critical issues only: a latency spike, a quarantined line and a late event.
DEGRADED = _jsonl(
    _row("a1", 5.0, duration_s=900.0),
    "{not json",
    _row("a2", 1.0),
    _row("a3", 6.0),
)


# -- public API ------------------------------------------------------------


def test_public_api_is_exported():
    assert sorted(swarm_eval.__all__) == sorted(PUBLIC_API)
    assert len(swarm_eval.__all__) == len(set(swarm_eval.__all__))
    for name, module_name in PUBLIC_API.items():
        module = importlib.import_module(f"subnet_replay.swarm_eval.{module_name}")
        assert getattr(swarm_eval, name) is getattr(module, name)


def test_star_import_exposes_exactly_all():
    namespace = {}
    exec("from subnet_replay.swarm_eval import *", namespace)
    namespace.pop("__builtins__")
    assert set(namespace) == set(PUBLIC_API)


# -- healthy run -----------------------------------------------------------


def test_healthy_run_stage_by_stage_matches_pipeline():
    load_result = load_trace_jsonl(HEALTHY)
    assert isinstance(load_result, LoadResult)
    assert load_result.quarantined == ()
    assert all(isinstance(event, TraceEvent) for event in load_result.events)
    assert [event.event_id for event in load_result.events] == ["a1", "a2", "f1", "n1", "a3"]

    schedule = order_replay_events(load_result.events)
    assert schedule == ReplaySchedule(
        ordered_ids=("a1", "a2", "f1", "n1", "a3"), watermark_s=5.0, late_event_ids=(), max_skew_s=0.0
    )

    assert detect_anomalies(load_result.events) == ()

    billable = [event for event in load_result.events if event.status != "no_delivery"]
    costs = summarize_costs(billable)
    assert isinstance(costs, CostSummary)
    assert (costs.total_jobs, costs.accepted_jobs, costs.failed_jobs) == (4, 3, 1)
    assert costs.paid_micros == 1_500_000
    assert costs.failed_micros == 250_000
    assert costs.all_in_cost_per_accepted_usd == pytest.approx(1.75 / 3)

    report = run_swarm_eval(HEALTHY, PipelineConfig(strict=True))
    assert report == PipelineReport(
        load_result=load_result,
        schedule=schedule,
        anomalies=(),
        costs=costs,
        gate_passed=True,
        failure_reasons=(),
    )


def test_healthy_run_renders_passing_reports():
    view = _report_view(run_swarm_eval(HEALTHY, PipelineConfig(strict=True)))

    data = json.loads(render_json_report(view))
    assert data["gate_passed"] is True
    assert data["counts"] == {"events": 5, "quarantined_lines": 0, "late_events": 0, "anomalies": 0}
    assert data["costs"]["paid_micros"] == 1_500_000
    assert data["anomalies"] == [] and data["quarantined"] == [] and data["failure_reasons"] == []
    assert "comparison" not in data

    md = render_markdown_report(view)
    assert "**Status:** PASSED" in md
    assert "| events | 5 |" in md
    assert "| paid_micros | $1.5000 |" in md
    assert "| failed_micros | $0.2500 |" in md
    assert "| all_in_cost_per_accepted_usd | $0.5833 |" in md
    assert md.count("None.") == 3


def test_healthy_run_cli_exits_0_with_matching_reports(tmp_path, capsys):
    view = _report_view(run_swarm_eval(HEALTHY, PipelineConfig(strict=True)))

    code, out, err = _cli(tmp_path, capsys, HEALTHY, "--strict")
    assert (code, err) == (0, "")
    assert out == render_json_report(view)

    code, out, err = _cli(tmp_path, capsys, HEALTHY, "--strict", "--format", "markdown")
    assert (code, err) == (0, "")
    assert out == render_markdown_report(view)


# -- critical stale-lease failure ------------------------------------------


@pytest.mark.parametrize("strict", [False, True])
def test_stale_lease_fails_gate_in_both_modes(strict):
    report = run_swarm_eval(STALE_LEASE, PipelineConfig(strict=strict))
    assert report.anomalies == (
        AnomalyFinding(
            rule="stale_lease_ttl",
            severity="critical",
            job_id="job-a2",
            miner_id="m2",
            detail="event a2: lease_ttl_s=30.0 below 120.0",
        ),
    )
    assert report.gate_passed is False
    expected = ("critical_anomalies=1", "anomalies=1") if strict else ("critical_anomalies=1",)
    assert report.failure_reasons == expected
    assert report.costs.total_jobs == 3


def test_stale_lease_renders_failed_reports():
    view = _report_view(run_swarm_eval(STALE_LEASE))

    data = json.loads(render_json_report(view))
    assert data["gate_passed"] is False
    assert data["failure_reasons"] == ["critical_anomalies=1"]
    assert data["anomalies"][0]["severity"] == "critical"

    md = render_markdown_report(view)
    assert "**Status:** FAILED" in md
    assert "- **critical** `stale_lease_ttl` (job_id `job-a2`, miner_id `m2`)" in md
    assert "- critical_anomalies=1" in md


def test_stale_lease_cli_exits_2_unless_threshold_lowered(tmp_path, capsys):
    code, out, _ = _cli(tmp_path, capsys, STALE_LEASE)
    assert code == 2
    assert json.loads(out)["failure_reasons"] == ["critical_anomalies=1"]

    code, out, _ = _cli(tmp_path, capsys, STALE_LEASE, "--min-lease-ttl", "30")
    assert code == 0
    assert json.loads(out)["anomalies"] == []


# -- strict-mode quarantine / late failures --------------------------------


def test_degraded_run_passes_default_but_fails_strict():
    default = run_swarm_eval(DEGRADED)
    assert [line_no for line_no, _ in default.load_result.quarantined] == [2]
    assert default.schedule.late_event_ids == ("a2",)
    assert default.schedule.ordered_ids == ("a2", "a1", "a3")
    assert [finding.rule for finding in default.anomalies] == ["latency_spike"]
    assert default.gate_passed is True

    strict = run_swarm_eval(DEGRADED, PipelineConfig(strict=True))
    assert strict.gate_passed is False
    assert strict.failure_reasons == ("quarantined_lines=1", "late_events=1", "anomalies=1")


def test_strict_failure_clears_when_issues_are_tolerated():
    clean = _jsonl(_row("a1", 5.0), _row("a2", 1.0))
    config = PipelineConfig(strict=True, allowed_lateness_s=4.0)
    assert run_swarm_eval(clean, PipelineConfig(strict=True)).failure_reasons == ("late_events=1",)
    assert run_swarm_eval(clean, config).gate_passed is True


def test_degraded_run_reports_quarantine_and_late_counts():
    view = _report_view(run_swarm_eval(DEGRADED, PipelineConfig(strict=True)))

    data = json.loads(render_json_report(view))
    assert data["counts"] == {"events": 3, "quarantined_lines": 1, "late_events": 1, "anomalies": 1}
    assert data["quarantined"][0][0] == 2

    md = render_markdown_report(view)
    assert "**Status:** FAILED" in md
    assert "- line 2: " in md
    assert "- **medium** `latency_spike`" in md
    for reason in ("quarantined_lines=1", "late_events=1", "anomalies=1"):
        assert f"- {reason}" in md


def test_degraded_run_cli_exit_codes(tmp_path, capsys):
    code, out, _ = _cli(tmp_path, capsys, DEGRADED)
    assert code == 0
    assert json.loads(out)["gate_passed"] is True

    code, out, _ = _cli(tmp_path, capsys, DEGRADED, "--strict", "--format", "markdown")
    assert code == 2
    assert "**Status:** FAILED" in out


# -- unknown cost and run comparison ---------------------------------------


def test_unknown_cost_stays_unknown_through_to_markdown():
    text = _jsonl(_row("a1", 1.0), _row("a2", 2.0, cost_known=False, cost_usd=None))
    report = run_swarm_eval(text)
    assert report.costs.paid_micros is None
    assert report.costs.all_in_cost_per_accepted_usd is None

    md = render_markdown_report(_report_view(report))
    assert "| paid_micros | unknown |" in md
    assert "| all_in_cost_per_accepted_usd | unknown |" in md
    assert json.loads(render_json_report(_report_view(report)))["costs"]["paid_micros"] is None


def test_compare_pipeline_runs_and_render_comparison():
    baseline = _run_metrics("baseline", run_swarm_eval(HEALTHY))
    assert baseline == RunMetrics("baseline", 4, 3, 14.0, 1.75)

    faster = _jsonl(_row("b1", 1.0), _row("b2", 2.0), _row("b3", 3.0, status="failed"), _row("b4", 4.0))
    candidate = _run_metrics("candidate", run_swarm_eval(faster))
    comparison = compare_runs(baseline, candidate)
    assert isinstance(comparison, ComparisonResult)
    assert comparison.regression_flags == ()
    assert comparison.verdict == "promote"

    view = _report_view(run_swarm_eval(faster))
    assert json.loads(render_json_report(view, comparison))["comparison"]["verdict"] == "promote"
    md = render_markdown_report(view, comparison)
    assert "**Verdict:** PROMOTE" in md
    assert "| Regression flags | none |" in md


def test_compare_flags_regressions_from_pipeline_runs():
    baseline = _run_metrics("baseline", run_swarm_eval(HEALTHY))
    worse = _jsonl(
        _row("c1", 1.0, status="failed"),
        _row("c2", 2.0, status="failed"),
        _row("c3", 30.0, cost_known=False, cost_usd=None),
    )
    comparison = compare_runs(baseline, _run_metrics("candidate", run_swarm_eval(worse)))
    assert comparison.regression_flags == ("pass_rate_regression", "slower_wall_clock", "incomplete_cost_coverage")
    assert comparison.cost_ratio is None
    assert comparison.verdict == "reject"
    assert "| Cost ratio | N/A |" in render_markdown_report(_report_view(run_swarm_eval(worse)), comparison)


# -- CLI exit codes --------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "argv", "expected"),
    [
        (HEALTHY, [], 0),
        (HEALTHY, ["--strict"], 0),
        (STALE_LEASE, [], 2),
        (STALE_LEASE, ["--strict"], 2),
        (DEGRADED, [], 0),
        (DEGRADED, ["--strict"], 2),
        ("", ["--strict"], 0),
    ],
)
def test_cli_exit_code_matrix(tmp_path, capsys, text, argv, expected):
    code, out, _ = _cli(tmp_path, capsys, text, *argv)
    assert code == expected
    assert json.loads(out)["gate_passed"] is (expected == 0)


def test_cli_writes_output_file(tmp_path, capsys):
    target = tmp_path / "report.md"
    code, out, _ = _cli(tmp_path, capsys, STALE_LEASE, "--format", "markdown", "--output", str(target))
    assert (code, out) == (2, "")
    assert target.read_text(encoding="utf-8") == render_markdown_report(_report_view(run_swarm_eval(STALE_LEASE)))


def test_cli_io_errors_exit_1(tmp_path, capsys):
    assert main(["--input", str(tmp_path / "missing.jsonl")]) == 1
    assert "cannot read input" in capsys.readouterr().err

    code, out, err = _cli(tmp_path, capsys, HEALTHY, "--output", str(tmp_path / "no-such-dir" / "out.json"))
    assert (code, out) == (1, "")
    assert "cannot write output" in err


def test_cli_usage_error_exits_via_argparse(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _cli(tmp_path, capsys, HEALTHY, "--streak-threshold", "0")
    assert excinfo.value.code == 2
    assert "usage:" in capsys.readouterr().err
