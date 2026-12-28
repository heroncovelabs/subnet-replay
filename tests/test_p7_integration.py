"""End-to-end multi-scenario integration tests for the swarm eval suite.

Covers loader -> clock -> anomalies -> cost -> pipeline -> reporting -> CLI.
Deterministic, stdlib only, no network.
"""
from __future__ import annotations

import json

import pytest

import subnet_replay.swarm_eval as swarm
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


def row(
    event_id,
    *,
    job="j1",
    miner="m1",
    ts=0.0,
    dur=10.0,
    status="accepted",
    cost=0.1,
    known=True,
    lease=None,
):
    data = {
        "event_id": event_id,
        "job_id": job,
        "miner_id": miner,
        "phase": "deliver",
        "timestamp_s": ts,
        "duration_s": dur,
        "status": status,
        "cost_usd": cost if known else None,
        "cost_known": known,
    }
    if lease is not None:
        data["lease_ttl_s"] = lease
    return json.dumps(data)


def trace(*lines):
    return "\n".join(lines) + "\n"


HEALTHY = trace(
    row("e1", job="j1", miner="m1", ts=1.0, dur=20.0, cost=0.25, lease=600.0),
    row("e2", job="j2", miner="m2", ts=2.0, dur=30.0, cost=0.5, lease=300.0),
    row("e3", job="j3", miner="m1", ts=3.0, dur=40.0, cost=0.0, known=True),
)

STALE_LEASE = trace(
    row("e1", job="j1", miner="m1", ts=1.0, lease=600.0),
    row("e2", job="j2", miner="m2", ts=2.0, lease=10.0),
)

STRICT_QUARANTINE = trace(
    row("e1", job="j1", ts=1.0),
    "{this is not json",
    row("e2", job="j2", ts=2.0),
)

LATE_EVENT = trace(
    row("e1", job="j1", ts=100.0),
    row("e2", job="j2", ts=50.0),
)

NO_DELIVERY_STREAK = trace(
    row("e1", job="j1", miner="m9", ts=1.0, status="no_delivery", cost=0.0),
    row("e2", job="j2", miner="m9", ts=2.0, status="no_delivery", cost=0.0),
    row("e3", job="j3", miner="m9", ts=3.0, status="no_delivery", cost=0.0),
    row("e4", job="j4", miner="m1", ts=4.0, status="accepted", cost=0.2),
)

UNKNOWN_COST = trace(
    row("e1", job="j1", ts=1.0, cost=0.2),
    row("e2", job="j2", ts=2.0, status="failed", known=False),
)


def _json(text: str) -> dict:
    return json.loads(text)


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


# --- public API -----------------------------------------------------------

EXPECTED_API = [
    "TraceEvent",
    "LoadResult",
    "load_trace_jsonl",
    "ReplaySchedule",
    "order_replay_events",
    "AnomalyFinding",
    "detect_anomalies",
    "CostSummary",
    "summarize_costs",
    "RunMetrics",
    "ComparisonResult",
    "compare_runs",
    "PipelineConfig",
    "PipelineReport",
    "run_swarm_eval",
    "render_json_report",
    "render_markdown_report",
    "main",
]


def test_public_api_exports_all_names_in_dunder_all():
    assert sorted(swarm.__all__) == sorted(EXPECTED_API)
    assert len(swarm.__all__) == len(set(swarm.__all__))
    for name in EXPECTED_API:
        assert hasattr(swarm, name), name


def test_public_api_reexports_are_the_defining_objects():
    from subnet_replay.swarm_eval.cli import main as cli_main
    from subnet_replay.swarm_eval.pipeline import run_swarm_eval as pipe_run
    from subnet_replay.swarm_eval.trace_loader import load_trace_jsonl as loader

    assert swarm.main is cli_main
    assert swarm.run_swarm_eval is pipe_run
    assert swarm.load_trace_jsonl is loader
    assert swarm.LoadResult is LoadResult
    assert swarm.TraceEvent is TraceEvent
    assert swarm.ReplaySchedule is ReplaySchedule
    assert swarm.AnomalyFinding is AnomalyFinding
    assert swarm.CostSummary is CostSummary
    assert swarm.RunMetrics is RunMetrics
    assert swarm.ComparisonResult is ComparisonResult
    assert swarm.PipelineConfig is PipelineConfig
    assert swarm.PipelineReport is PipelineReport


def test_star_import_exposes_exactly_the_public_api():
    namespace: dict = {}
    exec("from subnet_replay.swarm_eval import *", namespace)
    exported = {k for k in namespace if k != "__builtins__"}
    assert exported == set(EXPECTED_API)


# --- healthy run ----------------------------------------------------------

def test_healthy_run_passes_gate_end_to_end():
    report = run_swarm_eval(HEALTHY)

    assert isinstance(report, PipelineReport)
    assert isinstance(report.load_result, LoadResult)
    assert report.load_result.quarantined == ()
    assert [e.event_id for e in report.load_result.events] == ["e1", "e2", "e3"]
    assert isinstance(report.schedule, ReplaySchedule)
    assert report.schedule.ordered_ids == ("e1", "e2", "e3")
    assert report.schedule.late_event_ids == ()
    assert report.anomalies == ()
    assert isinstance(report.costs, CostSummary)
    assert report.costs.total_jobs == 3
    assert report.costs.accepted_jobs == 3
    assert report.costs.failed_jobs == 0
    assert report.costs.unknown_cost_jobs == 0
    # 0.25 + 0.5 + 0.0 USD in exact microdollars.
    assert report.costs.paid_micros == 750_000
    assert report.gate_passed is True
    assert report.failure_reasons == ()


def test_healthy_run_json_and_markdown_render_pass(tmp_path, capsys):
    report = run_swarm_eval(HEALTHY)

    payload = _json(render_json_report(report))
    assert payload["gate_passed"] is True
    assert payload["failure_reasons"] == []
    assert payload["anomalies"] == []
    assert payload["quarantined"] == []
    assert payload["costs"]["paid_micros"] == 750_000

    markdown = render_markdown_report(report)
    assert "PASS" in markdown
    assert "FAIL" not in markdown

    path = _write(tmp_path, "healthy.jsonl", HEALTHY)
    assert main(["--input", path]) == 0
    out = capsys.readouterr().out
    assert _json(out)["gate_passed"] is True


def test_healthy_run_is_deterministic_regardless_of_input_order():
    shuffled = trace(*reversed(HEALTHY.strip().split("\n")))
    a = run_swarm_eval(HEALTHY)
    b = run_swarm_eval(shuffled)
    assert a.schedule.ordered_ids == b.schedule.ordered_ids
    assert render_json_report(a) == render_json_report(b)


def test_empty_input_passes_with_zero_jobs():
    report = run_swarm_eval("")
    assert report.gate_passed is True
    assert report.costs.total_jobs == 0
    assert report.costs.accepted_jobs == 0
    assert report.anomalies == ()


# --- critical stale-lease failures ---------------------------------------

def test_stale_lease_is_critical_and_fails_gate():
    report = run_swarm_eval(STALE_LEASE)

    assert report.gate_passed is False
    assert report.failure_reasons == ("critical_anomalies=1",)
    assert len(report.anomalies) == 1
    finding = report.anomalies[0]
    assert finding.rule == "stale_lease_ttl"
    assert finding.severity == "critical"
    assert finding.job_id == "j2"
    assert finding.miner_id == "m2"


def test_stale_lease_fails_even_in_non_strict_mode_and_renders_fail(tmp_path, capsys):
    report = run_swarm_eval(STALE_LEASE, PipelineConfig(strict=False))
    assert report.gate_passed is False

    payload = _json(render_json_report(report))
    assert payload["gate_passed"] is False
    assert payload["failure_reasons"] == ["critical_anomalies=1"]
    assert payload["anomalies"][0]["rule"] == "stale_lease_ttl"

    markdown = render_markdown_report(report)
    assert "FAIL" in markdown
    assert "critical" in markdown
    assert "stale_lease_ttl" in markdown

    path = _write(tmp_path, "stale.jsonl", STALE_LEASE)
    assert main(["--input", path]) == 2
    assert _json(capsys.readouterr().out)["gate_passed"] is False


def test_stale_lease_threshold_can_be_relaxed_to_pass():
    report = run_swarm_eval(STALE_LEASE, PipelineConfig(min_lease_ttl_s=5.0))
    assert report.gate_passed is True
    assert report.anomalies == ()


def test_stale_lease_cli_with_relaxed_threshold_passes(tmp_path):
    path = _write(tmp_path, "stale.jsonl", STALE_LEASE)
    assert main(["--input", path, "--min-lease-ttl", "5"]) == 0


# --- strict-mode quarantine / late failures ------------------------------

def test_quarantine_is_tolerated_in_default_mode():
    report = run_swarm_eval(STRICT_QUARANTINE, PipelineConfig(strict=False))
    assert len(report.load_result.quarantined) == 1
    assert report.gate_passed is True
    assert report.failure_reasons == ()


def test_quarantine_fails_strict_mode_and_is_counted():
    report = run_swarm_eval(STRICT_QUARANTINE, PipelineConfig(strict=True))
    line_no, reason = report.load_result.quarantined[0]
    assert line_no == 2
    assert isinstance(reason, str) and reason
    assert report.gate_passed is False
    assert report.failure_reasons == ("quarantined_lines=1",)
    assert report.costs.total_jobs == 2

    payload = _json(render_json_report(report))
    assert payload["quarantined"][0]["line"] == 2
    assert payload["gate_passed"] is False


def test_quarantine_strict_cli_exit_code(tmp_path, capsys):
    path = _write(tmp_path, "q.jsonl", STRICT_QUARANTINE)
    assert main(["--input", path]) == 0
    capsys.readouterr()
    assert main(["--input", path, "--strict"]) == 2
    assert _json(capsys.readouterr().out)["failure_reasons"] == ["quarantined_lines=1"]


def test_late_event_is_detected_and_fails_strict_only():
    default = run_swarm_eval(LATE_EVENT, PipelineConfig(strict=False))
    assert default.schedule.late_event_ids == ("e2",)
    assert default.schedule.ordered_ids == ("e2", "e1")
    assert default.schedule.max_skew_s == pytest.approx(50.0)
    assert default.gate_passed is True

    strict = run_swarm_eval(LATE_EVENT, PipelineConfig(strict=True))
    assert strict.gate_passed is False
    assert strict.failure_reasons == ("late_events=1",)


def test_allowed_lateness_absorbs_late_event_in_strict_mode():
    config = PipelineConfig(strict=True, allowed_lateness_s=60.0)
    report = run_swarm_eval(LATE_EVENT, config)
    assert report.schedule.late_event_ids == ()
    assert report.gate_passed is True


def test_late_event_strict_cli_exit_codes(tmp_path):
    path = _write(tmp_path, "late.jsonl", LATE_EVENT)
    assert main(["--input", path, "--strict"]) == 2
    assert main(["--input", path, "--strict", "--allowed-lateness", "60"]) == 0


def test_strict_mode_fails_on_any_anomaly_not_just_critical():
    # Latency spike is medium severity: passes default gate, fails strict.
    text = trace(row("e1", job="j1", ts=1.0, dur=500.0))
    default = run_swarm_eval(text, PipelineConfig(strict=False))
    assert default.gate_passed is True
    assert [f.rule for f in default.anomalies] == ["latency_spike"]

    strict = run_swarm_eval(text, PipelineConfig(strict=True))
    assert strict.gate_passed is False
    assert strict.failure_reasons == ("anomalies=1",)


# --- anomaly rules through the pipeline ----------------------------------

def test_no_delivery_streak_is_high_severity_and_non_critical():
    report = run_swarm_eval(NO_DELIVERY_STREAK)
    rules = [(f.rule, f.severity, f.miner_id) for f in report.anomalies]
    assert ("no_delivery_streak", "high", "m9") in rules
    assert report.gate_passed is True
    assert report.costs.failed_jobs == 3
    assert report.costs.accepted_jobs == 1


def test_no_delivery_streak_threshold_tunable_via_config():
    report = run_swarm_eval(
        NO_DELIVERY_STREAK, PipelineConfig(no_delivery_streak_threshold=4)
    )
    assert not [f for f in report.anomalies if f.rule == "no_delivery_streak"]


def test_direct_anomaly_and_cost_and_order_calls_agree_with_pipeline():
    load = load_trace_jsonl(NO_DELIVERY_STREAK)
    assert isinstance(load, LoadResult)
    ordered = order_replay_events(load.events)
    assert ordered.ordered_ids == ("e1", "e2", "e3", "e4")

    canonical = sorted(load.events, key=lambda e: (e.timestamp_s, e.event_id))
    findings = detect_anomalies(canonical)
    costs = summarize_costs(canonical)
    report = run_swarm_eval(NO_DELIVERY_STREAK)
    assert findings == report.anomalies
    assert costs == report.costs


# --- cost ledger through the pipeline ------------------------------------

def test_unknown_cost_is_reported_as_unknown_not_zero(tmp_path, capsys):
    report = run_swarm_eval(UNKNOWN_COST)
    assert report.costs.unknown_cost_jobs == 1
    assert report.costs.failed_micros is None
    assert report.costs.paid_micros == 200_000

    payload = _json(render_json_report(report))
    assert payload["costs"]["failed_micros"] is None
    assert payload["costs"]["all_in_cost_per_accepted_usd"] is None
    assert payload["costs"]["known_only_cost_per_accepted_usd"] == pytest.approx(0.2)

    markdown = render_markdown_report(report)
    assert "Failed cost | unknown" in markdown
    assert "$0.00" not in markdown.split("Failed cost")[1].split("\n")[0]


def test_zero_cost_known_is_preserved_as_zero_micros():
    text = trace(row("e1", job="j1", ts=1.0, cost=0.0, known=True))
    report = run_swarm_eval(text)
    assert report.costs.paid_micros == 0
    assert report.costs.known_cost_jobs == 1


# --- comparison and reporting --------------------------------------------

def _metrics(name, *, accepted, total=10, wall=100.0, cost=1.0, unknown=0):
    return RunMetrics(
        name=name,
        total_jobs=total,
        accepted_jobs=accepted,
        wall_clock_s=wall,
        total_cost_usd=cost,
        unknown_cost_jobs=unknown,
    )


def test_comparison_rendered_in_json_and_markdown():
    report = run_swarm_eval(HEALTHY)
    baseline = _metrics("base", accepted=9)
    candidate = _metrics("cand", accepted=9)
    comparison = compare_runs(baseline, candidate)
    assert isinstance(comparison, ComparisonResult)
    assert comparison.verdict in {"promote", "hold", "reject"}

    payload = _json(render_json_report(report, comparison))
    assert payload["comparison"] is not None
    assert payload["gate_passed"] is True

    markdown = render_markdown_report(report, comparison)
    assert "base" in markdown and "cand" in markdown


def test_comparison_regression_verdict_reject():
    comparison = compare_runs(_metrics("base", accepted=9), _metrics("cand", accepted=3))
    assert comparison.verdict == "reject"
    assert "pass_rate_regression" in comparison.regression_flags


def test_comparison_unknown_cost_is_never_fabricated():
    comparison = compare_runs(
        _metrics("base", accepted=9),
        _metrics("cand", accepted=9, unknown=2),
    )
    assert comparison.cost_ratio is None
    assert comparison.verdict == "hold"


def test_json_render_is_canonical_sorted_keys():
    report = run_swarm_eval(HEALTHY)
    text = render_json_report(report)
    assert text == json.dumps(json.loads(text), sort_keys=True) or (
        list(json.loads(text).keys()) == sorted(json.loads(text).keys())
    )


def test_renderers_accept_real_report_without_counts_attribute():
    report = run_swarm_eval(HEALTHY)
    assert not hasattr(report, "counts")
    assert _json(render_json_report(report))["counts"]["total_jobs"] == 3


def test_render_rejects_non_report_objects():
    with pytest.raises(TypeError):
        render_json_report(object())
    with pytest.raises(TypeError):
        render_markdown_report(object())


# --- pipeline input validation -------------------------------------------

def test_run_swarm_eval_rejects_bad_config_type():
    with pytest.raises(TypeError):
        run_swarm_eval(HEALTHY, config={"strict": True})  # type: ignore[arg-type]


def test_run_swarm_eval_rejects_non_string_input():
    with pytest.raises(TypeError):
        run_swarm_eval(None)  # type: ignore[arg-type]


# --- CLI exit codes and I/O ----------------------------------------------

def test_cli_missing_input_returns_io_error(tmp_path, capsys):
    assert main(["--input", str(tmp_path / "missing.jsonl")]) == 1
    assert "cannot read input" in capsys.readouterr().err


def test_cli_invalid_argument_returns_io_error(tmp_path):
    path = _write(tmp_path, "h.jsonl", HEALTHY)
    assert main(["--input", path, "--latency-spike", "0"]) == 1
    assert main(["--input", path, "--streak-threshold", "0"]) == 1
    assert main(["--input", path, "--allowed-lateness", "-1"]) == 1


def test_cli_markdown_output_to_file(tmp_path, capsys):
    path = _write(tmp_path, "h.jsonl", HEALTHY)
    out_path = tmp_path / "report.md"
    assert main(["--input", path, "--format", "markdown", "--output", str(out_path)]) == 0
    assert capsys.readouterr().out == ""
    content = out_path.read_text(encoding="utf-8")
    assert "# Swarm Eval Report" in content
    assert "PASS" in content


def test_cli_unwritable_output_returns_io_error(tmp_path, capsys):
    path = _write(tmp_path, "h.jsonl", HEALTHY)
    bad_out = tmp_path / "no_such_dir" / "report.json"
    assert main(["--input", path, "--output", str(bad_out)]) == 1
    assert "cannot write output" in capsys.readouterr().err


def test_cli_gate_fail_writes_report_and_returns_two(tmp_path):
    path = _write(tmp_path, "stale.jsonl", STALE_LEASE)
    out_path = tmp_path / "report.json"
    assert main(["--input", path, "--output", str(out_path)]) == 2
    payload = _json(out_path.read_text(encoding="utf-8"))
    assert payload["gate_passed"] is False
    assert payload["failure_reasons"] == ["critical_anomalies=1"]


def test_cli_rejects_non_list_argv():
    with pytest.raises(TypeError):
        main("--input x")  # type: ignore[arg-type]
