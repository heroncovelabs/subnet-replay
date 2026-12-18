import math

from subnet_replay.diff import diff_trace_runs
from subnet_replay.report_md import (
    TOP_LATENCY_REGRESSIONS,
    escape_markdown,
    render_replay_report_markdown,
)
from subnet_replay.slo import evaluate_slo_budget


def span(trace_id, span_id, output=None, latency_ms=None):
    record = {"trace_id": trace_id, "span_id": span_id, "output": output}
    if latency_ms is not None:
        record["latency_ms"] = latency_ms
    return record


def slo(statuses_and_latencies, **kwargs):
    records = [{"status_code": s, "latency_ms": ms} for s, ms in statuses_and_latencies]
    return evaluate_slo_budget(records, **kwargs)


def section(markdown, title):
    body = markdown.split(f"## {title}\n", 1)[1]
    return body.split("\n## ", 1)[0]


def test_clean_diff_renders_pass_badges_and_empty_sections():
    report = diff_trace_runs([span("t1", "s1", {"a": 1}, 10)], [span("t1", "s1", {"a": 1}, 10)])
    md = render_replay_report_markdown(report)
    assert md.startswith("# Replay report\n\n**Overall:** ✅ PASS\n**Diff:** ✅ PASS (0 findings)\n")
    assert "**SLO:**" not in md
    assert "## SLO" not in md
    assert "| Matched spans | 1 |" in md
    assert "| latency\\_regression | 0 |" in md
    assert "_No latency regressions._" in section(md, "Top latency regressions")
    assert "_No output mismatches._" in section(md, "Output mismatches")
    assert md.endswith("\n") and not md.endswith("\n\n")


def test_findings_render_fail_badge_and_singular_count():
    report = diff_trace_runs([span("t1", "s1", 1)], [span("t1", "s1", 2)])
    md = render_replay_report_markdown(report)
    assert "**Overall:** ❌ FAIL" in md
    assert "**Diff:** ❌ FAIL (1 finding)" in md


def test_output_mismatch_table_uses_sorted_json_values():
    baseline = [span("t2", "s1", {"b": 1, "a": "x"}), span("t1", "s9", [1, 2])]
    candidate = [span("t2", "s1", {"a": "y", "b": 1}), span("t1", "s9", [1, 3])]
    md = render_replay_report_markdown(diff_trace_runs(baseline, candidate))
    table = section(md, "Output mismatches").strip().splitlines()
    assert table == [
        "| Trace | Span | Baseline | Candidate |",
        "| --- | --- | --- | --- |",
        "| t1 | s9 | \\[1, 2\\] | \\[1, 3\\] |",
        '| t2 | s1 | {"a": "x", "b": 1} | {"a": "y", "b": 1} |',
    ]


def test_schema_drift_is_not_listed_as_output_mismatch():
    report = diff_trace_runs([span("t1", "s1", {"a": 1})], [span("t1", "s1", {"a": "1"})])
    md = render_replay_report_markdown(report)
    assert report["counts"]["schema_drift"] == 1
    assert "_No output mismatches._" in section(md, "Output mismatches")


def test_latency_regressions_sorted_by_severity_then_ids():
    baseline = [span("t1", "a", latency_ms=100), span("t1", "b", latency_ms=100), span("t0", "c", latency_ms=100)]
    candidate = [span("t1", "a", latency_ms=150), span("t1", "b", latency_ms=300), span("t0", "c", latency_ms=150)]
    md = render_replay_report_markdown(diff_trace_runs(baseline, candidate))
    lines = section(md, "Top latency regressions").strip().splitlines()
    assert lines[0] == "Threshold: +25.00%. Showing 3 of 3."
    assert lines[2:] == [
        "| Trace | Span | Baseline (ms) | Candidate (ms) | Regression |",
        "| --- | --- | ---: | ---: | ---: |",
        "| t1 | b | 100 | 300 | +200.00% |",
        "| t0 | c | 100 | 150 | +50.00% |",
        "| t1 | a | 100 | 150 | +50.00% |",
    ]


def test_latency_regressions_are_capped_at_top_n():
    count = TOP_LATENCY_REGRESSIONS + 3
    baseline = [span("t", f"s{i}", latency_ms=100) for i in range(count)]
    candidate = [span("t", f"s{i}", latency_ms=200 + i) for i in range(count)]
    md = render_replay_report_markdown(diff_trace_runs(baseline, candidate))
    body = section(md, "Top latency regressions")
    assert f"Showing {TOP_LATENCY_REGRESSIONS} of {count}." in body
    rows = [line for line in body.splitlines() if line.startswith("| t |")]
    assert len(rows) == TOP_LATENCY_REGRESSIONS
    assert rows[0].startswith(f"| t | s{count - 1} |")


def test_slo_pass_section():
    report = diff_trace_runs([], [])
    md = render_replay_report_markdown(report, slo([(200, 10.0), (200, 20.5)]))
    assert "**Overall:** ✅ PASS" in md
    assert "**SLO:** ✅ PASS (burn rate 0.00, p95 20.5ms / limit 500ms)" in md
    slo_lines = section(md, "SLO")
    assert "| Success rate | 100.00% |" in slo_lines
    assert "| Target success rate | 99.00% |" in slo_lines
    assert "| p95 latency (ms) | 20.5 |" in slo_lines


def test_slo_failure_fails_overall_even_when_diff_is_clean():
    report = diff_trace_runs([], [])
    md = render_replay_report_markdown(report, slo([(200, 900.0), (500, 10.0)]))
    assert "**Overall:** ❌ FAIL" in md
    assert "**Diff:** ✅ PASS (0 findings)" in md
    assert "**SLO:** ❌ FAIL (burn rate 50.00, p95 900ms / limit 500ms)" in md
    slo_lines = section(md, "SLO")
    assert "| Error budget | ❌ FAIL |" in slo_lines
    assert "| Latency | ❌ FAIL |" in slo_lines


def test_slo_infinite_burn_rate():
    report = slo([(500, 1.0)], target_success_rate=1.0)
    assert math.isinf(report["burn_rate"])
    md = render_replay_report_markdown(diff_trace_runs([], []), report)
    assert "| Burn rate | ∞ |" in md


def test_escape_markdown_special_characters_and_newlines():
    assert escape_markdown("a|b") == "a\\|b"
    assert escape_markdown("*x* _y_ `z`") == "\\*x\\* \\_y\\_ \\`z\\`"
    assert escape_markdown("[l](u) <b> #h ~s~ \\") == "\\[l\\](u) \\<b\\> \\#h \\~s\\~ \\\\"
    assert escape_markdown("one\ntwo\r\nthree\rfour") == "one<br>two<br>three<br>four"
    assert escape_markdown("plain-text 1.5") == "plain-text 1.5"
    assert escape_markdown("") == ""


def test_hostile_ids_and_values_cannot_break_tables():
    baseline = [span("t|1", "s*<x>", "line1\nline2", 10)]
    candidate = [span("t|1", "s*<x>", "a|b", 20)]
    md = render_replay_report_markdown(diff_trace_runs(baseline, candidate))
    mismatch_row = section(md, "Output mismatches").strip().splitlines()[-1]
    assert mismatch_row == '| t\\|1 | s\\*\\<x\\> | "line1\\\\nline2" | "a\\|b" |'
    latency_row = section(md, "Top latency regressions").strip().splitlines()[-1]
    assert latency_row == "| t\\|1 | s\\*\\<x\\> | 10 | 20 | +100.00% |"


def test_raw_newline_in_value_is_flattened():
    report = {
        "baseline_span_count": 1,
        "candidate_span_count": 1,
        "matched_span_count": 1,
        "latency_regression_pct": 25.0,
        "counts": {"output_mismatch": 1},
        "findings": [
            {
                "kind": "output_mismatch",
                "trace_id": "t\n1",
                "span_id": "s",
                "detail": {"baseline": {1, 2}, "candidate": None},
            }
        ],
        "ok": False,
    }
    md = render_replay_report_markdown(report)
    assert "| t<br>1 | s | {1, 2} | null |" in md


def test_rendering_is_deterministic_across_input_order():
    baseline = [span("t1", "a", {"k": 1}, 10), span("t2", "b", 2, 10)]
    candidate = [span("t1", "a", {"k": 2}, 50), span("t2", "b", 3, 40)]
    slo_report = slo([(200, 5.0)])
    first = render_replay_report_markdown(diff_trace_runs(baseline, candidate), slo_report)
    second = render_replay_report_markdown(
        diff_trace_runs(list(reversed(baseline)), list(reversed(candidate))), slo_report
    )
    assert first == second
