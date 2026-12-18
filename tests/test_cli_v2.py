import io
import json
import xml.etree.ElementTree as ET

import pytest

from subnet_replay.cli_v2 import (
    DEMO_BASELINE,
    DEMO_CANDIDATE,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    build_parser,
    main,
)


def _span(span_id, output, latency_ms=10.0, status_code=200, trace_id="t1"):
    return {
        "trace_id": trace_id,
        "span_id": span_id,
        "subnet_uid": 76,
        "operation": "quote",
        "status_code": status_code,
        "latency_ms": latency_ms,
        "output": output,
    }


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


def _write_jsonl(path, values):
    path.write_text("".join(json.dumps(v) + "\n" for v in values), encoding="utf-8")
    return str(path)


def _run(capsys, argv):
    code = main(argv)
    out, err = capsys.readouterr()
    return code, out, err


# --- entrypoint / parsing ----------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [["demo"], ["diff", "a", "b"], ["slo", "a"], ["timeline-html", "a"], ["junit", "a", "b"]],
)
def test_parser_exposes_all_subcommands(argv):
    assert build_parser().parse_args(argv).command == argv[0]


def test_missing_subcommand_is_usage_error(capsys):
    code, out, err = _run(capsys, [])
    assert code == EXIT_USAGE
    assert out == ""
    assert "a subcommand is required" in err


def test_unknown_subcommand_is_usage_error(capsys):
    code, _, err = _run(capsys, ["bogus"])
    assert code == EXIT_USAGE
    assert "invalid choice" in err


def test_help_exits_zero(capsys):
    code, out, _ = _run(capsys, ["--help"])
    assert code == EXIT_OK
    assert "timeline-html" in out


def test_bad_option_type_is_usage_error(capsys):
    code, _, err = _run(capsys, ["slo", "x.json", "--target", "nope"])
    assert code == EXIT_USAGE
    assert "invalid float value" in err


# --- demo --------------------------------------------------------------------


def test_demo_text_summary(capsys):
    code, out, err = _run(capsys, ["demo"])
    assert code == EXIT_OK
    assert err == ""
    assert out.startswith("spans: baseline=3 candidate=3 matched=2\n")
    assert "- schema_drift t1/s2" in out
    assert "- missing_span t1/s3" in out
    assert "- extra_span t1/s4" in out


def test_demo_json_is_deterministic(capsys):
    _, first, _ = _run(capsys, ["demo", "--json"])
    _, second, _ = _run(capsys, ["demo", "--json"])
    assert first == second
    report = json.loads(first)
    assert report["ok"] is False
    assert report["counts"] == {
        "extra_span": 1,
        "latency_regression": 1,
        "missing_span": 1,
        "output_mismatch": 0,
        "schema_drift": 1,
    }


def test_demo_output_dir_writes_round_trippable_files(tmp_path, capsys):
    code, demo_out, _ = _run(capsys, ["demo", "--json", "--output-dir", str(tmp_path)])
    assert code == EXIT_OK
    baseline = tmp_path / "baseline.jsonl"
    candidate = tmp_path / "candidate.jsonl"
    assert [json.loads(line) for line in baseline.read_text().splitlines()] == list(DEMO_BASELINE)
    assert [json.loads(line) for line in candidate.read_text().splitlines()] == list(DEMO_CANDIDATE)

    code, diff_out, _ = _run(capsys, ["diff", str(baseline), str(candidate), "--json"])
    assert code == EXIT_ERROR
    assert diff_out == demo_out


def test_demo_output_dir_missing_reports_error(tmp_path, capsys):
    code, out, err = _run(capsys, ["demo", "--output-dir", str(tmp_path / "missing")])
    assert code == EXIT_ERROR
    assert out == ""
    assert "cannot write" in err


# --- diff --------------------------------------------------------------------


def test_diff_identical_runs_pass(tmp_path, capsys):
    spans = [_span("s1", {"v": 1}), _span("s2", [1, 2])]
    base = _write_json(tmp_path / "b.json", spans)
    cand = _write_jsonl(tmp_path / "c.jsonl", spans)
    code, out, err = _run(capsys, ["diff", base, cand])
    assert code == EXIT_OK
    assert err == ""
    assert "no differences found" in out


def test_diff_findings_fail_unless_allowed(tmp_path, capsys):
    base = _write_json(tmp_path / "b.json", [_span("s1", {"v": 1})])
    cand = _write_json(tmp_path / "c.json", [_span("s1", {"v": 2})])
    code, out, _ = _run(capsys, ["diff", base, cand])
    assert code == EXIT_ERROR
    assert "- output_mismatch t1/s1: {'v': 1} -> {'v': 2}" in out
    code, _, _ = _run(capsys, ["diff", base, cand, "--allow-findings"])
    assert code == EXIT_OK


def test_diff_threshold_controls_latency_regression(tmp_path, capsys):
    base = _write_json(tmp_path / "b.json", [_span("s1", None, latency_ms=100.0)])
    cand = _write_json(tmp_path / "c.json", [_span("s1", None, latency_ms=130.0)])
    code, out, _ = _run(capsys, ["diff", base, cand, "--json"])
    assert code == EXIT_ERROR
    assert json.loads(out)["counts"]["latency_regression"] == 1
    code, out, _ = _run(capsys, ["diff", base, cand, "--json", "--threshold-pct", "50"])
    assert code == EXIT_OK
    assert json.loads(out)["latency_regression_pct"] == 50.0


def test_diff_empty_files_pass(tmp_path, capsys):
    base = tmp_path / "b.jsonl"
    cand = tmp_path / "c.jsonl"
    base.write_text("", encoding="utf-8")
    cand.write_text("\n\n", encoding="utf-8")
    code, out, _ = _run(capsys, ["diff", str(base), str(cand), "--json"])
    assert code == EXIT_OK
    assert json.loads(out)["ok"] is True


def test_diff_negative_threshold_is_error(tmp_path, capsys):
    base = _write_json(tmp_path / "b.json", [])
    code, _, err = _run(capsys, ["diff", base, base, "--threshold-pct", "-1"])
    assert code == EXIT_ERROR
    assert "latency_regression_pct" in err


def test_diff_missing_file_is_error(tmp_path, capsys):
    base = _write_json(tmp_path / "b.json", [])
    code, out, err = _run(capsys, ["diff", base, str(tmp_path / "nope.json")])
    assert code == EXIT_ERROR
    assert out == ""
    assert "cannot read" in err


def test_diff_invalid_json_is_error(tmp_path, capsys):
    base = _write_json(tmp_path / "b.json", [])
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"trace_id": "t1"}\n{oops\n', encoding="utf-8")
    code, _, err = _run(capsys, ["diff", base, str(bad)])
    assert code == EXIT_ERROR
    assert "line 2" in err


def test_diff_non_object_record_is_error(tmp_path, capsys):
    base = _write_json(tmp_path / "b.json", [_span("s1", None), 5])
    code, _, err = _run(capsys, ["diff", base, base])
    assert code == EXIT_ERROR
    assert "record 1" in err and "expected a JSON object" in err


def test_diff_duplicate_span_is_error(tmp_path, capsys):
    base = _write_json(tmp_path / "b.json", [_span("s1", None), _span("s1", None)])
    code, _, err = _run(capsys, ["diff", base, base])
    assert code == EXIT_ERROR
    assert "duplicate" in err


def test_diff_reads_stdin(tmp_path, capsys, monkeypatch):
    spans = [_span("s1", {"v": 1})]
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(spans)))
    cand = _write_json(tmp_path / "c.json", spans)
    code, out, _ = _run(capsys, ["diff", "-", cand])
    assert code == EXIT_OK
    assert "no differences found" in out


# --- slo ---------------------------------------------------------------------


def test_slo_pass_text(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [_span(f"s{i}", None, latency_ms=float(i)) for i in range(1, 11)])
    code, out, err = _run(capsys, ["slo", trace])
    assert code == EXIT_OK
    assert err == ""
    assert out.splitlines()[0] == "status: pass"
    assert "p95_ms: 10.0 limit: 500.0" in out


def test_slo_fail_on_errors_json(tmp_path, capsys):
    records = [_span("s1", None), _span("s2", None, status_code=503)]
    trace = _write_jsonl(tmp_path / "t.jsonl", records)
    code, out, _ = _run(capsys, ["slo", trace, "--json"])
    assert code == EXIT_ERROR
    result = json.loads(out)
    assert result["status"] == "fail"
    assert result["failures"] == 1
    assert result["budget_ok"] is False
    assert result["latency_ok"] is True


def test_slo_fail_on_latency_limit(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [_span("s1", None, latency_ms=900.0)])
    code, out, _ = _run(capsys, ["slo", trace, "--json", "--p95-limit-ms", "800"])
    assert code == EXIT_ERROR
    assert json.loads(out)["latency_ok"] is False
    code, _, _ = _run(capsys, ["slo", trace, "--p95-limit-ms", "1000"])
    assert code == EXIT_OK


def test_slo_lenient_target_passes(tmp_path, capsys):
    records = [_span("s1", None), _span("s2", None, status_code=500)]
    trace = _write_json(tmp_path / "t.json", records)
    code, _, _ = _run(capsys, ["slo", trace, "--target", "0.5"])
    assert code == EXIT_OK


def test_slo_empty_trace_is_error(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [])
    code, out, err = _run(capsys, ["slo", trace])
    assert code == EXIT_ERROR
    assert out == ""
    assert "must not be empty" in err


def test_slo_missing_fields_is_error(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [{"latency_ms": 1.0}])
    code, _, err = _run(capsys, ["slo", trace])
    assert code == EXIT_ERROR
    assert "missing fields ['status_code']" in err


def test_slo_invalid_target_is_error(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [_span("s1", None)])
    code, _, err = _run(capsys, ["slo", trace, "--target", "1.5"])
    assert code == EXIT_ERROR
    assert "target_success_rate" in err


def test_slo_negative_latency_is_error(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [_span("s1", None, latency_ms=-1.0)])
    code, _, err = _run(capsys, ["slo", trace])
    assert code == EXIT_ERROR
    assert "non-negative" in err


# --- timeline-html -----------------------------------------------------------


def test_timeline_html_to_stdout_is_deterministic(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [_span("s1", None), _span("s2", None, status_code=503)])
    code, first, err = _run(capsys, ["timeline-html", trace, "--title", "<Run & 1>"])
    assert code == EXIT_OK
    assert err == ""
    assert first.startswith("<!DOCTYPE html>")
    assert "<title>&lt;Run &amp; 1&gt;</title>" in first
    assert 'class="bar error"' in first
    _, second, _ = _run(capsys, ["timeline-html", trace, "--title", "<Run & 1>"])
    assert first == second


def test_timeline_html_to_file(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [_span("s1", None)])
    target = tmp_path / "out.html"
    code, out, _ = _run(capsys, ["timeline-html", trace, "-o", str(target)])
    assert code == EXIT_OK
    assert out == ""
    text = target.read_text(encoding="utf-8")
    assert "<h1>Subnet Replay Timeline</h1>" in text
    assert text.endswith("</html>\n")


def test_timeline_html_empty_trace(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [])
    code, out, _ = _run(capsys, ["timeline-html", trace])
    assert code == EXIT_OK
    assert "No records." in out


def test_timeline_html_missing_latency_is_error(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [{"operation": "quote"}])
    code, out, err = _run(capsys, ["timeline-html", trace])
    assert code == EXIT_ERROR
    assert out == ""
    assert "latency_ms" in err


def test_timeline_html_unwritable_output_is_error(tmp_path, capsys):
    trace = _write_json(tmp_path / "t.json", [_span("s1", None)])
    code, _, err = _run(capsys, ["timeline-html", trace, "-o", str(tmp_path / "no" / "out.html")])
    assert code == EXIT_ERROR
    assert "cannot write" in err


# --- junit -------------------------------------------------------------------


def test_junit_with_findings_still_exits_zero(tmp_path, capsys):
    base = _write_json(tmp_path / "b.json", list(DEMO_BASELINE))
    cand = _write_json(tmp_path / "c.json", list(DEMO_CANDIDATE))
    code, out, err = _run(capsys, ["junit", base, cand, "--suite-name", "ci"])
    assert code == EXIT_OK
    assert err == ""
    root = ET.fromstring(out.split("\n", 1)[1])
    assert root.get("name") == "ci"
    assert root.get("failures") == "4"
    kinds = [f.get("type") for f in root.iter("failure")]
    assert kinds == ["latency_regression", "schema_drift", "missing_span", "extra_span"]


def test_junit_clean_diff_has_single_passing_case(tmp_path, capsys):
    spans = [_span("s1", {"v": 1})]
    base = _write_json(tmp_path / "b.json", spans)
    target = tmp_path / "junit.xml"
    code, out, _ = _run(capsys, ["junit", base, base, "-o", str(target)])
    assert code == EXIT_OK
    assert out == ""
    root = ET.fromstring(target.read_text(encoding="utf-8").split("\n", 1)[1])
    assert root.get("tests") == "1" and root.get("failures") == "0"
    assert [case.get("name") for case in root.iter("testcase")] == ["replay diff"]


def test_junit_threshold_is_recorded_as_property(tmp_path, capsys):
    base = _write_json(tmp_path / "b.json", [])
    code, out, _ = _run(capsys, ["junit", base, base, "--threshold-pct", "10"])
    assert code == EXIT_OK
    assert '<property name="latency_regression_pct" value="10.0" />' in out


def test_junit_invalid_input_is_error(tmp_path, capsys):
    base = _write_json(tmp_path / "b.json", [{"trace_id": "t1"}])
    code, out, err = _run(capsys, ["junit", base, base])
    assert code == EXIT_ERROR
    assert out == ""
    assert "span_id" in err


@pytest.mark.parametrize("command", ["diff", "junit"])
def test_diff_commands_report_bad_records_on_stderr(tmp_path, capsys, command):
    path = _write_json(tmp_path / "b.json", [{"trace_id": "t1", "span_id": ""}])
    code, out, err = _run(capsys, [command, path, path])
    assert code == EXIT_ERROR
    assert out == ""
    assert err.startswith("subnet-replay-v2: error:")
