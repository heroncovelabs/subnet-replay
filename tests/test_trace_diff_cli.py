import json

import pytest

from subnet_replay.diff import diff_trace_runs
from subnet_replay.trace_diff_cli import (
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REGRESSION,
    main,
    regression_findings,
    render_markdown,
    render_table,
)

BASELINE = [
    {"trace_id": "t1", "span_id": "a", "output": {"score": 1}, "latency_ms": 100},
    {"trace_id": "t1", "span_id": "b", "output": "ok", "latency_ms": 50},
    {"trace_id": "t2", "span_id": "c", "output": [1, 2], "latency_ms": 10},
]
CANDIDATE = [
    {"trace_id": "t1", "span_id": "a", "output": {"score": 1}, "latency_ms": 200},
    {"trace_id": "t1", "span_id": "b", "output": "a|b", "latency_ms": 50},
    {"trace_id": "t3", "span_id": "d", "output": None, "latency_ms": 5},
]


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return str(path)


@pytest.fixture
def files(tmp_path):
    return write_jsonl(tmp_path / "base.jsonl", BASELINE), write_jsonl(tmp_path / "cand.jsonl", CANDIDATE)


def test_identical_traces_pass(tmp_path, capsys):
    path = write_jsonl(tmp_path / "base.jsonl", BASELINE)
    assert main([path, path]) == EXIT_OK
    assert capsys.readouterr().out == "spans: baseline=3 candidate=3 matched=3\nno differences found\nresult: PASS\n"


def test_regressions_render_table_and_fail(files, capsys):
    assert main(list(files)) == EXIT_REGRESSION
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.splitlines() == [
        "spans: baseline=3 candidate=3 matched=2",
        "KIND                TRACE  SPAN  DETAIL",
        "------------------  -----  ----  -------------------------",
        "latency_regression  t1     a     100ms -> 200ms (+100.00%)",
        "output_mismatch     t1     b     'ok' -> 'a|b'",
        "missing_span        t2     c",
        "extra_span          t3     d",
        "result: FAIL (4 regressions)",
    ]


def test_output_is_deterministic(files, capsys):
    main(list(files))
    first = capsys.readouterr().out
    main(list(files))
    assert capsys.readouterr().out == first


def test_allowed_kinds_do_not_fail(files, capsys):
    argv = [*files, "--allow", "latency_regression", "--allow", "output_mismatch",
            "--allow", "missing_span", "--allow", "extra_span"]
    assert main(argv) == EXIT_OK
    assert capsys.readouterr().out.splitlines()[-1] == "result: PASS (4 allowed findings)"


def test_partial_allow_still_fails(files, capsys):
    assert main([*files, "--allow", "extra_span"]) == EXIT_REGRESSION
    assert capsys.readouterr().out.splitlines()[-1] == "result: FAIL (3 regressions)"


def test_threshold_controls_latency_regression(files, capsys):
    assert main([*files, "--threshold-pct", "150", "--allow", "output_mismatch",
                 "--allow", "missing_span", "--allow", "extra_span"]) == EXIT_OK
    assert "latency_regression" not in capsys.readouterr().out


def test_threshold_boundary_is_inclusive(tmp_path):
    base = write_jsonl(tmp_path / "b.jsonl", [{"trace_id": "t", "span_id": "s", "latency_ms": 100}])
    cand = write_jsonl(tmp_path / "c.jsonl", [{"trace_id": "t", "span_id": "s", "latency_ms": 125}])
    assert main([base, cand]) == EXIT_OK
    assert main([base, cand, "--threshold-pct", "24.9"]) == EXIT_REGRESSION


def test_markdown_written_to_file(files, tmp_path, capsys):
    target = tmp_path / "summary.md"
    assert main([*files, "--markdown", str(target), "--allow", "extra_span"]) == EXIT_REGRESSION
    assert capsys.readouterr().out.startswith("spans: baseline=3")
    markdown = target.read_text(encoding="utf-8")
    assert markdown.startswith("## :x: Trace diff: FAIL (3 regressions)\n")
    assert "(latency threshold 25%)" in markdown
    assert "| count | 3 | 3 | 2 |" in markdown
    assert "| `extra_span` | 1 | allowed |" in markdown
    assert "| `missing_span` | 1 | fails |" in markdown
    assert "| output_mismatch | t1 | b | 'ok' -> 'a\\|b' |" in markdown
    assert markdown.endswith("| extra_span | t3 | d |   |\n")


def test_markdown_to_stdout_replaces_table(files, capsys):
    assert main([*files, "--markdown", "-"]) == EXIT_REGRESSION
    out = capsys.readouterr().out
    assert out.startswith("## :x: Trace diff: FAIL (4 regressions)")
    assert "KIND " not in out


def test_markdown_clean_run():
    report = diff_trace_runs(BASELINE, BASELINE)
    markdown = render_markdown(report, baseline_name="main.jsonl", candidate_name="pr.jsonl")
    assert markdown.startswith("## :white_check_mark: Trace diff: PASS\n")
    assert "Baseline main.jsonl vs candidate pr.jsonl (latency threshold 25%)." in markdown
    assert markdown.endswith("No differences found.\n")


def test_markdown_collapses_newlines_in_cells():
    report = diff_trace_runs(
        [{"trace_id": "t", "span_id": "s", "output": "x"}],
        [{"trace_id": "t", "span_id": "s", "output": "line1\nline2"}],
    )
    row = render_markdown(report).splitlines()[-1]
    assert row == "| output_mismatch | t | s | 'x' -> 'line1\\nline2' |"


def test_schema_drift_detail_in_table():
    report = diff_trace_runs(
        [{"trace_id": "t", "span_id": "s", "output": {"a": 1}}],
        [{"trace_id": "t", "span_id": "s", "output": {"a": "1"}}],
    )
    assert "schema_drift  t      s     changed $.a number -> string" in render_table(report)


def test_regression_findings_filters_allowed_kinds():
    report = diff_trace_runs(BASELINE, CANDIDATE)
    assert len(regression_findings(report)) == 4
    kinds = [f["kind"] for f in regression_findings(report, {"missing_span", "extra_span"})]
    assert kinds == ["latency_regression", "output_mismatch"]


def test_json_array_input_supported(tmp_path, capsys):
    path = tmp_path / "base.json"
    path.write_text(json.dumps(BASELINE), encoding="utf-8")
    assert main([str(path), str(path)]) == EXIT_OK


def test_empty_files_pass(tmp_path, capsys):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert main([str(empty), str(empty)]) == EXIT_OK
    assert "spans: baseline=0 candidate=0 matched=0" in capsys.readouterr().out


def test_missing_file_is_invalid(tmp_path, capsys):
    path = write_jsonl(tmp_path / "base.jsonl", BASELINE)
    assert main([path, str(tmp_path / "nope.jsonl")]) == EXIT_INVALID
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cannot read" in captured.err


def test_malformed_json_is_invalid(tmp_path, capsys):
    path = write_jsonl(tmp_path / "base.jsonl", BASELINE)
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    assert main([path, str(bad)]) == EXIT_INVALID
    assert "invalid JSON" in capsys.readouterr().err


def test_non_object_record_is_invalid(tmp_path, capsys):
    path = write_jsonl(tmp_path / "base.jsonl", BASELINE)
    bad = tmp_path / "bad.jsonl"
    bad.write_text("[1, 2]\n", encoding="utf-8")
    assert main([path, str(bad)]) == EXIT_INVALID
    assert "expected a JSON object" in capsys.readouterr().err


def test_duplicate_span_is_invalid(tmp_path, capsys):
    path = write_jsonl(tmp_path / "base.jsonl", BASELINE)
    dup = write_jsonl(tmp_path / "dup.jsonl", [BASELINE[0], BASELINE[0]])
    assert main([path, dup]) == EXIT_INVALID
    assert "duplicate" in capsys.readouterr().err


def test_negative_threshold_is_invalid(files, capsys):
    assert main([*files, "--threshold-pct", "-1"]) == EXIT_INVALID
    assert "latency_regression_pct" in capsys.readouterr().err


def test_unwritable_markdown_path_is_invalid(files, tmp_path, capsys):
    assert main([*files, "--markdown", str(tmp_path / "missing" / "out.md")]) == EXIT_INVALID
    assert "cannot write" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["only-one.jsonl"], ["a", "b", "--allow", "bogus"]])
def test_usage_errors_return_invalid(argv, capsys):
    assert main(argv) == EXIT_INVALID
    assert "usage:" in capsys.readouterr().err


def test_help_exits_zero(capsys):
    assert main(["--help"]) == EXIT_OK
    assert "--markdown" in capsys.readouterr().out
