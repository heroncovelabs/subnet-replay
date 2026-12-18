import json

import pytest

from subnet_replay.compare_csv import (
    COLUMNS,
    export_comparison_csv,
    import_comparison_csv,
)
from subnet_replay.diff import diff_trace_runs


def _report(findings):
    return {"findings": findings}


def test_header_always_present_and_ordered():
    out = export_comparison_csv(_report([]))
    assert out == "kind,trace_id,span_id,detail\n"
    assert COLUMNS == ("kind", "trace_id", "span_id", "detail")


def test_export_row_and_detail_is_canonical_json():
    f = {"kind": "output_mismatch", "trace_id": "t1", "span_id": "s1", "detail": {"b": 2, "a": 1}}
    out = export_comparison_csv(_report([f]))
    lines = out.splitlines()
    assert lines[1] == 'output_mismatch,t1,s1,"{""a"":1,""b"":2}"'


def test_export_is_deterministic():
    f = {"kind": "missing_span", "trace_id": "t", "span_id": "s", "detail": {}}
    assert export_comparison_csv(_report([f])) == export_comparison_csv(_report([dict(f)]))


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@"])
def test_formula_prefixes_are_escaped(prefix):
    f = {"kind": "missing_span", "trace_id": prefix + "cmd", "span_id": "s", "detail": {}}
    out = export_comparison_csv(_report([f]))
    assert out.splitlines()[1].startswith("missing_span,'" + prefix + "cmd,")
    rows = import_comparison_csv(out)
    assert rows[0]["trace_id"] == prefix + "cmd"


def test_non_formula_values_not_escaped():
    f = {"kind": "extra_span", "trace_id": "abc", "span_id": "x'=y", "detail": {}}
    out = export_comparison_csv(_report([f]))
    assert out.splitlines()[1].startswith("extra_span,abc,x'=y,")
    assert import_comparison_csv(out)[0]["span_id"] == "x'=y"


def test_leading_apostrophe_round_trips():
    for value in ("'plain", "'=x", "''=x", "'"):
        f = {"kind": "extra_span", "trace_id": value, "span_id": "s", "detail": {}}
        rows = import_comparison_csv(export_comparison_csv(_report([f])))
        assert rows[0]["trace_id"] == value


def test_cell_with_comma_and_quote_round_trips():
    f = {"kind": "output_mismatch", "trace_id": 'a,"b"', "span_id": "s\nnl", "detail": {"k": "v"}}
    rows = import_comparison_csv(export_comparison_csv(_report([f])))
    assert rows == [
        {"kind": "output_mismatch", "trace_id": 'a,"b"', "span_id": "s\nnl", "detail": '{"k":"v"}'}
    ]


def test_import_empty_text_returns_empty_list():
    assert import_comparison_csv("") == []
    assert import_comparison_csv("   \n") == []


def test_import_header_only_returns_empty_list():
    assert import_comparison_csv("kind,trace_id,span_id,detail\n") == []


def test_import_rejects_wrong_header():
    with pytest.raises(ValueError):
        import_comparison_csv("a,b,c\n1,2,3\n")


def test_import_rejects_short_row():
    with pytest.raises(ValueError):
        import_comparison_csv("kind,trace_id,span_id,detail\nx,y\n")


def test_import_skips_blank_lines():
    text = "kind,trace_id,span_id,detail\n\nextra_span,t,s,{}\n"
    assert import_comparison_csv(text) == [
        {"kind": "extra_span", "trace_id": "t", "span_id": "s", "detail": "{}"}
    ]


def test_import_rejects_non_string():
    with pytest.raises(TypeError):
        import_comparison_csv(None)


def test_export_rejects_bad_report():
    with pytest.raises(TypeError):
        export_comparison_csv([])
    with pytest.raises(ValueError):
        export_comparison_csv({})
    with pytest.raises(TypeError):
        export_comparison_csv(_report(["not a mapping"]))


def test_export_preserves_finding_order():
    findings = [
        {"kind": "extra_span", "trace_id": "a", "span_id": "1", "detail": {}},
        {"kind": "missing_span", "trace_id": "b", "span_id": "2", "detail": {}},
    ]
    rows = import_comparison_csv(export_comparison_csv(_report(findings)))
    assert [r["trace_id"] for r in rows] == ["a", "b"]


def test_end_to_end_with_diff_report():
    base = [
        {"trace_id": "t1", "span_id": "s1", "output": {"x": 1}, "latency_ms": 10.0},
        {"trace_id": "t1", "span_id": "s2", "output": "ok", "latency_ms": 5.0},
    ]
    cand = [
        {"trace_id": "t1", "span_id": "s1", "output": {"x": 2}, "latency_ms": 30.0},
        {"trace_id": "t9", "span_id": "s3", "output": None},
    ]
    report = diff_trace_runs(base, cand)
    rows = import_comparison_csv(export_comparison_csv(report))
    assert len(rows) == len(report["findings"])
    kinds = [r["kind"] for r in rows]
    assert "output_mismatch" in kinds and "latency_regression" in kinds
    assert "missing_span" in kinds and "extra_span" in kinds
    for row, finding in zip(rows, report["findings"]):
        assert json.loads(row["detail"]) == json.loads(json.dumps(finding["detail"]))
