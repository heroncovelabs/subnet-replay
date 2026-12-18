import re

import pytest

from subnet_replay.diff import diff_trace_runs
from subnet_replay.replay_diff_html import render_diff_html


def span(trace_id, span_id, output=None, latency_ms=None):
    record = {"trace_id": trace_id, "span_id": span_id}
    if output is not None:
        record["output"] = output
    if latency_ms is not None:
        record["latency_ms"] = latency_ms
    return record


def finding_rows(page, kind):
    table = re.search(rf'<table class="findings" data-kind="{kind}">.*?</table>', page, re.S)
    assert table, f"no table for {kind}"
    return re.findall(r"<tr><td.*?</tr>", table.group(0))


def cells(row):
    return re.findall(r"<td[^>]*>(.*?)</td>", row)


@pytest.fixture
def mixed_report():
    baseline = [
        span("t1", "a", {"v": 1}, 10),
        span("t1", "b", {"v": 1}, 10),
        span("t1", "c", {"v": 1}, 100),
        span("t2", "gone"),
    ]
    candidate = [
        span("t1", "a", {"v": 2}, 10),
        span("t1", "b", {"v": "1", "extra": True}, 10),
        span("t1", "c", {"v": 1}, 150),
        span("t3", "new"),
    ]
    return diff_trace_runs(baseline, candidate)


def test_renders_complete_self_contained_document(mixed_report):
    page = render_diff_html(mixed_report)
    assert page.startswith('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n')
    assert page.endswith("</body>\n</html>\n")
    assert "<title>Replay Diff Report</title>" in page
    assert "<h1>Replay Diff Report</h1>" in page
    assert "<style>" in page
    assert "<script" not in page
    assert "<link" not in page
    assert "src=" not in page
    assert "http://" not in page and "https://" not in page


def test_output_is_deterministic(mixed_report):
    assert render_diff_html(mixed_report) == render_diff_html(dict(mixed_report))


def test_summary_shows_counts_and_fail_status(mixed_report):
    page = render_diff_html(mixed_report)
    assert '<span class="status fail">FAIL</span> 5 findings' in page
    assert '<tr><td>Baseline spans</td><td class="num">4</td></tr>' in page
    assert '<tr><td>Candidate spans</td><td class="num">4</td></tr>' in page
    assert '<tr><td>Matched spans</td><td class="num">3</td></tr>' in page
    for kind in ("extra_span", "latency_regression", "missing_span", "output_mismatch", "schema_drift"):
        assert f'<tr><td>{kind}</td><td class="num">1</td></tr>' in page


def test_sections_are_sorted_by_kind(mixed_report):
    page = render_diff_html(mixed_report)
    headings = re.findall(r'<h2 id="([^"]+)">', page)
    assert headings == ["extra_span", "latency_regression", "missing_span", "output_mismatch", "schema_drift"]


def test_side_by_side_table_has_baseline_and_candidate_columns(mixed_report):
    page = render_diff_html(mixed_report)
    assert page.count("<th>Baseline</th><th>Candidate</th>") == 5


def test_missing_and_extra_spans(mixed_report):
    page = render_diff_html(mixed_report)
    (missing,) = finding_rows(page, "missing_span")
    assert cells(missing) == ["t2", "gone", "<code>present</code>", "<code>missing</code>", ""]
    (extra,) = finding_rows(page, "extra_span")
    assert cells(extra) == ["t3", "new", "<code>missing</code>", "<code>present</code>", ""]


def test_output_mismatch_shows_json_values(mixed_report):
    (row,) = finding_rows(render_diff_html(mixed_report), "output_mismatch")
    assert cells(row) == ["t1", "a", "<code>{&quot;v&quot;: 1}</code>", "<code>{&quot;v&quot;: 2}</code>", ""]


def test_schema_drift_lists_removed_added_and_changed_paths(mixed_report):
    (row,) = finding_rows(render_diff_html(mixed_report), "schema_drift")
    assert cells(row) == [
        "t1",
        "b",
        "<code>$.v: number</code>",
        "<code>added $.extra</code><br><code>$.v: string</code>",
        "",
    ]


def test_schema_drift_removed_path():
    report = diff_trace_runs([span("t", "s", {"a": 1, "b": 2})], [span("t", "s", {"a": 1})])
    (row,) = finding_rows(render_diff_html(report), "schema_drift")
    assert cells(row)[2:4] == ["<code>removed $.b</code>", ""]


def test_latency_regression_shows_ms_and_change(mixed_report):
    (row,) = finding_rows(render_diff_html(mixed_report), "latency_regression")
    assert cells(row) == ["t1", "c", "<code>100.00 ms</code>", "<code>150.00 ms</code>", "<code>+50.00%</code>"]


def test_clean_report_renders_pass_and_placeholder():
    report = diff_trace_runs([span("t", "s", {"v": 1}, 5)], [span("t", "s", {"v": 1}, 5)])
    page = render_diff_html(report)
    assert '<span class="status pass">PASS</span> 0 findings' in page
    assert '<p class="empty">No differences found.</p>' in page
    assert 'class="findings"' not in page


def test_single_finding_is_singular():
    report = diff_trace_runs([span("t", "s")], [])
    assert "FAIL</span> 1 finding</p>" in render_diff_html(report)


def test_custom_title_is_escaped():
    page = render_diff_html(diff_trace_runs([], []), title='<script>alert("x")</script> & co')
    escaped = "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; co"
    assert f"<title>{escaped}</title>" in page
    assert f"<h1>{escaped}</h1>" in page
    assert "<script" not in page


def test_user_controlled_values_are_escaped():
    hostile = '<img src=x onerror="alert(1)">'
    report = diff_trace_runs(
        [span(hostile, "s&1", {"html": "<b>bold</b>"})],
        [span(hostile, "s&1", {"html": "</td><script>"})],
    )
    page = render_diff_html(report)
    assert "<img" not in page
    assert "<script" not in page
    assert "<b>" not in page
    (row,) = finding_rows(page, "output_mismatch")
    values = cells(row)
    assert values[0] == "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;"
    assert values[1] == "s&amp;1"
    assert values[3] == "<code>{&quot;html&quot;: &quot;&lt;/td&gt;&lt;script&gt;&quot;}</code>"


def test_unknown_kind_is_escaped_and_shows_detail_as_json():
    report = {
        "findings": [{"kind": 'odd"<kind>', "trace_id": "t", "span_id": "s", "detail": {"z": 1, "a": [2]}}],
    }
    page = render_diff_html(report)
    assert '<h2 id="odd&quot;&lt;kind&gt;">odd&quot;&lt;kind&gt; (1)</h2>' in page
    row = re.findall(r"<tr><td>t</td>.*?</tr>", page)[0]
    assert cells(row) == ["t", "s", "", "", "<code>{&quot;a&quot;: [2], &quot;z&quot;: 1}</code>"]


def test_minimal_report_renders_without_optional_fields():
    page = render_diff_html({"findings": [{"kind": "missing_span"}]})
    assert '<tr><td>Baseline spans</td><td class="num"></td></tr>' in page
    (row,) = finding_rows(page, "missing_span")
    assert cells(row)[:2] == ["", ""]


def test_non_json_output_values_fall_back_to_repr():
    report = {
        "findings": [
            {"kind": "output_mismatch", "trace_id": "t", "span_id": "s", "detail": {"baseline": {1, 2}, "candidate": None}}
        ]
    }
    (row,) = finding_rows(render_diff_html(report), "output_mismatch")
    assert cells(row)[2:4] == ["<code>{1, 2}</code>", "<code>null</code>"]


def test_findings_keep_report_order_within_kind():
    report = diff_trace_runs([span("t", "b"), span("t", "a"), span("s", "z")], [])
    rows = finding_rows(render_diff_html(report), "missing_span")
    assert [cells(row)[:2] for row in rows] == [["s", "z"], ["t", "a"], ["t", "b"]]


def test_accepts_tuple_findings():
    report = diff_trace_runs([span("t", "s")], [])
    as_tuple = {**report, "findings": tuple(report["findings"])}
    assert render_diff_html(as_tuple) == render_diff_html(report)


@pytest.mark.parametrize("title", [None, 1, b"bytes"])
def test_rejects_non_string_title(title):
    with pytest.raises(TypeError, match="title"):
        render_diff_html(diff_trace_runs([], []), title=title)


@pytest.mark.parametrize("report", [None, [], "report"])
def test_rejects_non_mapping_report(report):
    with pytest.raises(TypeError, match="diff_report"):
        render_diff_html(report)


@pytest.mark.parametrize("report", [{}, {"findings": None}, {"findings": "x"}])
def test_rejects_missing_findings_list(report):
    with pytest.raises(ValueError, match="findings"):
        render_diff_html(report)


def test_rejects_non_mapping_finding():
    with pytest.raises(TypeError, match="finding 1"):
        render_diff_html({"findings": [{"kind": "missing_span"}, "bad"]})


def test_title_is_keyword_only():
    with pytest.raises(TypeError):
        render_diff_html(diff_trace_runs([], []), "positional title")
