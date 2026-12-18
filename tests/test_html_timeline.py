import math
import re
from decimal import Decimal

import pytest

from subnet_replay.html_timeline import render_trace_timeline_html
from subnet_replay.jsonl_io import load_trace_jsonl
from subnet_replay.trace import TraceRecord


def rec(operation, latency_ms, start_ms=None, **extra):
    record = {"operation": operation, "latency_ms": latency_ms, **extra}
    if start_ms is not None:
        record["start_ms"] = start_ms
    return record


def table_rows(page, table_class):
    table = re.search(rf'<table class="{table_class}">.*?</table>', page, re.S).group(0)
    return re.findall(r"<tr><td.*?</tr>", table)


def body_rows(page):
    return table_rows(page, "waterfall")


def operation_cells(page):
    return [re.findall(r"<td[^>]*>(.*?)</td>", row) for row in table_rows(page, "operations")]


def bar_styles(page):
    return [(float(left), float(width)) for left, width in re.findall(r"left:([\d.]+)%;width:([\d.]+)%", page)]


def test_renders_complete_self_contained_document():
    page = render_trace_timeline_html([rec("quote", 10.0, subnet_uid=76, status_code=200)])
    assert page.startswith('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n')
    assert page.endswith("</body>\n</html>\n")
    assert "<title>Subnet Replay Timeline</title>" in page
    assert "<h1>Subnet Replay Timeline</h1>" in page
    assert '<p class="summary">1 record, total span 10.00 ms</p>' in page
    assert "<script" not in page
    assert "<link" not in page
    assert "src=" not in page
    assert "http://" not in page and "https://" not in page
    assert "<style>" in page


def test_row_shows_label_columns_and_timing():
    page = render_trace_timeline_html([rec("quote", 12.5, subnet_uid=76, status_code=200)])
    (row,) = body_rows(page)
    assert "<td>76</td><td>quote</td><td>200</td>" in row
    assert '<td class="num">0.00</td><td class="num">12.50</td>' in row
    assert 'class="bar"' in row
    assert bar_styles(page) == [(0.0, 100.0)]


def test_explicit_start_offsets_are_relative_to_earliest_start():
    records = [rec("a", 10, start_ms=1000), rec("b", 20, start_ms=1010), rec("c", 50, start_ms=1050)]
    page = render_trace_timeline_html(records)
    assert bar_styles(page) == [(0.0, 10.0), (10.0, 20.0), (50.0, 50.0)]
    offsets = [re.findall(r'<td class="num">([\d.]+)</td>', row)[1] for row in body_rows(page)]
    assert offsets == ["0.00", "10.00", "50.00"]
    assert "3 records, total span 100.00 ms" in page


def test_missing_start_chains_after_previous_record():
    page = render_trace_timeline_html([rec("a", 25), rec("b", 25), rec("c", 50)])
    assert bar_styles(page) == [(0.0, 25.0), (25.0, 25.0), (50.0, 50.0)]


def test_missing_start_chains_after_explicit_start():
    page = render_trace_timeline_html([rec("a", 10, start_ms=40), rec("b", 50)])
    assert bar_styles(page) == [(0.0, 16.6667), (16.6667, 83.3333)]


def test_overlapping_and_out_of_order_records_keep_input_order():
    records = [rec("late", 10, start_ms=50), rec("early", 40, start_ms=0)]
    page = render_trace_timeline_html(records)
    assert bar_styles(page) == [(83.3333, 16.6667), (0.0, 66.6667)]
    rows = body_rows(page)
    assert "late" in rows[0] and "early" in rows[1]


def test_negative_start_is_allowed():
    page = render_trace_timeline_html([rec("a", 5, start_ms=-5), rec("b", 5, start_ms=0)])
    assert bar_styles(page) == [(0.0, 50.0), (50.0, 50.0)]


def test_zero_total_span_renders_zero_width_bars():
    page = render_trace_timeline_html([rec("a", 0), rec("b", 0.0)])
    assert bar_styles(page) == [(0.0, 0.0), (0.0, 0.0)]
    assert "2 records, total span 0.00 ms" in page


def test_empty_records_render_placeholder():
    page = render_trace_timeline_html([])
    assert '<p class="empty">No records.</p>' in page
    assert "<table" not in page
    assert "Per-operation summary" not in page
    assert page.endswith("</body>\n</html>\n")


def test_accepts_generator_and_trace_record_dataclass():
    records = (r for r in [TraceRecord(76, "quote", "d1", 200, 30.0, 0.01), TraceRecord(12, "score", "d2", 503, 10.0, 0.0)])
    page = render_trace_timeline_html(records)
    rows = body_rows(page)
    assert len(rows) == 2
    assert "<td>76</td><td>quote</td><td>200</td>" in rows[0]
    assert "<code>cost_usd=0.01</code> <code>request_digest=d1</code>" in rows[0]
    assert 'class="bar error"' in rows[1]
    assert bar_styles(page) == [(0.0, 75.0), (75.0, 25.0)]


@pytest.mark.parametrize("status, error", [(199, False), (399, False), (400, True), (500, True), ("500", False), (True, False)])
def test_error_class_depends_on_integer_status(status, error):
    page = render_trace_timeline_html([rec("a", 1, status_code=status)])
    assert ('class="bar error"' in page) is error


def test_missing_label_fields_render_empty_cells():
    (row,) = body_rows(render_trace_timeline_html([{"latency_ms": 1}]))
    assert "<td></td><td></td><td></td>" in row
    assert row.endswith("<td></td></tr>")


def test_none_values_render_empty():
    (row,) = body_rows(render_trace_timeline_html([rec("a", 1, start_ms=None, subnet_uid=None, note=None)]))
    assert "<td></td><td>a</td>" in row
    assert "<code>note=</code>" in row
    (row,) = body_rows(render_trace_timeline_html([rec(None, 1)]))
    assert 'title=" +0.00 ms, 1.00 ms"' in row


def test_extra_fields_sorted_and_timing_and_labels_excluded():
    record = rec("op", 1, start_ms=0, zeta="z", alpha="a", subnet_uid=3, status_code=200)
    (row,) = body_rows(render_trace_timeline_html([record]))
    fields_cell = row.rsplit("<td>", 1)[1]
    assert fields_cell == "<code>alpha=a</code> <code>zeta=z</code></td></tr>"


def test_all_fields_and_title_are_html_escaped():
    evil = "<script>alert('x')</script>&\""
    record = {
        "operation": evil,
        "subnet_uid": evil,
        "status_code": evil,
        "latency_ms": 1,
        evil: evil,
    }
    page = render_trace_timeline_html([record], title=evil)
    assert "<script" not in page
    assert "'x'" not in page
    escaped = "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;&amp;&quot;"
    assert f"<title>{escaped}</title>" in page
    assert f"<h1>{escaped}</h1>" in page
    assert f"<td>{escaped}</td><td>{escaped}</td><td>{escaped}</td>" in page
    assert f"<code>{escaped}={escaped}</code>" in page
    assert f'title="{escaped} +0.00 ms, 1.00 ms"' in page


def test_custom_title():
    page = render_trace_timeline_html([], title="Run 42")
    assert "<title>Run 42</title>" in page and "<h1>Run 42</h1>" in page


def test_output_is_deterministic():
    records = [rec("a", 3.25, start_ms=1, b=2, a=1), rec("b", 7.5, extra={"k": [1, 2]})]
    assert render_trace_timeline_html(records) == render_trace_timeline_html(list(records))


def test_title_must_be_string():
    with pytest.raises(TypeError, match="title"):
        render_trace_timeline_html([], title=None)


def test_unsupported_record_type_raises():
    with pytest.raises(TypeError, match="record 1: unsupported record type: list"):
        render_trace_timeline_html([rec("a", 1), [1, 2]])


def test_missing_latency_raises():
    with pytest.raises(ValueError, match="record 0: missing 'latency_ms'"):
        render_trace_timeline_html([{"operation": "a"}])


@pytest.mark.parametrize("latency", ["10", None, True, math.nan, math.inf])
def test_invalid_latency_raises(latency):
    with pytest.raises(ValueError, match="latency_ms"):
        render_trace_timeline_html([rec("a", latency)])


def test_negative_latency_raises():
    with pytest.raises(ValueError, match="non-negative"):
        render_trace_timeline_html([rec("a", -1)])


@pytest.mark.parametrize("start", ["0", False, -math.inf, math.nan])
def test_invalid_start_raises(start):
    with pytest.raises(ValueError, match="start_ms"):
        render_trace_timeline_html([{"operation": "a", "latency_ms": 1, "start_ms": start}])


def test_operations_table_aggregates_calls_errors_latency_and_cost():
    records = [
        rec("quote", 10, subnet_uid=76, status_code=200, cost_usd=0.1),
        rec("fill", 30, subnet_uid=76, status_code=503, cost_usd="0.25"),
        rec("quote", 20, subnet_uid=1, status_code=429, cost_usd=0.2),
        rec("quote", 0, subnet_uid=1, status_code=200),
    ]
    page = render_trace_timeline_html(records)
    assert "<h2>Per-operation summary</h2>" in page
    assert operation_cells(page) == [
        ["fill", "1", "1", "30.00", "30.00", "30.00", "0.25"],
        ["quote", "3", "1", "30.00", "10.00", "20.00", "0.3"],
    ]


def test_operations_table_marks_error_counts():
    page = render_trace_timeline_html([rec("ok", 1, status_code=200), rec("bad", 1, status_code=500)])
    rows = table_rows(page, "operations")
    assert '<td class="num error">1</td>' in rows[0]
    assert '<td class="num error">' not in rows[1]


def test_operations_table_groups_missing_operation_and_stringifies_keys():
    page = render_trace_timeline_html([{"latency_ms": 4}, rec(None, 2), rec(7, 1), rec("7", 3)])
    assert operation_cells(page) == [
        ["", "2", "0", "6.00", "3.00", "4.00", "0"],
        ["7", "2", "0", "4.00", "2.00", "3.00", "0"],
    ]


def test_operations_table_escapes_operation_names():
    page = render_trace_timeline_html([rec("<b>&", 1)])
    assert operation_cells(page)[0][0] == "&lt;b&gt;&amp;"


def test_cost_sums_are_exact_for_all_numeric_types():
    costs = [0.1, 0.2, "0.0000001", Decimal("1E+2"), 3]
    page = render_trace_timeline_html([rec("a", 1, cost_usd=cost) for cost in costs])
    assert operation_cells(page)[0][-1] == "103.3000001"


def test_trace_record_costs_are_summed_per_operation():
    records = [TraceRecord(76, "quote", "d1", 200, 30.0, 0.01), TraceRecord(76, "quote", "d2", 500, 10.0, 0.02)]
    assert operation_cells(render_trace_timeline_html(records)) == [
        ["quote", "2", "1", "40.00", "20.00", "30.00", "0.03"],
    ]


@pytest.mark.parametrize("cost, message", [
    ("abc", "must be a number"),
    (True, "must be a number"),
    ([1], "must be a number"),
    (math.nan, "must be finite"),
    ("inf", "must be finite"),
    (-0.5, "must be non-negative"),
])
def test_invalid_cost_raises(cost, message):
    with pytest.raises(ValueError, match=f"record 1: 'cost_usd' {message}"):
        render_trace_timeline_html([rec("a", 1), rec("b", 1, cost_usd=cost)])


def test_renders_spans_loaded_from_jsonl():
    lines = [
        '{"operation": "chat", "subnet_uid": 1, "status_code": 200, "start_ms": 0, "latency_ms": 40, "cost_usd": 0.5}',
        "",
        '{"operation": "quote", "subnet_uid": 76, "status_code": 504, "start_ms": 40, "latency_ms": 60}',
    ]
    page = render_trace_timeline_html(load_trace_jsonl(lines))
    assert "2 records, total span 100.00 ms" in page
    assert bar_styles(page) == [(0.0, 40.0), (40.0, 60.0)]
    assert 'class="bar error"' in body_rows(page)[1]
    assert operation_cells(page) == [
        ["chat", "1", "0", "40.00", "40.00", "40.00", "0.5"],
        ["quote", "1", "1", "60.00", "60.00", "60.00", "0"],
    ]
