import json

import pytest

from subnet_replay import TraceRecord
from subnet_replay.failure_funnel_report import build_failure_funnel, render_json, render_markdown


def span(stage, status=200, **extra):
    return {"stage": stage, "status_code": status, **extra}


RECORDS = [
    span("route", 200),
    span("route", 503),
    span("infer", 429),
    span("infer", 429),
    span("infer", 504),
    span("infer", 200),
    span("settle", 500, error_class="LedgerConflict"),
]


def test_totals_and_bottleneck_ranking():
    report = build_failure_funnel(RECORDS)
    assert report["total_spans"] == 7
    assert report["failed_spans"] == 5
    assert report["failure_rate_pct"] == 71.43
    assert [row["stage"] for row in report["bottleneck_stages"]] == ["infer", "settle", "route"]
    assert report["bottleneck_stages"][0] == {
        "stage": "infer",
        "total_spans": 4,
        "failed_spans": 3,
        "failure_rate_pct": 75.0,
        "share_of_failures_pct": 60.0,
        "top_http_status": 429,
        "top_error_class": "rate_limit",
    }


def test_groups_by_stage_status_and_class():
    groups = build_failure_funnel(RECORDS)["groups"]
    assert [(g["stage"], g["http_status"], g["error_class"], g["failed_spans"]) for g in groups] == [
        ("infer", 429, "rate_limit", 2),
        ("infer", 504, "timeout", 1),
        ("route", 503, "upstream_5xx", 1),
        ("settle", 500, "LedgerConflict", 1),
    ]
    assert groups[0]["share_of_failures_pct"] == 40.0


def test_top_n_limits_stages_but_not_groups():
    report = build_failure_funnel(RECORDS, top_n=1)
    assert [row["stage"] for row in report["bottleneck_stages"]] == ["infer"]
    assert len(report["groups"]) == 4


def test_stage_falls_back_to_operation_and_accepts_trace_records():
    report = build_failure_funnel(
        [TraceRecord(1, "quote", "d1", 500, 1.0, 0.0), {"status": 401}, {"stage": " ", "operation": "sign", "status": "404"}]
    )
    assert [(g["stage"], g["http_status"]) for g in report["groups"]] == [("quote", 500), ("sign", 404), ("unknown", 401)]


def test_spans_without_status():
    report = build_failure_funnel(
        [
            {"stage": "a", "error": "request timed out"},
            {"stage": "a", "error_class": "DnsFailure"},
            {"stage": "a", "status_code": 503},
            {"stage": "a"},
            {"stage": "a", "status_code": 200, "error_class": "Recovered"},
        ]
    )
    assert report["total_spans"] == 5
    assert report["failed_spans"] == 3
    assert [(g["http_status"], g["error_class"]) for g in report["groups"]] == [
        (503, "upstream_5xx"),
        (None, "DnsFailure"),
        (None, "timeout"),
    ]


def test_stage_ties_break_by_failure_rate_then_name():
    records = [span("c", 500), span("b", 500), span("a", 500), span("a", 200)]
    report = build_failure_funnel(iter(records))
    assert [row["stage"] for row in report["bottleneck_stages"]] == ["b", "c", "a"]


def test_empty_input():
    report = build_failure_funnel([])
    assert report == {
        "total_spans": 0,
        "failed_spans": 0,
        "failure_rate_pct": None,
        "bottleneck_stages": [],
        "groups": [],
    }
    text = render_markdown(report)
    assert "- Failed: 0 (n/a)" in text
    assert text.count("_None._") == 2


@pytest.mark.parametrize("top_n", [0, -1, True, 1.5])
def test_invalid_top_n(top_n):
    with pytest.raises(ValueError, match="top_n"):
        build_failure_funnel([], top_n=top_n)


def test_rejects_single_mapping():
    with pytest.raises(TypeError):
        build_failure_funnel(span("a", 500))


def test_render_markdown():
    text = render_markdown(build_failure_funnel(RECORDS))
    assert text.startswith("# Failure funnel\n")
    assert "- Failed: 5 (71.43%)" in text
    assert "| infer | 3 | 4 | 75.00% | 60.00% | 429 | rate_limit |" in text
    assert "| settle | 500 | LedgerConflict | 1 | 20.00% |" in text


def test_render_markdown_escapes_cells():
    text = render_markdown(build_failure_funnel([span("a|b\nc", 500, error_class="x|y")]))
    assert "| a\\|b c | 500 | x\\|y | 1 | 100.00% |" in text


def test_render_json_round_trips_and_is_order_independent():
    report = build_failure_funnel(RECORDS)
    text = render_json(report)
    assert json.loads(text) == report
    assert text == render_json(build_failure_funnel(list(reversed(RECORDS))))
