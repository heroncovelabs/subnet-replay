import math
import re

import pytest

from subnet_replay.example_trace_gallery import (
    build_example_traces,
    render_trace_gallery_html,
    summarize_example_trace,
)

SECRET = "hunter2"


def span(span_id, latency_ms, start_ms=None, **extra):
    record = {"span_id": span_id, "latency_ms": latency_ms, **extra}
    if start_ms is not None:
        record["start_ms"] = start_ms
    return record


def example(name, spans, description=""):
    return {"name": name, "description": description, "spans": spans}


def section(page, index):
    return re.search(rf'<section class="example" id="example-{index}">.*?</section>', page, re.S).group(0)


def bar_styles(page):
    return [(float(left), float(width)) for left, width in re.findall(r"left:([\d.]+)%;width:([\d.]+)%", page)]


# --- build_example_traces -------------------------------------------------


def test_examples_have_expected_names_and_shape():
    examples = build_example_traces()
    assert [ex["name"] for ex in examples] == ["healthy-fanout", "slow-subnet", "partial-failure"]
    for ex in examples:
        assert ex["description"]
        assert ex["spans"]
        for record in ex["spans"]:
            assert record["trace_id"] == ex["name"]
            assert {"span_id", "subnet_uid", "operation", "start_ms", "latency_ms", "status_code"} <= set(record)


def test_examples_are_deterministic_and_fresh():
    first, second = build_example_traces(), build_example_traces()
    assert first == second
    first[0]["spans"][0]["latency_ms"] = -1
    assert build_example_traces() == second


def test_examples_are_redacted():
    for ex in build_example_traces():
        for record in ex["spans"]:
            request = record["request"]
            assert request["headers"]["Authorization"] == "[REDACTED]"
            assert request["headers"]["Content-Type"] == "application/json"
            assert request["body"]["api_key"] == "[REDACTED]"
            assert request["url"].startswith("https://[REDACTED]@subnet-")
            assert SECRET not in repr(record)
            assert "demo-token" not in repr(record)


def test_examples_cover_healthy_slow_and_failing_runs():
    summaries = {ex["name"]: summarize_example_trace(ex["spans"]) for ex in build_example_traces()}
    assert summaries["healthy-fanout"]["failures"] == []
    assert summaries["slow-subnet"]["failures"] == []
    top = summaries["slow-subnet"]["breakdown"][0]
    assert (top["subnet_uid"], top["operation"]) == (1, "prompt")
    assert top["share_pct"] > 80
    failed = summaries["partial-failure"]["failures"]
    assert [(f["span_id"], f["status_code"]) for f in failed] == [("s1", 504), ("s3", 500)]


# --- summarize_example_trace ----------------------------------------------


def test_summary_breakdown_and_wall_time():
    spans = [
        span("a", 100.0, 0.0, subnet_uid=1, operation="prompt", status_code=200),
        span("b", 50.0, 0.0, subnet_uid=18, operation="score", status_code=200),
        span("c", 50.0, 100.0, subnet_uid=1, operation="prompt", status_code=200),
    ]
    summary = summarize_example_trace(spans)
    assert summary["span_count"] == 3
    assert summary["wall_ms"] == 150.0
    assert summary["busy_ms"] == 200.0
    assert summary["breakdown"] == [
        {"subnet_uid": 1, "operation": "prompt", "calls": 2, "failures": 0, "total_ms": 150.0, "share_pct": 75.0},
        {"subnet_uid": 18, "operation": "score", "calls": 1, "failures": 0, "total_ms": 50.0, "share_pct": 25.0},
    ]
    assert summary["failures"] == []


def test_summary_ties_sort_by_subnet_then_operation():
    spans = [
        span("a", 10.0, subnet_uid=2, operation="b"),
        span("b", 10.0, subnet_uid=1, operation="z"),
        span("c", 10.0, subnet_uid=1, operation="a"),
    ]
    breakdown = summarize_example_trace(spans)["breakdown"]
    assert [(e["subnet_uid"], e["operation"]) for e in breakdown] == [(1, "a"), (1, "z"), (2, "b")]


def test_summary_failures_from_status_and_error():
    spans = [
        span("ok", 10.0, 5.0, status_code=200),
        span("bad", 20.0, 15.0, subnet_uid=76, operation="quote", status_code=503),
        span("err", 5.0, 40.0, status_code=200, error="boom"),
        span("empty-error", 5.0, 50.0, status_code=200, error=""),
    ]
    summary = summarize_example_trace(spans)
    assert summary["failures"] == [
        {"span_id": "bad", "subnet_uid": 76, "operation": "quote", "status_code": 503, "error": None, "offset_ms": 10.0},
        {"span_id": "err", "subnet_uid": None, "operation": "", "status_code": 200, "error": "boom", "offset_ms": 35.0},
    ]


def test_summary_chains_missing_start_times():
    summary = summarize_example_trace([span("a", 10.0), span("b", 5.0), span("c", 1.0, start_ms=0.0)])
    assert summary["wall_ms"] == 15.0
    assert summary["busy_ms"] == 16.0


def test_summary_of_no_spans():
    assert summarize_example_trace([]) == {
        "span_count": 0, "wall_ms": 0.0, "busy_ms": 0.0, "breakdown": [], "failures": [],
    }


def test_summary_zero_latency_has_zero_share():
    summary = summarize_example_trace([span("a", 0, operation="noop")])
    assert summary["breakdown"][0]["share_pct"] == 0.0


def test_summary_does_not_mutate_input():
    spans = [span("a", 10.0, operation="x")]
    snapshot = [dict(s) for s in spans]
    summarize_example_trace(spans)
    assert spans == snapshot


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"span_id": "a"}, "missing 'latency_ms'"),
        (span("a", -1.0), "non-negative"),
        (span("a", math.nan), "finite"),
        (span("a", "10"), "must be a number"),
        (span("a", True), "must be a number"),
        (span("a", 1.0, start_ms=math.inf), "finite"),
    ],
)
def test_summary_rejects_invalid_timing(bad, message):
    with pytest.raises(ValueError, match=message):
        summarize_example_trace([bad])


@pytest.mark.parametrize("bad", ["spans", {"latency_ms": 1}, [1]])
def test_summary_rejects_non_mapping_spans(bad):
    with pytest.raises(TypeError):
        summarize_example_trace(bad)


# --- render_trace_gallery_html --------------------------------------------


def test_gallery_is_self_contained_and_interactive():
    page = render_trace_gallery_html(build_example_traces())
    assert page.startswith('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n')
    assert page.endswith("</body>\n</html>\n")
    assert "<title>Subnet Replay Example Traces</title>" in page
    assert "default-src 'none'" in page
    assert not re.search(r"(src|href)=", page)
    assert "http://" not in page
    assert page.count("<script>") == 1
    assert 'id="failures-only"' in page
    for index, name in enumerate(["healthy-fanout", "slow-subnet", "partial-failure"]):
        assert f'<button type="button" data-example="example-{index}">{name}</button>' in page
        assert f"<h2>{name}</h2>" in section(page, index)


def test_gallery_is_deterministic():
    assert render_trace_gallery_html(build_example_traces()) == render_trace_gallery_html(build_example_traces())


def test_gallery_shows_no_secrets():
    page = render_trace_gallery_html(build_example_traces())
    assert SECRET not in page
    assert "demo-token" not in page
    assert "[REDACTED]" in page


def test_gallery_marks_failures():
    page = render_trace_gallery_html(build_example_traces())
    failing = section(page, 2)
    assert failing.count('<tr class="span failed">') == 2
    assert "504 upstream timeout" in failing
    assert "500 price feed unavailable" in failing
    assert "2 failed" in failing
    assert '<tr class="span failed">' not in section(page, 0)


def test_gallery_breakdown_and_bars():
    page = render_trace_gallery_html(
        [example("one", [span("a", 75.0, 0.0, operation="x"), span("b", 25.0, 75.0, operation="y")])]
    )
    body = section(page, 0)
    assert "2 spans, wall time 100.00 ms, busy time 100.00 ms, 0 failed" in body
    assert '<td class="num">75.00</td><td class="num">75.0%</td>' in body
    assert bar_styles(body) == [(0.0, 75.0), (75.0, 25.0)]


def test_gallery_zero_wall_time_bars():
    page = render_trace_gallery_html([example("instant", [span("a", 0.0, 5.0)])])
    assert bar_styles(page) == [(0.0, 0.0)]


def test_gallery_escapes_all_values():
    evil = "<script>alert(1)</script>"
    page = render_trace_gallery_html(
        [example(evil, [span(evil, 1.0, operation=evil, error=evil, request={"q": evil})], description=evil)],
        title=evil,
    )
    assert evil not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page


def test_gallery_empty_inputs():
    page = render_trace_gallery_html([])
    assert '<p class="empty">No example traces.</p>' in page
    assert "<script>" not in page
    page = render_trace_gallery_html([example("blank", [])])
    assert '<p class="empty">No spans recorded.</p>' in section(page, 0)


def test_gallery_custom_title():
    page = render_trace_gallery_html([], title="My & Gallery")
    assert "<title>My &amp; Gallery</title>" in page


@pytest.mark.parametrize(
    "examples, error",
    [
        ("nope", TypeError),
        ({"name": "x", "spans": []}, TypeError),
        ([1], TypeError),
        ([{"spans": []}], TypeError),
        ([{"name": "", "spans": []}], TypeError),
        ([{"name": "x", "spans": "abc"}], TypeError),
        ([{"name": "x", "spans": [], "description": 3}], TypeError),
        ([{"name": "x", "spans": [1]}], TypeError),
        ([example("x", []), example("x", [])], ValueError),
        ([example("x", [{"span_id": "a"}])], ValueError),
    ],
)
def test_gallery_rejects_invalid_examples(examples, error):
    with pytest.raises(error):
        render_trace_gallery_html(examples)


def test_gallery_rejects_non_string_title():
    with pytest.raises(TypeError):
        render_trace_gallery_html([], title=None)
