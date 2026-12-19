import math

import pytest

from subnet_replay import TraceRecord
from subnet_replay.diff_viewer import compare_runs, render_diff_html, render_diff_markdown


def rec(operation, latency_ms, cost_usd=0.0, status_code=200, **extra):
    return {"operation": operation, "latency_ms": latency_ms, "cost_usd": cost_usd, "status_code": status_code, **extra}


BASELINE = [
    rec("quote", 100.0, 0.01),
    rec("quote", 120.0, 0.01),
    rec("score", 50.0, 0.02),
    rec("legacy", 10.0, 0.0),
]
CANDIDATE = [
    rec("quote", 150.0, 0.015),
    rec("quote", 170.0, 0.015, status_code=503),
    rec("score", 40.0, 0.01),
    rec("embed", 30.0, 0.005, error="timeout"),
]


def by_op(rows):
    return {row["operation"]: row for row in rows}


def test_compare_runs_aggregates_and_computes_deltas():
    rows = compare_runs(BASELINE, CANDIDATE)
    assert [row["operation"] for row in rows] == ["embed", "legacy", "quote", "score"]
    quote = by_op(rows)["quote"]
    assert quote["status"] == "changed"
    assert quote["baseline"] == {"calls": 2, "mean_latency_ms": 110.0, "total_cost_usd": 0.02, "errors": 0}
    assert quote["candidate"]["mean_latency_ms"] == 160.0
    assert quote["candidate"]["errors"] == 1
    assert quote["latency_delta_ms"] == 50.0
    assert quote["latency_delta_pct"] == pytest.approx(50.0 / 110.0 * 100.0)
    assert quote["cost_delta_usd"] == pytest.approx(0.01)
    assert quote["error_delta"] == 1


def test_compare_runs_added_and_removed_operations():
    rows = by_op(compare_runs(BASELINE, CANDIDATE))
    embed, legacy = rows["embed"], rows["legacy"]
    assert embed["status"] == "added" and embed["baseline"] is None
    assert embed["latency_delta_ms"] == 30.0 and embed["latency_delta_pct"] is None
    assert embed["error_delta"] == 1
    assert legacy["status"] == "removed" and legacy["candidate"] is None
    assert legacy["latency_delta_ms"] == -10.0 and legacy["latency_delta_pct"] is None


def test_compare_runs_unchanged_and_zero_baseline_latency():
    runs = [rec("ping", 0.0), rec("quote", 5.0, 0.1)]
    rows = by_op(compare_runs(runs, list(runs)))
    assert rows["ping"]["status"] == "unchanged"
    assert rows["ping"]["latency_delta_pct"] is None
    assert rows["quote"]["status"] == "unchanged"
    assert rows["quote"]["latency_delta_pct"] == 0.0


def test_compare_runs_call_count_change_alone_is_changed():
    rows = compare_runs([rec("quote", 5.0)], [rec("quote", 5.0), rec("quote", 5.0, 0.0)])
    assert rows[0]["status"] == "changed"


def test_compare_runs_accepts_trace_record_objects_and_generators():
    base = (TraceRecord(1, "quote", "d1", 200, 10.0, 0.5) for _ in range(2))
    cand = [TraceRecord(1, "quote", "d1", 500, 20.0, 0.5)]
    (row,) = compare_runs(base, cand)
    assert row["baseline"]["calls"] == 2
    assert row["candidate"]["errors"] == 1
    assert row["latency_delta_ms"] == 10.0
    assert row["cost_delta_usd"] == -0.5


def test_error_detection_rules():
    cand = [
        rec("a", 1.0, status_code=399),
        rec("a", 1.0, status_code=400),
        rec("a", 1.0, status_code=True),
        rec("a", 1.0, status_code=None, error=""),
        rec("a", 1.0, status_code=None, error="boom"),
    ]
    (row,) = compare_runs([], cand)
    assert row["candidate"]["errors"] == 2


def test_empty_runs():
    assert compare_runs([], []) == []
    md = render_diff_markdown([], [])
    assert "0 operations" in md and "No operations recorded" in md
    page = render_diff_html([], [])
    assert '<p class="empty">' in page and "<table" not in page


@pytest.mark.parametrize(
    "record, exc",
    [
        ({"latency_ms": 1.0, "cost_usd": 0.0}, ValueError),
        (rec("", 1.0), ValueError),
        (rec(7, 1.0), ValueError),
        (rec("a", -1.0), ValueError),
        (rec("a", math.nan), ValueError),
        (rec("a", 1.0, math.inf), ValueError),
        (rec("a", "1.0"), TypeError),
        (rec("a", True), TypeError),
        (object(), TypeError),
    ],
)
def test_malformed_records_raise(record, exc):
    with pytest.raises(exc):
        compare_runs([record], [])
    with pytest.raises(exc):
        compare_runs([], [record])


def test_error_message_names_run_and_index():
    with pytest.raises(ValueError, match=r"candidate record 1: missing required field 'cost_usd'"):
        compare_runs([], [rec("a", 1.0), {"operation": "a", "latency_ms": 1.0}])


@pytest.mark.parametrize("records", ["quote", {"operation": "quote"}])
def test_non_iterable_of_records_rejected(records):
    with pytest.raises(TypeError):
        compare_runs(records, [])


def test_markdown_rendering_highlights_regressions():
    md = render_diff_markdown(BASELINE, CANDIDATE, title="Run A vs B")
    lines = md.splitlines()
    assert lines[0] == "# Run A vs B"
    assert lines[2] == "4 operations: 2 changed, 1 added, 1 removed, 0 unchanged"
    assert md.endswith("\n")
    quote = next(line for line in lines if line.startswith("| quote "))
    assert quote == (
        "| quote | changed | 2 | 2 | 110.00 | 160.00 | **+50.00 (+45.5%)** "
        "| 0.020000 | 0.030000 | **+0.010000** | 0 | 1 | **+1** |"
    )
    score = next(line for line in lines if line.startswith("| score "))
    assert "| -10.00 (-20.0%) |" in score and "| -0.010000 |" in score and "| +0 |" in score
    legacy = next(line for line in lines if line.startswith("| legacy "))
    assert legacy.startswith("| legacy | removed | 1 | — | 10.00 | — | -10.00 |")


def test_markdown_escapes_pipes_and_newlines():
    md = render_diff_markdown([rec("a|b\nc", 1.0)], [], title="x|y")
    assert "| a\\|b c | removed |" in md
    assert md.startswith("# x\\|y\n")


def test_markdown_has_no_negative_zero():
    md = render_diff_markdown([rec("a", 1.0, 0.1)], [rec("a", 1.0, 0.1)])
    assert "-0.00" not in md
    assert "+0.00 (+0.0%)" in md


def test_html_rendering_side_by_side_with_highlight_classes():
    page = render_diff_html(BASELINE, CANDIDATE)
    assert page.startswith("<!DOCTYPE html>\n") and page.endswith("</html>\n")
    assert "<title>Trace Run Comparison</title>" in page
    assert page.count("<tr data-status=") == 4
    quote = next(line for line in page.splitlines() if line.startswith('<tr data-status="changed"><td>quote'))
    assert '<td class="num baseline">110.00</td><td class="num candidate">160.00</td>' in quote
    assert '<td class="num worse">+50.00 (+45.5%)</td>' in quote
    assert '<td class="num worse">+0.010000</td>' in quote
    assert '<td class="num worse">+1</td>' in quote
    score = next(line for line in page.splitlines() if "<td>score</td>" in line)
    assert '<td class="num better">-10.00 (-20.0%)</td>' in score
    assert '<td class="num same">+0</td>' in score
    assert '<tr data-status="added"><td>embed</td>' in page
    assert '<tr data-status="removed"><td>legacy</td>' in page


def test_html_escapes_untrusted_text():
    page = render_diff_html([rec("<script>alert(1)</script>", 1.0)], [], title='<b>"x"</b>')
    assert "<script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<title>&lt;b&gt;&quot;x&quot;&lt;/b&gt;</title>" in page


def test_renderers_are_deterministic_and_order_independent():
    shuffled = list(reversed(CANDIDATE))
    assert render_diff_html(BASELINE, CANDIDATE) == render_diff_html(BASELINE, shuffled)
    assert render_diff_markdown(BASELINE, CANDIDATE) == render_diff_markdown(BASELINE, shuffled)


@pytest.mark.parametrize("render", [render_diff_html, render_diff_markdown])
def test_non_string_title_rejected(render):
    with pytest.raises(TypeError):
        render([], [], title=None)
