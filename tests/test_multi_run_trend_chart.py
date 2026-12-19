import xml.etree.ElementTree as ET

import pytest

from subnet_replay import TraceRecord
from subnet_replay.multi_run_trend_chart import render_trend_html, render_trend_svg, summarize_runs

SVG_NS = "{http://www.w3.org/2000/svg}"


def recs(*pairs):
    return [{"latency_ms": latency, "cost_usd": cost} for latency, cost in pairs]


RUNS = [
    ("run-1", recs((10, 0.5), (20, 0.25), (30, 0.25))),
    ("run-2", recs((40, 1.0))),
    ("run-3", recs((20, 0.0), (20, 0.5))),
]


def parse(svg):
    return ET.fromstring(svg.encode("utf-8"))


def points(root, cls):
    return [el for el in root.iter(f"{SVG_NS}circle") if el.get("class") == cls]


def polylines(root, cls):
    return [el for el in root.iter(f"{SVG_NS}polyline") if el.get("class") == cls]


def test_summarize_runs_happy_path():
    assert summarize_runs(RUNS) == [
        {"run_id": "run-1", "count": 3, "mean_latency_ms": 20.0, "p95_latency_ms": 30.0, "total_cost_usd": 1.0},
        {"run_id": "run-2", "count": 1, "mean_latency_ms": 40.0, "p95_latency_ms": 40.0, "total_cost_usd": 1.0},
        {"run_id": "run-3", "count": 2, "mean_latency_ms": 20.0, "p95_latency_ms": 20.0, "total_cost_usd": 0.5},
    ]


def test_summarize_accepts_mapping_and_trace_records_and_generators():
    records = (TraceRecord(76, "quote", "k", 200, float(v), 0.1) for v in range(1, 21))
    [summary] = summarize_runs({"r": records})
    assert summary["count"] == 20
    assert summary["mean_latency_ms"] == 10.5
    assert summary["p95_latency_ms"] == 19.0  # nearest rank ceil(0.95 * 20) = 19
    assert summary["total_cost_usd"] == pytest.approx(2.0)


def test_summarize_preserves_input_order():
    runs = [("b", recs((1, 0))), ("a", recs((2, 0))), ("c", recs((3, 0)))]
    assert [s["run_id"] for s in summarize_runs(runs)] == ["b", "a", "c"]


def test_empty_run_has_no_latency_and_zero_cost():
    assert summarize_runs([("empty", [])]) == [
        {"run_id": "empty", "count": 0, "mean_latency_ms": None, "p95_latency_ms": None, "total_cost_usd": 0.0}
    ]


def test_no_runs():
    assert summarize_runs([]) == []
    root = parse(render_trend_svg([]))
    assert "no runs" in "".join(root.itertext())
    assert not list(root.iter(f"{SVG_NS}circle"))
    assert not list(root.iter(f"{SVG_NS}polyline"))


@pytest.mark.parametrize(
    "runs, error",
    [
        (None, TypeError),
        ("run", TypeError),
        ([["run", []]], TypeError),
        ([("run",)], TypeError),
        ([("", [])], ValueError),
        ([("  ", [])], ValueError),
        ([(1, [])], ValueError),
        ([("a", []), ("a", [])], ValueError),
        ([("a", None)], TypeError),
        ([("a", {"latency_ms": 1, "cost_usd": 0})], TypeError),
        ([("a", [{"cost_usd": 0}])], ValueError),
        ([("a", [{"latency_ms": 1}])], ValueError),
        ([("a", [object()])], ValueError),
        ([("a", recs(("1", 0)))], TypeError),
        ([("a", recs((True, 0)))], TypeError),
        ([("a", recs((-1, 0)))], ValueError),
        ([("a", recs((1, -0.5)))], ValueError),
        ([("a", recs((float("nan"), 0)))], ValueError),
        ([("a", recs((1, float("inf"))))], ValueError),
        ([("a", recs((10**400, 0)))], ValueError),
    ],
)
def test_invalid_runs_are_rejected(runs, error):
    with pytest.raises(error):
        summarize_runs(runs)
    with pytest.raises(error):
        render_trend_svg(runs)


def test_svg_is_well_formed_and_has_one_point_per_run_and_series():
    svg = render_trend_svg(RUNS, title="Nightly")
    assert svg.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<svg')
    assert svg.endswith("</svg>\n")
    root = parse(svg)
    assert root.find(f"{SVG_NS}title").text == "Nightly"
    for cls in ("point-mean", "point-p95", "point-total"):
        assert len(points(root, cls)) == 3
    assert len(polylines(root, "series-mean")) == 1
    labels = [el.text for el in root.iter(f"{SVG_NS}text") if el.get("class") == "run-label"]
    assert labels == ["run-1", "run-2", "run-3"]
    tooltips = [el.find(f"{SVG_NS}title").text for el in points(root, "point-p95")]
    assert tooltips == ["run-1 p95: 30", "run-2 p95: 40", "run-3 p95: 20"]


def test_points_are_scaled_to_panel_peak():
    root = parse(render_trend_svg(RUNS, width=500, panel_height=220))
    # Plot spans x 80..480; latency panel plots y 50..250 with peak 40 ms.
    p95 = [(float(el.get("cx")), float(el.get("cy"))) for el in points(root, "point-p95")]
    assert p95 == [(80.0, 100.0), (280.0, 50.0), (480.0, 150.0)]
    # Cost panel starts at y 270, plots y 290..490 with peak 1.0 USD.
    cost = [float(el.get("cy")) for el in points(root, "point-total")]
    assert cost == [290.0, 290.0, 390.0]


def test_single_run_is_centered_and_draws_no_lines():
    root = parse(render_trend_svg([("only", recs((5, 0.1)))], width=500))
    assert [el.get("cx") for el in points(root, "point-mean")] == ["280"]
    assert not list(root.iter(f"{SVG_NS}polyline"))


def test_latency_lines_break_at_empty_runs():
    runs = [("a", recs((1, 0))), ("b", recs((2, 0))), ("gap", []), ("c", recs((3, 0))), ("d", recs((4, 0)))]
    root = parse(render_trend_svg(runs))
    assert len(polylines(root, "series-mean")) == 2
    assert len(points(root, "point-mean")) == 4
    assert len(polylines(root, "series-total")) == 1
    assert len(points(root, "point-total")) == 5


def test_all_zero_values_do_not_divide_by_zero():
    root = parse(render_trend_svg([("a", recs((0, 0))), ("b", recs((0, 0)))], panel_height=220))
    assert {el.get("cy") for el in points(root, "point-mean")} == {"250"}


def test_untrusted_text_is_escaped():
    runs = [("<script>&'\"\x00", recs((1, 0)))]
    svg = render_trend_svg(runs, title="</svg><b>")
    assert "<script>" not in svg and "</svg><b>" not in svg
    root = parse(svg)
    assert root.find(f"{SVG_NS}title").text == "</svg><b>"
    html = render_trend_html(runs, title="</svg><b>")
    assert "<script>" not in html and "</svg><b>" not in html


def test_output_is_deterministic():
    assert render_trend_svg(RUNS) == render_trend_svg(list(RUNS))
    assert render_trend_html(RUNS) == render_trend_html(dict(RUNS))


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"title": None}, TypeError),
        ({"width": 100}, ValueError),
        ({"width": 800.0}, ValueError),
        ({"width": True}, ValueError),
        ({"panel_height": 20}, ValueError),
        ({"panel_height": "200"}, ValueError),
    ],
)
def test_invalid_options_are_rejected(kwargs, error):
    with pytest.raises(error):
        render_trend_svg(RUNS, **kwargs)
    with pytest.raises(error):
        render_trend_html(RUNS, **kwargs)


def test_html_page_embeds_svg_and_summary_table():
    runs = RUNS + [("empty", [])]
    html = render_trend_html(runs, title="Trend")
    assert html.startswith("<!DOCTYPE html>\n")
    assert html.endswith("</html>\n")
    assert "<?xml" not in html
    assert html.count("<svg ") == 1
    assert "<title>Trend</title>" in html and "<h1>Trend</h1>" in html
    assert "<tr><td>run-1</td><td>3</td><td>20</td><td>30</td><td>1</td></tr>" in html
    assert "<tr><td>empty</td><td>0</td><td>-</td><td>-</td><td>0</td></tr>" in html
    assert "http://" not in html.replace('xmlns="http://www.w3.org/2000/svg"', "")
    assert "src=" not in html and "href=" not in html
