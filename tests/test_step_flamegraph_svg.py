import math
import re
import xml.etree.ElementTree as ET

import pytest

from subnet_replay.step_flamegraph_svg import (
    FAIL_COLOR,
    PASS_COLOR,
    TraceSpan,
    render_step_flamegraph_svg,
)

SVG_NS = "{http://www.w3.org/2000/svg}"


def _pipeline():
    return [
        TraceSpan("clone", 0, 100),
        TraceSpan("setup", 100, 200),
        TraceSpan("edit", 300, 400),
        TraceSpan("verify", 700, 250, passed=False),
        TraceSpan("judge", 950, 50),
    ]


def _bars(svg):
    root = ET.fromstring(svg)
    return [group.find(f"{SVG_NS}rect") for group in root.iter(f"{SVG_NS}g")]


def _labels(svg):
    root = ET.fromstring(svg)
    return [group.find(f"{SVG_NS}text").text for group in root.iter(f"{SVG_NS}g")]


def test_renders_well_formed_svg_with_one_bar_per_span():
    svg = render_step_flamegraph_svg(_pipeline())
    root = ET.fromstring(svg)
    assert root.tag == f"{SVG_NS}svg"
    assert root.get("width") == "900"
    assert _labels(svg) == ["clone", "setup", "edit", "verify", "judge"]
    assert "5 steps, 1 failed, total 1000.0 ms" in svg


def test_bars_are_color_coded_by_status():
    svg = render_step_flamegraph_svg(_pipeline())
    colors = [bar.get("fill") for bar in _bars(svg)]
    assert colors == [PASS_COLOR, PASS_COLOR, PASS_COLOR, FAIL_COLOR, PASS_COLOR]
    classes = [group.get("class") for group in ET.fromstring(svg).iter(f"{SVG_NS}g")]
    assert classes == ["span pass", "span pass", "span pass", "span fail", "span pass"]


def test_bars_are_positioned_proportionally_on_shared_axis():
    svg = render_step_flamegraph_svg(_pipeline(), width=900)
    bars = _bars(svg)
    chart_x, chart_width = 130.0, 760.0
    assert float(bars[0].get("x")) == chart_x
    assert float(bars[0].get("width")) == pytest.approx(76.0)
    assert float(bars[2].get("x")) == pytest.approx(chart_x + 0.3 * chart_width)
    last = bars[-1]
    assert float(last.get("x")) + float(last.get("width")) == pytest.approx(chart_x + chart_width)
    ys = [int(bar.get("y")) for bar in bars]
    assert ys == sorted(ys) and len(set(ys)) == len(ys)


def test_output_is_deterministic_and_self_contained():
    first = render_step_flamegraph_svg(_pipeline())
    second = render_step_flamegraph_svg(list(_pipeline()))
    assert first == second
    assert "href" not in first and "<script" not in first
    assert first.endswith("</svg>\n")


def test_rows_are_ordered_by_start_with_stable_ties():
    spans = [
        TraceSpan("verify", 50, 10),
        TraceSpan("clone", 0, 10),
        TraceSpan("tie-b", 20, 5),
        TraceSpan("tie-a", 20, 5),
    ]
    assert _labels(render_step_flamegraph_svg(spans)) == ["clone", "tie-b", "tie-a", "verify"]


def test_times_are_relative_to_earliest_start():
    shifted = [TraceSpan(s.name, s.start_ms + 5000, s.duration_ms, s.passed) for s in _pipeline()]
    assert render_step_flamegraph_svg(shifted) == render_step_flamegraph_svg(_pipeline())


def test_labels_and_tooltips_are_xml_escaped():
    span = TraceSpan("<edit> & \"q\" 'x'\x01", 0, 10, passed=False)
    svg = render_step_flamegraph_svg([span])
    assert "<edit>" not in svg
    assert "&lt;edit&gt; &amp; &quot;q&quot; &apos;x&apos;�" in svg
    root = ET.fromstring(svg)
    title = next(root.iter(f"{SVG_NS}title")).text
    assert title == "<edit> & \"q\" 'x'�: 10.0 ms (fail)"


def test_long_names_are_truncated_but_tooltip_keeps_full_name():
    name = "verify-" + "x" * 30
    svg = render_step_flamegraph_svg([TraceSpan(name, 0, 1)])
    label = _labels(svg)[0]
    assert len(label) == 16 and label.endswith("...")
    assert next(ET.fromstring(svg).iter(f"{SVG_NS}title")).text.startswith(name + ":")


def test_empty_spans_render_placeholder():
    svg = render_step_flamegraph_svg([])
    root = ET.fromstring(svg)
    assert "no steps" in svg
    assert _bars(svg) == []
    assert int(root.get("height")) > 0


def test_zero_duration_spans_get_minimum_visible_width():
    svg = render_step_flamegraph_svg([TraceSpan("clone", 10, 0), TraceSpan("setup", 10, 0)])
    assert [float(bar.get("width")) for bar in _bars(svg)] == [1.0, 1.0]
    assert "total 0.0 ms" in svg


def test_accepts_generators_and_custom_width():
    svg = render_step_flamegraph_svg((span for span in _pipeline()), width=400)
    root = ET.fromstring(svg)
    assert root.get("width") == "400"
    for bar in _bars(svg):
        assert float(bar.get("x")) + float(bar.get("width")) <= 390.0 + 1e-9


def test_height_grows_with_row_count():
    one = ET.fromstring(render_step_flamegraph_svg(_pipeline()[:1]))
    five = ET.fromstring(render_step_flamegraph_svg(_pipeline()))
    assert int(five.get("height")) - int(one.get("height")) == 4 * 24


def test_coordinates_use_fixed_precision():
    svg = render_step_flamegraph_svg([TraceSpan("edit", 0, 1), TraceSpan("judge", 1, 2)])
    for bar in _bars(svg):
        for attribute in ("x", "width"):
            assert re.fullmatch(r"\d+\.\d{2}", bar.get(attribute))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "start_ms": 0, "duration_ms": 1},
        {"name": "   ", "start_ms": 0, "duration_ms": 1},
        {"name": 3, "start_ms": 0, "duration_ms": 1},
        {"name": "edit", "start_ms": math.nan, "duration_ms": 1},
        {"name": "edit", "start_ms": 0, "duration_ms": math.inf},
        {"name": "edit", "start_ms": "0", "duration_ms": 1},
        {"name": "edit", "start_ms": True, "duration_ms": 1},
        {"name": "edit", "start_ms": 0, "duration_ms": -1},
        {"name": "edit", "start_ms": 0, "duration_ms": 1, "passed": 1},
    ],
)
def test_trace_span_rejects_invalid_fields(kwargs):
    with pytest.raises(ValueError):
        TraceSpan(**kwargs)


def test_trace_span_end_and_defaults():
    span = TraceSpan("setup", 2.5, 4)
    assert span.passed is True
    assert span.end_ms == 6.5


def test_rejects_invalid_width():
    with pytest.raises(ValueError):
        render_step_flamegraph_svg(_pipeline(), width=100)
    with pytest.raises(TypeError):
        render_step_flamegraph_svg(_pipeline(), width=900.0)
    with pytest.raises(TypeError):
        render_step_flamegraph_svg(_pipeline(), width=True)


def test_rejects_non_span_items():
    with pytest.raises(TypeError):
        render_step_flamegraph_svg([{"name": "clone", "start_ms": 0, "duration_ms": 1}])
