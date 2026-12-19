import xml.etree.ElementTree as ET
from dataclasses import dataclass

import pytest

from subnet_replay.flamegraph_svg import escape_xml, format_duration, render_flamegraph_svg

NS = {"svg": "http://www.w3.org/2000/svg"}


def _parse(svg):
    return ET.fromstring(svg.encode("utf-8"))


def _bars(root):
    return [group.find("svg:rect", NS) for group in root.findall("svg:g", NS)]


def _spans():
    return [
        {"name": "forward", "start_ms": 0, "duration_ms": 100, "netuid": 1},
        {"name": "query", "start_ms": 10, "duration_ms": 40, "depth": 1, "netuid": 1},
        {"name": "score", "start_ms": 50, "duration_ms": 50, "depth": 1},
    ]


def test_renders_wellformed_standalone_svg():
    svg = render_flamegraph_svg(_spans(), title="Run", width=420)
    assert svg.startswith('<?xml version="1.0" encoding="UTF-8"?>\n')
    assert svg.endswith("</svg>\n")
    root = _parse(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert root.get("width") == "420"
    assert root.find("svg:title", NS).text == "Run"
    assert "href" not in svg and "<script" not in svg
    heading = root.find("svg:text", NS).text
    assert heading == "Run - 3 spans, 100 ms"


def test_bar_geometry_is_proportional_and_stacked_by_depth():
    root = _parse(render_flamegraph_svg(_spans(), width=420, row_height=20))
    bars = _bars(root)
    assert len(bars) == 3
    # 400px chart over 100ms -> 4px per ms, offset by 10px padding.
    forward, query, score = bars
    assert (forward.get("x"), forward.get("width"), forward.get("y")) == ("10", "400", "34")
    assert (query.get("x"), query.get("width"), query.get("y")) == ("50", "160", "54")
    assert (score.get("x"), score.get("width"), score.get("y")) == ("210", "200", "54")
    assert root.get("height") == str(24 + 2 * 20 + 20)


def test_duration_labels_and_tooltips():
    root = _parse(render_flamegraph_svg(_spans(), width=420))
    groups = root.findall("svg:g", NS)
    tooltips = [g.find("svg:rect/svg:title", NS).text for g in groups]
    assert tooltips == ["sn1 forward (100 ms)", "sn1 query (40 ms)", "score (50 ms)"]
    labels = [g.find("svg:text", NS).text for g in groups]
    assert labels == tooltips


def test_netuid_colors_are_stable_and_unlabelled_spans_are_grey():
    root = _parse(render_flamegraph_svg(_spans(), width=420))
    forward, query, score = _bars(root)
    assert forward.get("fill") == query.get("fill")
    assert forward.get("fill").startswith("#")
    assert score.get("fill") == "#9e9e9e"


def test_output_is_deterministic_regardless_of_input_order():
    spans = _spans()
    assert render_flamegraph_svg(spans) == render_flamegraph_svg(list(reversed(spans)))


def test_strict_xml_escaping_of_names_and_title():
    nasty = "<script>alert('x')</script> & \"q\""
    svg = render_flamegraph_svg(
        [{"name": nasty, "start_ms": 0, "duration_ms": 5}], title="a<b>&c", width=2000
    )
    assert "<script>" not in svg
    assert "&lt;script&gt;alert(&apos;x&apos;)&lt;/script&gt; &amp; &quot;q&quot;" in svg
    root = _parse(svg)
    assert root.find("svg:title", NS).text == "a<b>&c"
    assert root.find("svg:g/svg:rect/svg:title", NS).text == f"{nasty} (5 ms)"


def test_invalid_xml_characters_are_replaced():
    replacement = chr(0xFFFD)
    assert escape_xml("a\x00b\x1fc\x7fd") == f"a{replacement}b{replacement}c\x7fd"
    assert escape_xml("tab\tnl\ncr\r") == "tab\tnl\ncr\r"
    assert escape_xml(chr(0xD800) + chr(0xFFFE)) == replacement * 2
    assert escape_xml(chr(0x1F600)) == chr(0x1F600)
    svg = render_flamegraph_svg([{"name": "bad\x01name\x0b", "start_ms": 0, "duration_ms": 1}])
    tooltip = _parse(svg).find("svg:g/svg:rect/svg:title", NS).text
    assert tooltip == f"bad{replacement}name{replacement} (1 ms)"


@pytest.mark.parametrize(
    ("duration_ms", "expected"),
    [
        (0, "0 ms"),
        (0.25, "250 us"),
        (0.0015, "1.5 us"),
        (1, "1 ms"),
        (12.345, "12.35 ms"),
        (999.5, "999.5 ms"),
        (1000, "1 s"),
        (2500, "2.5 s"),
    ],
)
def test_format_duration(duration_ms, expected):
    assert format_duration(duration_ms) == expected


def test_narrow_bars_hide_or_truncate_labels():
    spans = [
        {"name": "wide-" + "x" * 200, "start_ms": 0, "duration_ms": 99},
        {"name": "tiny", "start_ms": 99, "duration_ms": 1},
    ]
    root = _parse(render_flamegraph_svg(spans, width=220))
    wide, tiny = root.findall("svg:g", NS)
    text = wide.find("svg:text", NS).text
    assert text.startswith("wide-x") and text.endswith("...")
    assert len(text) == int((198 - 6) / 7)
    assert tiny.find("svg:text", NS) is None
    assert tiny.find("svg:rect/svg:title", NS).text == "tiny (1 ms)"


def test_empty_input_renders_placeholder():
    root = _parse(render_flamegraph_svg([], title="Empty"))
    assert root.findall("svg:g", NS) == []
    assert root.find("svg:text", NS).text == "Empty - no spans"


def test_zero_total_duration_uses_minimum_bar_width():
    spans = [{"name": "instant", "start_ms": 5, "duration_ms": 0}]
    root = _parse(render_flamegraph_svg(spans, width=100))
    (bar,) = _bars(root)
    assert bar.get("width") == "1"
    assert bar.get("x") == "10"
    assert bar.find("svg:title", NS).text == "instant (0 ms)"


def test_negative_and_float_starts_are_relative_to_earliest():
    spans = [
        {"name": "a", "start_ms": -10.5, "duration_ms": 10.5},
        {"name": "b", "start_ms": 0.0, "duration_ms": 10.5},
    ]
    a, b = _bars(_parse(render_flamegraph_svg(spans, width=120)))
    assert (a.get("x"), a.get("width")) == ("10", "50")
    assert (b.get("x"), b.get("width")) == ("60", "50")


def test_accepts_objects_with_attributes():
    @dataclass
    class Span:
        name: str
        start_ms: float
        duration_ms: float
        depth: int = 0
        netuid: int | None = None

    svg = render_flamegraph_svg([Span("rpc", 0, 3.5, netuid=76)])
    assert _parse(svg).find("svg:g/svg:rect/svg:title", NS).text == "sn76 rpc (3.5 ms)"


@pytest.mark.parametrize(
    ("span", "error", "match"),
    [
        ({"start_ms": 0, "duration_ms": 1}, ValueError, "missing field 'name'"),
        ({"name": "  ", "start_ms": 0, "duration_ms": 1}, ValueError, "name must be"),
        ({"name": "a", "duration_ms": 1}, ValueError, "missing field 'start_ms'"),
        ({"name": "a", "start_ms": "0", "duration_ms": 1}, TypeError, "start_ms must be a number"),
        ({"name": "a", "start_ms": True, "duration_ms": 1}, TypeError, "start_ms must be a number"),
        ({"name": "a", "start_ms": float("nan"), "duration_ms": 1}, ValueError, "start_ms must be finite"),
        ({"name": "a", "start_ms": 0, "duration_ms": float("inf")}, ValueError, "duration_ms must be finite"),
        ({"name": "a", "start_ms": 0, "duration_ms": -1}, ValueError, "non-negative"),
        ({"name": "a", "start_ms": 0, "duration_ms": 1, "depth": -1}, ValueError, "depth"),
        ({"name": "a", "start_ms": 0, "duration_ms": 1, "depth": 1.0}, ValueError, "depth"),
        ({"name": "a", "start_ms": 0, "duration_ms": 1, "netuid": "1"}, ValueError, "netuid"),
        (object(), TypeError, "expected a mapping"),
    ],
)
def test_invalid_spans_are_rejected(span, error, match):
    with pytest.raises(error, match=match):
        render_flamegraph_svg([span])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"title": None}, TypeError),
        ({"width": 20}, ValueError),
        ({"width": 300.0}, ValueError),
        ({"width": True}, ValueError),
        ({"row_height": 0}, ValueError),
    ],
)
def test_invalid_options_are_rejected(kwargs, error):
    with pytest.raises(error):
        render_flamegraph_svg([], **kwargs)
