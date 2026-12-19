import decimal
import xml.etree.ElementTree as ET
from decimal import Decimal

import pytest

from subnet_replay.cost_per_accepted_chart import (
    SIZE_BUCKETS,
    SizeBucketMetric,
    render_cost_per_accepted_markdown,
    render_cost_per_accepted_svg,
)

SVG_NS = "{http://www.w3.org/2000/svg}"


def _metrics():
    return [
        SizeBucketMetric("large", Decimal("90"), 3),
        SizeBucketMetric("small", Decimal("0.4"), 4),
        SizeBucketMetric("medium", Decimal("15"), 1),
    ]


def _bars(svg):
    root = ET.fromstring(svg.split("\n", 1)[1])
    return {rect.get("data-bucket"): rect for rect in root.iter(f"{SVG_NS}rect") if rect.get("class") == "bar"}


def _labels(svg):
    root = ET.fromstring(svg.split("\n", 1)[1])
    return [text.text for text in root.iter(f"{SVG_NS}text") if text.get("class") == "bucket-label"]


def test_metric_computes_exact_cost_per_accepted():
    metric = SizeBucketMetric("small", 0.1, 3)
    assert metric.total_cost == Decimal("0.1")
    assert metric.cost_per_accepted == Decimal("0.1") / Decimal(3)
    assert SizeBucketMetric("large", 10, 4).cost_per_accepted == Decimal("2.5")
    assert SizeBucketMetric("medium", Decimal("7"), 0).cost_per_accepted is None


def test_metric_display_label_defaults_to_bucket():
    assert SizeBucketMetric("medium", 1, 1).display_label == "medium"
    assert SizeBucketMetric("medium", 1, 1, label="Mid tier").display_label == "Mid tier"


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"bucket": "huge", "total_cost": 1, "accepted_count": 1}, ValueError),
        ({"bucket": "small", "total_cost": -1, "accepted_count": 1}, ValueError),
        ({"bucket": "small", "total_cost": float("nan"), "accepted_count": 1}, ValueError),
        ({"bucket": "small", "total_cost": float("inf"), "accepted_count": 1}, ValueError),
        ({"bucket": "small", "total_cost": Decimal("Infinity"), "accepted_count": 1}, ValueError),
        ({"bucket": "small", "total_cost": "1", "accepted_count": 1}, TypeError),
        ({"bucket": "small", "total_cost": True, "accepted_count": 1}, TypeError),
        ({"bucket": "small", "total_cost": 1, "accepted_count": -1}, ValueError),
        ({"bucket": "small", "total_cost": 1, "accepted_count": True}, ValueError),
        ({"bucket": "small", "total_cost": 1, "accepted_count": 1.0}, ValueError),
        ({"bucket": "small", "total_cost": 1, "accepted_count": 1, "label": 5}, TypeError),
    ],
)
def test_metric_rejects_invalid_values(kwargs, error):
    with pytest.raises(error):
        SizeBucketMetric(**kwargs)


def test_svg_is_well_formed_and_self_contained():
    svg = render_cost_per_accepted_svg(_metrics())
    assert svg.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<svg ')
    assert svg.endswith("</svg>\n")
    ET.fromstring(svg.split("\n", 1)[1])
    assert "href" not in svg and "<script" not in svg and "url(" not in svg


def test_svg_orders_buckets_by_size_and_scales_bars():
    svg = render_cost_per_accepted_svg(_metrics())
    assert _labels(svg) == list(SIZE_BUCKETS)
    bars = _bars(svg)
    # cost per accepted: small 0.1, medium 15, large 30 -> large is the tallest bar
    assert bars["large"].get("height") == "230"
    assert bars["large"].get("y") == "50"
    assert bars["medium"].get("height") == "115"
    assert bars["small"].get("height") == "0.77"
    assert "30.0000 USD" in svg and "15.0000 USD" in svg and "0.1000 USD" in svg
    assert "max 30.0000 USD per accepted outcome" in svg


def test_svg_shows_na_without_bar_when_nothing_accepted():
    svg = render_cost_per_accepted_svg([SizeBucketMetric("small", 5, 0), SizeBucketMetric("large", 8, 2)])
    bars = _bars(svg)
    assert set(bars) == {"large"}
    assert ">n/a</text>" in svg
    assert _labels(svg) == ["small", "large"]


def test_svg_all_zero_cost_draws_flat_bars():
    svg = render_cost_per_accepted_svg([SizeBucketMetric("medium", 0, 3)])
    assert _bars(svg)["medium"].get("height") == "0"
    assert "0.0000 USD" in svg


def test_svg_empty_metrics_render_no_data():
    svg = render_cost_per_accepted_svg([])
    assert "no data" in svg
    assert not _bars(svg)
    ET.fromstring(svg.split("\n", 1)[1])


def test_svg_escapes_labels_and_title():
    svg = render_cost_per_accepted_svg(
        [SizeBucketMetric("small", 1, 1, label='<b>"S" & co\x01</b>')], title="A < B & 'C'"
    )
    assert "<b>" not in svg
    assert "&lt;b&gt;&quot;S&quot; &amp; co�&lt;/b&gt;" in svg
    assert "A &lt; B &amp; &apos;C&apos;" in svg
    root = ET.fromstring(svg.split("\n", 1)[1])
    assert root.find(f"{SVG_NS}title").text == "A < B & 'C'"


def test_mappings_never_leak_private_reserve_fields():
    secret = "reserve-" + "hunter2"
    records = [
        {"bucket": "small", "total_cost": Decimal("1.5"), "accepted_count": 1, "reserve": secret},
        {"bucket": "large", "total_cost": Decimal("12"), "accepted_count": 4, "private_reserve_usd": secret},
    ]
    svg = render_cost_per_accepted_svg(records)
    markdown = render_cost_per_accepted_markdown(records)
    for output in (svg, markdown):
        assert secret not in output
        assert "reserve" not in output
    assert "3.0000 USD" in svg and "1.5000 USD" in svg


def test_mapping_label_is_used_and_missing_fields_rejected():
    svg = render_cost_per_accepted_svg([{"bucket": "medium", "total_cost": 2, "accepted_count": 1, "label": "M"}])
    assert _labels(svg) == ["M"]
    with pytest.raises(ValueError, match="accepted_count"):
        render_cost_per_accepted_svg([{"bucket": "medium", "total_cost": 2}])


@pytest.mark.parametrize("render", [render_cost_per_accepted_svg, render_cost_per_accepted_markdown])
def test_renderers_reject_invalid_inputs(render):
    with pytest.raises(ValueError, match="duplicate bucket"):
        render([SizeBucketMetric("small", 1, 1), {"bucket": "small", "total_cost": 2, "accepted_count": 1}])
    with pytest.raises(TypeError):
        render(None)
    with pytest.raises(TypeError):
        render({"bucket": "small", "total_cost": 1, "accepted_count": 1})
    with pytest.raises(TypeError):
        render([("small", 1, 1)])
    with pytest.raises(TypeError):
        render([], title=None)


def test_markdown_table_with_text_bars():
    markdown = render_cost_per_accepted_markdown(_metrics())
    assert markdown == (
        "## Cost per Accepted Outcome by task size\n"
        "\n"
        "| Bucket | Total cost (USD) | Accepted | Cost per accepted (USD) | Chart |\n"
        "| --- | ---: | ---: | ---: | --- |\n"
        "| small | 0.4000 | 4 | 0.1000 |  |\n"
        "| medium | 15.0000 | 1 | 15.0000 | `##########` |\n"
        "| large | 90.0000 | 3 | 30.0000 | `####################` |\n"
    )


def test_markdown_handles_unaccepted_empty_and_escaping():
    markdown = render_cost_per_accepted_markdown(
        [SizeBucketMetric("small", 2, 0, label="a|b\n<c>")], title="T | <x>"
    )
    assert "## T \\| &lt;x&gt;" in markdown
    assert "| a\\|b &lt;c&gt; | 2.0000 | 0 | n/a |  |" in markdown
    assert "_no data_" in render_cost_per_accepted_markdown([])


def test_output_is_deterministic_and_independent_of_global_decimal_context():
    expected_svg = render_cost_per_accepted_svg(_metrics())
    expected_md = render_cost_per_accepted_markdown(_metrics())
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_DOWN
        assert render_cost_per_accepted_svg(list(reversed(_metrics()))) == expected_svg
        assert render_cost_per_accepted_markdown(list(reversed(_metrics()))) == expected_md
