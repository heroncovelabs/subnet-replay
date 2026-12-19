import re
from types import SimpleNamespace

import pytest

from subnet_replay import TraceRecord
from subnet_replay.html_digest_generator import DEFAULT_TITLE, TOP_REGRESSIONS, render_replay_digest_html


def traces():
    return [
        TraceRecord(18, "quote", "d" * 64, 200, 100.0, 0.01),
        {"operation": "quote", "status_code": 200, "latency_ms": 300.0, "cost_usd": 0.02},
        {"method": "submit", "status_code": 503, "latency_ms": 50.0},
        SimpleNamespace(operation="poll", latency_ms=0, error="timeout", cost_usd=0),
    ]


def summary(**extra):
    return {
        "date": "2026-12-19",
        "regressions": [
            {"name": "quote p95", "url": "https://ci.example/runs/1", "delta_pct": 12.5},
            {"name": "submit errors", "url": "runs/2.html", "delta_pct": 40},
        ],
        **extra,
    }


def render(s=None, t=None, **kwargs):
    return render_replay_digest_html(summary() if s is None else s, traces() if t is None else t, **kwargs)


def kpis(page):
    return dict(re.findall(r'<span class="label">([^<]+)</span><span class="value">([^<]+)</span>', page))


def test_document_structure():
    page = render()
    assert page.startswith("<!DOCTYPE html>\n<html lang=\"en\">\n")
    assert page.endswith("</body>\n</html>\n")
    assert f"<title>{DEFAULT_TITLE} - 2026-12-19</title>" in page
    assert f"<h1>{DEFAULT_TITLE}</h1>" in page
    assert '<p class="date">2026-12-19</p>' in page


def test_self_contained_without_external_resources_or_scripts():
    page = render()
    lowered = page.lower()
    assert "<script" not in lowered
    assert "<link" not in lowered
    assert "@import" not in lowered
    assert "src=" not in lowered
    assert "url(" not in lowered
    assert page.count("<style>") == 1
    assert "default-src 'none'" in page


def test_kpi_cards():
    assert kpis(render()) == {
        "Traces": "4",
        "Error rate": "50.0%",
        "p50 latency": "50.00 ms",
        "p95 latency": "300.00 ms",
        "Total cost": "$0.0300",
    }


def test_latency_bars_sorted_and_scaled_to_slowest_p95():
    rows = re.findall(
        r'<tr><td>([^<]+)</td><td class="num">(\d+)</td>.*?width:([\d.]+)%.*?<td class="num">([^<]+)</td></tr>',
        render(),
    )
    assert rows == [
        ("quote", "2", "100.0", "300.00 ms"),
        ("submit", "1", "16.7", "50.00 ms"),
        ("poll", "1", "0.0", "0.00 ms"),
    ]


def test_bars_with_equal_latency_sort_by_name_and_all_zero_has_zero_width():
    page = render(t=[{"operation": "b", "latency_ms": 0}, {"operation": "a", "latency_ms": 0}])
    assert re.findall(r"<tr><td>(\w)</td>", page) == ["a", "b"]
    assert re.findall(r'style="width:([\d.]+)%', page) == ["0.0", "0.0"]


def test_regressions_ranked_by_delta_and_linked():
    page = render()
    items = re.findall(r"<li>(.*?)</li>", page)
    assert items == [
        '<a href="runs/2.html">submit errors</a> <span class="delta">+40.0%</span>',
        '<a href="https://ci.example/runs/1">quote p95</a> <span class="delta">+12.5%</span>',
    ]


def test_regressions_truncated_to_top_n_with_note():
    regressions = [{"name": f"r{i}", "url": f"/r{i}", "delta_pct": i} for i in range(TOP_REGRESSIONS + 2)]
    page = render(summary(regressions=regressions))
    names = re.findall(r'<a href="/r\d">(r\d)</a>', page)
    assert names == ["r6", "r5", "r4", "r3", "r2"]
    assert "2 more regressions not shown." in page
    page = render(summary(regressions=regressions), top_regressions=6)
    assert "1 more regression not shown." in page


def test_regression_ties_break_by_name():
    regressions = [{"name": n, "url": "", "delta_pct": 1.0} for n in ("b", "a", "c")]
    page = render(summary(regressions=regressions))
    assert re.findall(r"<li>(\w) ", page) == ["a", "b", "c"]


@pytest.mark.parametrize(
    "url",
    ["javascript:alert(1)", "JavaScript:alert(1)", "data:text/html,x", " javascript:x", "java\tscript:x", ""],
)
def test_unsafe_urls_are_not_linked(url):
    page = render(summary(regressions=[{"name": "bad", "url": url, "delta_pct": 1}]))
    assert "<a " not in page
    assert '<li>bad <span class="delta">+1.0%</span></li>' in page


def test_untrusted_strings_are_escaped():
    evil = '<script>alert("x")</script>&\''
    escaped = "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;&amp;&#x27;"
    page = render(
        summary(
            date=evil,
            title=evil,
            regressions=[{"name": evil, "url": 'https://x/?a=1&b="><img>', "delta_pct": 3}],
        ),
        [{"operation": evil, "latency_ms": 1}],
    )
    assert "<script" not in page
    assert "<img" not in page
    assert f"<h1>{escaped}</h1>" in page
    assert f"<tr><td>{escaped}</td>" in page
    assert f'<a href="https://x/?a=1&amp;b=&quot;&gt;&lt;img&gt;">{escaped}</a>' in page


def test_empty_traces_and_regressions():
    page = render({"date": "2026-12-19"}, [])
    assert kpis(page) == {
        "Traces": "0",
        "Error rate": "n/a",
        "p50 latency": "n/a",
        "p95 latency": "n/a",
        "Total cost": "$0.0000",
    }
    assert "No traces recorded." in page
    assert "No regressions." in page
    assert "<table" not in page and "<ol" not in page


def test_top_regressions_zero_hides_all():
    page = render(top_regressions=0)
    assert "<ol" not in page
    assert "2 more regressions not shown." in page
    assert "No regressions." not in page


def test_custom_title_and_negative_delta():
    page = render(summary(title="Nightly", regressions=[{"name": "r", "url": "/r", "delta_pct": -2.25}]))
    assert "<h1>Nightly</h1>" in page
    assert '<span class="delta">-2.2%</span>' in page


def test_output_is_deterministic_and_input_order_independent_for_rankings():
    assert render() == render()
    s = summary()
    reordered = dict(s, regressions=list(reversed(s["regressions"])))
    assert render(reordered) == render()


@pytest.mark.parametrize(
    "s, error",
    [
        ([], TypeError),
        ({}, ValueError),
        ({"date": "  "}, ValueError),
        ({"date": "d", "title": 3}, ValueError),
        ({"date": "d", "regressions": "x"}, TypeError),
        ({"date": "d", "regressions": None}, TypeError),
        ({"date": "d", "regressions": [1]}, TypeError),
        ({"date": "d", "regressions": [{"url": "/", "delta_pct": 1}]}, ValueError),
        ({"date": "d", "regressions": [{"name": "n", "delta_pct": 1}]}, TypeError),
        ({"date": "d", "regressions": [{"name": "n", "url": "/"}]}, ValueError),
        ({"date": "d", "regressions": [{"name": "n", "url": "/", "delta_pct": True}]}, TypeError),
        ({"date": "d", "regressions": [{"name": "n", "url": "/", "delta_pct": float("nan")}]}, ValueError),
    ],
)
def test_invalid_summary(s, error):
    with pytest.raises(error):
        render_replay_digest_html(s, [])


@pytest.mark.parametrize(
    "t, error",
    [
        (None, TypeError),
        ("abc", TypeError),
        ({"operation": "x"}, TypeError),
        ([{"latency_ms": 1}], ValueError),
        ([{"operation": "", "latency_ms": 1}], ValueError),
        ([{"operation": "x"}], ValueError),
        ([{"operation": "x", "latency_ms": "1"}], TypeError),
        ([{"operation": "x", "latency_ms": -1}], ValueError),
        ([{"operation": "x", "latency_ms": float("inf")}], ValueError),
        ([{"operation": "x", "latency_ms": 1, "cost_usd": -0.5}], ValueError),
        ([{"operation": "x", "latency_ms": 1, "status_code": "500"}], TypeError),
    ],
)
def test_invalid_traces(t, error):
    with pytest.raises(error):
        render_replay_digest_html({"date": "d"}, t)


@pytest.mark.parametrize("top", [-1, True, 1.5])
def test_invalid_top_regressions(top):
    with pytest.raises(ValueError):
        render(top_regressions=top)
