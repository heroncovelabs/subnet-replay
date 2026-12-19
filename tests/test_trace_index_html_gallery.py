import re
from html.parser import HTMLParser

import pytest

from subnet_replay.trace_index_html_gallery import GalleryEntry, render_trace_gallery_html


class _Collector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.text = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text.append(data)


def _parse(page):
    parser = _Collector()
    parser.feed(page)
    parser.close()
    return parser


def _entries():
    return [
        GalleryEntry("trace-a", "accepted", 50.0, subnet_uid=76, summary="quote ok"),
        GalleryEntry("trace-b", "rejected", 200.0),
        GalleryEntry("trace-c", "accepted", 0),
    ]


def test_renders_complete_document_with_default_title():
    page = render_trace_gallery_html(_entries())
    assert page.startswith("<!DOCTYPE html>\n")
    assert page.endswith("</html>\n")
    assert "<title>Public Replay Gallery</title>" in page
    assert "<h1>Public Replay Gallery</h1>" in page


def test_custom_title_is_used():
    page = render_trace_gallery_html([], title="Nightly")
    assert "<title>Nightly</title>" in page and "<h1>Nightly</h1>" in page


def test_entries_keep_input_order_with_verdict_badges():
    page = render_trace_gallery_html(_entries())
    assert page.index("trace-a") < page.index("trace-b") < page.index("trace-c")
    items = [attrs["class"] for tag, attrs in _parse(page).tags if tag == "li"]
    assert items == ["entry verdict-accepted", "entry verdict-rejected", "entry verdict-accepted"]
    assert page.count('<span class="badge badge-accepted">accepted</span>') == 2
    assert page.count('<span class="badge badge-rejected">rejected</span>') == 1


def test_filter_controls_show_counts_and_css_hides_other_verdict():
    page = render_trace_gallery_html(_entries())
    assert '<input type="radio" name="verdict" id="filter-all" checked>' in page
    assert ">All (3)</label>" in page
    assert ">Accepted (2)</label>" in page
    assert ">Rejected (1)</label>" in page
    assert "#filter-accepted:checked~.gallery .verdict-rejected" in page
    assert "#filter-rejected:checked~.gallery .verdict-accepted" in page


def test_duration_bars_scale_to_slowest_entry():
    page = render_trace_gallery_html(_entries())
    widths = re.findall(r'class="bar-fill" style="width:([0-9.]+)%"', page)
    assert widths == ["25.0", "100.0", "0.0"]
    assert '<span class="duration">50.00 ms</span>' in page


def test_all_zero_durations_render_empty_bars():
    page = render_trace_gallery_html([GalleryEntry("t", "accepted", 0.0), GalleryEntry("u", "rejected", 0)])
    assert re.findall(r"width:([0-9.]+)%", page) == ["0.0", "0.0"]


def test_optional_fields_are_shown_only_when_present():
    page = render_trace_gallery_html(_entries())
    assert page.count('class="subnet"') == 1 and "subnet 76" in page
    assert page.count('class="summary"') == 1 and "quote ok" in page


def test_empty_gallery_shows_placeholder():
    page = render_trace_gallery_html([])
    assert "No traces to show." in page
    assert "<ul" not in page
    assert ">All (0)</label>" in page


def test_accepts_any_iterable_including_generators():
    assert render_trace_gallery_html(iter(_entries())) == render_trace_gallery_html(_entries())


def test_output_is_deterministic():
    assert render_trace_gallery_html(_entries(), title="X") == render_trace_gallery_html(_entries(), title="X")


def test_user_text_is_escaped():
    evil = '<script>alert("x")</script>&\''
    page = render_trace_gallery_html(
        [GalleryEntry(evil, "rejected", 1.0, summary=evil)], title=evil
    )
    assert "<script" not in page
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;&amp;&#x27;" in page
    parsed = _parse(page)
    assert "script" not in {tag for tag, _ in parsed.tags}
    assert "".join(parsed.text).count(evil) == 4  # title, heading, trace id, summary


def test_page_is_self_contained():
    page = render_trace_gallery_html(_entries())
    tags = _parse(page).tags
    assert not [tag for tag, _ in tags if tag in {"script", "link", "img", "iframe"}]
    assert not any("src" in attrs or "href" in attrs for _, attrs in tags)
    assert "http://" not in page and "https://" not in page
    assert "@import" not in page and "url(" not in page


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"trace_id": "", "verdict": "accepted", "duration_ms": 1}, ValueError),
        ({"trace_id": "  ", "verdict": "accepted", "duration_ms": 1}, ValueError),
        ({"trace_id": 7, "verdict": "accepted", "duration_ms": 1}, ValueError),
        ({"trace_id": "t", "verdict": "ACCEPTED", "duration_ms": 1}, ValueError),
        ({"trace_id": "t", "verdict": "pending", "duration_ms": 1}, ValueError),
        ({"trace_id": "t", "verdict": "accepted", "duration_ms": -1}, ValueError),
        ({"trace_id": "t", "verdict": "accepted", "duration_ms": float("nan")}, ValueError),
        ({"trace_id": "t", "verdict": "accepted", "duration_ms": float("inf")}, ValueError),
        ({"trace_id": "t", "verdict": "accepted", "duration_ms": True}, TypeError),
        ({"trace_id": "t", "verdict": "accepted", "duration_ms": "5"}, TypeError),
        ({"trace_id": "t", "verdict": "accepted", "duration_ms": 1, "subnet_uid": "76"}, TypeError),
        ({"trace_id": "t", "verdict": "accepted", "duration_ms": 1, "subnet_uid": False}, TypeError),
        ({"trace_id": "t", "verdict": "accepted", "duration_ms": 1, "summary": None}, TypeError),
    ],
)
def test_invalid_entries_are_rejected(kwargs, error):
    with pytest.raises(error):
        GalleryEntry(**kwargs)


def test_entry_is_immutable():
    entry = GalleryEntry("t", "accepted", 1.0)
    with pytest.raises(AttributeError):
        entry.verdict = "rejected"


@pytest.mark.parametrize("entries", [None, "trace", b"trace"])
def test_invalid_entries_argument(entries):
    with pytest.raises(TypeError):
        render_trace_gallery_html(entries)


def test_non_entry_items_are_rejected():
    with pytest.raises(TypeError, match="entry 1"):
        render_trace_gallery_html([GalleryEntry("t", "accepted", 1.0), {"trace_id": "u"}])


def test_title_must_be_str():
    with pytest.raises(TypeError):
        render_trace_gallery_html([], title=None)
