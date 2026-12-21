import math
from types import SimpleNamespace

import pytest

from subnet_replay.acceptance_window_utilization import (
    DEFAULT_WINDOW_S,
    WindowUtilizationReport,
    analyze_window_utilization,
    render_markdown,
)

WINDOW = 1000


def settled(delivery_id, opened, latency):
    return {
        "delivery_id": delivery_id,
        "window_opened_at": opened,
        "disposition": "settled",
        "disposed_at": opened + latency,
    }


def auto_closed(delivery_id, opened, latency=WINDOW):
    return {
        "delivery_id": delivery_id,
        "window_opened_at": opened,
        "disposition": "auto_closed",
        "disposed_at": opened + latency,
    }


def still_open(delivery_id, opened):
    return {"delivery_id": delivery_id, "window_opened_at": opened, "disposition": "window_open"}


def test_mixed_dispositions_summary():
    deliveries = [
        settled("public-repo-1", 100, 100),
        settled("public-repo-2", 200, 300),
        settled("private-repo-1", 300, 200),
        settled("private-repo-2", 400, 400),
        auto_closed("public-repo-3", 500),
        still_open("public-repo-4", 600),
    ]
    report = analyze_window_utilization(deliveries, WINDOW)
    assert report.delivery_count == 6
    assert (report.settled_count, report.auto_closed_count, report.open_count) == (4, 1, 1)
    assert report.settle_rate == pytest.approx(0.8)
    assert (report.p50_s, report.p90_s, report.p99_s, report.max_s) == (200.0, 400.0, 400.0, 400.0)
    assert report.mean_utilization == pytest.approx(0.25)
    assert report.window_s == 1000.0


def test_report_is_order_independent():
    deliveries = [settled(f"d{i}", i * 10, i * 7) for i in range(20)] + [auto_closed("x", 5)]
    forward = analyze_window_utilization(deliveries, WINDOW)
    backward = analyze_window_utilization(list(reversed(deliveries)), WINDOW)
    assert forward == backward
    assert forward.to_dict() == backward.to_dict()


def test_nearest_rank_percentiles():
    deliveries = [settled(f"d{i}", 0, i) for i in range(1, 101)]
    report = analyze_window_utilization(deliveries, WINDOW)
    assert (report.p50_s, report.p90_s, report.p99_s, report.max_s) == (50.0, 90.0, 99.0, 100.0)


def test_empty_input_has_no_statistics():
    report = analyze_window_utilization([], WINDOW)
    assert report.delivery_count == 0
    assert report.settle_rate is None
    assert report.p50_s is None and report.max_s is None
    assert report.mean_utilization is None


def test_only_open_deliveries_have_no_rate():
    report = analyze_window_utilization([still_open("a", 1), still_open("b", 2)], WINDOW)
    assert report.open_count == 2
    assert report.settle_rate is None


def test_all_auto_closed():
    report = analyze_window_utilization([auto_closed("a", 0), auto_closed("b", 0, WINDOW + 5)], WINDOW)
    assert report.settle_rate == 0.0
    assert report.max_s is None


def test_window_boundaries_are_inclusive():
    report = analyze_window_utilization(
        [settled("a", 0, 0), settled("b", 0, WINDOW), auto_closed("c", 0, WINDOW)], WINDOW
    )
    assert report.settled_count == 2
    assert report.max_s == float(WINDOW)
    assert report.mean_utilization == pytest.approx(0.5)


def test_default_window_and_none_disposed_at_for_open():
    delivery = still_open("a", 0)
    delivery["disposed_at"] = None
    report = analyze_window_utilization([delivery, settled("b", 0, 43200)])
    assert report.window_s == float(DEFAULT_WINDOW_S)
    assert report.mean_utilization == pytest.approx(0.5)


def test_accepts_objects_and_generators():
    objects = (SimpleNamespace(**settled(f"d{i}", 0, 10 * i)) for i in range(1, 4))
    report = analyze_window_utilization(objects, WINDOW)
    assert report.settled_count == 3
    assert report.p50_s == 20.0


def test_to_dict_key_order():
    report = analyze_window_utilization([settled("a", 0, 10)], WINDOW)
    assert list(report.to_dict()) == [
        "window_s",
        "delivery_count",
        "settled_count",
        "auto_closed_count",
        "open_count",
        "settle_rate",
        "p50_s",
        "p90_s",
        "p99_s",
        "max_s",
        "mean_utilization",
    ]
    assert isinstance(report, WindowUtilizationReport)


def test_render_markdown_is_signed_and_neutral():
    report = analyze_window_utilization([settled("a", 0, 250), auto_closed("b", 0)], WINDOW)
    text = render_markdown(report)
    assert text.startswith("## Acceptance window utilization\n")
    assert "- Settle rate: 50.0%" in text
    assert "- Mean window utilization: 25.0%" in text
    assert "250.00 s" in text
    assert text.endswith("The Ormas team\n")


def test_render_markdown_empty_report():
    text = render_markdown(analyze_window_utilization([], WINDOW))
    assert "- Settle rate: n/a" in text
    assert "n/a / n/a / n/a / n/a" in text


@pytest.mark.parametrize("window", [0, -1, math.inf, math.nan, True, "86400", None])
def test_invalid_window(window):
    with pytest.raises(ValueError):
        analyze_window_utilization([], window)


@pytest.mark.parametrize("deliveries", [None, "abc", b"abc", {"delivery_id": "a"}, 42])
def test_invalid_deliveries_container(deliveries):
    with pytest.raises(TypeError):
        analyze_window_utilization(deliveries, WINDOW)


@pytest.mark.parametrize("item", [None, "x", 3, 1.5])
def test_invalid_delivery_item(item):
    with pytest.raises(TypeError):
        analyze_window_utilization([item], WINDOW)


@pytest.mark.parametrize(
    "delivery, message",
    [
        ({**settled("a", 0, 1), "delivery_id": ""}, "delivery_id"),
        ({**settled("a", 0, 1), "delivery_id": 7}, "delivery_id"),
        ({**settled("a", 0, 1), "disposition": "rejected"}, "disposition"),
        ({"delivery_id": "a", "disposition": "settled", "disposed_at": 1}, "window_opened_at"),
        ({**settled("a", 0, 1), "window_opened_at": -1}, "non-negative"),
        ({**settled("a", 0, 1), "window_opened_at": True}, "epoch seconds"),
        ({**settled("a", 0, 1), "disposed_at": math.nan}, "finite"),
        ({**settled("a", 0, 1), "disposed_at": None}, "requires disposed_at"),
        ({**auto_closed("a", 0), "disposed_at": None}, "requires disposed_at"),
        ({**still_open("a", 0), "disposed_at": 5}, "must not have disposed_at"),
        (settled("a", 100, -1), "precedes"),
        (settled("a", 0, WINDOW + 1), "settled after"),
        (auto_closed("a", 0, WINDOW - 1), "auto_closed before"),
    ],
)
def test_malformed_delivery(delivery, message):
    with pytest.raises(ValueError, match=message):
        analyze_window_utilization([delivery], WINDOW)


def test_duplicate_delivery_id():
    with pytest.raises(ValueError, match="duplicate"):
        analyze_window_utilization([settled("a", 0, 1), auto_closed("a", 0)], WINDOW)
