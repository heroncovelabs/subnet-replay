from dataclasses import FrozenInstanceError, dataclass
from datetime import datetime, timedelta, timezone

import pytest

from subnet_replay.cohort_acceptance_trend import (
    CohortTrendRow,
    compute_acceptance_trends,
    render_trend_markdown,
)

T0 = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())
DAY = 86400
HOUR = 3600


def ev(cohort, offset, accepted):
    return {"cohort": cohort, "timestamp": T0 + offset, "accepted": accepted}


def day_events(cohort, day, accepted, rejected):
    return [ev(cohort, day * DAY + i, True) for i in range(accepted)] + [
        ev(cohort, day * DAY + 100 + i, False) for i in range(rejected)
    ]


@dataclass
class Event:
    cohort: str
    timestamp: object
    accepted: bool


def test_daily_trend_happy_path_flags_regression():
    events = day_events("c-a", 0, 9, 1) + day_events("c-a", 1, 8, 2) + day_events("c-a", 2, 5, 5)
    [row] = compute_acceptance_trends(events)
    assert row.cohort == "c-a"
    assert row.buckets == ("2026-12-01", "2026-12-02", "2026-12-03")
    assert row.totals == (10, 10, 10)
    assert row.accepted == (9, 8, 5)
    assert row.rates == (0.9, 0.8, 0.5)
    assert row.max_drop_pp == pytest.approx(30.0)
    assert row.max_drop_bucket == "2026-12-03"
    assert row.regression is True
    assert row.sparkline == "@#+"
    assert (row.total_events, row.total_accepted) == (30, 22)


def test_cohorts_sorted_and_independent():
    events = day_events("zeta", 0, 1, 0) + day_events("alpha", 0, 0, 1) + day_events("zeta", 1, 1, 0)
    rows = compute_acceptance_trends(events)
    assert [row.cohort for row in rows] == ["alpha", "zeta"]
    assert rows[0].rates == (0.0,)
    assert rows[0].sparkline == "."
    assert rows[1].rates == (1.0, 1.0)
    assert rows[1].max_drop_pp == 0.0
    assert rows[1].max_drop_bucket is None
    assert rows[1].regression is False


def test_exactly_ten_point_drop_is_not_regression():
    events = day_events("c", 0, 6, 4) + day_events("c", 1, 5, 5)
    [row] = compute_acceptance_trends(events)
    assert row.max_drop_pp == pytest.approx(10.0)
    assert row.regression is False


def test_just_over_ten_point_drop_is_regression():
    events = day_events("c", 0, 600, 400) + day_events("c", 1, 499, 501)
    [row] = compute_acceptance_trends(events)
    assert row.max_drop_pp == pytest.approx(10.1)
    assert row.regression is True


def test_rising_rate_is_not_regression():
    events = day_events("c", 0, 1, 9) + day_events("c", 1, 9, 1)
    [row] = compute_acceptance_trends(events)
    assert row.max_drop_pp == 0.0
    assert row.regression is False


def test_hourly_buckets():
    events = [ev("c", 0, True), ev("c", 59 * 60, True), ev("c", HOUR, False), ev("c", HOUR + 10, True)]
    [row] = compute_acceptance_trends(events, bucket="hour")
    assert row.buckets == ("2026-12-01T00:00Z", "2026-12-01T01:00Z")
    assert row.totals == (2, 2)
    assert row.rates == (1.0, 0.5)
    assert row.regression is True
    assert row.max_drop_bucket == "2026-12-01T01:00Z"


def test_gap_buckets_are_filled_and_skipped_for_drops():
    events = day_events("c", 0, 1, 0) + day_events("c", 2, 0, 1)
    [row] = compute_acceptance_trends(events)
    assert row.buckets == ("2026-12-01", "2026-12-02", "2026-12-03")
    assert row.totals == (1, 0, 1)
    assert row.rates == (1.0, None, 0.0)
    assert row.sparkline == "@_."
    assert row.max_drop_pp == pytest.approx(100.0)
    assert row.max_drop_bucket == "2026-12-03"


def test_rolling_window_smooths_rates():
    events = day_events("c", 0, 10, 0) + day_events("c", 1, 10, 0) + day_events("c", 2, 0, 10)
    [daily] = compute_acceptance_trends(events)
    [rolling] = compute_acceptance_trends(events, window=3)
    assert daily.rates == (1.0, 1.0, 0.0)
    assert rolling.rates == pytest.approx((1.0, 1.0, 2 / 3))
    assert rolling.max_drop_pp == pytest.approx(100 / 3)
    assert rolling.regression is True


def test_rolling_window_bridges_gaps():
    events = day_events("c", 0, 1, 1) + day_events("c", 2, 1, 0)
    [row] = compute_acceptance_trends(events, window=2)
    assert row.rates == (0.5, 0.5, 1.0)


def test_objects_datetimes_and_float_timestamps():
    base = datetime(2026, 12, 1, 23, 30)
    events = [
        Event("c", base, True),
        Event("c", base.replace(tzinfo=timezone.utc) + timedelta(hours=1), False),
        Event("c", T0 + 0.75, True),
    ]
    [row] = compute_acceptance_trends(events)
    assert row.buckets == ("2026-12-01", "2026-12-02")
    assert row.totals == (2, 1)
    assert row.rates == (1.0, 0.0)


def test_input_order_does_not_matter():
    events = day_events("a", 0, 3, 1) + day_events("b", 1, 1, 3) + day_events("a", 1, 1, 1)
    assert compute_acceptance_trends(events) == compute_acceptance_trends(list(reversed(events)))


def test_empty_events():
    assert compute_acceptance_trends([]) == []
    assert compute_acceptance_trends(iter([])) == []


def test_row_is_frozen():
    [row] = compute_acceptance_trends(day_events("c", 0, 1, 0))
    assert isinstance(row, CohortTrendRow)
    with pytest.raises(FrozenInstanceError):
        row.cohort = "other"


@pytest.mark.parametrize("bucket", ["week", "Day", "", None])
def test_invalid_bucket(bucket):
    with pytest.raises(ValueError, match="bucket"):
        compute_acceptance_trends([], bucket=bucket)


@pytest.mark.parametrize("window", [0, -1, 1.5, True, "2"])
def test_invalid_window(window):
    with pytest.raises(ValueError, match="window"):
        compute_acceptance_trends([], window=window)


@pytest.mark.parametrize("events", [None, "abc", {"cohort": "c"}])
def test_invalid_events_container(events):
    with pytest.raises(TypeError):
        compute_acceptance_trends(events)


@pytest.mark.parametrize(
    "event, message",
    [
        ({"timestamp": T0, "accepted": True}, "cohort"),
        ({"cohort": "c", "accepted": True}, "timestamp"),
        ({"cohort": "c", "timestamp": T0}, "accepted"),
        ({"cohort": "", "timestamp": T0, "accepted": True}, "cohort"),
        ({"cohort": 7, "timestamp": T0, "accepted": True}, "cohort"),
        ({"cohort": "c", "timestamp": T0, "accepted": 1}, "accepted"),
        ({"cohort": "c", "timestamp": "2026-12-01", "accepted": True}, "timestamp"),
        ({"cohort": "c", "timestamp": True, "accepted": True}, "timestamp"),
        ({"cohort": "c", "timestamp": -1, "accepted": True}, "timestamp"),
        ({"cohort": "c", "timestamp": float("nan"), "accepted": True}, "timestamp"),
        ({"cohort": "c", "timestamp": float("inf"), "accepted": True}, "timestamp"),
    ],
)
def test_invalid_events(event, message):
    with pytest.raises(ValueError, match=rf"event 1: .*{message}"):
        compute_acceptance_trends([ev("ok", 0, True), event])


def test_render_markdown_table():
    events = (
        day_events("c-a", 0, 9, 1)
        + day_events("c-a", 1, 8, 2)
        + day_events("c-a", 2, 5, 5)
        + day_events("c-b", 1, 1, 1)
    )
    assert render_trend_markdown(compute_acceptance_trends(events)) == (
        "| Cohort | Buckets | Events | Accepted | First | Last | Max drop (pp) | Trend | Status |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |\n"
        "| c-a | 2026-12-01..2026-12-03 | 30 | 22 | 90.0% | 50.0% | 30.0 | `@#+` | REGRESSION @ 2026-12-03 |\n"
        "| c-b | 2026-12-02 | 2 | 1 | 50.0% | 50.0% | 0.0 | `+` | ok |\n"
    )


def test_render_markdown_empty_and_escaping():
    assert render_trend_markdown([]) == (
        "| Cohort | Buckets | Events | Accepted | First | Last | Max drop (pp) | Trend | Status |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |\n"
    )
    [row] = compute_acceptance_trends(day_events("a|b", 0, 1, 0))
    assert "| a\\|b | 2026-12-01 |" in render_trend_markdown([row])


def test_render_is_deterministic_and_ascii():
    events = day_events("x", 0, 3, 1) + day_events("y", 0, 1, 3) + day_events("x", 3, 0, 4)
    first = render_trend_markdown(compute_acceptance_trends(events))
    second = render_trend_markdown(compute_acceptance_trends(list(reversed(events))))
    assert first == second
    assert first.isascii()
