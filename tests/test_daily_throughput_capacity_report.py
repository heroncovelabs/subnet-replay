import dataclasses
import math
from datetime import date, datetime, timezone
from fractions import Fraction

import pytest

from subnet_replay.daily_throughput_capacity_report import (
    AUDIENCE_PRIVATE_REPO,
    AUDIENCE_PUBLIC_REPO,
    GRADED_LABEL,
    HOURS_PER_DAY,
    MIN_STABLE_SAMPLES,
    SIGNATURE,
    STABILITY_TOLERANCE,
    CapacityReportRow,
    CohortResult,
    DailyThroughputCapacityReport,
    HourlyThroughputRow,
    StabilityRow,
    build_daily_throughput_capacity_report,
    format_daily_throughput_capacity_report,
    render_markdown_report,
    track_stability,
)


def day(day_value, accepted=10, hourly_capacity=2, **extra):
    return {
        "day": day_value,
        "accepted_deliveries": accepted,
        "hourly_capacity": hourly_capacity,
        **extra,
    }


def hour(hour_value, accepted=10, capacity=None, **extra):
    record = {"hour": hour_value, "accepted_deliveries": accepted, **extra}
    if capacity is not None:
        record["capacity"] = capacity
    return record


@dataclasses.dataclass
class DayRecord:
    day: object
    accepted_deliveries: object
    hourly_capacity: object
    daylight_hours: object = HOURS_PER_DAY


@dataclasses.dataclass
class HourRecord:
    hour: object
    accepted_deliveries: object
    capacity: object = None


# --- report model ----------------------------------------------------------


def test_build_report_returns_typed_rows_in_day_order():
    report = build_daily_throughput_capacity_report(
        [day("2026-01-02", 6, 1), day("2026-01-01", 8, 2)],
        [hour(5, 3, 1), hour(1, 2)],
    )

    assert isinstance(report, DailyThroughputCapacityReport)
    assert report.title == "Daily throughput capacity report"
    assert report.audience == AUDIENCE_PUBLIC_REPO
    assert [row.day for row in report.rows] == ["2026-01-01", "2026-01-02"]
    assert isinstance(report.rows[0], CapacityReportRow)
    assert report.rows[0] == CapacityReportRow(
        day="2026-01-01",
        accepted_deliveries=8,
        hourly_capacity=Fraction(2),
        daylight_hours=Fraction(24),
        daily_capacity=Fraction(48),
        utilization=Fraction(1, 6),
    )
    assert [row.hour for row in report.hourly_rows] == [1, 5]
    assert isinstance(report.hourly_rows[0], HourlyThroughputRow)
    assert report.hourly_rows[0].capacity is None
    assert report.hourly_rows[0].utilization is None
    assert report.hourly_rows[1].capacity == Fraction(1)
    assert report.hourly_rows[1].utilization == Fraction(3)


def test_report_totals_busiest_and_peak_properties():
    report = build_daily_throughput_capacity_report(
        [day("2026-01-01", 4, 1), day("2026-01-02", 6, 1)]
    )

    assert report.total_deliveries == 10
    assert report.total_capacity == Fraction(48)
    assert report.overall_utilization == Fraction(5, 24)
    assert report.busiest_day is report.rows[1]
    assert report.peak_utilization_day is report.rows[1]


def test_busiest_and_peak_ties_choose_earliest_day():
    report = build_daily_throughput_capacity_report(
        [day("2026-01-03", 6, 1), day("2026-01-01", 6, 1), day("2026-01-02", 6, 1)]
    )

    assert report.busiest_day is report.rows[0]
    assert report.peak_utilization_day is report.rows[0]


def test_row_headroom_and_over_capacity_property():
    report = build_daily_throughput_capacity_report(
        [day("2026-01-01", 50, 1), day("2026-01-02", 10, 1)]
    )

    assert report.rows[0].headroom == Fraction(-26)
    assert report.rows[0].is_over_capacity
    assert report.rows[1].headroom == Fraction(14)
    assert not report.rows[1].is_over_capacity


def test_report_to_dict_has_stable_keys_and_plain_values():
    report = build_daily_throughput_capacity_report(
        [day("2026-01-01", 12, 1)], [hour(2, 4, 2)]
    )
    payload = report.to_dict()

    assert list(payload) == ["title", "audience", "rows", "hourly_rows"]
    assert payload["rows"][0] == {
        "day": "2026-01-01",
        "accepted_deliveries": 12,
        "hourly_capacity": "1",
        "daylight_hours": "24",
        "daily_capacity": "24",
        "utilization": "0.5",
    }
    assert payload["hourly_rows"][0] == {
        "hour": 2,
        "accepted_deliveries": 4,
        "capacity": "2",
        "utilization": "2",
    }


def test_report_is_frozen():
    report = build_daily_throughput_capacity_report([day("2026-01-01", 1, 1)])

    with pytest.raises(dataclasses.FrozenInstanceError):
        report.title = "changed"
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.rows[0].day = "2026-01-02"


# --- input forms -----------------------------------------------------------


def test_objects_are_accepted_like_mappings():
    from_objects = build_daily_throughput_capacity_report(
        [DayRecord("2026-01-01", 9, 2, 12)], [HourRecord(3, 4, 2)]
    )
    from_mappings = build_daily_throughput_capacity_report(
        [day("2026-01-01", 9, 2, daylight_hours=12)], [hour(3, 4, 2)]
    )

    assert from_objects == from_mappings


def test_accepted_alias_and_keyed_mappings_are_accepted():
    report = build_daily_throughput_capacity_report(
        [
            {"day": "2026-01-02", "accepted": 3, "hourly_capacity": 1},
            {"day": "2026-01-01", "accepted": 2, "hourly_capacity": 1},
        ],
        {4: {"accepted": 5, "capacity": 2}, 1: 1},
    )

    assert [(row.day, row.accepted_deliveries) for row in report.rows] == [
        ("2026-01-01", 2),
        ("2026-01-02", 3),
    ]
    keyed = build_daily_throughput_capacity_report(
        {"2026-01-01": {"accepted": 4, "hourly_capacity": 1}}
    )
    assert keyed.rows[0].accepted_deliveries == 4
    assert [(row.hour, row.accepted_deliveries) for row in report.hourly_rows] == [
        (1, 1),
        (4, 5),
    ]


def test_generators_and_explicit_none_hourly_are_accepted():
    dailies = (den for den in [day("2026-01-01", 2, 1)])
    report = build_daily_throughput_capacity_report(dailies, None)

    assert len(report.rows) == 1
    assert report.hourly_rows == ()


def test_dates_and_datetimes_are_normalised_to_utc_iso_days():
    utc_day = datetime(2026, 1, 1, 23, 30, tzinfo=timezone.utc)
    shifted_day = datetime(2026, 1, 2, 1, 30, tzinfo=timezone.utc)
    report = build_daily_throughput_capacity_report(
        [day(utc_day, 1, 1), day(shifted_day, 2, 1), day(date(2026, 1, 3), 3, 1)]
    )

    assert [row.day for row in report.rows] == [
        "2026-01-01",
        "2026-01-02",
        "2026-01-03",
    ]


# --- formatting ------------------------------------------------------------


def test_happy_path_markdown_report_contains_deliveries_capacity_and_signature():
    rendered = format_daily_throughput_capacity_report(
        [day("2026-01-02", 5, 1), day("2026-01-01", 12, 1)],
        [hour(3, 4, 2), hour(1, 7)],
    )

    assert rendered.startswith("# Daily throughput capacity report\n\n")
    assert f"**{GRADED_LABEL}:** {AUDIENCE_PUBLIC_REPO}" in rendered
    assert f"{AUDIENCE_PUBLIC_REPO}, {AUDIENCE_PRIVATE_REPO}" in rendered
    assert "**Daily accepted deliveries:** 17 accepted deliveries across 2 days" in rendered
    assert "**Capacity utilization:** 35.42%" in rendered
    assert "**Busiest day:** 2026-01-01 (12 accepted deliveries)" in rendered
    assert "**Peak utilization:** 2026-01-01 (50.00%)" in rendered
    assert "| 2026-01-01 | 12 | 24 | 50.00% |" in rendered
    assert "| 2026-01-02 | 5 | 24 | 20.83% |" in rendered
    assert "| 01:00 | 7 | n/a | n/a |" in rendered
    assert "| 03:00 | 4 | 2 | 200.00% |" in rendered
    assert "**Hourly accepted deliveries:** 11 accepted deliveries across 2 hours" in rendered
    assert rendered.rstrip().endswith(f"— {SIGNATURE}")
    assert rendered.endswith("\n")


def test_format_is_deterministic_and_independent_of_input_order():
    dailies = [day("2026-01-02", 5, 2), day("2026-01-01", 9, 1)]
    hours = [hour(4, 3, 1), hour(1, 8, 2)]
    expected = format_daily_throughput_capacity_report(dailies, hours)

    assert format_daily_throughput_capacity_report(reversed(dailies), reversed(hours)) == expected
    assert format_daily_throughput_capacity_report(dailies, hours) == expected


def test_audience_title_and_hourly_options_change_only_requested_parts():
    dailies, hours = [day("2026-01-01", 4, 1)], [hour(2, 1, 1)]

    private = format_daily_throughput_capacity_report(
        dailies, hours, audience=AUDIENCE_PRIVATE_REPO
    )
    assert f"**{GRADED_LABEL}:** {AUDIENCE_PRIVATE_REPO}" in private

    omitted = format_daily_throughput_capacity_report(dailies, hours, include_hourly=False)
    assert "### Hourly throughput" not in omitted

    zero = format_daily_throughput_capacity_report(dailies, hours, top_hours=0)
    assert "_Hourly detail omitted._" in zero

    titled = format_daily_throughput_capacity_report(
        dailies, hours, title="  Nightly   capacity  "
    )
    assert titled.startswith("# Nightly capacity\n")


def test_top_hours_limits_busiest_rows_with_stable_ties():
    dailies = []
    hours = [
        {"hour": 3, "accepted_deliveries": 9},
        {"hour": 1, "accepted_deliveries": 5},
        {"hour": 2, "accepted_deliveries": 5},
        {"hour": 4, "accepted_deliveries": 1},
    ]
    rendered = format_daily_throughput_capacity_report(dailies, hours, top_hours=2)

    table_rows = [line for line in rendered.splitlines() if line.startswith("| ")][2:]
    assert table_rows == [
        "| 03:00 | 9 | n/a | n/a |",
        "| 01:00 | 5 | n/a | n/a |",
    ]


def test_empty_inputs_render_placeholder_sections():
    rendered = format_daily_throughput_capacity_report([], [])

    assert "**Daily accepted deliveries:** 0 accepted deliveries across 0 days" in rendered
    assert "**Capacity utilization:** n/a" in rendered
    assert "_No daily throughput records._" in rendered
    assert "_No hourly throughput records._" in rendered


def test_render_markdown_report_renders_existing_report():
    report = build_daily_throughput_capacity_report([day("2026-01-01", 2, 1)], [])

    assert render_markdown_report(report) == format_daily_throughput_capacity_report(
        [day("2026-01-01", 2, 1)], []
    )


def test_decimal_capacity_and_fractional_daylight_hours_are_exact():
    report = build_daily_throughput_capacity_report(
        [day("2026-01-01", 5, 1, daylight_hours=2.5)]
    )

    assert report.rows[0].daily_capacity == Fraction(5, 2)
    assert report.rows[0].headroom == Fraction(-5, 2)
    rendered = format_daily_throughput_capacity_report(
        [day("2026-01-01", 5, 1, daylight_hours=2.5)]
    )
    assert "| 2026-01-01 | 5 | 2.5 | 200.00% |" in rendered


def test_capacity_can_be_a_float():
    report = build_daily_throughput_capacity_report([day("2026-01-01", 3, 0.5)])

    assert report.rows[0].daily_capacity == Fraction(12)


def test_float_capacity_uses_shortest_decimal_representation():
    report = build_daily_throughput_capacity_report(
        [day("2026-01-01", 1, 0.1, daylight_hours=1)]
    )

    assert report.rows[0].daily_capacity == Fraction(1, 10)
    assert "| 2026-01-01 | 1 | 0.1 | 1000.00% |" in format_daily_throughput_capacity_report(
        [day("2026-01-01", 1, 0.1, daylight_hours=1)]
    )


# --- report validation -----------------------------------------------------


@pytest.mark.parametrize("daily", [None, "daily", b"daily", 42, {"2026-01-01"}])
def test_report_rejects_non_iterable_daily(daily):
    with pytest.raises(TypeError):
        format_daily_throughput_capacity_report(daily)


@pytest.mark.parametrize("bad", [None, "row", 7, 1.5])
def test_report_rejects_non_record_daily(bad):
    with pytest.raises(TypeError):
        format_daily_throughput_capacity_report([bad])


def test_report_accepts_object_daily_and_hourly_records():
    report = build_daily_throughput_capacity_report(
        [DayRecord("2026-01-01", 5, 2)], [HourRecord(2, 1, 2)]
    )
    assert report.rows[0].accepted_deliveries == 5
    assert report.hourly_rows[0].hour == 2


@pytest.mark.parametrize(
    "record",
    [
        {"accepted_deliveries": 1, "hourly_capacity": 1},
        {"day": "2026-01-01", "hourly_capacity": 1},
        {"day": "2026-01-01", "accepted_deliveries": 1},
        {"day": None, "accepted_deliveries": 1, "hourly_capacity": 1},
    ],
)
def test_report_rejects_missing_daily_fields(record):
    with pytest.raises(ValueError, match="missing"):
        format_daily_throughput_capacity_report([record])


@pytest.mark.parametrize("value", ["", "2026-1-1", "2026-02-30", "2026-01-01T00:00:00", 20260101])
def test_report_rejects_invalid_days(value):
    with pytest.raises(ValueError, match="day"):
        format_daily_throughput_capacity_report([day(value)])


def test_report_rejects_duplicate_days_and_hours():
    with pytest.raises(ValueError, match="duplicate day"):
        format_daily_throughput_capacity_report([day("2026-01-01"), day("2026-01-01")])
    with pytest.raises(ValueError, match="duplicate hour"):
        format_daily_throughput_capacity_report([], [hour(1), hour(1)])


@pytest.mark.parametrize("value", [-1, 1.5, True, "1", None])
def test_report_rejects_invalid_accepted_counts(value):
    with pytest.raises(ValueError, match="accepted_deliveries"):
        format_daily_throughput_capacity_report([day("2026-01-01", value)])


@pytest.mark.parametrize("value", [0, -1, 0.0, float("nan"), float("inf"), True, "1", None])
def test_report_rejects_invalid_hourly_capacity(value):
    with pytest.raises(ValueError, match="hourly_capacity"):
        format_daily_throughput_capacity_report([day("2026-01-01", 1, value)])


@pytest.mark.parametrize("value", [0, -2, 25, True, "3", None])
def test_report_rejects_invalid_daylight_hours(value):
    with pytest.raises(ValueError, match="daylight_hours"):
        format_daily_throughput_capacity_report(
            [day("2026-01-01", 1, 1, daylight_hours=value)]
        )


@pytest.mark.parametrize("value", [-1, 24, 1.5, True, "2", None])
def test_report_rejects_invalid_hours(value):
    with pytest.raises(ValueError, match="hour"):
        format_daily_throughput_capacity_report([], [hour(value)])


@pytest.mark.parametrize("hourly", [None, "x", 3])
def test_report_accepts_none_but_rejects_non_iterable_hourly(hourly):
    if hourly is None:
        assert build_daily_throughput_capacity_report([], hourly).hourly_rows == ()
    else:
        with pytest.raises(TypeError):
            format_daily_throughput_capacity_report([], hourly)


@pytest.mark.parametrize("bad", [None, "x", 4, 1.5])
def test_report_rejects_non_record_hourly(bad):
    with pytest.raises(TypeError):
        format_daily_throughput_capacity_report([], [bad])


@pytest.mark.parametrize(
    "record",
    [
        {"accepted_deliveries": 1},
        {"hour": 1},
        {"hour": None, "accepted_deliveries": 1},
        {"hour": 1, "accepted_deliveries": None},
    ],
)
def test_report_rejects_missing_hourly_fields(record):
    with pytest.raises(ValueError, match="missing"):
        format_daily_throughput_capacity_report([], [record])


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "1"])
def test_report_rejects_invalid_hourly_capacity_on_hourly_records(value):
    with pytest.raises(ValueError, match="capacity"):
        format_daily_throughput_capacity_report([], [hour(1, 1, capacity=value)])


def test_report_rejects_unknown_fields_without_leaking_values():
    unexpected = "ignored-value"
    with pytest.raises(ValueError, match="unknown"):
        format_daily_throughput_capacity_report([day("2026-01-01", extra=unexpected)])
    with pytest.raises(ValueError, match="unknown"):
        format_daily_throughput_capacity_report([], [hour(1, extra=unexpected)])


@pytest.mark.parametrize("audience", ["internal", "", "PUBLIC repo", 3])
def test_report_rejects_unknown_audience(audience):
    with pytest.raises(ValueError, match="audience"):
        format_daily_throughput_capacity_report([], audience=audience)


@pytest.mark.parametrize("title", ["", "   ", None, 3])
def test_report_rejects_invalid_title(title):
    with pytest.raises(ValueError, match="title"):
        format_daily_throughput_capacity_report([], title=title)


@pytest.mark.parametrize("top_hours", [-1, 25])
def test_report_rejects_out_of_range_top_hours(top_hours):
    with pytest.raises(ValueError, match="top_hours"):
        format_daily_throughput_capacity_report([], top_hours=top_hours)


@pytest.mark.parametrize("top_hours", [True, 1.5, "2"])
def test_report_rejects_wrong_type_top_hours(top_hours):
    with pytest.raises(TypeError, match="top_hours"):
        format_daily_throughput_capacity_report([], top_hours=top_hours)


@pytest.mark.parametrize("include_hourly", [1, "yes", None])
def test_report_rejects_non_bool_include_hourly(include_hourly):
    with pytest.raises(TypeError, match="include_hourly"):
        format_daily_throughput_capacity_report([], include_hourly=include_hourly)


def test_render_markdown_report_validates_its_argument():
    with pytest.raises(TypeError):
        render_markdown_report("not a report")
    with pytest.raises(ValueError):
        render_markdown_report(build_daily_throughput_capacity_report([]), top_hours=25)


# --- cohort stability tracker ---------------------------------------------


def test_track_stability_computes_rounded_rates_and_sorted_rows():
    rows = track_stability(
        [
            CohortResult("rust", 2, 3),
            CohortResult("python", 1, 3),
            CohortResult("go", 3, 3),
        ]
    )

    assert rows == [
        StabilityRow("go", 1.0, False, True),
        StabilityRow("python", 0.3333, False, True),
        StabilityRow("rust", 0.6667, True, True),
    ]


def test_track_stability_marks_mean_boundary_stable_and_outside_unstable():
    rows = track_stability(
        [CohortResult("low", 2, 5), CohortResult("mid", 3, 5), CohortResult("high", 4, 5)]
    )

    assert rows == [
        StabilityRow("high", 0.8, False, False),
        StabilityRow("low", 0.4, False, False),
        StabilityRow("mid", 0.6, True, False),
    ]

    outside = track_stability(
        [CohortResult("a", 0, 10), CohortResult("b", 5, 10), CohortResult("c", 9, 10)]
    )
    assert [row.stable for row in outside] == [False, True, False]


def test_track_stability_exact_five_samples_is_not_drift():
    rows = track_stability([CohortResult("a", 1, 2), CohortResult("b", 1, 2)])

    assert all(row.drift for row in rows)
    assert all(row.stable for row in rows)
    exact = track_stability([CohortResult("a", 2, 5), CohortResult("b", 3, 5)])
    assert all(not row.drift for row in exact)
    assert not any(row.stable for row in exact)
    assert MIN_STABLE_SAMPLES == 5
    assert STABILITY_TOLERANCE == 0.05


def test_track_stability_drift_threshold_is_strictly_below_five():
    rows = track_stability([CohortResult("a", 1, 4), CohortResult("b", 2, 4)])

    assert all(row.drift for row in rows)


def test_track_stability_empty_and_mapping_inputs():
    assert track_stability([]) == []
    rows = track_stability([{"language": "z", "accepted": 1, "total": 2}])
    assert rows == [StabilityRow("z", 0.5, True, True)]


@pytest.mark.parametrize("total", [0, -1, True, 1.5, "2"])
def test_cohort_result_rejects_non_positive_or_invalid_total(total):
    with pytest.raises(ValueError):
        CohortResult("python", 0, total)


def test_cohort_result_rejects_invalid_language_and_accepted():
    for args in [("", 0, 1), (" ", 0, 1), (1, 0, 1), ("x", -1, 1), ("x", 2, 1), ("x", True, 1)]:
        with pytest.raises(ValueError):
            CohortResult(*args)


def test_cohort_result_is_frozen():
    result = CohortResult("python", 1, 2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.total = 3


@pytest.mark.parametrize("results", [None, "x", 3])
def test_track_stability_rejects_non_iterable(results):
    with pytest.raises(TypeError):
        track_stability(results)


@pytest.mark.parametrize("bad", [None, "x", 3, 1.5])
def test_track_stability_rejects_non_record_items(bad):
    with pytest.raises(TypeError):
        track_stability([bad])


@pytest.mark.parametrize("item", [{"language": "x", "accepted": 1}, {"language": "", "accepted": 1, "total": 2}])
def test_track_stability_rejects_missing_or_blank_fields(item):
    with pytest.raises(ValueError):
        track_stability([item])


def test_track_stability_rejects_duplicate_languages():
    with pytest.raises(ValueError, match="duplicate"):
        track_stability([CohortResult("python", 1, 2), CohortResult("python", 1, 2)])
