import dataclasses
import random
from datetime import datetime, timedelta, timezone

import pytest

from subnet_replay.hourly_throughput_capacity_profiler import (
    ACCEPTED_OUTCOMES,
    DEFAULT_PEAK_HOURS,
    ThroughputProfileRecord,
    profileHourlyThroughput,
)

HOUR = 3600
DAY = 24 * HOUR
T0 = 1_700_006_400  # 2023-11-15T00:00:00Z, a UTC midnight
SECRET = "sk-" + "secret" * 4


@dataclasses.dataclass
class Job:
    """Plain object exposing the same fields as a mapping job."""

    completed_at: object
    outcome: object = "accepted"


def job(offset, outcome="accepted", **extra):
    return {"completed_at": T0 + offset, "outcome": outcome, **extra}


def by_hour(records):
    return {record.hour: record for record in records}


# --- happy paths -----------------------------------------------------------


def test_empty_input_yields_no_records():
    assert profileHourlyThroughput([], None) == ()


def test_single_hour_profile():
    records = profileHourlyThroughput([job(0), job(10), job(3599, "rejected")], None)
    assert records == (
        ThroughputProfileRecord(
            hour=0,
            sample_count=1,
            completed_total=3,
            accepted_total=2,
            p50_rate=2.0,
            p95_rate=2.0,
            max_rate=2.0,
            peak_rank=1,
        ),
    )
    assert records[0].is_peak
    assert records[0].mean_rate == 2.0


def test_window_fills_gap_hours_with_zero_rate():
    records = profileHourlyThroughput([job(0), job(3 * HOUR + 5)], None)
    assert [record.hour for record in records] == [0, 1, 2, 3]
    hours = by_hour(records)
    assert hours[1].sample_count == 1 and hours[1].accepted_total == 0
    assert hours[1].p50_rate == hours[1].p95_rate == 0.0
    assert not hours[1].is_peak and not hours[2].is_peak


def test_percentiles_across_days_use_nearest_rank():
    # Hour 5 on 20 consecutive days with 1..20 accepted outcomes.
    jobs = [job(day * DAY + 5 * HOUR + n) for day in range(20) for n in range(day + 1)]
    hours = by_hour(profileHourlyThroughput(jobs, None))
    assert len(hours) == 24
    five = hours[5]
    assert five.sample_count == 20
    assert five.accepted_total == sum(range(1, 21))
    assert (five.p50_rate, five.p95_rate, five.max_rate) == (10.0, 19.0, 20.0)
    assert five.peak_rank == 1
    # The window runs from 05:00 on the first day to 05:00 on the last day.
    assert hours[4].sample_count == 19
    assert hours[6].sample_count == 19
    assert hours[6].completed_total == 0


def test_rates_are_floats():
    record = profileHourlyThroughput([job(0)], None)[0]
    for value in (record.p50_rate, record.p95_rate, record.max_rate):
        assert type(value) is float


def test_peak_hours_ranked_by_p95_then_p50_then_total_then_hour():
    jobs = (
        [job(0 * HOUR + n) for n in range(3)]  # hour 0: 3
        + [job(1 * HOUR + n) for n in range(5)]  # hour 1: 5
        + [job(2 * HOUR + n) for n in range(5)]  # hour 2: 5 (tie with hour 1)
        + [job(3 * HOUR + n) for n in range(1)]  # hour 3: 1
    )
    hours = by_hour(profileHourlyThroughput(jobs, None))
    assert {hour: record.peak_rank for hour, record in hours.items()} == {0: 3, 1: 1, 2: 2, 3: None}


def test_p50_breaks_p95_tie():
    # Over two days both hours share p95 = 4 but hour 1 has the higher p50.
    jobs = (
        [job(0 * HOUR + n) for n in range(4)]
        + [job(DAY + 0 * HOUR + n) for n in range(1)]
        + [job(1 * HOUR + n) for n in range(4)]
        + [job(DAY + 1 * HOUR + n) for n in range(4)]
    )
    hours = by_hour(profileHourlyThroughput(jobs, {"peak_hours": 1}))
    assert hours[1].peak_rank == 1
    assert hours[0].peak_rank is None


def test_peak_hours_option_limits_and_disables_peaks():
    jobs = [job(hour * HOUR) for hour in range(6)]
    flagged = [r.hour for r in profileHourlyThroughput(jobs, {"peak_hours": 2}) if r.is_peak]
    assert flagged == [0, 1]
    assert not any(r.is_peak for r in profileHourlyThroughput(jobs, {"peak_hours": 0}))
    assert sum(r.is_peak for r in profileHourlyThroughput(jobs, {"peak_hours": 100})) == 6


def test_default_peak_count():
    jobs = [job(hour * HOUR) for hour in range(10)]
    assert sum(r.is_peak for r in profileHourlyThroughput(jobs, None)) == DEFAULT_PEAK_HOURS == 3


def test_hours_without_accepted_outcomes_are_never_peaks():
    records = profileHourlyThroughput([job(0, "rejected"), job(HOUR, "failed")], {"peak_hours": 5})
    assert [r.completed_total for r in records] == [1, 1]
    assert all(r.accepted_total == 0 and not r.is_peak for r in records)


def test_accepted_outcomes_option_and_normalisation():
    jobs = [job(0, " Accepted "), job(1, "PARTIAL"), job(2, "rejected")]
    assert ACCEPTED_OUTCOMES == ("accepted",)
    assert profileHourlyThroughput(jobs, None)[0].accepted_total == 1
    custom = profileHourlyThroughput(jobs, {"accepted_outcomes": ["accepted", "Partial"]})
    assert custom[0].accepted_total == 2
    assert custom[0].completed_total == 3


def test_incomplete_jobs_are_ignored():
    jobs = [job(0), {"completed_at": None, "outcome": "accepted"}, {"outcome": "accepted"}, Job(None)]
    records = profileHourlyThroughput(jobs, None)
    assert len(records) == 1 and records[0].completed_total == 1
    assert profileHourlyThroughput([{"completed_at": None}], None) == ()


def test_window_wraps_midnight():
    records = profileHourlyThroughput([job(22 * HOUR), job(DAY + 1 * HOUR)], None)
    assert [r.hour for r in records] == [0, 1, 22, 23]
    assert all(r.sample_count == 1 for r in records)


def test_hour_boundaries_are_half_open():
    hours = by_hour(profileHourlyThroughput([job(HOUR - 1), job(HOUR), job(HOUR - 0.5)], None))
    assert hours[0].accepted_total == 2
    assert hours[1].accepted_total == 1


def test_datetimes_objects_and_extra_keys():
    aware = datetime.fromtimestamp(T0 + 2 * HOUR, tz=timezone.utc)
    naive = aware.replace(tzinfo=None) + timedelta(minutes=30)
    shifted = aware.astimezone(timezone(timedelta(hours=5)))
    jobs = [Job(aware), {"completed_at": naive, "outcome": "accepted", "api_key": SECRET}, Job(shifted)]
    records = profileHourlyThroughput(jobs, None)
    assert len(records) == 1
    assert records[0].hour == 2 and records[0].accepted_total == 3
    assert SECRET not in repr(records)


def test_result_is_independent_of_job_order():
    rng = random.Random(1234)
    jobs = [
        job(rng.randrange(0, 7 * DAY), rng.choice(["accepted", "accepted", "rejected"]))
        for _ in range(500)
    ]
    expected = profileHourlyThroughput(jobs, None)
    for _ in range(5):
        rng.shuffle(jobs)
        assert profileHourlyThroughput(jobs, None) == expected
    assert profileHourlyThroughput(iter(jobs), None) == expected
    assert sum(r.completed_total for r in expected) == 500
    assert [r.peak_rank for r in expected if r.is_peak] != []


def test_record_to_dict_and_frozen():
    record = profileHourlyThroughput([job(0)], None)[0]
    assert list(record.to_dict()) == [
        "hour",
        "sample_count",
        "completed_total",
        "accepted_total",
        "p50_rate",
        "p95_rate",
        "max_rate",
        "peak_rank",
    ]
    with pytest.raises(dataclasses.FrozenInstanceError):
        record.hour = 3


def test_options_default_to_none():
    assert profileHourlyThroughput([job(0)]) == profileHourlyThroughput([job(0)], {})


# --- invalid input -----------------------------------------------------------


@pytest.mark.parametrize("jobs", [None, "jobs", b"jobs", {"completed_at": 0}, 42])
def test_rejects_non_iterable_jobs(jobs):
    with pytest.raises(TypeError):
        profileHourlyThroughput(jobs, None)


@pytest.mark.parametrize("bad", [None, "job", 7, 1.5])
def test_rejects_non_record_jobs(bad):
    with pytest.raises(TypeError):
        profileHourlyThroughput([bad], None)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "0", [0]])
def test_rejects_invalid_completed_at(value):
    with pytest.raises(ValueError, match="completed_at"):
        profileHourlyThroughput([{"completed_at": value, "outcome": "accepted"}], None)


def test_rejects_pre_epoch_datetime():
    with pytest.raises(ValueError, match="epoch"):
        profileHourlyThroughput([Job(datetime(1969, 12, 31, tzinfo=timezone.utc))], None)


@pytest.mark.parametrize("outcome", [None, 1, True])
def test_rejects_completed_job_without_string_outcome(outcome):
    with pytest.raises(ValueError, match="outcome"):
        profileHourlyThroughput([{"completed_at": T0, "outcome": outcome}], None)
    with pytest.raises(ValueError, match="outcome"):
        profileHourlyThroughput([{"completed_at": T0}], None)


def test_error_messages_do_not_leak_extra_fields():
    with pytest.raises(ValueError) as excinfo:
        profileHourlyThroughput([{"completed_at": -5, "outcome": "accepted", "token": SECRET}], None)
    assert SECRET not in str(excinfo.value)


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ([("peak_hours", 1)], TypeError),
        ({"peak_hours": "2"}, TypeError),
        ({"peak_hours": True}, TypeError),
        ({"peak_hours": -1}, ValueError),
        ({"accepted_outcomes": "accepted"}, TypeError),
        ({"accepted_outcomes": None}, TypeError),
        ({"accepted_outcomes": 3}, TypeError),
        ({"accepted_outcomes": []}, ValueError),
        ({"accepted_outcomes": ["accepted", " "]}, ValueError),
        ({"accepted_outcomes": [1]}, ValueError),
        ({"window": 3}, ValueError),
    ],
)
def test_rejects_invalid_options(options, error):
    with pytest.raises(error):
        profileHourlyThroughput([job(0)], options)
