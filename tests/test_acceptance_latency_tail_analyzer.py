import dataclasses
import math
import random

import pytest

from subnet_replay.acceptance_latency_tail_analyzer import (
    TAIL_PERCENTILES,
    TailLatencyReport,
    analyzeAcceptanceLatencyTail,
)

T0 = 1_700_000_000
SECRET = "sk-" + "secret" * 4


@dataclasses.dataclass
class Job:
    """Plain object exposing the same fields as a mapping record."""

    submitted_at: object
    accepted_at: object = None


def job(latency, submitted=T0, **extra):
    accepted = None if latency is None else submitted + latency
    return {"submitted_at": submitted, "accepted_at": accepted, **extra}


def expected_rank(ordered, percentile):
    return ordered[math.ceil(percentile / 100 * len(ordered)) - 1]


# --- happy paths -----------------------------------------------------------


def test_reports_nearest_rank_tail_over_one_hundred_jobs():
    report = analyzeAcceptanceLatencyTail([job(latency) for latency in range(1, 101)])
    assert isinstance(report, TailLatencyReport)
    assert report.accepted_count == 100
    assert report.unaccepted_count == 0
    assert report.job_count == 100
    assert (report.p50_s, report.p95_s, report.p99_s, report.max_s) == (50.0, 95.0, 99.0, 100.0)


def test_single_job_fills_every_statistic():
    report = analyzeAcceptanceLatencyTail([job(12.5)])
    assert (report.p50_s, report.p95_s, report.p99_s, report.max_s) == (12.5, 12.5, 12.5, 12.5)


def test_small_sample_tail_is_the_max():
    report = analyzeAcceptanceLatencyTail([job(3), job(1), job(2), job(10)])
    assert report.p50_s == 2.0
    assert report.p95_s == report.p99_s == report.max_s == 10.0


def test_statistics_are_floats():
    report = analyzeAcceptanceLatencyTail([job(4), job(8)])
    for value in (report.p50_s, report.p95_s, report.p99_s, report.max_s):
        assert type(value) is float


def test_object_records_match_mapping_records():
    mappings = [job(5, submitted=T0 + 1), job(7), job(None)]
    objects = [Job(r["submitted_at"], r["accepted_at"]) for r in mappings]
    assert analyzeAcceptanceLatencyTail(objects) == analyzeAcceptanceLatencyTail(mappings)


def test_accepts_a_generator():
    report = analyzeAcceptanceLatencyTail(job(n) for n in (1, 2, 3))
    assert report.accepted_count == 3
    assert report.max_s == 3.0


def test_jobs_with_different_submit_times():
    records = [job(30, submitted=T0), job(5, submitted=T0 + 1000), job(60, submitted=T0 - 500)]
    report = analyzeAcceptanceLatencyTail(records)
    assert report.p50_s == 30.0
    assert report.max_s == 60.0


def test_zero_latency_is_allowed():
    report = analyzeAcceptanceLatencyTail([job(0), job(0)])
    assert report.p50_s == report.max_s == 0.0


def test_matches_reference_percentiles_on_random_sample():
    rng = random.Random(1234)
    latencies = [rng.randint(0, 10_000) for _ in range(537)]
    report = analyzeAcceptanceLatencyTail([job(latency) for latency in latencies])
    ordered = sorted(latencies)
    assert report.p50_s == expected_rank(ordered, 50)
    assert report.p95_s == expected_rank(ordered, 95)
    assert report.p99_s == expected_rank(ordered, 99)
    assert report.max_s == max(latencies)


def test_tail_percentiles_constant():
    assert TAIL_PERCENTILES == (50, 95, 99)


# --- unaccepted jobs -------------------------------------------------------


def test_unaccepted_jobs_are_counted_but_excluded_from_latency():
    records = [job(10), job(None), {"submitted_at": T0}, Job(T0)]
    report = analyzeAcceptanceLatencyTail(records)
    assert report.accepted_count == 1
    assert report.unaccepted_count == 3
    assert report.job_count == 4
    assert report.p50_s == report.max_s == 10.0


def test_only_unaccepted_jobs_yield_none_statistics():
    report = analyzeAcceptanceLatencyTail([job(None), job(None)])
    assert report.accepted_count == 0
    assert report.unaccepted_count == 2
    assert (report.p50_s, report.p95_s, report.p99_s, report.max_s) == (None, None, None, None)


def test_empty_input_yields_empty_report():
    report = analyzeAcceptanceLatencyTail([])
    assert report == TailLatencyReport(0, 0, None, None, None, None)
    assert report.job_count == 0


# --- determinism -----------------------------------------------------------


def test_report_is_independent_of_record_order():
    records = [job(latency) for latency in (9, 1, 4, 4, 250, 17, None, 3)]
    expected = analyzeAcceptanceLatencyTail(records)
    rng = random.Random(7)
    for _ in range(10):
        shuffled = records[:]
        rng.shuffle(shuffled)
        assert analyzeAcceptanceLatencyTail(shuffled) == expected


def test_to_dict_has_fixed_key_order_and_values():
    report = analyzeAcceptanceLatencyTail([job(2), job(4), job(None)])
    assert list(report.to_dict().items()) == [
        ("job_count", 3),
        ("accepted_count", 2),
        ("unaccepted_count", 1),
        ("p50_s", 2.0),
        ("p95_s", 4.0),
        ("p99_s", 4.0),
        ("max_s", 4.0),
    ]


def test_report_is_frozen_and_hashable():
    report = analyzeAcceptanceLatencyTail([job(1)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.max_s = 99.0
    assert hash(report) == hash(analyzeAcceptanceLatencyTail([job(1)]))


def test_extra_fields_never_reach_report():
    report = analyzeAcceptanceLatencyTail([job(5, api_key=SECRET, hotkey="5Fake")])
    assert SECRET not in repr(report)
    assert SECRET not in repr(report.to_dict())


def test_input_records_are_not_mutated():
    records = [job(5), job(None)]
    snapshot = [dict(record) for record in records]
    analyzeAcceptanceLatencyTail(records)
    assert records == snapshot


# --- validation ------------------------------------------------------------


@pytest.mark.parametrize("records", [None, "jobs", b"jobs", {"submitted_at": T0}, 42])
def test_rejects_non_iterable_records(records):
    with pytest.raises(TypeError):
        analyzeAcceptanceLatencyTail(records)


@pytest.mark.parametrize("record", [None, "job", 3, 1.5])
def test_rejects_non_record_items(record):
    with pytest.raises(TypeError, match="record 1"):
        analyzeAcceptanceLatencyTail([job(1), record])


def test_rejects_missing_submitted_at():
    with pytest.raises(ValueError, match="submitted_at"):
        analyzeAcceptanceLatencyTail([{"accepted_at": T0}])


@pytest.mark.parametrize("field", ["submitted_at", "accepted_at"])
@pytest.mark.parametrize("value", [True, "1700000000", float("nan"), float("inf"), -1])
def test_rejects_invalid_timestamps(field, value):
    record = job(1)
    record[field] = value
    with pytest.raises(ValueError, match=field):
        analyzeAcceptanceLatencyTail([record])


def test_rejects_null_submitted_at():
    with pytest.raises(ValueError, match="submitted_at"):
        analyzeAcceptanceLatencyTail([{"submitted_at": None, "accepted_at": T0}])


def test_rejects_acceptance_before_submission():
    with pytest.raises(ValueError, match="precedes"):
        analyzeAcceptanceLatencyTail([job(-1)])


def test_error_messages_do_not_leak_extra_fields():
    record = {"submitted_at": "bad", "api_key": SECRET}
    with pytest.raises(ValueError) as excinfo:
        analyzeAcceptanceLatencyTail([record])
    assert SECRET not in str(excinfo.value)
