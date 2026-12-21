from datetime import datetime, timedelta, timezone

import pytest

from subnet_replay.replay_log_timeline_merger import (
    SOURCES,
    TimelineEvent,
    format_timeline,
    merge_job_timelines,
    parse_utc_timestamp,
)


def _logs():
    return {
        "judge": [
            {"job_id": "job-a", "timestamp": "2026-03-01T10:00:04Z", "event": "graded", "verdict": "pass"},
        ],
        "runner": [
            {"job_id": "job-a", "timestamp": "2026-03-01T10:00:02Z", "event": "started"},
            {"job_id": "job-b", "timestamp": "2026-03-01T10:00:01Z", "event": "started"},
            {"job_id": "job-a", "timestamp": "2026-03-01T10:00:03Z", "event": "finished", "exit_code": 0},
        ],
        "gateway": [
            {"job_id": "job-a", "timestamp": "2026-03-01T11:00:01+01:00", "event": "routed"},
        ],
        "feeder": [
            {"job_id": "job-b", "timestamp": "2026-03-01T10:00:00Z", "event": "queued", "repo": "public repo"},
            {"job_id": "job-a", "timestamp": "2026-03-01T10:00:00Z", "event": "queued", "repo": "private repo"},
        ],
    }


def _summary(events):
    return [(e.source, e.event) for e in events]


def test_sources_are_in_pipeline_order():
    assert SOURCES == ("feeder", "gateway", "runner", "judge")


def test_merges_sources_into_ordered_timeline_per_job():
    timelines = merge_job_timelines(_logs())
    assert list(timelines) == ["job-a", "job-b"]
    assert _summary(timelines["job-a"]) == [
        ("feeder", "queued"),
        ("gateway", "routed"),
        ("runner", "started"),
        ("runner", "finished"),
        ("judge", "graded"),
    ]
    assert _summary(timelines["job-b"]) == [("feeder", "queued"), ("runner", "started")]


def test_timestamps_are_normalised_to_utc():
    routed = merge_job_timelines(_logs())["job-a"][1]
    assert routed.timestamp == datetime(2026, 3, 1, 10, 0, 1, tzinfo=timezone.utc)
    assert routed.timestamp.utcoffset() == timedelta(0)


def test_attributes_exclude_reserved_fields_and_keep_extras():
    job_a = merge_job_timelines(_logs())["job-a"]
    assert job_a[0].attributes == {"repo": "private repo"}
    assert job_a[3].attributes == {"exit_code": 0}
    assert job_a[1].attributes == {}


def test_ties_break_by_source_order_then_sequence():
    stamp = "2026-03-01T10:00:00Z"
    logs = {
        "judge": [{"job_id": "j", "timestamp": stamp, "event": "graded"}],
        "runner": [
            {"job_id": "j", "timestamp": stamp, "event": "first"},
            {"job_id": "j", "timestamp": stamp, "event": "second"},
        ],
        "feeder": [{"job_id": "j", "timestamp": stamp, "event": "queued"}],
    }
    events = merge_job_timelines(logs)["j"]
    assert [e.event for e in events] == ["queued", "first", "second", "graded"]
    assert [e.sequence for e in events] == [0, 0, 1, 0]


def test_result_is_independent_of_mapping_order():
    logs = _logs()
    reversed_logs = {source: logs[source] for source in reversed(list(logs))}
    assert merge_job_timelines(logs) == merge_job_timelines(reversed_logs)


def test_job_id_filter_keeps_requested_jobs_including_empty():
    timelines = merge_job_timelines(_logs(), job_ids=["job-b", "job-missing"])
    assert list(timelines) == ["job-b", "job-missing"]
    assert _summary(timelines["job-b"]) == [("feeder", "queued"), ("runner", "started")]
    assert timelines["job-missing"] == []


def test_job_ids_must_not_be_a_single_string():
    with pytest.raises(TypeError, match="job_ids"):
        merge_job_timelines(_logs(), job_ids="job-a")


@pytest.mark.parametrize("job_ids", [["job-a", 7], ["job-a", ""], [None]])
def test_job_ids_must_be_non_empty_strings(job_ids):
    with pytest.raises(ValueError, match="job_ids must contain only non-empty strings"):
        merge_job_timelines(_logs(), job_ids=job_ids)


def test_empty_and_partial_inputs():
    assert merge_job_timelines({}) == {}
    only_runner = {"runner": [{"job_id": "j", "timestamp": "2026-03-01T10:00:00Z", "event": "started"}]}
    assert _summary(merge_job_timelines(only_runner)["j"]) == [("runner", "started")]


def test_accepts_aware_datetime_and_generators():
    stamp = datetime(2026, 3, 1, 12, 0, tzinfo=timezone(timedelta(hours=2)))
    logs = {"gateway": ({"job_id": "j", "timestamp": stamp, "event": "routed"} for _ in range(1))}
    (event,) = merge_job_timelines(logs)["j"]
    assert event.timestamp == datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)


def test_input_records_are_not_mutated():
    logs = _logs()
    snapshot = {source: [dict(record) for record in records] for source, records in logs.items()}
    merge_job_timelines(logs)
    assert logs == snapshot


def test_rejects_unknown_source():
    with pytest.raises(ValueError, match="unknown log sources"):
        merge_job_timelines({"scheduler": []})


def test_rejects_non_mapping_logs_and_records():
    with pytest.raises(TypeError, match="logs must be a mapping"):
        merge_job_timelines([("runner", [])])
    with pytest.raises(TypeError, match="runner record 0: expected a mapping"):
        merge_job_timelines({"runner": ["not a record"]})


@pytest.mark.parametrize(
    "record, message",
    [
        ({"timestamp": "2026-03-01T10:00:00Z", "event": "x"}, "missing required field 'job_id'"),
        ({"job_id": "j", "event": "x"}, "missing required field 'timestamp'"),
        ({"job_id": "j", "timestamp": "2026-03-01T10:00:00Z"}, "missing required field 'event'"),
        ({"job_id": "", "timestamp": "2026-03-01T10:00:00Z", "event": "x"}, "'job_id' must be a non-empty string"),
        ({"job_id": 7, "timestamp": "2026-03-01T10:00:00Z", "event": "x"}, "'job_id' must be a non-empty string"),
        ({"job_id": "j", "timestamp": "2026-03-01T10:00:00Z", "event": "  "}, "'event' must be a non-empty string"),
        ({"job_id": "j", "timestamp": "2026-03-01T10:00:00", "event": "x"}, "must include a UTC offset"),
        ({"job_id": "j", "timestamp": "yesterday", "event": "x"}, "invalid ISO-8601 timestamp"),
    ],
)
def test_rejects_malformed_records(record, message):
    with pytest.raises(ValueError, match=message) as excinfo:
        merge_job_timelines({"judge": [record]})
    assert str(excinfo.value).startswith("judge record 0:")


def test_rejects_non_string_timestamp_with_type_error():
    with pytest.raises(TypeError, match="feeder record 0: timestamp must be a string or datetime"):
        merge_job_timelines({"feeder": [{"job_id": "j", "timestamp": 1700000000, "event": "x"}]})


def test_parse_utc_timestamp_variants():
    expected = datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc)
    assert parse_utc_timestamp("2026-03-01T10:00:00Z") == expected
    assert parse_utc_timestamp("2026-03-01T10:00:00z") == expected
    assert parse_utc_timestamp(" 2026-03-01T05:00:00-05:00 ") == expected
    assert parse_utc_timestamp(expected) == expected
    with pytest.raises(ValueError):
        parse_utc_timestamp(datetime(2026, 3, 1, 10, 0))
    with pytest.raises(TypeError):
        parse_utc_timestamp(None)
    with pytest.raises(TypeError):
        parse_utc_timestamp(True)


def test_format_timeline_renders_postmortem_lines():
    rendered = format_timeline(merge_job_timelines(_logs())["job-a"])
    assert rendered.splitlines() == [
        "2026-03-01T10:00:00.000Z +0ms [feeder] job-a queued repo='private repo'",
        "2026-03-01T10:00:01.000Z +1000ms [gateway] job-a routed",
        "2026-03-01T10:00:02.000Z +2000ms [runner] job-a started",
        "2026-03-01T10:00:03.000Z +3000ms [runner] job-a finished exit_code=0",
        "2026-03-01T10:00:04.000Z +4000ms [judge] job-a graded verdict='pass'",
    ]


def test_format_timeline_sorts_attributes_and_handles_empty():
    event = TimelineEvent(
        job_id="j",
        timestamp=datetime(2026, 3, 1, 10, 0, 0, 1500, tzinfo=timezone.utc),
        source="runner",
        sequence=0,
        event="finished",
        attributes={"z": 1, "a": "Graded"},
    )
    assert format_timeline([event]) == "2026-03-01T10:00:00.001Z +0ms [runner] j finished a='Graded' z=1"
    assert format_timeline([]) == ""


def test_merge_is_deterministic_across_runs():
    first = format_timeline(merge_job_timelines(_logs())["job-a"])
    for _ in range(3):
        assert format_timeline(merge_job_timelines(_logs())["job-a"]) == first
