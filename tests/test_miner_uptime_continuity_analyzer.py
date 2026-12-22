import dataclasses
import json
from types import SimpleNamespace

import pytest

from subnet_replay.miner_uptime_continuity_analyzer import UptimeGap, analyzeMinerUptime


def beats(miner_id, *times):
    return [{"miner_id": miner_id, "timestamp": t} for t in times]


def analyze_one(*times, **options):
    options.setdefault("expected_interval", 10)
    (report,) = analyzeMinerUptime(beats("m", *times), options)
    return report


def test_empty_series_gives_no_reports():
    assert analyzeMinerUptime([], {}) == []


def test_steady_heartbeats_form_one_window():
    report = analyze_one(0, 10, 20, 30)
    assert [(w.start, w.end, w.duration, w.heartbeat_count) for w in report.windows] == [(0, 30, 30, 4)]
    assert report.gaps == report.continuity_gaps == ()
    assert (report.uptime, report.observed_span, report.uptime_ratio) == (30, 30, 1.0)


def test_gap_splits_windows_by_default():
    report = analyze_one(0, 10, 45, 55)
    gap = UptimeGap("m", 10.0, 45.0, 35.0, 3, True)
    assert report.gaps == report.continuity_gaps == (gap,)
    assert [(w.start, w.end) for w in report.windows] == [(0, 10), (45, 55)]
    assert (report.uptime, report.observed_span) == (20, 55)
    assert report.uptime_ratio == pytest.approx(20 / 55)


def test_short_gap_below_continuity_threshold_keeps_window_open():
    report = analyze_one(0, 25, 100, continuity_threshold=30)
    assert [(g.duration, g.breaks_continuity) for g in report.gaps] == [(25, False), (75, True)]
    assert report.continuity_gaps == report.gaps[1:]
    assert [(w.start, w.end, w.heartbeat_count) for w in report.windows] == [(0, 25, 2), (100, 100, 1)]


def test_boundaries_are_inclusive():
    assert analyze_one(0, 12, tolerance=2).gaps == ()
    assert len(analyze_one(0, 13, tolerance=2).gaps) == 1
    assert analyze_one(0, 30, continuity_threshold=30).continuity_gaps == ()
    assert len(analyze_one(0, 31, continuity_threshold=30).continuity_gaps) == 1


@pytest.mark.parametrize("delta, missed", [(11, 1), (20, 1), (21, 2), (30, 2)])
def test_missed_heartbeat_count(delta, missed):
    assert analyze_one(0, delta).gaps[0].missed_heartbeats == missed


def test_decimal_steps_do_not_create_false_gaps():
    times = [1700000000.0, 1700000000.1, 1700000000.2, 1700000000.3]
    assert analyze_one(*times, expected_interval=0.1).gaps == ()


def test_single_and_duplicate_heartbeats():
    for report in (analyze_one(5), analyze_one(5, 5)):
        assert report.gaps == ()
        assert (report.uptime, report.observed_span, report.uptime_ratio) == (0, 0, 1.0)
    assert analyze_one(5, 5).heartbeat_count == 2


def test_miners_are_independent_and_order_does_not_matter():
    series = beats("b", 0, 100) + beats("a", 50, 60)
    reports = analyzeMinerUptime(series, {"expected_interval": 10})
    assert [r.miner_id for r in reports] == ["a", "b"]
    assert [len(r.gaps) for r in reports] == [0, 1]
    assert analyzeMinerUptime(iter(series[::-1]), {"expected_interval": 10}) == reports


def test_default_interval_objects_and_ts_ms():
    series = [SimpleNamespace(miner_id="m", ts_ms=t) for t in (0, 60, 121)]
    (report,) = analyzeMinerUptime(series)
    assert [(g.start, g.end) for g in report.gaps] == [(60, 121)]


def test_report_is_frozen_and_json_friendly():
    report = analyze_one(0, 50)
    assert json.loads(json.dumps(report.to_dict()))["gaps"][0]["duration"] == 50
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.gaps[0].duration = 0


@pytest.mark.parametrize(
    "beat",
    [
        {"timestamp": 1},
        {"miner_id": "", "timestamp": 1},
        {"miner_id": 7, "timestamp": 1},
        {"miner_id": "m"},
        {"miner_id": "m", "timestamp": "1"},
        {"miner_id": "m", "timestamp": True},
        {"miner_id": "m", "timestamp": -1},
        {"miner_id": "m", "timestamp": float("nan")},
        {"miner_id": "m", "timestamp": 10**400},
    ],
)
def test_malformed_heartbeats_are_rejected(beat):
    with pytest.raises(ValueError):
        analyzeMinerUptime([beat], {})


@pytest.mark.parametrize(
    "options",
    [
        {"expected_interval": 0},
        {"expected_interval": float("inf")},
        {"tolerance": -1},
        {"continuity_threshold": 59},
        {"interval": 10},
    ],
)
def test_invalid_option_values_are_rejected(options):
    with pytest.raises(ValueError):
        analyzeMinerUptime([], options)


def test_non_mapping_options_are_rejected():
    with pytest.raises(TypeError):
        analyzeMinerUptime([], 10)
