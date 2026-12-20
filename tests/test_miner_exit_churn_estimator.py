import dataclasses
from types import SimpleNamespace

import pytest

from subnet_replay.miner_exit_churn_estimator import (
    DEFAULT_WINDOW_S,
    ChurnWindow,
    MinerExitChurnReport,
    estimateMinerExitChurn,
)


def _ev(hotkey, timestamp, **extra):
    return {"hotkey": hotkey, "timestamp": timestamp, **extra}


def test_reports_exits_entries_and_rates_per_window():
    events = [
        _ev("a", 0), _ev("b", 1), _ev("c", 2), _ev("d", 3),
        _ev("a", 10), _ev("b", 11), _ev("e", 12),
        _ev("a", 25),
    ]
    report = estimateMinerExitChurn(events, {"window_s": 10})
    assert report.windows == (
        ChurnWindow(0, 0.0, 10.0, 4, 0, 0, 4, None, (), ("a", "b", "c", "d")),
        ChurnWindow(1, 10.0, 20.0, 3, 2, 2, 1, 0.5, ("c", "d"), ("e",)),
        ChurnWindow(2, 20.0, 30.0, 1, 1, 2, 0, 2 / 3, ("b", "e"), ()),
    )
    assert report.window_count == 3
    assert report.hotkey_count == 5
    assert report.event_count == 8
    assert report.total_exits == 4
    assert report.total_at_risk == 7
    assert report.churn_rate == 4 / 7
    assert report.mean_window_exit_rate == 7 / 12


def test_stable_population_has_zero_churn():
    events = [_ev(h, t) for t in (0, 60, 120) for h in ("x", "y")]
    report = estimateMinerExitChurn(events, {"window_s": 60})
    assert [w.exit_count for w in report.windows] == [0, 0, 0]
    assert [w.exit_rate for w in report.windows] == [None, 0.0, 0.0]
    assert report.churn_rate == 0.0
    assert report.mean_window_exit_rate == 0.0


def test_event_on_boundary_belongs_to_later_window():
    report = estimateMinerExitChurn([_ev("a", 9.999), _ev("b", 10)], {"window_s": 10})
    assert [(w.start, w.end) for w in report.windows] == [(0.0, 10.0), (10.0, 20.0)]
    assert report.windows[0].entered == ("a",)
    assert report.windows[1].exited == ("a",)
    assert report.windows[1].entered == ("b",)


def test_origin_anchors_window_boundaries():
    report = estimateMinerExitChurn(
        [_ev("a", 105), _ev("a", 114), _ev("b", 125)], {"window_s": 10, "origin": 5}
    )
    assert report.origin == 5.0
    assert [(w.index, w.start, w.end) for w in report.windows] == [(10, 105.0, 115.0), (11, 115.0, 125.0), (12, 125.0, 135.0)]
    assert [w.present_count for w in report.windows] == [1, 0, 1]


def test_events_before_origin_land_in_negative_windows():
    report = estimateMinerExitChurn([_ev("a", 0), _ev("a", 10)], {"window_s": 10, "origin": 5})
    assert [(w.index, w.start, w.end) for w in report.windows] == [(-1, -5.0, 5.0), (0, 5.0, 15.0)]
    assert report.churn_rate == 0.0


def test_empty_gap_window_marks_everyone_exited_and_next_rate_undefined():
    report = estimateMinerExitChurn([_ev("a", 0), _ev("b", 0), _ev("a", 25)], {"window_s": 10})
    assert [w.present_count for w in report.windows] == [2, 0, 1]
    assert report.windows[1].exit_rate == 1.0
    assert report.windows[1].exited == ("a", "b")
    assert report.windows[2].exit_rate is None
    assert report.windows[2].entered == ("a",)
    assert report.total_exits == 2
    assert report.total_at_risk == 2
    assert report.churn_rate == 1.0
    assert report.mean_window_exit_rate == 1.0


def test_returning_hotkey_counts_as_exit_then_entry():
    report = estimateMinerExitChurn(
        [_ev("a", 0), _ev("b", 0), _ev("b", 10), _ev("a", 20), _ev("b", 20)], {"window_s": 10}
    )
    assert report.windows[1].exited == ("a",)
    assert report.windows[2].entered == ("a",)
    assert report.windows[2].exit_rate == 0.0


def test_repeated_events_in_one_window_count_once():
    report = estimateMinerExitChurn([_ev("a", 1), _ev("a", 2), _ev("a", 3)], {"window_s": 10})
    assert report.event_count == 3
    assert report.hotkey_count == 1
    assert report.windows[0].present_count == 1


def test_single_window_has_no_defined_rates():
    report = estimateMinerExitChurn([_ev("a", 5), _ev("b", 6)])
    assert report.window_s == DEFAULT_WINDOW_S
    assert report.window_count == 1
    assert report.total_at_risk == 0
    assert report.churn_rate is None
    assert report.mean_window_exit_rate is None


def test_empty_events_yield_empty_report():
    report = estimateMinerExitChurn([], None)
    assert report == MinerExitChurnReport(
        window_s=DEFAULT_WINDOW_S,
        origin=0.0,
        hotkey_count=0,
        event_count=0,
        windows=(),
        total_exits=0,
        total_at_risk=0,
        churn_rate=None,
        mean_window_exit_rate=None,
    )


def test_fractional_window_boundaries_are_exact():
    report = estimateMinerExitChurn([_ev("a", 0.5), _ev("b", 0.75)], {"window_s": 0.25})
    assert [(w.index, w.start, w.end) for w in report.windows] == [(2, 0.5, 0.75), (3, 0.75, 1.0)]
    assert report.windows[1].exited == ("a",)


def test_accepts_objects_generators_and_ignores_extra_fields():
    events = (
        e
        for e in [
            SimpleNamespace(hotkey="hk1", timestamp=0, secret="hunter2"),
            _ev("hk2", 0, payload={"x": 1}),
            _ev("hk1", 70),
        ]
    )
    report = estimateMinerExitChurn(events, {"window_s": 60})
    assert report.windows[1].exited == ("hk2",)
    assert "hunter2" not in repr(report)


def test_results_are_independent_of_event_order():
    events = [_ev("a", 0), _ev("b", 5), _ev("c", 15), _ev("a", 12), _ev("b", 31)]
    first = estimateMinerExitChurn(events, {"window_s": 10})
    second = estimateMinerExitChurn(list(reversed(events)), {"window_s": 10})
    assert first == second


def test_report_is_frozen():
    report = estimateMinerExitChurn([_ev("a", 0)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.churn_rate = 1.0


@pytest.mark.parametrize("events", [None, "abc", {"hotkey": "a"}, 42])
def test_rejects_non_iterable_events(events):
    with pytest.raises(TypeError):
        estimateMinerExitChurn(events)


@pytest.mark.parametrize(
    "event, error",
    [
        ({"timestamp": 1}, ValueError),
        ({"hotkey": "a"}, ValueError),
        ({"hotkey": None, "timestamp": 1}, ValueError),
        ({"hotkey": "  ", "timestamp": 1}, ValueError),
        ({"hotkey": 7, "timestamp": 1}, TypeError),
        ({"hotkey": "a", "timestamp": True}, TypeError),
        ({"hotkey": "a", "timestamp": "1"}, TypeError),
        ({"hotkey": "a", "timestamp": float("nan")}, ValueError),
        ({"hotkey": "a", "timestamp": float("inf")}, ValueError),
        ({"hotkey": "a", "timestamp": -1}, ValueError),
    ],
)
def test_rejects_malformed_events(event, error):
    with pytest.raises(error, match="event 0"):
        estimateMinerExitChurn([event])


@pytest.mark.parametrize(
    "options, error",
    [
        ([("window_s", 10)], TypeError),
        ({"window": 10}, ValueError),
        ({"window_s": 0}, ValueError),
        ({"window_s": -5}, ValueError),
        ({"window_s": float("inf")}, ValueError),
        ({"window_s": True}, TypeError),
        ({"window_s": "10"}, TypeError),
        ({"origin": -1}, ValueError),
        ({"origin": None}, TypeError),
    ],
)
def test_rejects_invalid_options(options, error):
    with pytest.raises(error):
        estimateMinerExitChurn([_ev("a", 0)], options)
