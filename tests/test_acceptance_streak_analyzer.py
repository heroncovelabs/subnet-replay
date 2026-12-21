import itertools
import math

import pytest

from subnet_replay.acceptance_streak_analyzer import (
    AcceptanceStreakReport,
    analyze_acceptance_streaks,
    expected_false_trips,
    false_trip_probability,
    render_markdown,
    rolling_acceptance,
    streak_distribution,
)

A, M = True, False


def _brute_force(trials, p, k):
    """Exhaustively enumerate every outcome sequence: (expected trips, P(trip >= 1))."""
    expected = 0.0
    at_least_one = 0.0
    for seq in itertools.product((True, False), repeat=trials):
        weight = math.prod(p if flag else 1.0 - p for flag in seq)
        trips = streak_distribution(seq).runs_at_least(k)
        expected += weight * trips
        at_least_one += weight * (trips > 0)
    return expected, at_least_one


def test_streak_distribution_histograms_runs():
    dist = streak_distribution([A, A, M, M, M, A, M, A, A, A, M, M])
    assert dist.acceptance_runs == {1: 1, 2: 1, 3: 1}
    assert dist.miss_runs == {1: 1, 2: 1, 3: 1}
    assert dist.longest_acceptance_streak == 3
    assert dist.longest_miss_streak == 3
    assert dist.runs_at_least(2) == 2
    assert dist.runs_at_least(4) == 0


def test_streak_distribution_accepts_kind_strings_and_ints():
    dist = streak_distribution([" Accepted ", "rejected", "TIMED_OUT", "missed", 1, 0])
    assert dist.acceptance_runs == {1: 2}
    assert dist.miss_runs == {1: 1, 3: 1}


def test_streak_distribution_empty_stream():
    dist = streak_distribution([])
    assert dist.acceptance_runs == {} and dist.miss_runs == {}
    assert dist.longest_acceptance_streak == 0 and dist.longest_miss_streak == 0


def test_rolling_acceptance_windows():
    windows = rolling_acceptance([A, M, M, A, A], 3)
    assert [(w.start, w.end) for w in windows] == [(0, 3), (1, 4), (2, 5)]
    assert [w.accepted for w in windows] == [1, 1, 2]
    assert [w.acceptance_rate for w in windows] == [1 / 3, 1 / 3, 2 / 3]
    assert [w.longest_miss_streak for w in windows] == [2, 2, 1]
    assert all(w.total == 3 for w in windows)


def test_rolling_acceptance_short_stream_is_empty():
    assert rolling_acceptance([A, M], 3) == ()


@pytest.mark.parametrize("trials,p,k", [(0, 0.7, 1), (3, 0.5, 4), (5, 0.8, 2), (6, 0.3, 3), (7, 0.9, 1)])
def test_expected_trips_and_probability_match_enumeration(trials, p, k):
    expected, at_least_one = _brute_force(trials, p, k)
    assert expected_false_trips(trials, p, k) == pytest.approx(expected, abs=1e-12)
    assert false_trip_probability(trials, p, k) == pytest.approx(at_least_one, abs=1e-12)


def test_expected_trips_degenerate_probabilities():
    assert expected_false_trips(10, 1.0, 2) == 0.0
    assert expected_false_trips(10, 0.0, 2) == 1.0
    assert false_trip_probability(10, 1.0, 2) == 0.0
    assert false_trip_probability(10, 0.0, 2) == 1.0
    assert false_trip_probability(1, 0.0, 2) == 0.0


def test_analyze_reports_observed_versus_expected():
    outcomes = [A, A, M, M, M, A, M, A, A, A, M, M]
    report = analyze_acceptance_streaks(outcomes, trip_threshold=2, window=4)
    assert isinstance(report, AcceptanceStreakReport)
    assert report.trials == 12 and report.accepted == 6
    assert report.acceptance_rate == 0.5
    assert report.baseline_acceptance == 0.5
    assert report.observed_trips == 2
    assert report.observed_trip_rate == pytest.approx(2 / 12)
    assert report.expected_trips == pytest.approx(0.25 * (1 + 10 * 0.5))
    assert report.expected_trip_rate == pytest.approx(report.expected_trips / 12)
    assert report.excess_trips == pytest.approx(2 - report.expected_trips)
    assert report.trip_probability == pytest.approx(false_trip_probability(12, 0.5, 2))
    assert len(report.windows) == 9


def test_analyze_explicit_baseline_and_determinism():
    outcomes = ["accepted", "rejected", "rejected", "accepted"]
    first = analyze_acceptance_streaks(outcomes, trip_threshold=2, window=2, baseline_acceptance=0.9)
    second = analyze_acceptance_streaks(list(outcomes), trip_threshold=2, window=2, baseline_acceptance=0.9)
    assert first == second
    assert first.baseline_acceptance == 0.9
    assert first.expected_trips == pytest.approx(0.01 * (1 + 2 * 0.9))


def test_analyze_empty_stream():
    report = analyze_acceptance_streaks([], trip_threshold=3, window=5)
    assert report.trials == 0 and report.observed_trips == 0
    assert report.acceptance_rate == 0.0 and report.baseline_acceptance == 1.0
    assert report.expected_trips == 0.0 and report.expected_trip_rate == 0.0
    assert report.trip_probability == 0.0 and report.observed_trip_rate == 0.0
    assert report.windows == ()


def test_render_markdown_is_signed_and_neutral():
    report = analyze_acceptance_streaks([A, M, M, A], trip_threshold=2, window=2)
    text = render_markdown(report)
    assert "## Acceptance streak report" in text
    assert "| 2 | 1 |" in text
    assert "Observed trips: 1" in text
    assert text.rstrip().endswith("-- The Ormas team")
    with pytest.raises(TypeError):
        render_markdown("not a report")


@pytest.mark.parametrize("outcomes", [None, "accepted", b"\x01", 5])
def test_invalid_outcome_containers(outcomes):
    with pytest.raises(TypeError):
        streak_distribution(outcomes)


def test_invalid_outcome_items():
    with pytest.raises(ValueError, match="outcome 1"):
        streak_distribution([A, "pending"])
    with pytest.raises(TypeError, match="outcome 0"):
        streak_distribution([2])
    with pytest.raises(TypeError):
        streak_distribution([0.5])
    with pytest.raises(TypeError):
        streak_distribution([None])


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"trip_threshold": 0, "window": 2}, ValueError),
        ({"trip_threshold": True, "window": 2}, TypeError),
        ({"trip_threshold": 2.0, "window": 2}, TypeError),
        ({"trip_threshold": 2, "window": 0}, ValueError),
        ({"trip_threshold": 2, "window": "3"}, TypeError),
        ({"trip_threshold": 2, "window": 2, "baseline_acceptance": 1.5}, ValueError),
        ({"trip_threshold": 2, "window": 2, "baseline_acceptance": -0.1}, ValueError),
        ({"trip_threshold": 2, "window": 2, "baseline_acceptance": math.nan}, ValueError),
        ({"trip_threshold": 2, "window": 2, "baseline_acceptance": False}, TypeError),
        ({"trip_threshold": 2, "window": 2, "baseline_acceptance": "0.5"}, TypeError),
    ],
)
def test_analyze_rejects_invalid_knobs(kwargs, error):
    with pytest.raises(error):
        analyze_acceptance_streaks([A, M], **kwargs)


@pytest.mark.parametrize("func", [expected_false_trips, false_trip_probability])
def test_expected_functions_reject_invalid_inputs(func):
    with pytest.raises(ValueError):
        func(-1, 0.5, 2)
    with pytest.raises(TypeError):
        func(3.0, 0.5, 2)
    with pytest.raises(ValueError):
        func(3, math.inf, 2)
    with pytest.raises(ValueError):
        func(3, 0.5, 0)


def test_runs_at_least_rejects_invalid_length():
    dist = streak_distribution([M])
    with pytest.raises(ValueError):
        dist.runs_at_least(0)
    with pytest.raises(TypeError):
        dist.runs_at_least(None)
