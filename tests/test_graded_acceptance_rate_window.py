import pytest

from subnet_replay.graded_acceptance_rate_window import (
    GradedEvent,
    compute_graded_acceptance_windows,
)

NOW = 1_000_000.0


def ev(age, outcome):
    return {"timestamp": NOW - age, "outcome": outcome}


def test_empty_has_no_rates():
    r = compute_graded_acceptance_windows([], NOW)
    assert set(r) == {"24h", "7d"}
    assert r["24h"].acceptance_rate is None
    assert r["7d"].delivery_rate is None
    assert r["24h"].total == 0


def test_outcomes_separated():
    events = [
        ev(10, "accepted"),
        ev(20, "accepted"),
        ev(30, "rejected"),
        ev(40, "inconclusive"),
        ev(50, "no_delivery"),
    ]
    w = compute_graded_acceptance_windows(events, NOW)["24h"]
    assert (w.accepted, w.rejected, w.inconclusive, w.no_delivery) == (2, 1, 1, 1)
    assert w.acceptance_rate == pytest.approx(2 / 3)
    assert w.delivery_rate == pytest.approx(4 / 5)


def test_only_non_decisive_gives_no_acceptance_rate():
    w = compute_graded_acceptance_windows(
        [ev(1, "inconclusive"), ev(2, "no_delivery")], NOW
    )["24h"]
    assert w.acceptance_rate is None
    assert w.delivery_rate == 0.5


def test_window_boundaries():
    events = [
        ev(86400, "accepted"),  # excluded from 24h (lower bound open)
        ev(86399, "rejected"),
        ev(604800, "accepted"),  # excluded from 7d
        ev(604799, "accepted"),
    ]
    r = compute_graded_acceptance_windows(events, NOW)
    assert r["24h"].total == 1 and r["24h"].rejected == 1
    assert r["7d"].total == 3 and r["7d"].accepted == 2


def test_event_at_now_included_future_ignored():
    r = compute_graded_acceptance_windows([ev(0, "accepted"), ev(-1, "rejected")], NOW)
    assert r["24h"].total == 1 and r["24h"].accepted == 1


def test_graded_event_objects_and_determinism():
    events = [GradedEvent(NOW - 5, "accepted"), GradedEvent(NOW - 6, "rejected")]
    a = compute_graded_acceptance_windows(events, NOW)
    b = compute_graded_acceptance_windows(list(reversed(events)), NOW)
    assert a == b
    assert a["7d"].acceptance_rate == 0.5


@pytest.mark.parametrize(
    "bad",
    [
        {"timestamp": 1.0},
        {"outcome": "accepted"},
        {"timestamp": 1.0, "outcome": "maybe"},
        {"timestamp": 1.0, "outcome": 3},
        {"timestamp": float("nan"), "outcome": "accepted"},
        {"timestamp": -1, "outcome": "accepted"},
        {"timestamp": True, "outcome": "accepted"},
        {"timestamp": "1", "outcome": "accepted"},
        "accepted",
    ],
)
def test_invalid_events(bad):
    with pytest.raises(ValueError):
        compute_graded_acceptance_windows([bad], NOW)


@pytest.mark.parametrize("now", [-1, float("inf"), float("nan"), True, "1"])
def test_invalid_now(now):
    with pytest.raises(ValueError):
        compute_graded_acceptance_windows([], now)


@pytest.mark.parametrize("events", [None, "abc", {"timestamp": 1}])
def test_invalid_events_container(events):
    with pytest.raises(TypeError):
        compute_graded_acceptance_windows(events, NOW)
