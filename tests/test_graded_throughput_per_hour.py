import random

import pytest

from subnet_replay.graded_throughput_per_hour import (
    PRIVATE_REPO,
    PUBLIC_REPO,
    TIERS,
    GradedEvent,
    GradedThroughputTracker,
    track_graded_throughput,
)

NOW = 10_000.0


def ev(ts, tier=PUBLIC_REPO, accepted=True, spend=1.0):
    return GradedEvent(ts, tier, accepted, spend)


def test_empty_returns_both_tiers():
    rows = track_graded_throughput([], NOW)
    assert [r.tier for r in rows] == list(TIERS)
    for r in rows:
        assert r.evaluated == 0 and r.accepted == 0
        assert r.accepted_per_hour == 0.0 and r.spend_per_hour == 0.0
        assert r.spend_per_accepted is None and r.acceptance_rate is None


def test_split_by_tier():
    rows = track_graded_throughput(
        [
            ev(9000, PUBLIC_REPO, True, 2.0),
            ev(9100, PUBLIC_REPO, False, 1.0),
            ev(9200, PRIVATE_REPO, True, 6.0),
        ],
        NOW,
    )
    pub, priv = rows
    assert (pub.evaluated, pub.accepted, pub.spend_per_hour) == (2, 1, 3.0)
    assert pub.acceptance_rate == 0.5 and pub.spend_per_accepted == 3.0
    assert (priv.evaluated, priv.accepted, priv.spend_per_hour) == (1, 1, 6.0)
    assert priv.accepted_per_hour == 1.0 and priv.acceptance_rate == 1.0


def test_window_boundaries():
    start = NOW - 3600
    rows = track_graded_throughput([ev(start), ev(start + 0.5), ev(NOW), ev(NOW + 1)], NOW)
    assert rows[0].evaluated == 2  # start excluded, now included, future excluded


def test_rejected_only_has_no_cost_per_accepted():
    row = track_graded_throughput([ev(9500, accepted=False, spend=4.0)], NOW)[0]
    assert row.accepted == 0 and row.spend_per_hour == 4.0
    assert row.spend_per_accepted is None and row.acceptance_rate == 0.0


def test_order_independent():
    events = [
        ev(9000 + i, tier=TIERS[i % 2], accepted=i % 3 == 0, spend=i / 10)
        for i in range(30)
    ]
    shuffled = events[:]
    random.Random(7).shuffle(shuffled)
    assert track_graded_throughput(events, NOW) == track_graded_throughput(shuffled, NOW)


def test_incremental_record_and_len():
    t = GradedThroughputTracker()
    t.record(ev(9000))
    assert len(t) == 1
    assert t.snapshot(NOW)[0].accepted == 1
    assert t.snapshot(NOW + 7200)[0].accepted == 0


@pytest.mark.parametrize(
    "bad",
    [
        ev(-1),
        ev(float("nan")),
        ev(float("inf")),
        ev(True),
        ev("9000"),
        ev(9000, tier="other"),
        ev(9000, accepted=1),
        ev(9000, spend=-0.5),
        ev(9000, spend=float("nan")),
        ev(9000, spend=False),
        "not an event",
    ],
)
def test_invalid_events_rejected(bad):
    with pytest.raises(ValueError):
        GradedThroughputTracker().record(bad)


@pytest.mark.parametrize("now", [-1, float("nan"), float("inf"), True, "1"])
def test_invalid_now_rejected(now):
    with pytest.raises(ValueError):
        GradedThroughputTracker().snapshot(now)


def test_constructor_validates():
    with pytest.raises(ValueError):
        GradedThroughputTracker([ev(1), ev(-5)])
