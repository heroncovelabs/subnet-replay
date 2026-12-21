import pytest

from subnet_replay.outage_impact_attribution import (
    OutageWindow,
    attribute_outage_impact,
)

W = OutageWindow(100, 200)


def ev(task_id, kind, timestamp, due_at=None):
    d = {"task_id": task_id, "kind": kind, "timestamp": timestamp}
    if due_at is not None:
        d["due_at"] = due_at
    return d


def test_empty():
    r = attribute_outage_impact(W, [])
    assert (r.dead_lettered, r.delayed_settlements, r.clean_requeues) == (0, 0, 0)
    assert r.max_settlement_delay == 0


def test_dead_letter_window_bounds_and_unique():
    r = attribute_outage_impact(W, [
        ev("a", "dead_letter", 100), ev("a", "dead_letter", 150),
        ev("b", "dead_letter", 199), ev("c", "dead_letter", 200),
        ev("d", "dead_letter", 99),
    ])
    assert r.dead_lettered_task_ids == ("a", "b")
    assert r.dead_lettered == 2


def test_delayed_settlements():
    r = attribute_outage_impact(W, [
        ev("a", "settlement", 250, due_at=150),
        ev("b", "settlement", 150, due_at=150),
        ev("c", "settlement", 300, due_at=200),
        ev("d", "settlement", 130, due_at=120),
        ev("e", "settlement", 120, due_at=130),
    ])
    assert r.delayed_settlement_task_ids == ("a", "d")
    assert r.total_settlement_delay == 110
    assert r.max_settlement_delay == 100


def test_clean_requeue():
    r = attribute_outage_impact(W, [
        ev("a", "dead_letter", 120), ev("a", "requeue", 200),
        ev("b", "dead_letter", 120), ev("b", "requeue", 150),
        ev("c", "dead_letter", 120), ev("c", "requeue", 210),
        ev("c", "dead_letter", 220),
        ev("d", "requeue", 300),
        ev("e", "dead_letter", 110),
    ])
    assert r.clean_requeue_task_ids == ("a",)
    assert r.clean_requeues == 1


def test_order_independent_and_objects():
    events = [
        ev("b", "dead_letter", 120),
        ev("b", "requeue", 250),
        ev("a", "dead_letter", 101),
    ]
    assert attribute_outage_impact(W, events) == attribute_outage_impact(
        W, events[::-1]
    )

    class E:
        task_id = "z"
        kind = "dead_letter"
        timestamp = 100

    assert attribute_outage_impact(W, [E()]).dead_lettered_task_ids == ("z",)


@pytest.mark.parametrize(
    "start,end", [(5, 5), (6, 5), (-1, 3), (True, 3), (1.5, 3)]
)
def test_invalid_window(start, end):
    with pytest.raises(ValueError):
        OutageWindow(start, end)


@pytest.mark.parametrize("bad", [
    {"task_id": "", "kind": "requeue", "timestamp": 1},
    {"task_id": 1, "kind": "requeue", "timestamp": 1},
    {"task_id": "a", "kind": "nope", "timestamp": 1},
    {"task_id": "a", "kind": "requeue", "timestamp": -1},
    {"task_id": "a", "kind": "requeue", "timestamp": True},
    {"task_id": "a", "kind": "settlement", "timestamp": 1},
    {"task_id": "a", "kind": "settlement", "timestamp": 1, "due_at": -2},
])
def test_invalid_events(bad):
    with pytest.raises(ValueError):
        attribute_outage_impact(W, [bad])


def test_invalid_window_type():
    with pytest.raises(ValueError):
        attribute_outage_impact((1, 2), [])
