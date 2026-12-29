import dataclasses
from dataclasses import dataclass

import pytest

from subnet_replay.ledger_sim.metrics_rollup import MetricsSnapshot, compute_metrics
from subnet_replay.ledger_sim.state_machine import EscrowState


@dataclass(frozen=True)
class EscrowRecord:
    state: str
    amount_micros: int
    cost_known: bool
    settled_cost_micros: int | None


def _rec(state, amount=1_000_000, cost=0, known=True):
    return EscrowRecord(state, amount, known, cost)


def _dict(state, amount=1_000_000, cost=0, known=True):
    return {
        "state": state,
        "amount_micros": amount,
        "cost_known": known,
        "settled_cost_micros": cost,
    }


def test_empty_input():
    snap = compute_metrics([])
    assert snap == MetricsSnapshot(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None)


def test_snapshot_is_frozen():
    snap = compute_metrics([])
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.paid_count = 1


@pytest.mark.parametrize("make", [_rec, _dict])
def test_classifies_every_state(make):
    escrows = [
        make("settled_paid", amount=2_000_000, cost=100),
        make("resolved_paid", amount=3_000_000, cost=200),
        make("settled_refunded", amount=500_000, cost=10),
        make("resolved_refunded", amount=700_000, cost=20),
        make("disputed", amount=9_000_000, cost=5),
        make("created", cost=1),
        make("funded", cost=1),
        make("leased", cost=1),
        make("delivered", cost=1),
    ]
    snap = compute_metrics(escrows)
    assert snap.total_escrows == 9
    assert snap.paid_count == 2
    assert snap.refunded_count == 2
    assert snap.disputed_count == 1
    assert snap.active_count == 4
    assert snap.settled_paid_micros == 5_000_000
    assert snap.refunded_micros == 1_200_000
    assert snap.known_cost_count == 9
    assert snap.unknown_cost_count == 0
    assert snap.total_cost_micros == 339
    assert snap.avg_cost_per_paid_usd == pytest.approx(339 / 2 / 1_000_000)
    assert snap.acceptance_rate == pytest.approx(0.5)


def test_accepts_enum_states_and_mixed_inputs():
    escrows = [_rec(EscrowState.SETTLED_PAID), _dict(EscrowState.RESOLVED_REFUNDED)]
    snap = compute_metrics(escrows)
    assert (snap.paid_count, snap.refunded_count) == (1, 1)


def test_unknown_cost_flag_forces_none():
    escrows = [_rec("settled_paid", cost=100), _rec("settled_paid", cost=50, known=False)]
    snap = compute_metrics(escrows)
    assert snap.known_cost_count == 1
    assert snap.unknown_cost_count == 1
    assert snap.total_cost_micros is None
    assert snap.avg_cost_per_paid_usd is None


def test_missing_cost_value_forces_none_even_if_flagged_known():
    escrows = [_dict("settled_paid", cost=100), _dict("settled_paid", cost=None, known=True)]
    snap = compute_metrics(escrows)
    assert snap.unknown_cost_count == 1
    assert snap.total_cost_micros is None
    assert snap.avg_cost_per_paid_usd is None


def test_legitimate_zero_cost_is_preserved():
    snap = compute_metrics([_rec("settled_paid", cost=0), _rec("resolved_paid", cost=0)])
    assert snap.unknown_cost_count == 0
    assert snap.total_cost_micros == 0
    assert snap.avg_cost_per_paid_usd == 0.0


def test_avg_cost_is_none_without_paid_escrows():
    snap = compute_metrics([_rec("settled_refunded", cost=40)])
    assert snap.total_cost_micros == 40
    assert snap.avg_cost_per_paid_usd is None
    assert snap.acceptance_rate == 0.0


def test_acceptance_rate_none_when_nothing_decided():
    snap = compute_metrics([_rec("disputed"), _rec("funded")])
    assert snap.acceptance_rate is None


@pytest.mark.parametrize("state", ["unknown", "", "PAID", "settled_paid\n", None, 3])
def test_rejects_unknown_state(state):
    with pytest.raises(ValueError):
        compute_metrics([_dict(state)])


@pytest.mark.parametrize("field", ["state", "amount_micros", "cost_known", "settled_cost_micros"])
def test_rejects_missing_field(field):
    escrow = _dict("settled_paid")
    del escrow[field]
    with pytest.raises(ValueError):
        compute_metrics([escrow])


def test_rejects_object_missing_attribute():
    with pytest.raises(ValueError):
        compute_metrics([object()])


@pytest.mark.parametrize("amount", [1.5, "100", True, None])
def test_rejects_non_int_amount(amount):
    with pytest.raises(TypeError):
        compute_metrics([_dict("settled_paid", amount=amount)])


@pytest.mark.parametrize("field", ["amount", "cost"])
def test_rejects_negative_micros(field):
    with pytest.raises(ValueError):
        compute_metrics([_dict("settled_paid", **{field: -1})])


@pytest.mark.parametrize("cost", [1.0, "0", False])
def test_rejects_non_int_cost(cost):
    with pytest.raises(TypeError):
        compute_metrics([_dict("settled_paid", cost=cost)])


@pytest.mark.parametrize("known", [1, 0, "yes", None])
def test_rejects_non_bool_cost_known(known):
    with pytest.raises(TypeError):
        compute_metrics([_dict("settled_paid", known=known)])


@pytest.mark.parametrize("escrows", ["settled_paid", b"x", {"state": "settled_paid"}])
def test_rejects_non_sequence_input(escrows):
    with pytest.raises(TypeError):
        compute_metrics(escrows)
