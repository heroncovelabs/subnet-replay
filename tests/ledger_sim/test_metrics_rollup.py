import dataclasses
from dataclasses import dataclass

import pytest

from subnet_replay.ledger_sim.metrics_rollup import MetricsSnapshot, compute_metrics
from subnet_replay.ledger_sim.state_machine import EscrowState


@dataclass(frozen=True)
class EscrowRecord:
    state: str
    amount_micros: int
    cost_known: bool = True
    settled_cost_micros: int | None = 0


def _escrow(state, amount_micros=1_000_000, cost_known=True, settled_cost_micros=0):
    return {
        "state": state,
        "amount_micros": amount_micros,
        "cost_known": cost_known,
        "settled_cost_micros": settled_cost_micros,
    }


def test_snapshot_is_frozen():
    snapshot = compute_metrics([])
    with pytest.raises(dataclasses.FrozenInstanceError):
        snapshot.paid_count = 1


def test_empty_input():
    assert compute_metrics([]) == MetricsSnapshot(
        total_escrows=0,
        paid_count=0,
        refunded_count=0,
        disputed_count=0,
        active_count=0,
        settled_paid_micros=0,
        refunded_micros=0,
        known_cost_count=0,
        unknown_cost_count=0,
        total_cost_micros=0,
        avg_cost_per_paid_usd=None,
        acceptance_rate=None,
    )


def test_classifies_every_state():
    escrows = [
        _escrow("settled_paid", 1_000_000),
        _escrow("resolved_paid", 2_000_000),
        _escrow("settled_refunded", 300_000),
        _escrow("resolved_refunded", 400_000),
        _escrow("disputed", 5_000_000),
        _escrow("created"),
        _escrow("funded"),
        _escrow("leased"),
        _escrow("delivered"),
    ]
    snapshot = compute_metrics(escrows)
    assert snapshot.total_escrows == 9
    assert snapshot.paid_count == 2
    assert snapshot.refunded_count == 2
    assert snapshot.disputed_count == 1
    assert snapshot.active_count == 4
    assert snapshot.settled_paid_micros == 3_000_000
    assert snapshot.refunded_micros == 700_000
    assert snapshot.acceptance_rate == 0.5


def test_accepts_dataclasses_and_enum_states():
    escrows = [
        EscrowRecord(EscrowState.SETTLED_PAID, 1_500_000, True, 250_000),
        EscrowRecord("resolved_paid", 500_000, True, 750_000),
        EscrowRecord(EscrowState.SETTLED_REFUNDED, 200_000, True, 0),
    ]
    snapshot = compute_metrics(escrows)
    assert snapshot.paid_count == 2
    assert snapshot.refunded_count == 1
    assert snapshot.settled_paid_micros == 2_000_000
    assert snapshot.refunded_micros == 200_000
    assert snapshot.known_cost_count == 3
    assert snapshot.unknown_cost_count == 0
    assert snapshot.total_cost_micros == 1_000_000
    assert snapshot.avg_cost_per_paid_usd == pytest.approx(0.5)
    assert snapshot.acceptance_rate == pytest.approx(2 / 3)


def test_mixed_dicts_and_dataclasses():
    escrows = [_escrow("settled_paid"), EscrowRecord("disputed", 1)]
    snapshot = compute_metrics(escrows)
    assert snapshot.paid_count == 1
    assert snapshot.disputed_count == 1


def test_known_zero_cost_is_preserved():
    snapshot = compute_metrics([_escrow("settled_paid", cost_known=True, settled_cost_micros=0)])
    assert snapshot.known_cost_count == 1
    assert snapshot.unknown_cost_count == 0
    assert snapshot.total_cost_micros == 0
    assert snapshot.avg_cost_per_paid_usd == 0.0


@pytest.mark.parametrize(
    "unknown",
    [
        _escrow("settled_paid", cost_known=False, settled_cost_micros=0),
        _escrow("settled_paid", cost_known=False, settled_cost_micros=123),
        _escrow("settled_paid", cost_known=True, settled_cost_micros=None),
        _escrow("settled_paid", cost_known=False, settled_cost_micros=None),
        _escrow("created", cost_known=False, settled_cost_micros=None),
        {"state": "settled_paid", "amount_micros": 1},
        EscrowRecord("settled_paid", 1, False, None),
    ],
)
def test_any_unknown_cost_hides_totals(unknown):
    escrows = [_escrow("settled_paid", settled_cost_micros=500_000), unknown]
    snapshot = compute_metrics(escrows)
    assert snapshot.unknown_cost_count == 1
    assert snapshot.known_cost_count == 1
    assert snapshot.total_cost_micros is None
    assert snapshot.avg_cost_per_paid_usd is None


def test_no_paid_escrows_gives_no_average():
    snapshot = compute_metrics([_escrow("settled_refunded", settled_cost_micros=10)])
    assert snapshot.total_cost_micros == 10
    assert snapshot.avg_cost_per_paid_usd is None
    assert snapshot.acceptance_rate == 0.0


def test_acceptance_rate_ignores_active_and_disputed():
    snapshot = compute_metrics([_escrow("settled_paid"), _escrow("disputed"), _escrow("leased")])
    assert snapshot.acceptance_rate == 1.0


@pytest.mark.parametrize(
    "escrow, error",
    [
        (_escrow("SETTLED_PAID"), ValueError),
        (_escrow("settled_paid "), ValueError),
        (_escrow(""), ValueError),
        (_escrow(None), TypeError),
        ({"amount_micros": 1}, ValueError),
        ({"state": "settled_paid"}, ValueError),
        (_escrow("settled_paid", amount_micros=-1), ValueError),
        (_escrow("settled_paid", amount_micros=1.0), TypeError),
        (_escrow("settled_paid", amount_micros=True), TypeError),
        (_escrow("settled_paid", settled_cost_micros=-1), ValueError),
        (_escrow("settled_paid", settled_cost_micros=1.5), TypeError),
        (_escrow("settled_paid", cost_known="yes"), TypeError),
        (_escrow("settled_paid", cost_known=1), TypeError),
    ],
)
def test_rejects_malformed_escrows(escrow, error):
    with pytest.raises(error):
        compute_metrics([escrow])


@pytest.mark.parametrize("escrows", [None, "settled_paid", {"state": "settled_paid"}])
def test_rejects_non_sequence_input(escrows):
    with pytest.raises(TypeError):
        compute_metrics(escrows)
