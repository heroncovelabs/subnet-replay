"""Unit tests for metrics_rollup and Cost Honesty enforcement (P8-10)."""

from __future__ import annotations

import pytest

from subnet_replay.ledger_sim.escrow_service import EscrowRecord
from subnet_replay.ledger_sim.metrics_rollup import MetricsSnapshot, compute_metrics


def _make_escrow(
    eid: str,
    state: str,
    amount_micros: int = 1_000_000,
    settled_cost_micros: int | None = None,
    cost_known: bool = False,
) -> EscrowRecord:
    return EscrowRecord(
        escrow_id=eid,
        buyer_account="buyer:1",
        miner_account="miner:1",
        amount_micros=amount_micros,
        state=state,
        lease_expires_at_s=None,
        delivery_ref="ref" if state != "funded" else None,
        created_at_s=100.0,
        updated_at_s=110.0,
        settled_cost_micros=settled_cost_micros,
        cost_known=cost_known,
    )


def test_metrics_all_known_costs() -> None:
    escrows = [
        _make_escrow("e1", "settled_paid", 1_000_000, 800_000, True),
        _make_escrow("e2", "resolved_paid", 2_000_000, 1_200_000, True),
        _make_escrow("e3", "settled_refunded", 500_000, None, False),
        _make_escrow("e4", "disputed", 750_000, None, False),
        _make_escrow("e5", "funded", 250_000, None, False),
    ]
    snap = compute_metrics(escrows)
    assert isinstance(snap, MetricsSnapshot)
    assert snap.total_escrows == 5
    assert snap.paid_count == 2
    assert snap.refunded_count == 1
    assert snap.disputed_count == 1
    assert snap.active_count == 2
    assert snap.settled_paid_micros == 3_000_000
    assert snap.refunded_micros == 500_000
    assert snap.known_cost_count == 2
    assert snap.unknown_cost_count == 0
    assert snap.total_cost_micros == 2_000_000
    assert snap.avg_cost_per_paid_usd == pytest.approx(1.0)
    assert snap.acceptance_rate == pytest.approx(2 / 3)


def test_metrics_cost_honesty_with_any_unknown_cost() -> None:
    escrows = [
        _make_escrow("e1", "settled_paid", 1_000_000, 800_000, True),
        _make_escrow("e2", "settled_paid", 2_000_000, None, False),
    ]
    snap = compute_metrics(escrows)
    assert snap.paid_count == 2
    assert snap.known_cost_count == 1
    assert snap.unknown_cost_count == 1
    assert snap.total_cost_micros is None
    assert snap.avg_cost_per_paid_usd is None
    assert snap.acceptance_rate == pytest.approx(1.0)


def test_metrics_empty() -> None:
    snap = compute_metrics([])
    assert snap.total_escrows == 0
    assert snap.total_cost_micros == 0
    assert snap.avg_cost_per_paid_usd is None
    assert snap.acceptance_rate is None
