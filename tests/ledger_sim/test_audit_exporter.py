"""Unit tests for audit bundle JSON and Markdown exporter (P8-12)."""

from __future__ import annotations

import json
from pathlib import Path

from subnet_replay.ledger_sim.audit_exporter import (
    build_audit_bundle,
    render_audit_json,
    render_audit_markdown,
)
from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService


def test_audit_exporter_json_sorted_and_markdown_known_cost(tmp_path: Path) -> None:
    db_path = tmp_path / "audit_known.db"
    clock = ManualClock(1_700_000_000.0)
    with EscrowService(db_path, clock=clock) as svc:
        svc.credit_account("buyer:1", 2_000_000)
        svc.create_and_fund("e1", "buyer:1", 1_000_000)
        svc.lease("e1", "miner:1", lease_ttl_s=60.0)
        svc.deliver("e1", "ref-1")
        svc.settle_paid("e1", settled_cost_micros=750_000)

    bundle = build_audit_bundle(db_path, now_s=1_700_000_050.0)
    assert bundle["invariants_ok"] is True
    assert bundle["chain_ok"] is True
    assert bundle["metrics"]["total_cost_micros"] == 750_000

    rendered_json = render_audit_json(bundle)
    assert rendered_json == json.dumps(
        json.loads(rendered_json), sort_keys=True, indent=2, ensure_ascii=False
    )

    md = render_audit_markdown(bundle)
    assert "# Ledger Simulation Audit Report" in md
    assert "`PASS`" in md
    assert "$0.750000" in md


def test_audit_exporter_cost_honesty_never_renders_zero_for_unknown_cost(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "audit_unknown.db"
    clock = ManualClock(1_700_000_000.0)
    with EscrowService(db_path, clock=clock) as svc:
        svc.credit_account("buyer:1", 2_000_000)
        svc.create_and_fund("e-unk", "buyer:1", 1_000_000)
        svc.lease("e-unk", "miner:1", lease_ttl_s=60.0)
        svc.deliver("e-unk", "ref-unk")
        svc.settle_paid("e-unk")  # cost_known=False, settled_cost_micros=None

    bundle = build_audit_bundle(db_path, now_s=1_700_000_050.0)
    assert bundle["metrics"]["unknown_cost_count"] == 1
    assert bundle["metrics"]["total_cost_micros"] is None
    assert bundle["metrics"]["avg_cost_per_paid_usd"] is None

    md = render_audit_markdown(bundle)
    assert "unknown (N/A)" in md
    assert "| Total Settled Cost | unknown (N/A) |" in md
    assert "| Avg Cost per Paid Escrow | unknown (N/A) |" in md
    assert "| `e-unk` | `settled_paid` | $1.000000 | unknown |" in md
    assert "| Total Settled Cost | $0.00" not in md
    assert "| Avg Cost per Paid Escrow | $0.00" not in md
