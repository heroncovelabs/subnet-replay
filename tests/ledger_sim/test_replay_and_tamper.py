"""Tamper detection, webhook replay rejection, and Cost Honesty rendering tests (P8-16)."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import pytest

from subnet_replay.ledger_sim.audit_exporter import (
    build_audit_bundle,
    render_audit_json,
    render_audit_markdown,
)
from subnet_replay.ledger_sim.cli import main as cli_main
from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService
from subnet_replay.ledger_sim.webhook_signer import sign_webhook, verify_webhook


def test_one_microdollar_sqlite_tamper_caught_by_verify_chain_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "tamper.db"
    clock = ManualClock(1_700_000_000.0)

    with EscrowService(db_path, clock=clock) as svc:
        svc.credit_account("buyer:1", 2_000_000)
        svc.create_and_fund("e1", "buyer:1", 1_000_000)
        svc.lease("e1", "miner:1", lease_ttl_s=60.0)
        svc.deliver("e1", "ref-1")
        svc.settle_paid("e1", settled_cost_micros=950_000)
        assert svc.ledger.verify_chain() == (True, None)
        assert svc.verify_invariants() == (True, [])

    assert cli_main(["verify-invariants", "--db", str(db_path)]) == 0
    capsys.readouterr()

    # Directly tamper a single row by 1 microdollar (+1) in SQLite
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "UPDATE ledger_entries SET delta_micros = delta_micros + 1 WHERE seq_id = 6"
        )
        conn.commit()
    finally:
        conn.close()

    with EscrowService(db_path) as svc:
        chain_ok, chain_err = svc.ledger.verify_chain()
        assert chain_ok is False
        assert chain_err is not None
        inv_ok, violations = svc.verify_invariants()
        assert inv_ok is False
        assert any("ledger_chain" in v for v in violations)

    exit_code = cli_main(["verify-invariants", "--db", str(db_path)])
    assert exit_code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["invariants_ok"] is False
    assert len(payload["violations"]) >= 1


def test_webhook_replay_and_tamper_rejection() -> None:
    secret = "whsec_replay_guard"
    t0 = 1_700_000_000
    body = b'{"escrow_id":"e1","state":"settled_paid","amount_micros":1000000}'
    sig_header = sign_webhook(secret, t0, body)

    # Fresh delivery succeeds
    assert verify_webhook(secret, sig_header, body, now_s=t0 + 10, tolerance_s=300.0) is True

    # Replayed after tolerance window fails
    assert (
        verify_webhook(secret, sig_header, body, now_s=t0 + 301, tolerance_s=300.0)
        is False
    )

    # Future-dated replay beyond tolerance fails
    assert (
        verify_webhook(secret, sig_header, body, now_s=t0 - 301, tolerance_s=300.0)
        is False
    )

    # 1-byte body mutation fails
    tampered_body = b'{"escrow_id":"e1","state":"settled_paid","amount_micros":1000001}'
    assert verify_webhook(secret, sig_header, tampered_body, now_s=t0 + 10) is False


def test_cost_honesty_rendering_across_bundle_json_and_markdown(tmp_path: Path) -> None:
    db_path = tmp_path / "cost_honesty.db"
    clock = ManualClock(1_700_000_000.0)

    with EscrowService(db_path, clock=clock) as svc:
        svc.credit_account("buyer:ch", 5_000_000)

        # Known cost escrow
        svc.create_and_fund("e-known", "buyer:ch", 1_000_000)
        svc.lease("e-known", "miner:1", lease_ttl_s=60.0)
        svc.deliver("e-known", "ref-k")
        svc.settle_paid("e-known", settled_cost_micros=700_000)

        # Unknown cost escrow
        svc.create_and_fund("e-unknown", "buyer:ch", 1_000_000)
        svc.lease("e-unknown", "miner:2", lease_ttl_s=60.0)
        svc.deliver("e-unknown", "ref-u")
        svc.settle_paid("e-unknown")  # cost_known=False

    bundle = build_audit_bundle(db_path, now_s=1_700_000_100.0)
    assert bundle["metrics"]["known_cost_count"] == 1
    assert bundle["metrics"]["unknown_cost_count"] == 1
    assert bundle["metrics"]["total_cost_micros"] is None
    assert bundle["metrics"]["avg_cost_per_paid_usd"] is None

    json_str = render_audit_json(bundle)
    parsed = json.loads(json_str)
    assert parsed["metrics"]["total_cost_micros"] is None
    assert parsed["metrics"]["avg_cost_per_paid_usd"] is None

    md = render_audit_markdown(bundle)
    assert "| Total Settled Cost | unknown (N/A) |" in md
    assert "| Avg Cost per Paid Escrow | unknown (N/A) |" in md
    assert "| `e-unknown` | `settled_paid` | $1.000000 | unknown |" in md
    assert "| `e-known` | `settled_paid` | $1.000000 | $0.700000 |" in md
    for line in md.splitlines():
        if (
            "Settled Cost" in line
            or "Avg Cost" in line
            or line.startswith("| `e-unknown` |")
        ):
            assert "$0.00" not in line
