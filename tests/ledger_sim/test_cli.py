"""Unit tests for the ledger_sim CLI (P8-13)."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import pytest

from subnet_replay.ledger_sim.cli import main


def test_cli_init_replay_reconcile_export_and_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "cli.db"
    script_path = tmp_path / "script.json"
    out_md = tmp_path / "report.md"

    assert main(["init", "--db", str(db_path)]) == 0
    assert db_path.is_file()
    capsys.readouterr()

    steps = [
        {"action": "credit", "account": "buyer:1", "amount_micros": 3_000_000},
        {
            "action": "create_and_fund",
            "escrow_id": "e1",
            "buyer_account": "buyer:1",
            "amount_micros": 1_000_000,
        },
        {
            "action": "lease",
            "escrow_id": "e1",
            "miner_account": "miner:1",
            "lease_ttl_s": 60.0,
        },
        {"action": "advance_clock", "seconds": 10.0},
        {"action": "deliver", "escrow_id": "e1", "delivery_ref": "ref-1"},
        {
            "action": "settle_paid",
            "escrow_id": "e1",
            "settled_cost_micros": 800_000,
        },
        {
            "action": "create_and_fund",
            "escrow_id": "e2",
            "buyer_account": "buyer:1",
            "amount_micros": 1_000_000,
        },
        {
            "action": "lease",
            "escrow_id": "e2",
            "miner_account": "miner:2",
            "lease_ttl_s": 30.0,
        },
    ]
    script_path.write_text(json.dumps(steps), encoding="utf-8")

    assert (
        main(
            [
                "replay-script",
                "--db",
                str(db_path),
                "--script",
                str(script_path),
                "--start-s",
                "1700000000",
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["steps_executed"] == len(steps)

    # Reconcile after e2 lease expires
    assert (
        main(["reconcile", "--db", str(db_path), "--now-s", "1700000100"]) == 0
    )
    rec = json.loads(capsys.readouterr().out)
    assert rec["expired_leases_refunded"] == 1
    assert rec["invariants_ok"] is True

    # Verify invariants -> 0
    assert main(["verify-invariants", "--db", str(db_path)]) == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["invariants_ok"] is True

    # Export markdown report to file
    assert (
        main(
            [
                "export-report",
                "--db",
                str(db_path),
                "--format",
                "markdown",
                "--out",
                str(out_md),
                "--now-s",
                "1700000100",
            ]
        )
        == 0
    )
    md_text = out_md.read_text(encoding="utf-8")
    assert "$0.800000" in md_text
    assert "`PASS`" in md_text

    # Tamper 1 microdollar -> verify-invariants returns exit code 2
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "UPDATE ledger_entries SET delta_micros = delta_micros + 1 WHERE seq_id = 2"
        )
        conn.commit()
    finally:
        conn.close()

    assert main(["verify-invariants", "--db", str(db_path)]) == 2
    tampered = json.loads(capsys.readouterr().out)
    assert tampered["invariants_ok"] is False
    assert len(tampered["violations"]) >= 1


def test_cli_missing_files_and_usage_errors_return_one(tmp_path: Path) -> None:
    missing_db = tmp_path / "nope.db"
    missing_script = tmp_path / "nope.json"

    assert main(["verify-invariants", "--db", str(missing_db)]) == 1
    assert main(["reconcile", "--db", str(missing_db)]) == 1
    assert main(["export-report", "--db", str(missing_db)]) == 1
    assert (
        main(["replay-script", "--db", str(missing_db), "--script", str(missing_script)])
        == 1
    )
    assert main(["unknown-subcommand"]) == 1
