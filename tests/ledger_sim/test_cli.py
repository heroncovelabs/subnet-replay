import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from subnet_replay.ledger_sim.cli import main

NOW = 1_700_000_000.0

SCRIPT = [
    {"action": "credit", "account": "buyer:alice", "amount_micros": 10_000_000, "now_s": NOW},
    {"action": "fund", "escrow_id": "e1", "buyer_account": "buyer:alice", "amount_micros": 3_000_000},
    {"action": "lease", "escrow_id": "e1", "miner_account": "miner:bob", "lease_ttl_s": 60},
    {"action": "deliver", "escrow_id": "e1", "delivery_ref": "ref-1", "cost_micros": 1_000_000,
     "cost_known": True},
    {"action": "settle_paid", "escrow_id": "e1"},
    {"action": "fund", "escrow_id": "e2", "buyer_account": "buyer:alice", "amount_micros": 2_000_000},
    {"action": "settle_refund", "escrow_id": "e2", "reason": "cancelled"},
    {"action": "fund", "escrow_id": "e3", "buyer_account": "buyer:alice", "amount_micros": 1_000_000},
    {"action": "lease", "escrow_id": "e3", "miner_account": "miner:bob", "lease_ttl_s": 60},
    {"action": "deliver", "escrow_id": "e3", "delivery_ref": "ref-3"},
    {"action": "dispute", "escrow_id": "e3", "reason": "bad output"},
    {"action": "resolve", "escrow_id": "e3", "decision": "refunded"},
    {"action": "fund", "escrow_id": "e4", "buyer_account": "buyer:alice", "amount_micros": 500_000},
    {"action": "lease", "escrow_id": "e4", "miner_account": "miner:bob", "lease_ttl_s": 30},
]


def _write_script(path: Path, items) -> Path:
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return path


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "ledger.db"
    assert main(["init", "--db", str(path)]) == 0
    script = _write_script(tmp_path / "script.jsonl", SCRIPT)
    assert main(["replay-script", "--db", str(path), "--script", str(script)]) == 0
    return path


def _balances(path: Path) -> dict:
    with sqlite3.connect(path) as conn:
        rows = conn.execute("SELECT account, SUM(delta_micros) FROM ledger_entries GROUP BY account")
        return dict(rows.fetchall())


def test_replay_script_executes_all_actions(db):
    balances = _balances(db)
    assert balances["miner:bob"] == 3_000_000
    assert balances["buyer:alice"] == 10_000_000 - 3_000_000 - 500_000
    assert balances["escrow:e4"] == 500_000
    with sqlite3.connect(db) as conn:
        states = dict(conn.execute("SELECT escrow_id, state FROM escrows"))
    assert states == {
        "e1": "settled_paid",
        "e2": "settled_refunded",
        "e3": "resolved_refunded",
        "e4": "leased",
    }


def test_replaying_same_script_again_is_idempotent(db, tmp_path):
    before = _balances(db)
    script = tmp_path / "script.jsonl"
    assert main(["replay-script", "--db", str(db), "--script", str(script)]) == 0
    assert _balances(db) == before


def test_verify_invariants_clean(db, capsys):
    assert main(["verify-invariants", "--db", str(db)]) == 0
    assert "invariants ok" in capsys.readouterr().out


def test_verify_invariants_detects_corrupted_history(db, capsys):
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE ledger_entries SET delta_micros = delta_micros + 1 WHERE seq_id = 2")
    assert main(["verify-invariants", "--db", str(db)]) == 2
    err = capsys.readouterr().err
    assert "hash chain" in err and "sum to 1" in err


def test_verify_invariants_detects_unbalanced_but_rehashed_row(db):
    # Appending a one-sided row with a valid hash keeps the chain intact but
    # breaks conservation.
    from subnet_replay.ledger_sim.ledger_store import LedgerStore

    with sqlite3.connect(db) as conn:
        LedgerStore(conn)._append("forged", "buyer:alice", 5, NOW, "forged")
    assert main(["verify-invariants", "--db", str(db)]) == 2


def test_reconcile_refunds_expired_lease_and_stays_clean(db, capsys):
    assert main(["reconcile", "--db", str(db), "--now", str(NOW + 3600)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["expired_leases_refunded"] == ["e4"]
    assert report["invariants_ok"] is True
    assert _balances(db)["escrow:e4"] == 0
    assert main(["reconcile", "--db", str(db), "--now", str(NOW + 3600)]) == 0
    assert json.loads(capsys.readouterr().out)["expired_leases_refunded"] == []


def test_reconcile_detects_chain_violation(db, capsys):
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE ledger_entries SET memo = 'tampered' WHERE seq_id = 1")
    assert main(["reconcile", "--db", str(db), "--now", str(NOW)]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["invariants_ok"] is False and report["violations"]


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e400", "abc", "", " 5", "5\n", "1_000"])
def test_reconcile_rejects_bad_now(db, value):
    assert main(["reconcile", "--db", str(db), "--now", value]) == 1


def test_export_report_json_to_stdout(db, capsys):
    assert main(["export-report", "--db", str(db), "--format", "json"]) == 0
    bundle = json.loads(capsys.readouterr().out)
    for field in ("invariants_ok", "chain_ok", "chain_head_hash", "balances", "metrics"):
        assert field in bundle
    assert bundle["invariants_ok"] is True


def test_export_report_markdown_to_file(db, tmp_path):
    out = tmp_path / "report.md"
    assert main(["export-report", "--db", str(db), "--format", "markdown", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# Ledger Audit Report")
    assert "$0.00" not in text


def test_export_report_unwritable_out_is_io_error(db, tmp_path):
    out = tmp_path / "missing-dir" / "report.json"
    assert main(["export-report", "--db", str(db), "--format", "json", "--out", str(out)]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        ["verify-invariants"],
        ["reconcile"],
        ["export-report"],
        ["replay-script"],
    ],
)
def test_missing_database_returns_1(tmp_path, argv):
    extra = {
        "export-report": ["--format", "json"],
        "replay-script": ["--script", str(_write_script(tmp_path / "s.jsonl", SCRIPT[:1]))],
    }.get(argv[0], [])
    assert main(argv + ["--db", str(tmp_path / "nope.db")] + extra) == 1
    assert not (tmp_path / "nope.db").exists()


def test_missing_script_returns_1(db, tmp_path):
    assert main(["replay-script", "--db", str(db), "--script", str(tmp_path / "nope.jsonl")]) == 1


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["bogus"],
        ["init"],
        ["export-report", "--db", "x.db", "--format", "csv"],
    ],
)
def test_usage_errors_return_1(argv):
    assert main(argv) == 1


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        "[1, 2]",
        "",
        '{"action": "mint", "account": "buyer:alice", "amount_micros": 1}',
        '{"action": "credit", "account": "buyer:alice"}',
        '{"action": "credit", "account": "buyer:alice", "amount_micros": 1, "extra": 1}',
        '{"action": "credit", "account": "buyer:alice", "amount_micros": -5}',
        '{"action": "credit", "account": "buyer:alice", "amount_micros": 1.5}',
        '{"action": "credit", "account": "buyer:alice", "amount_micros": 1, "now_s": NaN}',
        '{"action": "credit", "account": "buyer:alice", "amount_micros": 1, "now_s": true}',
        '{"action": "credit", "account": "buyer:alice", "amount_micros": 1, "amount_micros": 2}',
        '{"action": "resolve", "escrow_id": "e1", "decision": "maybe"}',
        '{"action": "settle_paid", "escrow_id": "missing"}',
    ],
)
def test_malformed_script_line_returns_1(db, tmp_path, line):
    script = tmp_path / "bad.jsonl"
    script.write_text(json.dumps(SCRIPT[0]) + "\n" + line + "\n", encoding="utf-8")
    before = _balances(db)
    assert main(["replay-script", "--db", str(db), "--script", str(script)]) == 1
    assert _balances(db) == before


def test_python_dash_m_entry_point(tmp_path):
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    db_path = tmp_path / "cli.db"

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "subnet_replay.ledger_sim.cli", *args],
            capture_output=True, text=True, env=env,
        )

    assert run("init", "--db", str(db_path)).returncode == 0
    script = _write_script(tmp_path / "s.jsonl", SCRIPT[:5])
    assert run("replay-script", "--db", str(db_path), "--script", str(script)).returncode == 0
    assert run("verify-invariants", "--db", str(db_path)).returncode == 0
    assert run("reconcile", "--db", str(db_path), "--now", str(NOW)).returncode == 0
    assert run("export-report", "--db", str(db_path), "--format", "markdown").returncode == 0
    assert run("verify-invariants", "--db", str(tmp_path / "nope.db")).returncode == 1
