import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from subnet_replay.ledger_sim.cli import main

SRC_DIR = Path(__file__).resolve().parents[2] / "src"

SCRIPT = [
    {"action": "credit", "account": "alice", "amount_micros": 5_000_000, "at": 1000.0},
    {"action": "fund", "escrow_id": "e1", "buyer_account": "alice", "amount_micros": 2_000_000},
    {"action": "lease", "escrow_id": "e1", "miner_account": "miner1", "lease_ttl_s": 60},
    {"action": "deliver", "escrow_id": "e1", "delivery_ref": "ref-1",
     "cost_micros": 1_500_000, "cost_known": True, "at": 1010.0},
    {"action": "settle_paid", "escrow_id": "e1"},
    {"action": "fund", "escrow_id": "e2", "buyer_account": "alice", "amount_micros": 1_000_000},
    {"action": "settle_refund", "escrow_id": "e2", "reason": "cancelled"},
    {"action": "fund", "escrow_id": "e3", "buyer_account": "alice", "amount_micros": 1_000_000},
    {"action": "lease", "escrow_id": "e3", "miner_account": "miner1", "lease_ttl_s": 60},
    {"action": "deliver", "escrow_id": "e3", "delivery_ref": "ref-3"},
    {"action": "dispute", "escrow_id": "e3", "reason": "bad output"},
    {"action": "resolve", "escrow_id": "e3", "decision": "refunded"},
]


def _write_script(path, actions):
    path.write_text("".join(json.dumps(a) + "\n" for a in actions), encoding="utf-8")
    return path


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "ledger.db"
    assert main(["init", "--db", str(path)]) == 0
    return path


@pytest.fixture
def replayed_db(db, tmp_path):
    script = _write_script(tmp_path / "script.jsonl", SCRIPT)
    assert main(["replay-script", "--db", str(db), "--script", str(script)]) == 0
    return db


def _balance(db, account):
    with sqlite3.connect(db) as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(delta_micros), 0) FROM journal_entries WHERE account = ?",
            (account,),
        ).fetchone()
    return row[0]


def test_replay_script_applies_all_actions(db, tmp_path, capsys):
    script = _write_script(tmp_path / "script.jsonl", SCRIPT)
    assert main(["replay-script", "--db", str(db), "--script", str(script)]) == 0
    assert json.loads(capsys.readouterr().out) == {"actions_applied": 12}
    assert _balance(db, "alice") == 3_000_000
    assert _balance(db, "miner1") == 2_000_000


def test_replay_script_is_idempotent(replayed_db, tmp_path):
    script = _write_script(tmp_path / "script.jsonl", SCRIPT)
    assert main(["replay-script", "--db", str(replayed_db), "--script", str(script)]) == 0
    assert _balance(replayed_db, "alice") == 3_000_000


def test_verify_invariants_clean(replayed_db, capsys):
    capsys.readouterr()
    assert main(["verify-invariants", "--db", str(replayed_db)]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "violations": []}


def test_verify_invariants_detects_corrupted_row(replayed_db, capsys):
    with sqlite3.connect(replayed_db) as conn:
        conn.execute("UPDATE journal_entries SET memo = 'tampered' WHERE seq_id = 1")
    capsys.readouterr()
    assert main(["verify-invariants", "--db", str(replayed_db)]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert any("chain" in v for v in out["violations"])


def test_verify_invariants_detects_unbalanced_row(replayed_db, capsys):
    with sqlite3.connect(replayed_db) as conn:
        conn.execute("UPDATE journal_entries SET delta_micros = delta_micros + 1 WHERE seq_id = 2")
    capsys.readouterr()
    assert main(["verify-invariants", "--db", str(replayed_db)]) == 2
    out = json.loads(capsys.readouterr().out)
    assert any("sum to" in v for v in out["violations"])


def test_reconcile_clean_and_refunds_expired_lease(db, tmp_path, capsys):
    script = _write_script(tmp_path / "s.jsonl", [
        {"action": "credit", "account": "bob", "amount_micros": 100, "at": 50.0},
        {"action": "fund", "escrow_id": "x", "buyer_account": "bob", "amount_micros": 100},
        {"action": "lease", "escrow_id": "x", "miner_account": "m", "lease_ttl_s": 10},
    ])
    assert main(["replay-script", "--db", str(db), "--script", str(script)]) == 0
    capsys.readouterr()
    assert main(["reconcile", "--db", str(db), "--now", "100"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["expired_leases_refunded"] == ["x"]
    assert report["invariants_ok"] is True
    assert _balance(db, "bob") == 100


def test_reconcile_detects_corruption(replayed_db):
    with sqlite3.connect(replayed_db) as conn:
        conn.execute("UPDATE journal_entries SET delta_micros = 7 WHERE seq_id = 1")
    assert main(["reconcile", "--db", str(replayed_db), "--now", "2000"]) == 2


@pytest.mark.parametrize("now", ["nan", "inf", "-inf", "1e999", "", "1.0\n", "abc", "1_000"])
def test_reconcile_rejects_bad_now(replayed_db, now):
    assert main(["reconcile", "--db", str(replayed_db), "--now", now]) == 1


def test_export_report_json(replayed_db, tmp_path):
    out = tmp_path / "report.json"
    assert main(["export-report", "--db", str(replayed_db), "--format", "json",
                 "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["invariants"] == {"ok": True, "violations": []}
    assert report["metrics"]["paid_count"] == 1
    assert report["metrics"]["refunded_count"] == 2
    assert report["balances_micros"]["alice"] == 3_000_000
    assert [e["escrow_id"] for e in report["escrows"]] == ["e1", "e2", "e3"]


def test_export_report_markdown_stdout(replayed_db, capsys):
    capsys.readouterr()
    assert main(["export-report", "--db", str(replayed_db), "--format", "markdown"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("# Ledger report")
    assert "All invariants hold." in text
    assert "| e1 | settled_paid | alice | miner1 | 2000000 |" in text


def test_missing_db_returns_1(tmp_path):
    missing = str(tmp_path / "missing.db")
    assert main(["verify-invariants", "--db", missing]) == 1
    assert main(["reconcile", "--db", missing]) == 1
    assert main(["export-report", "--db", missing, "--format", "json"]) == 1
    assert not Path(missing).exists()


def test_missing_script_returns_1(db, tmp_path):
    assert main(["replay-script", "--db", str(db), "--script", str(tmp_path / "no.jsonl")]) == 1


@pytest.mark.parametrize("argv", [
    [],
    ["bogus"],
    ["init"],
    ["export-report", "--db", "x.db", "--format", "html"],
])
def test_usage_errors_return_1(argv):
    assert main(argv) == 1


@pytest.mark.parametrize("line", [
    "not json",
    "[1, 2]",
    "",
    '{"action": "explode"}',
    '{"action": "credit", "account": "a"}',
    '{"action": "credit", "account": "a", "amount_micros": 1, "extra": 1}',
    '{"action": "credit", "account": "a", "amount_micros": 1, "amount_micros": 2}',
    '{"action": "credit", "account": "a", "amount_micros": 1, "at": NaN}',
    '{"action": "credit", "account": "a", "amount_micros": 1, "at": true}',
    '{"action": "credit", "account": "a", "amount_micros": 1.5}',
    '{"action": "credit", "account": "system:mint", "amount_micros": 1}',
    '{"action": "settle_paid", "escrow_id": "nope"}',
])
def test_replay_script_rejects_bad_lines(db, tmp_path, line):
    script = tmp_path / "bad.jsonl"
    script.write_text(line + "\n", encoding="utf-8")
    assert main(["replay-script", "--db", str(db), "--script", str(script)]) == 1


def test_replay_script_rejects_blank_line_in_middle(db, tmp_path):
    script = tmp_path / "s.jsonl"
    script.write_text(json.dumps(SCRIPT[0]) + "\n\n" + json.dumps(SCRIPT[1]) + "\n")
    assert main(["replay-script", "--db", str(db), "--script", str(script)]) == 1


def test_python_dash_m(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    db = tmp_path / "ledger.db"
    script = _write_script(tmp_path / "script.jsonl", SCRIPT)

    def run(*args):
        return subprocess.run(
            [sys.executable, "-m", "subnet_replay.ledger_sim.cli", *args],
            env=env, capture_output=True, text=True,
        )

    assert run("init", "--db", str(db)).returncode == 0
    assert run("replay-script", "--db", str(db), "--script", str(script)).returncode == 0
    assert run("verify-invariants", "--db", str(db)).returncode == 0
    assert run("reconcile", "--db", str(db), "--now", "5000").returncode == 0
    result = run("export-report", "--db", str(db), "--format", "json")
    assert result.returncode == 0
    assert json.loads(result.stdout)["invariants"]["ok"] is True
    assert run("verify-invariants", "--db", str(tmp_path / "missing.db")).returncode == 1
