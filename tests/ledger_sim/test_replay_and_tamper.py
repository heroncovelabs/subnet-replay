"""Cross-module checks: journal tamper detection, webhook replay window and
Cost Honesty in the audit exports."""
import json
import sqlite3

import pytest

from subnet_replay.ledger_sim.audit_exporter import (
    build_audit_bundle,
    render_audit_json,
    render_audit_markdown,
)
from subnet_replay.ledger_sim.cli import main
from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService
from subnet_replay.ledger_sim.ledger_store import LedgerStore
from subnet_replay.ledger_sim.webhook_signer import sign_webhook, verify_webhook

NOW = 1_700_000_000.0
BUYER = "buyer:alice"
MINER = "miner:bob"

SECRET = "hunter2"
PAYLOAD = b'{"event":"settled","escrow_id":"e1","amount_micros":2000000}'
TS = 1_700_000_000


@pytest.fixture
def db(tmp_path):
    """A ledger with one paid escrow of known cost and one of unknown cost."""
    path = tmp_path / "ledger.db"
    service = EscrowService(path, clock=ManualClock(NOW))
    try:
        service.credit_account(BUYER, 10_000_000, "credit-1")
        for escrow_id, amount, cost in (("e1", 2_000_000, 500_000), ("e2", 1_000_000, None)):
            service.create_and_fund(escrow_id, BUYER, amount, f"fund-{escrow_id}")
            service.lease(escrow_id, MINER, 60.0, f"lease-{escrow_id}")
            service.deliver(
                escrow_id,
                f"ref-{escrow_id}",
                f"deliver-{escrow_id}",
                cost_micros=cost,
                cost_known=cost is not None,
            )
            service.settle_paid(escrow_id, f"settle-{escrow_id}")
    finally:
        service.close()
    return path


def _verify_chain(path):
    conn = sqlite3.connect(path)
    try:
        return LedgerStore(conn).verify_chain()
    finally:
        conn.close()


def _execute(path, sql, params=()):
    conn = sqlite3.connect(path)
    try:
        with conn:
            conn.execute(sql, params)
    finally:
        conn.close()


# --- Journal SHA-256 chain tamper detection --------------------------------


def test_untampered_journal_is_clean(db):
    assert _verify_chain(db) == (True, None)
    assert main(["verify-invariants", "--db", str(db)]) == 0


@pytest.mark.parametrize("delta", [1, -1])
def test_one_microdollar_tamper_fails_chain_and_cli(db, delta, capsys):
    _execute(db, "UPDATE ledger_entries SET delta_micros = delta_micros + ? WHERE seq_id = 3", (delta,))

    ok, reason = _verify_chain(db)
    assert ok is False
    assert reason.startswith("seq_id 3:")

    assert main(["verify-invariants", "--db", str(db)]) == 2
    assert "hash chain" in capsys.readouterr().err


def test_balanced_one_microdollar_tamper_is_caught_by_chain_alone(db, capsys):
    # Shift 1 micro between two rows so all balances still sum to zero: only
    # the hash chain can reveal the edit.
    _execute(db, "UPDATE ledger_entries SET delta_micros = delta_micros + 1 WHERE seq_id = 3")
    _execute(db, "UPDATE ledger_entries SET delta_micros = delta_micros - 1 WHERE seq_id = 4")
    conn = sqlite3.connect(db)
    try:
        assert sum(LedgerStore(conn).all_balances().values()) == 0
    finally:
        conn.close()

    ok, reason = _verify_chain(db)
    assert ok is False
    assert reason.startswith("seq_id 3:")

    assert main(["verify-invariants", "--db", str(db)]) == 2
    err = capsys.readouterr().err
    assert "hash chain" in err and "sum to" not in err


def test_tamper_is_reported_in_audit_exports(db):
    _execute(db, "UPDATE ledger_entries SET delta_micros = delta_micros + 1 WHERE seq_id = 1")
    bundle = build_audit_bundle(db, now_s=NOW)

    decoded = json.loads(render_audit_json(bundle))
    assert decoded["chain_ok"] is False
    assert decoded["invariants_ok"] is False

    text = render_audit_markdown(bundle)
    assert "Journal chain OK: no" in text
    assert "Invariants OK: no" in text


# --- Webhook replay window --------------------------------------------------


@pytest.mark.parametrize("skew", [0, 299.9, 300, -300])
def test_webhook_within_window_is_accepted(skew):
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS + skew) is True


@pytest.mark.parametrize("skew", [300.001, 301, 3600, -300.001, -3600])
def test_webhook_outside_window_is_rejected(skew):
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS + skew) is False


def test_replayed_webhook_with_refreshed_timestamp_is_rejected():
    # An attacker re-stamping an old delivery cannot reuse its signature.
    old = sign_webhook(SECRET, TS, PAYLOAD)
    signature = old.split(",v1=", 1)[1]
    forged = f"t={TS + 1000},v1={signature}"
    assert verify_webhook(SECRET, forged, PAYLOAD, now_s=TS + 1000) is False


@pytest.mark.parametrize(
    "payload",
    [
        PAYLOAD.replace(b"2000000", b"2000001"),
        PAYLOAD + b" ",
        PAYLOAD[:-1],
        b"",
    ],
)
def test_webhook_with_tampered_payload_is_rejected(payload):
    header = sign_webhook(SECRET, TS, PAYLOAD)
    assert verify_webhook(SECRET, header, payload, now_s=TS) is False


def test_webhook_signed_with_other_secret_is_rejected():
    header = sign_webhook("not-" + SECRET, TS, PAYLOAD)
    assert verify_webhook(SECRET, header, PAYLOAD, now_s=TS) is False


# --- Cost Honesty in exports ------------------------------------------------


def test_unknown_cost_is_null_in_json_export(db):
    decoded = json.loads(render_audit_json(build_audit_bundle(db, now_s=NOW)))
    metrics = decoded["metrics"]
    assert metrics["unknown_cost_count"] == 1
    assert metrics["total_cost_micros"] is None
    assert metrics["avg_cost_per_paid_usd"] is None


def test_unknown_cost_never_renders_as_zero_dollars_in_markdown(db):
    text = render_audit_markdown(build_audit_bundle(db, now_s=NOW))
    assert "| Total cost | unknown |" in text
    assert "| Avg cost per paid escrow | N/A |" in text
    assert "$0.00" not in text


@pytest.mark.parametrize("fmt", ["json", "markdown"])
def test_cli_export_keeps_unknown_cost_honest(db, fmt, capsys):
    assert main(["export-report", "--db", str(db), "--format", fmt]) == 0
    out = capsys.readouterr().out
    assert "$0.00" not in out
    if fmt == "json":
        assert json.loads(out)["metrics"]["total_cost_micros"] is None
    else:
        assert "| Total cost | unknown |" in out
