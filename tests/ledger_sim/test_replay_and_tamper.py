"""Tamper detection, webhook replay protection and Cost Honesty in exports."""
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

SECRET = "hunter2"
SIGNED_AT_S = 1_700_000_000
PAYLOAD = b'{"escrow_id":"e1","event":"settled_paid","amount_micros":2000000}'


def _populate(db_path, *, cost_known):
    service = EscrowService(db_path, clock=ManualClock(start_s=1_000.0))
    try:
        service.credit_account("alice", 5_000_000, "credit-alice")
        service.create_and_fund("e1", "alice", 2_000_000, "fund-e1")
        service.lease("e1", "miner", 60, "lease-e1")
        if cost_known:
            service.deliver("e1", "ref-1", "deliver-e1", cost_micros=1_500_000, cost_known=True)
        else:
            service.deliver("e1", "ref-1", "deliver-e1")
        service.settle_paid("e1", "settle-e1")
    finally:
        service.close()


@pytest.fixture
def known_db(tmp_path):
    path = tmp_path / "known.db"
    _populate(path, cost_known=True)
    return path


@pytest.fixture
def unknown_db(tmp_path):
    path = tmp_path / "unknown.db"
    _populate(path, cost_known=False)
    return path


def _verify_chain(db_path):
    conn = sqlite3.connect(db_path)
    try:
        return LedgerStore(conn).verify_chain()
    finally:
        conn.close()


def _tamper_one_micro(db_path, seq_id):
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "UPDATE journal_entries SET delta_micros = delta_micros + 1 WHERE seq_id = ?",
            (seq_id,),
        )
        conn.commit()
    finally:
        conn.close()


# -- journal hash chain ------------------------------------------------------------


def test_untampered_journal_passes_store_and_cli(known_db, capsys):
    assert _verify_chain(known_db) == (True, None)

    assert main(["verify-invariants", "--db", str(known_db)]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "violations": []}


@pytest.mark.parametrize("seq_id", [1, 4, 6])
def test_one_micro_tamper_fails_verify_chain(known_db, seq_id):
    _tamper_one_micro(known_db, seq_id)

    ok, error = _verify_chain(known_db)

    assert ok is False
    assert error == f"seq_id {seq_id}: entry_hash mismatch (row was modified)"


def test_one_micro_tamper_fails_cli_verify_invariants_with_exit_2(known_db, capsys):
    _tamper_one_micro(known_db, 3)

    assert main(["verify-invariants", "--db", str(known_db)]) == 2

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert any(
        "journal chain broken" in problem and "seq_id 3" in problem
        for problem in report["violations"]
    )


# -- webhook replay window -----------------------------------------------------------


def test_fresh_signature_is_accepted_up_to_the_window_edge():
    header = sign_webhook(SECRET, SIGNED_AT_S, PAYLOAD)

    for skew_s in (0, 300, -300):
        assert verify_webhook(SECRET, header, PAYLOAD, now_s=SIGNED_AT_S + skew_s)


@pytest.mark.parametrize("skew_s", [300.001, 301, -301, 3_600])
def test_signature_outside_replay_window_is_rejected(skew_s):
    header = sign_webhook(SECRET, SIGNED_AT_S, PAYLOAD)

    assert not verify_webhook(SECRET, header, PAYLOAD, now_s=SIGNED_AT_S + skew_s)


def test_tampered_payload_is_rejected():
    header = sign_webhook(SECRET, SIGNED_AT_S, PAYLOAD)
    tampered = PAYLOAD.replace(b"2000000", b"2000001")

    assert not verify_webhook(SECRET, header, tampered, now_s=SIGNED_AT_S)


def test_tampered_signature_or_timestamp_is_rejected():
    header = sign_webhook(SECRET, SIGNED_AT_S, PAYLOAD)
    prefix, mac = header.split(",v1=")
    flipped_mac = f"{prefix},v1={'0' if mac[0] != '0' else '1'}{mac[1:]}"
    # Re-dating an old signature to slip it into the window must break the MAC.
    redated = f"t={SIGNED_AT_S + 1_000},v1={mac}"

    assert not verify_webhook(SECRET, flipped_mac, PAYLOAD, now_s=SIGNED_AT_S)
    assert not verify_webhook(SECRET, redated, PAYLOAD, now_s=SIGNED_AT_S + 1_000)
    assert not verify_webhook("hunter3", header, PAYLOAD, now_s=SIGNED_AT_S)


# -- Cost Honesty in exports -------------------------------------------------------


def test_audit_exports_render_unknown_cost_honestly(unknown_db):
    bundle = build_audit_bundle(unknown_db, now_s=2_000.0)

    exported = json.loads(render_audit_json(bundle))
    assert exported["metrics"]["unknown_cost_count"] == 1
    assert exported["metrics"]["total_cost_micros"] is None
    assert exported["metrics"]["avg_cost_per_paid_usd"] is None

    markdown = render_audit_markdown(bundle)
    assert "| Total cost | unknown |" in markdown
    assert "| Avg cost per paid | N/A |" in markdown
    assert "$0.00" not in markdown
    assert "| Total cost | 0.000000 USD |" not in markdown


def test_audit_exports_render_known_cost(known_db):
    bundle = build_audit_bundle(known_db, now_s=2_000.0)

    assert json.loads(render_audit_json(bundle))["metrics"]["total_cost_micros"] == 1_500_000
    markdown = render_audit_markdown(bundle)
    assert "| Total cost | 1.500000 USD |" in markdown
    assert "| Avg cost per paid | 1.500000 USD |" in markdown


def test_cli_export_report_never_renders_unknown_cost_as_zero(unknown_db, tmp_path):
    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"

    assert main(["export-report", "--db", str(unknown_db), "--format", "json",
                 "--out", str(json_out)]) == 0
    assert main(["export-report", "--db", str(unknown_db), "--format", "markdown",
                 "--out", str(md_out)]) == 0

    metrics = json.loads(json_out.read_text(encoding="utf-8"))["metrics"]
    assert metrics["total_cost_micros"] is None
    assert metrics["avg_cost_per_paid_usd"] is None

    markdown = md_out.read_text(encoding="utf-8")
    assert "$0.00" not in markdown
    assert "| total_cost_micros | 0 |" not in markdown
    assert "| avg_cost_per_paid_usd | 0.0 |" not in markdown
