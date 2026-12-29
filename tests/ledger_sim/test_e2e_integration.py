"""End-to-end, multi-tenant flow through the public ``subnet_replay.ledger_sim`` API.

Two buyers and two miners share one database: credit -> fund -> lease ->
deliver -> settle, expired-lease reconciliation, signed webhook delivery with
a retry, a third tenant driven over the HTTP API, and finally the CLI and the
audit exporter reading the same database.
"""
import json
import sqlite3
import time
import urllib.request
from contextlib import closing

import pytest

import subnet_replay.ledger_sim as ledger_sim
from subnet_replay.ledger_sim import (
    TERMINAL_STATES,
    EscrowService,
    EscrowState,
    IdempotencyConflictError,
    InsufficientFundsError,
    InvalidTransitionError,
    ManualClock,
    RetryPolicy,
    WebhookQueue,
    build_audit_bundle,
    compute_metrics,
    main,
    reconcile_database,
    render_audit_json,
    render_audit_markdown,
    start_http_server,
    verify_webhook,
)

EXPECTED_EXPORTS = {
    "Money", "CurrencyMismatchError", "EscrowState", "TERMINAL_STATES",
    "InvalidTransitionError", "can_transition", "require_transition",
    "IdempotencyStore", "IdempotencyRecord", "IdempotencyConflictError",
    "payload_digest", "LedgerStore", "JournalEntry", "UnbalancedJournalError",
    "InsufficientFundsError", "ManualClock", "SystemClock", "RetryPolicy",
    "next_retry_delay_s", "is_lease_expired", "sign_webhook", "verify_webhook",
    "EscrowService", "EscrowRecord", "ReconcileReport", "reconcile_database",
    "WebhookQueue", "WebhookEvent", "MetricsSnapshot", "compute_metrics",
    "create_wsgi_app", "start_http_server", "build_audit_bundle",
    "render_audit_json", "render_audit_markdown", "main",
}

WEBHOOK_SECRET = "hunter2"
HTTP_SECRET = "test-secret"  # create_wsgi_app's default response-signing secret


@pytest.fixture
def clock():
    return ManualClock(start_s=1_000.0)


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "ledger.db"


@pytest.fixture
def svc(db_path, clock):
    service = EscrowService(db_path, clock=clock)
    yield service
    service.close()


def _post(base_url, path, body, key):
    request = urllib.request.Request(
        base_url + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Idempotency-Key": key},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.status, json.loads(response.read())


def _get(base_url, path):
    with urllib.request.urlopen(base_url + path, timeout=10) as response:
        raw = response.read()
        signature = response.headers["X-Signature"]
    assert verify_webhook(HTTP_SECRET, signature, raw, now_s=time.time())
    return json.loads(raw)


def test_package_exports_every_public_symbol():
    assert set(ledger_sim.__all__) == EXPECTED_EXPORTS
    for name in EXPECTED_EXPORTS:
        assert getattr(ledger_sim, name) is not None
    from subnet_replay.ledger_sim.cli import main as cli_main

    assert main is cli_main


def test_tenants_are_isolated_and_requests_idempotent(svc):
    assert svc.credit_account("alice", 1_000_000, "credit-alice") == 1_000_000
    assert svc.credit_account("alice", 1_000_000, "credit-alice") == 1_000_000
    assert svc.credit_account("bob", 200_000, "credit-bob") == 200_000

    with pytest.raises(IdempotencyConflictError):
        svc.credit_account("bob", 999, "credit-alice")
    with pytest.raises(InsufficientFundsError):
        svc.create_and_fund("bob-1", "bob", 500_000, "fund-bob-1")
    assert svc.get_escrow("bob-1") is None

    first = svc.create_and_fund("alice-1", "alice", 400_000, "fund-alice-1")
    assert svc.create_and_fund("alice-1", "alice", 400_000, "fund-alice-1") == first
    with pytest.raises(InvalidTransitionError):
        svc.settle_paid("alice-1", "settle-too-early")

    assert svc.balance_micros("alice") == 600_000
    assert svc.balance_micros("bob") == 200_000
    assert svc.verify_invariants() == (True, [])


def test_multi_tenant_flow_from_credit_to_cli_export(svc, db_path, clock, tmp_path, capsys):
    # credit -> fund -> lease -> deliver -> settle for two buyers and two miners.
    svc.credit_account("alice", 5_000_000, "credit-alice")
    svc.credit_account("bob", 3_000_000, "credit-bob")
    svc.create_and_fund("alice-1", "alice", 2_000_000, "fund-alice-1")
    svc.create_and_fund("alice-2", "alice", 1_000_000, "fund-alice-2")
    svc.create_and_fund("bob-1", "bob", 1_500_000, "fund-bob-1")
    svc.lease("alice-1", "miner-x", 300.0, "lease-alice-1")
    svc.lease("bob-1", "miner-y", 300.0, "lease-bob-1")
    svc.lease("alice-2", "miner-y", 60.0, "lease-alice-2")

    clock.advance(30.0)
    svc.deliver("alice-1", "result-a1", "deliver-alice-1", cost_micros=1_200_000, cost_known=True)
    svc.deliver("bob-1", "result-b1", "deliver-bob-1", cost_micros=500_000, cost_known=True)
    assert svc.settle_paid("alice-1", "settle-alice-1").state == EscrowState.SETTLED_PAID.value
    assert svc.settle_paid("bob-1", "settle-bob-1").state == EscrowState.SETTLED_PAID.value

    # miner-y never delivers alice-2; the reconciler refunds the expired lease once.
    clock.advance(60.0)
    report = reconcile_database(db_path, now_s=clock.now())
    assert report.expired_leases_refunded == ("alice-2",)
    assert report.invariants_ok
    assert reconcile_database(db_path, now_s=clock.now()).expired_leases_refunded == ()
    assert svc.get_escrow("alice-2").state == EscrowState.SETTLED_REFUNDED.value

    expected_balances = {
        "alice": 3_000_000,
        "bob": 1_500_000,
        "miner-x": 2_000_000,
        "miner-y": 1_500_000,
    }
    for account, micros in expected_balances.items():
        assert svc.balance_micros(account) == micros
    assert svc.verify_invariants() == (True, [])

    # webhook: one signed event per terminal escrow; the first send to bob fails.
    received = []
    failed_once = set()

    def sender(event_type, body, headers):
        assert verify_webhook(
            WEBHOOK_SECRET, headers["X-Ormas-Signature"], body, now_s=clock.now()
        )
        payload = json.loads(body)
        if payload["buyer_account"] == "bob" and "bob" not in failed_once:
            failed_once.add("bob")
            return False
        received.append((event_type, payload["escrow_id"]))
        return True

    with closing(sqlite3.connect(db_path)) as conn:
        queue = WebhookQueue(conn, secret=WEBHOOK_SECRET, policy=RetryPolicy(base_delay_s=10.0))
        queue.init_schema()
        for record in svc.list_escrows():
            assert record.state in TERMINAL_STATES
            payload = {
                "escrow_id": record.escrow_id,
                "buyer_account": record.buyer_account,
                "state": record.state,
            }
            queue.enqueue(record.escrow_id, f"escrow.{record.state}", payload, clock.now())

        assert queue.deliver_due(clock.now(), sender) == {
            "delivered": 2, "retried": 1, "dead_lettered": 0,
        }
        clock.advance(10.0)
        assert queue.deliver_due(clock.now(), sender) == {
            "delivered": 1, "retried": 0, "dead_lettered": 0,
        }
        assert queue.list_events("pending") == []
    assert sorted(received) == [
        ("escrow.settled_paid", "alice-1"),
        ("escrow.settled_paid", "bob-1"),
        ("escrow.settled_refunded", "alice-2"),
    ]

    # HTTP API: a third tenant runs the whole lifecycle over HTTP.
    server, thread, base_url = start_http_server(svc)
    try:
        assert _post(base_url, "/accounts/credit",
                     {"account": "carol", "amount_micros": 800_000}, "http-credit") == (
            200, {"account": "carol", "balance_micros": 800_000})
        status, created = _post(base_url, "/escrows", {
            "escrow_id": "carol-1", "buyer_account": "carol", "amount_micros": 800_000,
        }, "http-fund")
        assert (status, created["state"]) == (201, "funded")
        _post(base_url, "/escrows/carol-1/lease",
              {"miner_account": "miner-x", "lease_ttl_s": 120.0}, "http-lease")
        _post(base_url, "/escrows/carol-1/deliver",
              {"delivery_ref": "result-c1", "cost_micros": 300_000, "cost_known": True},
              "http-deliver")
        status, settled = _post(base_url, "/escrows/carol-1/settle-paid", {}, "http-settle")
        assert (status, settled["state"]) == (200, "settled_paid")

        assert _get(base_url, "/balances/miner-x")["balance_micros"] == 2_800_000
        assert _get(base_url, "/balances/alice")["balance_micros"] == 3_000_000
        audit = _get(base_url, "/audit")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
    assert audit["invariants_ok"] is True
    assert audit["metrics"]["paid_count"] == 3
    assert audit["metrics"]["refunded_count"] == 1
    assert audit["balances"]["carol"] == 0

    metrics = compute_metrics(svc.list_escrows())
    assert metrics.settled_paid_micros == 4_300_000
    assert metrics.refunded_micros == 1_000_000
    # alice-2 was never delivered, so its cost is unknown and the total is too.
    assert metrics.total_cost_micros is None

    # CLI: verify and export the same database.
    assert main(["verify-invariants", "--db", str(db_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "violations": []}

    json_out = tmp_path / "report.json"
    assert main(["export-report", "--db", str(db_path), "--format", "json",
                 "--out", str(json_out)]) == 0
    exported = json.loads(json_out.read_text(encoding="utf-8"))
    assert exported["invariants"] == {"ok": True, "violations": []}
    for account, micros in {**expected_balances, "carol": 0, "miner-x": 2_800_000}.items():
        assert exported["balances_micros"][account] == micros
    assert sum(exported["balances_micros"].values()) == 0
    assert [e["escrow_id"] for e in exported["escrows"]] == [
        "alice-1", "alice-2", "bob-1", "carol-1",
    ]

    md_out = tmp_path / "report.md"
    assert main(["export-report", "--db", str(db_path), "--format", "markdown",
                 "--out", str(md_out)]) == 0
    markdown = md_out.read_text(encoding="utf-8")
    assert "All invariants hold." in markdown
    assert "| carol-1 | settled_paid | carol | miner-x | 800000 |" in markdown

    bundle = build_audit_bundle(db_path, now_s=clock.now())
    assert bundle["invariants_ok"] is True
    assert bundle["journal"]["chain_ok"] is True
    assert json.loads(render_audit_json(bundle)) == bundle
    rendered = render_audit_markdown(bundle)
    assert "- Invariants OK: yes" in rendered
    assert "| Total cost | unknown |" in rendered
