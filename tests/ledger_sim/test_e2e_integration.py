"""End-to-end multi-tenant flow using only the public ``subnet_replay.ledger_sim`` API."""
import json
import sqlite3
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
    Money,
    RetryPolicy,
    WebhookQueue,
    build_audit_bundle,
    main,
    reconcile_database,
    render_audit_markdown,
    start_http_server,
    verify_webhook,
)

WEBHOOK_SECRET = "e2e-webhook-secret"
HTTP_SECRET = "test-secret"  # start_http_server signs with create_wsgi_app's default

EXPECTED_EXPORTS = {
    "Money", "CurrencyMismatchError", "EscrowState", "TERMINAL_STATES", "InvalidTransitionError",
    "can_transition", "require_transition", "IdempotencyStore", "IdempotencyRecord",
    "IdempotencyConflictError", "payload_digest", "LedgerStore", "JournalEntry",
    "UnbalancedJournalError", "InsufficientFundsError", "ManualClock", "SystemClock",
    "RetryPolicy", "next_retry_delay_s", "is_lease_expired", "sign_webhook", "verify_webhook",
    "EscrowService", "EscrowRecord", "ReconcileReport", "reconcile_database", "WebhookQueue",
    "WebhookEvent", "MetricsSnapshot", "compute_metrics", "create_wsgi_app", "start_http_server",
    "build_audit_bundle", "render_audit_json", "render_audit_markdown", "main",
}


def usd(amount: str) -> int:
    return Money.from_usd(amount).micros


@pytest.fixture
def clock():
    return ManualClock()


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "ledger.db"


@pytest.fixture
def service(db_path, clock):
    svc = EscrowService(db_path, clock=clock)
    yield svc
    svc.close()


@pytest.fixture
def base_url(service):
    server, thread, url = start_http_server(service)
    yield url
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _http(base_url, method, path, body=None, *, key=None):
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Idempotency-Key"] = key
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(base_url + path, data=data, method=method, headers=headers)
    with urllib.request.urlopen(request, timeout=10) as response:
        raw = response.read()
        return response.status, json.loads(raw), response.headers["X-Ormas-Signature"], raw


def _run_service_tenants(service, clock):
    """Two buyers and two miners: one paid, one disputed+refunded, one left to expire."""
    assert service.credit_account("alice", usd("5"), "credit-alice") == usd("5")
    assert service.credit_account("bob", usd("3"), "credit-bob") == usd("3")

    service.create_and_fund("esc-alice-1", "alice", usd("2"), "fund-a1")
    service.lease("esc-alice-1", "miner-1", 600.0, "lease-a1")
    clock.advance(10)
    service.deliver("esc-alice-1", "ipfs://a1", "deliver-a1", cost_micros=usd("1.5"), cost_known=True)
    paid = service.settle_paid("esc-alice-1", "settle-a1")
    assert paid.state == EscrowState.SETTLED_PAID

    service.create_and_fund("esc-bob-1", "bob", usd("1"), "fund-b1")
    service.lease("esc-bob-1", "miner-2", 600.0, "lease-b1")
    service.deliver("esc-bob-1", "ipfs://b1", "deliver-b1")
    service.open_dispute("esc-bob-1", "dispute-b1", reason="bad output")
    resolved = service.resolve_dispute("esc-bob-1", "refunded", "resolve-b1")
    assert resolved.state == EscrowState.RESOLVED_REFUNDED

    service.create_and_fund("esc-alice-2", "alice", usd("1"), "fund-a2")
    service.lease("esc-alice-2", "miner-2", 60.0, "lease-a2")
    clock.advance(120)


def test_package_exports_every_public_symbol():
    assert set(ledger_sim.__all__) == EXPECTED_EXPORTS
    for name in EXPECTED_EXPORTS:
        assert getattr(ledger_sim, name) is not None, name


def test_multi_tenant_lifecycle_through_webhooks_http_and_cli(service, clock, db_path, base_url, tmp_path):
    _run_service_tenants(service, clock)

    # Tenants are isolated: one tenant's funds never cover another's escrow.
    with pytest.raises(InsufficientFundsError):
        service.create_and_fund("esc-bob-2", "bob", usd("4"), "fund-b2")
    with pytest.raises(InvalidTransitionError):
        service.lease("esc-alice-1", "miner-2", 60.0, "release-a1")
    # Idempotent replay returns the original record; reusing a key for another payload conflicts.
    assert service.settle_paid("esc-alice-1", "settle-a1").state == EscrowState.SETTLED_PAID
    with pytest.raises(IdempotencyConflictError):
        service.credit_account("bob", usd("5"), "credit-alice")

    # Reconcile refunds the expired lease and queues one webhook per terminal escrow.
    with closing(sqlite3.connect(db_path)) as conn:
        queue = WebhookQueue(conn, secret=WEBHOOK_SECRET, policy=RetryPolicy(max_attempts=2))
        queue.init_schema()
        report = reconcile_database(db_path, now_s=clock.now())
        assert report.invariants_ok, report.violations
        assert report.expired_leases_refunded == ("esc-alice-2",)
        assert set(report.webhooks_enqueued) == {"esc-alice-1", "esc-alice-2", "esc-bob-1"}
        assert reconcile_database(db_path, now_s=clock.now()).webhooks_enqueued == ()

        received = {}

        def sender(event_id, payload_bytes, headers):
            assert headers["Content-Type"] == "application/json"
            assert verify_webhook(
                WEBHOOK_SECRET, headers["X-Ormas-Signature"], payload_bytes, now_s=clock.now()
            )
            received[event_id] = json.loads(payload_bytes)
            return True

        counts = queue.deliver_due(clock.now(), sender)
        assert counts == {"attempted": 3, "delivered": 3, "retried": 0, "dead_lettered": 0}
        assert {event.status for event in queue.list_events()} == {"delivered"}
        states = {payload["escrow_id"]: payload["state"] for payload in received.values()}
        assert states == {
            "esc-alice-1": "settled_paid",
            "esc-alice-2": "settled_refunded",
            "esc-bob-1": "resolved_refunded",
        }
        assert set(states.values()) <= TERMINAL_STATES

    assert service.balance_micros("alice") == usd("3")
    assert service.balance_micros("bob") == usd("3")
    assert service.balance_micros("miner-1") == usd("2")
    assert service.balance_micros("miner-2") == 0

    # A third tenant runs the same lifecycle over the HTTP API.
    status, health, _, _ = _http(base_url, "GET", "/health")
    assert (status, health) == (200, {"status": "ok"})
    _http(base_url, "POST", "/accounts/credit", {"account": "carol", "amount_micros": usd("2")}, key="c1")
    status, record, _, _ = _http(
        base_url, "POST", "/escrows",
        {"escrow_id": "esc-carol-1", "buyer_account": "carol", "amount_micros": usd("2")}, key="c2",
    )
    assert (status, record["state"]) == (201, "funded")
    _http(base_url, "POST", "/escrows/esc-carol-1/lease",
          {"miner_account": "miner-2", "lease_ttl_s": 300.0}, key="c3")
    _http(base_url, "POST", "/escrows/esc-carol-1/deliver",
          {"delivery_ref": "ipfs://c1", "cost_micros": usd("0.25"), "cost_known": True}, key="c4")
    status, record, _, _ = _http(base_url, "POST", "/escrows/esc-carol-1/settle-paid", {}, key="c5")
    assert (status, record["state"]) == (200, "settled_paid")
    _, balance, _, _ = _http(base_url, "GET", "/balances/miner-2")
    assert balance == {"account": "miner-2", "balance_micros": usd("2")}

    status, audit, signature, raw = _http(base_url, "GET", "/audit")
    assert status == 200
    assert verify_webhook(HTTP_SECRET, signature, raw, now_s=clock.now())
    assert audit["invariants_ok"] is True
    assert sum(audit["balances"].values()) == 0
    assert audit["balances"]["carol"] == 0
    assert audit["metrics"]["total_escrows"] == 4
    assert audit["metrics"]["paid_count"] == 2
    assert audit["metrics"]["refunded_count"] == 2

    # The CLI exports the same audit the library builds.
    json_out = tmp_path / "audit.json"
    md_out = tmp_path / "audit.md"
    assert main(["export-report", "--db", str(db_path), "--format", "json", "--out", str(json_out)]) == 0
    assert main(["export-report", "--db", str(db_path), "--format", "markdown", "--out", str(md_out)]) == 0
    assert main(["verify-invariants", "--db", str(db_path)]) == 0

    exported = json.loads(json_out.read_text(encoding="utf-8"))
    bundle = build_audit_bundle(db_path, now_s=clock.now())
    assert exported["invariants_ok"] is True and exported["chain_ok"] is True
    assert exported["chain_head_hash"] == bundle["chain_head_hash"]
    assert exported["balances"] == bundle["balances"] == audit["balances"]
    assert exported["metrics"]["unknown_cost_count"] == 2
    assert exported["metrics"]["total_cost_micros"] is None

    markdown = md_out.read_text(encoding="utf-8")
    assert markdown.strip() == render_audit_markdown(bundle).strip()
    assert "| Total cost | unknown |" in markdown
    assert "N/A" in markdown
    assert "$0.00" not in markdown


def test_cli_flags_tampered_ledger_and_missing_database(service, clock, db_path, tmp_path):
    _run_service_tenants(service, clock)
    assert main(["verify-invariants", "--db", str(db_path)]) == 0

    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("UPDATE ledger_entries SET delta_micros = delta_micros + 1 WHERE account = 'bob'")

    assert main(["verify-invariants", "--db", str(db_path)]) == 2
    bundle = build_audit_bundle(db_path, now_s=clock.now())
    assert bundle["invariants_ok"] is False
    assert bundle["chain_ok"] is False
    assert main(["export-report", "--db", str(tmp_path / "missing.db"), "--format", "json"]) == 1
