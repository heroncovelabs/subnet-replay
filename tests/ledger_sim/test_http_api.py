import json
import urllib.error
import urllib.request

import pytest

from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService
from subnet_replay.ledger_sim.http_api import start_http_server
from subnet_replay.ledger_sim.webhook_signer import verify_webhook

AMOUNT = 1_000_000


@pytest.fixture
def clock():
    return ManualClock()


@pytest.fixture
def service(tmp_path, clock):
    svc = EscrowService(tmp_path / "escrow.db", clock=clock)
    yield svc
    svc.close()


@pytest.fixture
def base_url(service):
    server, thread, url = start_http_server(service)
    yield url
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _request(base_url, method, path, body=None, *, key=None, raw=None):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Idempotency-Key"] = key
    req = urllib.request.Request(base_url + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read()), resp.headers
    except urllib.error.HTTPError as err:
        with err:
            return err.code, json.loads(err.read()), err.headers


def _credit(base_url, account="buyer", amount=5 * AMOUNT, key="mint-1"):
    return _request(
        base_url, "POST", "/accounts/credit", {"account": account, "amount_micros": amount}, key=key
    )


def _fund(base_url, escrow_id="e1", amount=AMOUNT, key=None):
    body = {"escrow_id": escrow_id, "buyer_account": "buyer", "amount_micros": amount}
    return _request(base_url, "POST", "/escrows", body, key=key or f"fund-{escrow_id}")


def _post(base_url, escrow_id, action, body=None, key=None):
    return _request(
        base_url, "POST", f"/escrows/{escrow_id}/{action}", body, key=key or f"{action}-{escrow_id}"
    )


def _delivered(base_url, escrow_id="e1", **deliver_fields):
    assert _fund(base_url, escrow_id)[0] == 201
    status, _, _ = _post(base_url, escrow_id, "lease", {"miner_account": "miner", "lease_ttl_s": 60})
    assert status == 200
    status, record, _ = _post(
        base_url, escrow_id, "deliver", {"delivery_ref": "ref-1", **deliver_fields}
    )
    assert status == 200
    return record


def _balance(base_url, account):
    status, body, _ = _request(base_url, "GET", f"/balances/{account}")
    assert status == 200 and body["account"] == account
    return body["balance_micros"]


def test_start_http_server_binds_loopback_url(base_url):
    assert base_url.startswith("http://127.0.0.1:")
    assert int(base_url.rsplit(":", 1)[1]) > 0


def test_health(base_url):
    status, body, headers = _request(base_url, "GET", "/health")
    assert (status, body) == (200, {"status": "ok"})
    assert headers["Content-Type"] == "application/json"


def test_responses_are_signed_with_webhook_secret(base_url, clock):
    req = urllib.request.Request(base_url + "/health")
    with urllib.request.urlopen(req, timeout=5) as resp:
        raw = resp.read()
        signature = resp.headers["X-Ormas-Signature"]
    assert verify_webhook("test-secret", signature, raw, now_s=clock.now())
    assert not verify_webhook("other-secret", signature, raw, now_s=clock.now())


def test_paid_lifecycle(base_url):
    assert _credit(base_url)[:2] == (200, {"account": "buyer", "balance_micros": 5 * AMOUNT})

    status, record, _ = _fund(base_url)
    assert status == 201
    assert record["state"] == "funded" and record["amount_micros"] == AMOUNT
    assert _balance(base_url, "buyer") == 4 * AMOUNT
    assert _balance(base_url, "escrow:e1") == AMOUNT

    status, record, _ = _post(base_url, "e1", "lease", {"miner_account": "miner", "lease_ttl_s": 60})
    assert (status, record["state"], record["miner_account"]) == (200, "leased", "miner")
    status, record, _ = _post(
        base_url, "e1", "deliver", {"delivery_ref": "ref-1", "cost_micros": 250, "cost_known": True}
    )
    assert (status, record["state"], record["delivery_ref"]) == (200, "delivered", "ref-1")
    status, record, _ = _post(base_url, "e1", "settle-paid")
    assert (status, record["state"]) == (200, "settled_paid")

    status, record, _ = _request(base_url, "GET", "/escrows/e1")
    assert (status, record["state"], record["settled_cost_micros"]) == (200, "settled_paid", 250)
    assert _balance(base_url, "miner") == AMOUNT
    assert _balance(base_url, "escrow:e1") == 0


def test_refund_lifecycle(base_url):
    _credit(base_url)
    _fund(base_url)
    status, record, _ = _post(base_url, "e1", "settle-refund", {"reason": "cancelled"})
    assert (status, record["state"]) == (200, "settled_refunded")
    assert _balance(base_url, "buyer") == 5 * AMOUNT


@pytest.mark.parametrize(
    ("decision", "state", "account"),
    [("paid", "resolved_paid", "miner"), ("refunded", "resolved_refunded", "buyer")],
)
def test_dispute_and_resolve(base_url, decision, state, account):
    _credit(base_url)
    _delivered(base_url)
    before = _balance(base_url, account)
    status, record, _ = _post(base_url, "e1", "dispute", {"reason": "bad output"})
    assert (status, record["state"]) == (200, "disputed")
    status, record, _ = _post(base_url, "e1", "resolve", {"decision": decision})
    assert (status, record["state"]) == (200, state)
    assert _balance(base_url, account) == before + AMOUNT


def test_fund_replay_returns_original_without_double_charge(base_url):
    _credit(base_url)
    first = _fund(base_url, key="fund-key")
    second = _fund(base_url, key="fund-key")
    assert first[0] == second[0] == 201
    assert first[1] == second[1]
    assert _balance(base_url, "buyer") == 4 * AMOUNT


def test_fund_mutated_payload_conflicts_without_double_charge(base_url):
    _credit(base_url)
    assert _fund(base_url, key="fund-key")[0] == 201
    status, body, _ = _fund(base_url, amount=2 * AMOUNT, key="fund-key")
    assert status == 409 and "different payload" in body["error"]
    status, body, _ = _fund(base_url, escrow_id="e2", key="fund-key")
    assert status == 409
    assert _balance(base_url, "buyer") == 4 * AMOUNT
    assert _request(base_url, "GET", "/escrows/e2")[0] == 404


def test_credit_replay_and_conflict_do_not_double_mint(base_url):
    assert _credit(base_url, key="k")[:2] == (200, {"account": "buyer", "balance_micros": 5 * AMOUNT})
    assert _credit(base_url, key="k")[:2] == (200, {"account": "buyer", "balance_micros": 5 * AMOUNT})
    assert _credit(base_url, amount=AMOUNT, key="k")[0] == 409
    assert _balance(base_url, "buyer") == 5 * AMOUNT


def test_transition_replay_and_conflict(base_url):
    _credit(base_url)
    _fund(base_url)
    lease = {"miner_account": "miner", "lease_ttl_s": 60}
    first = _post(base_url, "e1", "lease", lease, key="lease-key")
    assert first[0] == 200
    assert _post(base_url, "e1", "lease", lease, key="lease-key")[:2] == first[:2]
    mutated = {"miner_account": "other", "lease_ttl_s": 60}
    assert _post(base_url, "e1", "lease", mutated, key="lease-key")[0] == 409


def test_requests_without_idempotency_key_are_not_deduplicated(base_url):
    body = {"account": "buyer", "amount_micros": AMOUNT}
    assert _request(base_url, "POST", "/accounts/credit", body)[0] == 200
    assert _request(base_url, "POST", "/accounts/credit", body)[0] == 200
    assert _balance(base_url, "buyer") == 2 * AMOUNT


def test_invalid_transition_is_409(base_url):
    _credit(base_url)
    _fund(base_url)
    status, body, _ = _post(base_url, "e1", "settle-paid")
    assert status == 409 and "error" in body
    assert _request(base_url, "GET", "/escrows/e1")[1]["state"] == "funded"


def test_insufficient_funds_is_409(base_url):
    _credit(base_url, amount=AMOUNT)
    assert _fund(base_url, amount=2 * AMOUNT)[0] == 409
    assert _balance(base_url, "buyer") == AMOUNT
    assert _request(base_url, "GET", "/escrows/e1")[0] == 404


def test_duplicate_escrow_is_409(base_url):
    _credit(base_url)
    _fund(base_url, key="first")
    assert _fund(base_url, key="second")[0] == 409
    assert _balance(base_url, "buyer") == 4 * AMOUNT


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/escrows/missing"),
        ("POST", "/escrows/missing/lease"),
        ("POST", "/escrows/missing/settle-paid"),
        ("GET", "/nope"),
        ("GET", "/escrows/e1/extra/parts"),
    ],
)
def test_not_found(base_url, method, path):
    body = {"miner_account": "miner", "lease_ttl_s": 60} if path.endswith("lease") else None
    status, payload, _ = _request(base_url, method, path, body, key="k")
    assert status == 404 and "error" in payload


def test_wrong_method_is_405(base_url):
    assert _request(base_url, "POST", "/health", {})[0] == 405
    assert _request(base_url, "GET", "/accounts/credit")[0] == 405


@pytest.mark.parametrize(
    "raw",
    [b"{not json", b"[1, 2]", b'"text"', b"null", b"\xff\xfe", b'{"account": "buyer", "amount_micros": NaN}'],
)
def test_malformed_json_is_400(base_url, raw):
    status, body, _ = _request(base_url, "POST", "/accounts/credit", raw=raw, key="k")
    assert status == 400 and "error" in body
    assert _balance(base_url, "buyer") == 0


@pytest.mark.parametrize(
    "body",
    [
        {"account": "buyer"},
        {"account": "buyer", "amount_micros": AMOUNT, "extra": 1},
        {"account": "buyer", "amount_micros": "100"},
        {"account": "buyer", "amount_micros": 1.5},
        {"account": "buyer", "amount_micros": True},
        {"account": "buyer", "amount_micros": 0},
        {"account": "buyer", "amount_micros": -1},
        {"account": "system:mint", "amount_micros": AMOUNT},
        {"account": " buyer", "amount_micros": AMOUNT},
        {"account": ["buyer"], "amount_micros": AMOUNT},
    ],
)
def test_invalid_credit_fields_are_400(base_url, body):
    assert _request(base_url, "POST", "/accounts/credit", body, key="k")[0] == 400


@pytest.mark.parametrize(
    "body",
    [
        {"escrow_id": ["e1"], "buyer_account": "buyer", "amount_micros": AMOUNT},
        {"escrow_id": "", "buyer_account": "buyer", "amount_micros": AMOUNT},
        {"escrow_id": "e1", "buyer_account": "buyer"},
    ],
)
def test_invalid_fund_fields_are_400(base_url, body):
    _credit(base_url)
    assert _request(base_url, "POST", "/escrows", body, key="k")[0] == 400


@pytest.mark.parametrize(
    ("action", "body"),
    [
        ("lease", {"miner_account": "miner"}),
        ("lease", {"miner_account": "miner", "lease_ttl_s": 0}),
        ("lease", {"miner_account": "miner", "lease_ttl_s": "60"}),
        ("settle-paid", {"unexpected": True}),
        ("settle-refund", {"reason": 5}),
    ],
)
def test_invalid_action_fields_are_400(base_url, action, body):
    _credit(base_url)
    _fund(base_url)
    assert _post(base_url, "e1", action, body)[0] == 400


def test_invalid_resolve_decision_is_400(base_url):
    _credit(base_url)
    _delivered(base_url)
    _post(base_url, "e1", "dispute")
    assert _post(base_url, "e1", "resolve", {"decision": "maybe"})[0] == 400


def test_empty_idempotency_key_is_400(base_url):
    body = {"account": "buyer", "amount_micros": AMOUNT}
    assert _request(base_url, "POST", "/accounts/credit", body, key="")[0] == 400


def test_audit_reports_invariants_balances_and_metrics(base_url):
    _credit(base_url)
    _delivered(base_url, "e1", cost_micros=100, cost_known=True)
    _post(base_url, "e1", "settle-paid")
    _fund(base_url, "e2")
    _post(base_url, "e2", "settle-refund")
    _fund(base_url, "e3")

    status, audit, _ = _request(base_url, "GET", "/audit")
    assert status == 200
    assert audit["invariants_ok"] is True and audit["violations"] == []
    assert audit["balances"] == {
        "buyer": 3 * AMOUNT,
        "escrow:e1": 0,
        "escrow:e2": 0,
        "escrow:e3": AMOUNT,
        "miner": AMOUNT,
        "system:mint": -5 * AMOUNT,
    }
    metrics = audit["metrics"]
    assert metrics["total_escrows"] == 3
    assert (metrics["paid_count"], metrics["refunded_count"], metrics["active_count"]) == (1, 1, 1)
    assert metrics["settled_paid_micros"] == AMOUNT
    assert metrics["refunded_micros"] == AMOUNT
    assert metrics["unknown_cost_count"] == 2
    assert metrics["total_cost_micros"] is None and metrics["avg_cost_per_paid_usd"] is None
    assert metrics["acceptance_rate"] == 0.5


def test_audit_reports_broken_invariants(base_url, service):
    _credit(base_url)
    _fund(base_url)
    service._conn.execute("UPDATE escrows SET state = 'settled_paid' WHERE escrow_id = 'e1'")
    status, audit, _ = _request(base_url, "GET", "/audit")
    assert status == 200
    assert audit["invariants_ok"] is False
    assert any("e1" in problem for problem in audit["violations"])
