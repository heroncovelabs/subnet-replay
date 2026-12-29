import json
import threading
import urllib.error
import urllib.request

import pytest

from subnet_replay.ledger_sim.clock_and_retry import ManualClock
from subnet_replay.ledger_sim.escrow_service import EscrowService
from subnet_replay.ledger_sim.http_api import create_wsgi_app, start_http_server
from subnet_replay.ledger_sim.webhook_signer import verify_webhook


@pytest.fixture
def clock():
    return ManualClock(start_s=1_000.0)


@pytest.fixture
def svc(tmp_path, clock):
    service = EscrowService(tmp_path / "escrow.db", clock=clock)
    yield service
    service.close()


@pytest.fixture
def base_url(svc):
    server, thread, url = start_http_server(svc)
    yield url
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _request(base_url, method, path, payload=None, *, key=None, raw=None):
    data = raw if raw is not None else (None if payload is None else json.dumps(payload).encode())
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Idempotency-Key"] = key
    req = urllib.request.Request(base_url + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read()), dict(resp.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read()), dict(exc.headers)


def _post(base_url, path, payload=None, **kwargs):
    status, body, _ = _request(base_url, "POST", path, payload, **kwargs)
    return status, body


def _get(base_url, path):
    status, body, _ = _request(base_url, "GET", path)
    return status, body


def _delivered(base_url, escrow_id="e1", amount=600):
    assert _post(base_url, "/accounts/credit", {"account": "alice", "amount_micros": 1_000})[0] == 200
    fund = {"escrow_id": escrow_id, "buyer_account": "alice", "amount_micros": amount}
    assert _post(base_url, "/escrows", fund)[0] == 201
    lease = {"miner_account": "miner", "lease_ttl_s": 60}
    assert _post(base_url, f"/escrows/{escrow_id}/lease", lease)[0] == 200
    deliver = {"delivery_ref": "ref-1", "cost_micros": amount // 2, "cost_known": True}
    status, body = _post(base_url, f"/escrows/{escrow_id}/deliver", deliver)
    assert status == 200 and body["state"] == "delivered"


def test_health(base_url):
    assert _get(base_url, "/health") == (200, {"status": "ok"})


def test_paid_lifecycle_and_audit(base_url):
    status, body = _post(base_url, "/accounts/credit", {"account": "alice", "amount_micros": 1_000})
    assert (status, body) == (200, {"account": "alice", "balance_micros": 1_000})

    fund = {"escrow_id": "e1", "buyer_account": "alice", "amount_micros": 600}
    status, body = _post(base_url, "/escrows", fund)
    assert status == 201 and body["state"] == "funded" and body["amount_micros"] == 600

    status, body = _post(base_url, "/escrows/e1/lease", {"miner_account": "miner", "lease_ttl_s": 60})
    assert status == 200 and body["state"] == "leased" and body["lease_expires_at_s"] == 1_060.0

    deliver = {"delivery_ref": "ref-1", "cost_micros": 250, "cost_known": True}
    status, body = _post(base_url, "/escrows/e1/deliver", deliver)
    assert status == 200 and body["state"] == "delivered" and body["delivery_ref"] == "ref-1"

    status, body = _post(base_url, "/escrows/e1/settle-paid")
    assert status == 200 and body["state"] == "settled_paid"

    status, body = _get(base_url, "/escrows/e1")
    assert status == 200 and body["state"] == "settled_paid" and body["miner_account"] == "miner"
    assert _get(base_url, "/balances/alice") == (200, {"account": "alice", "balance_micros": 400})
    assert _get(base_url, "/balances/miner") == (200, {"account": "miner", "balance_micros": 600})

    status, body = _get(base_url, "/audit")
    assert status == 200
    assert body["invariants_ok"] is True and body["problems"] == []
    assert body["balances"] == {
        "alice": 400,
        "escrow:e1": 0,
        "miner": 600,
        "system:mint": -1_000,
    }
    metrics = body["metrics"]
    assert metrics["total_escrows"] == 1 and metrics["paid_count"] == 1
    assert metrics["settled_paid_micros"] == 600 and metrics["total_cost_micros"] == 250


def test_refund_dispute_and_resolve(base_url):
    _post(base_url, "/accounts/credit", {"account": "alice", "amount_micros": 1_000})
    _post(base_url, "/escrows", {"escrow_id": "r1", "buyer_account": "alice", "amount_micros": 300})
    status, body = _post(base_url, "/escrows/r1/settle-refund", {"reason": "buyer cancelled"})
    assert status == 200 and body["state"] == "settled_refunded"

    _delivered(base_url, "d1", amount=500)
    status, body = _post(base_url, "/escrows/d1/dispute", {"reason": "bad output"})
    assert status == 200 and body["state"] == "disputed"
    status, body = _post(base_url, "/escrows/d1/resolve", {"decision": "refunded"})
    assert status == 200 and body["state"] == "resolved_refunded"

    assert _get(base_url, "/balances/alice") == (200, {"account": "alice", "balance_micros": 2_000})
    status, body = _get(base_url, "/audit")
    assert body["invariants_ok"] is True
    assert body["metrics"]["refunded_count"] == 2 and body["metrics"]["refunded_micros"] == 800


def test_idempotent_replay_and_conflict_do_not_double_charge(base_url):
    credit = {"account": "alice", "amount_micros": 1_000}
    assert _post(base_url, "/accounts/credit", credit, key="c1") == (
        200,
        {"account": "alice", "balance_micros": 1_000},
    )
    assert _post(base_url, "/accounts/credit", credit, key="c1")[0] == 200
    assert _get(base_url, "/balances/alice")[1]["balance_micros"] == 1_000

    fund = {"escrow_id": "e1", "buyer_account": "alice", "amount_micros": 600}
    first = _post(base_url, "/escrows", fund, key="f1")
    assert first[0] == 201
    assert _post(base_url, "/escrows", fund, key="f1") == first

    mutated = {**fund, "amount_micros": 700}
    status, body = _post(base_url, "/escrows", mutated, key="f1")
    assert status == 409 and "idempotency key" in body["error"]
    status, _ = _post(base_url, "/accounts/credit", {**credit, "amount_micros": 5}, key="c1")
    assert status == 409

    assert _get(base_url, "/balances/alice")[1]["balance_micros"] == 400
    assert _get(base_url, "/balances/escrow:e1")[1]["balance_micros"] == 600
    assert _get(base_url, "/audit")[1]["invariants_ok"] is True


def test_concurrent_replays_charge_once(base_url):
    _post(base_url, "/accounts/credit", {"account": "alice", "amount_micros": 1_000})
    fund = {"escrow_id": "e1", "buyer_account": "alice", "amount_micros": 600}
    statuses = []

    def worker():
        statuses.append(_post(base_url, "/escrows", fund, key="same-key")[0])

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert statuses == [201] * 8
    assert _get(base_url, "/balances/alice")[1]["balance_micros"] == 400


def test_conflict_status_codes(base_url):
    status, body = _post(base_url, "/escrows", {"escrow_id": "e1", "buyer_account": "bob", "amount_micros": 10})
    assert status == 409 and "would drop" in body["error"]

    _post(base_url, "/accounts/credit", {"account": "alice", "amount_micros": 1_000})
    fund = {"escrow_id": "e1", "buyer_account": "alice", "amount_micros": 100}
    assert _post(base_url, "/escrows", fund)[0] == 201
    assert _post(base_url, "/escrows", fund)[0] == 409  # already exists, new key

    status, body = _post(base_url, "/escrows/e1/settle-paid")
    assert status == 409 and "illegal transition" in body["error"]
    assert _post(base_url, "/escrows/e1/resolve", {"decision": "paid"})[0] == 409


def test_lease_expiry_is_conflict(base_url, clock):
    _post(base_url, "/accounts/credit", {"account": "alice", "amount_micros": 1_000})
    _post(base_url, "/escrows", {"escrow_id": "e1", "buyer_account": "alice", "amount_micros": 100})
    _post(base_url, "/escrows/e1/lease", {"miner_account": "miner", "lease_ttl_s": 5})
    clock.advance(10)
    status, body = _post(base_url, "/escrows/e1/deliver", {"delivery_ref": "ref"})
    assert status == 409 and "expired" in body["error"]


def test_not_found(base_url):
    assert _get(base_url, "/escrows/missing")[0] == 404
    assert _post(base_url, "/escrows/missing/settle-paid")[0] == 404
    assert _post(base_url, "/escrows/missing/lease", {"miner_account": "m", "lease_ttl_s": 1})[0] == 404
    assert _get(base_url, "/nope")[0] == 404
    assert _post(base_url, "/escrows/e1/explode")[0] == 404


def test_method_not_allowed(base_url):
    assert _request(base_url, "GET", "/accounts/credit")[0] == 405
    assert _post(base_url, "/health")[0] == 405


@pytest.mark.parametrize(
    "raw",
    [b"{not json", b"[1, 2]", b'"text"', b"\xff\xfe", b'{"account": "alice", "amount_micros": NaN}'],
)
def test_malformed_json_is_400(base_url, raw):
    status, body = _post(base_url, "/accounts/credit", raw=raw)
    assert status == 400 and "error" in body
    assert _get(base_url, "/balances/alice")[1]["balance_micros"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"account": "alice"},
        {"account": "alice", "amount_micros": 10, "extra": 1},
        {"account": "alice", "amount_micros": "10"},
        {"account": "alice", "amount_micros": True},
        {"account": "alice", "amount_micros": 0},
        {"account": "alice", "amount_micros": 10**16},
        {"account": "system:mint", "amount_micros": 10},
        {"account": "", "amount_micros": 10},
    ],
)
def test_invalid_fields_are_400(base_url, payload):
    assert _post(base_url, "/accounts/credit", payload)[0] == 400


def test_invalid_lifecycle_fields_are_400(base_url):
    _delivered(base_url)
    assert _post(base_url, "/escrows/e1/resolve", {"decision": "maybe"})[0] == 400
    assert _post(base_url, "/escrows/e1/settle-paid", {"unexpected": 1})[0] == 400
    assert _post(base_url, "/escrows", {"escrow_id": "bad id", "buyer_account": "a", "amount_micros": 1})[0] == 400


def test_invalid_idempotency_key_is_400(base_url):
    credit = {"account": "alice", "amount_micros": 10}
    assert _post(base_url, "/accounts/credit", credit, key="has space")[0] == 400


def test_responses_are_signed(svc):
    app = create_wsgi_app(svc, webhook_secret="hunter2")
    captured = {}

    def start_response(status, headers):
        captured["status"] = status
        captured["headers"] = dict(headers)

    environ = {"REQUEST_METHOD": "GET", "PATH_INFO": "/health"}
    body = b"".join(app(environ, start_response))
    assert captured["status"] == "200 OK"
    header = captured["headers"]["X-Signature"]
    assert verify_webhook("hunter2", header, body, now_s=float(header.split(",")[0][2:]))
    assert not verify_webhook("other", header, body, now_s=float(header.split(",")[0][2:]))


def test_empty_webhook_secret_rejected(svc):
    with pytest.raises(ValueError):
        create_wsgi_app(svc, webhook_secret="")
