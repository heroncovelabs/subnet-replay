"""Pure-stdlib WSGI/HTTP JSON API for the escrow and double-entry ledger service."""

from __future__ import annotations

from collections.abc import Callable
import json
import socketserver
import threading
from typing import Any
from urllib.parse import unquote
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer

from .escrow_service import (
    EscrowAlreadyExistsError,
    EscrowNotFoundError,
    EscrowService,
    LeaseExpiredError,
)
from .idempotency import IdempotencyConflictError, payload_digest
from .ledger_store import InsufficientFundsError
from .metrics_rollup import compute_metrics
from .state_machine import InvalidTransitionError, TERMINAL_STATES
from .webhook_queue import WebhookQueue

_STATUS_REASONS: dict[int, str] = {
    200: "200 OK",
    201: "201 Created",
    400: "400 Bad Request",
    404: "404 Not Found",
    405: "405 Method Not Allowed",
    409: "409 Conflict",
    500: "500 Internal Server Error",
}


class _QuietWSGIRequestHandler(WSGIRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


class _ThreadingWSGIServer(socketserver.ThreadingMixIn, WSGIServer):
    daemon_threads = True
    allow_reuse_address = True


def _read_json_body(environ: dict[str, Any]) -> dict[str, Any]:
    raw_len = environ.get("CONTENT_LENGTH", "")
    try:
        length = int(raw_len) if raw_len else 0
    except ValueError as exc:
        raise ValueError("invalid Content-Length header") from exc
    if length < 0:
        raise ValueError("Content-Length cannot be negative")
    raw = environ["wsgi.input"].read(length) if length > 0 else b""
    if not raw.strip():
        return {}
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("JSON request body must be an object")
    return parsed


def _require_field(body: dict[str, Any], field: str) -> Any:
    if field not in body:
        raise KeyError(f"missing required field: {field}")
    return body[field]


def create_wsgi_app(
    service: EscrowService,
    *,
    webhook_secret: str = "test-secret",
) -> Callable[[dict[str, Any], Callable[..., Any]], list[bytes]]:
    """Build a pure-stdlib WSGI callable exposing the EscrowService JSON API."""
    with service._lock:  # noqa: SLF001
        webhook_queue = WebhookQueue(service.connection, secret=webhook_secret)
        webhook_queue.init_schema()

    def _enqueue_terminal_webhook(escrow_dict: dict[str, Any]) -> None:
        state = escrow_dict.get("state")
        if state in TERMINAL_STATES:
            with service._lock:  # noqa: SLF001
                webhook_queue.enqueue(
                    escrow_id=str(escrow_dict["escrow_id"]),
                    event_type=f"escrow.{state}",
                    payload=escrow_dict,
                    now_s=float(service.clock.now()),
                )

    def _respond(
        start_response: Callable[..., Any],
        status_code: int,
        payload: dict[str, Any],
    ) -> list[bytes]:
        body = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        status_line = _STATUS_REASONS.get(status_code, f"{status_code} Error")
        headers = [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(body))),
        ]
        start_response(status_line, headers)
        return [body]

    def _dispatch_post(
        path: str,
        body: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        if path == "/accounts/credit":
            account = _require_field(body, "account")
            amount_micros = _require_field(body, "amount_micros")
            memo = body.get("memo", "credit")
            new_balance = service.credit_account(
                account=account,
                amount_micros=amount_micros,
                memo=memo,
            )
            return 200, {"account": account, "balance_micros": new_balance}

        if path == "/escrows":
            escrow_id = _require_field(body, "escrow_id")
            buyer_account = _require_field(body, "buyer_account")
            amount_micros = _require_field(body, "amount_micros")
            record = service.create_and_fund(
                escrow_id=escrow_id,
                buyer_account=buyer_account,
                amount_micros=amount_micros,
            )
            return 201, record.to_dict()

        segments = [seg for seg in path.split("/") if seg]
        if len(segments) == 3 and segments[0] == "escrows":
            escrow_id = unquote(segments[1])
            action = segments[2]

            if action == "lease":
                miner_account = _require_field(body, "miner_account")
                lease_ttl_s = body.get("lease_ttl_s", 300.0)
                record = service.lease(
                    escrow_id=escrow_id,
                    miner_account=miner_account,
                    lease_ttl_s=lease_ttl_s,
                )
                return 200, record.to_dict()

            if action == "deliver":
                delivery_ref = _require_field(body, "delivery_ref")
                miner_account = body.get("miner_account")
                record = service.deliver(
                    escrow_id=escrow_id,
                    delivery_ref=delivery_ref,
                    miner_account=miner_account,
                )
                return 200, record.to_dict()

            if action == "settle-paid":
                record = service.settle_paid(
                    escrow_id=escrow_id,
                    settled_cost_micros=body.get("settled_cost_micros"),
                    cost_known=body.get("cost_known"),
                )
                result = record.to_dict()
                _enqueue_terminal_webhook(result)
                return 200, result

            if action == "settle-refund":
                record = service.settle_refund(
                    escrow_id=escrow_id,
                    reason=body.get("reason", "refund"),
                )
                result = record.to_dict()
                _enqueue_terminal_webhook(result)
                return 200, result

            if action == "dispute":
                record = service.open_dispute(
                    escrow_id=escrow_id,
                    reason=body.get("reason", "dispute"),
                )
                return 200, record.to_dict()

            if action == "resolve":
                pay_miner = _require_field(body, "pay_miner")
                record = service.resolve_dispute(
                    escrow_id=escrow_id,
                    pay_miner=pay_miner,
                    settled_cost_micros=body.get("settled_cost_micros"),
                    cost_known=body.get("cost_known"),
                )
                result = record.to_dict()
                _enqueue_terminal_webhook(result)
                return 200, result

        raise _RouteNotFoundError(f"unknown POST route: {path}")

    def _dispatch_get(path: str) -> tuple[int, dict[str, Any]]:
        if path == "/health":
            return 200, {"status": "ok"}

        if path == "/audit":
            invariants_ok, violations = service.verify_invariants()
            escrows = service.list_escrows()
            metrics = compute_metrics(escrows)
            return 200, {
                "invariants_ok": invariants_ok,
                "violations": violations,
                "metrics": metrics.to_dict(),
                "balances": service.all_balances(),
            }

        segments = [seg for seg in path.split("/") if seg]
        if len(segments) == 2 and segments[0] == "escrows":
            escrow_id = unquote(segments[1])
            record = service.get_escrow(escrow_id)
            return 200, record.to_dict()

        if len(segments) == 2 and segments[0] == "balances":
            account = unquote(segments[1])
            return 200, {
                "account": account,
                "balance_micros": service.balance_micros(account),
            }

        raise _RouteNotFoundError(f"unknown GET route: {path}")

    def app(
        environ: dict[str, Any],
        start_response: Callable[..., Any],
    ) -> list[bytes]:
        method = str(environ.get("REQUEST_METHOD", "GET")).upper()
        path = str(environ.get("PATH_INFO", "/"))
        if path != "/" and path.endswith("/"):
            path = path.rstrip("/")

        try:
            if method == "GET":
                status_code, payload = _dispatch_get(path)
                return _respond(start_response, status_code, payload)

            if method == "POST":
                body = _read_json_body(environ)
                idem_key = environ.get("HTTP_IDEMPOTENCY_KEY")
                if idem_key is not None:
                    idem_key = str(idem_key).strip()
                    if not idem_key:
                        raise ValueError("Idempotency-Key header cannot be empty")
                    digest = payload_digest(
                        {"method": method, "path": path, "body": body}
                    )
                    with service._lock:  # noqa: SLF001
                        now_s = float(service.clock.now())
                        cached = service.idempotency.check_or_reserve(
                            idem_key, digest, now_s
                        )
                        if cached is not None:
                            envelope = json.loads(cached.response_json)
                            return _respond(
                                start_response,
                                int(envelope["status"]),
                                envelope["body"],
                            )
                        status_code, payload = _dispatch_post(path, body)
                        service.idempotency.record_response(
                            idem_key,
                            digest,
                            {"status": status_code, "body": payload},
                            now_s,
                        )
                        return _respond(start_response, status_code, payload)

                status_code, payload = _dispatch_post(path, body)
                return _respond(start_response, status_code, payload)

            return _respond(
                start_response,
                405,
                {"error": f"method {method} not allowed"},
            )
        except (_RouteNotFoundError, EscrowNotFoundError) as exc:
            return _respond(start_response, 404, {"error": str(exc)})
        except (
            InvalidTransitionError,
            IdempotencyConflictError,
            EscrowAlreadyExistsError,
            InsufficientFundsError,
            LeaseExpiredError,
        ) as exc:
            return _respond(start_response, 409, {"error": str(exc)})
        except (
            json.JSONDecodeError,
            ValueError,
            TypeError,
            KeyError,
            OverflowError,
        ) as exc:
            return _respond(start_response, 400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            return _respond(start_response, 500, {"error": str(exc)})

    return app


class _RouteNotFoundError(LookupError):
    """Internal marker for unmatched HTTP paths."""


def start_http_server(
    service: EscrowService,
    host: str = "127.0.0.1",
    port: int = 0,
    *,
    webhook_secret: str = "test-secret",
) -> tuple[WSGIServer, threading.Thread, str]:
    """Start a threaded background WSGI HTTP server and return (server, thread, base_url)."""
    wsgi_app = create_wsgi_app(service, webhook_secret=webhook_secret)
    server = _ThreadingWSGIServer((host, port), _QuietWSGIRequestHandler)
    server.set_app(wsgi_app)
    bound_host, bound_port = server.server_address[:2]
    base_url = f"http://{bound_host}:{bound_port}"
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
        name=f"ledger-sim-http-{bound_port}",
    )
    thread.start()
    return server, thread, base_url
