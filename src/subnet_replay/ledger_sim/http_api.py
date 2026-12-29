"""Pure-stdlib WSGI JSON API over ``EscrowService``.

Routes::

    GET  /health                        -> 200 {"status": "ok"}
    POST /accounts/credit               -> 200 {"account", "balance_micros"}
    POST /escrows                       -> 201 escrow record (create and fund)
    POST /escrows/<id>/lease            -> 200 escrow record
    POST /escrows/<id>/deliver          -> 200 escrow record
    POST /escrows/<id>/settle-paid      -> 200 escrow record
    POST /escrows/<id>/settle-refund    -> 200 escrow record
    POST /escrows/<id>/dispute          -> 200 escrow record
    POST /escrows/<id>/resolve          -> 200 escrow record
    GET  /escrows/<id>                  -> 200 escrow record
    GET  /balances/<account>            -> 200 {"account", "balance_micros"}
    GET  /audit                         -> 200 {"invariants_ok", "problems", "balances", "metrics"}

Mutating requests honour the ``Idempotency-Key`` header: replaying a key with
the same payload returns the original response, reusing it with a different
payload is a 409. Requests without the header get a fresh key each time.
Every response carries an ``X-Signature`` header (see ``webhook_signer``)
over its body, keyed by ``webhook_secret``.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import asdict
from http import HTTPStatus
from http.server import HTTPServer
from socketserver import ThreadingMixIn
from typing import Any, Callable, Iterable
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server

from .escrow_service import EscrowService, LeaseExpiredError
from .idempotency import IdempotencyConflictError
from .ledger_store import InsufficientFundsError
from .metrics_rollup import compute_metrics
from .state_machine import InvalidTransitionError
from .webhook_signer import sign_webhook

__all__ = ["create_wsgi_app", "start_http_server"]

MAX_BODY_BYTES = 1 << 20

_ESCROW_ACTION_RE = re.compile(r"/escrows/([^/]+)/([a-z-]+)")
_ESCROW_RE = re.compile(r"/escrows/([^/]+)")
_BALANCE_RE = re.compile(r"/balances/([^/]+)")

_CONFLICT_ERRORS = (
    IdempotencyConflictError,
    InvalidTransitionError,
    InsufficientFundsError,
    LeaseExpiredError,
)


class HTTPError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name} is not allowed")


def _read_json(environ: dict[str, Any]) -> dict[str, Any]:
    """Return the request body as a JSON object; an empty body is ``{}``."""
    raw_length = environ.get("CONTENT_LENGTH") or "0"
    if not re.fullmatch(r"[0-9]{1,8}", raw_length):
        raise HTTPError(HTTPStatus.BAD_REQUEST, f"invalid Content-Length: {raw_length!r}")
    length = int(raw_length)
    if length > MAX_BODY_BYTES:
        raise HTTPError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request body too large")
    body = environ["wsgi.input"].read(length) if length else b""
    if not body:
        return {}
    try:
        data = json.loads(body.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPError(HTTPStatus.BAD_REQUEST, f"malformed JSON: {exc}") from None
    if not isinstance(data, dict):
        raise HTTPError(HTTPStatus.BAD_REQUEST, "request body must be a JSON object")
    return data


def _fields(
    body: dict[str, Any], required: tuple[str, ...], optional: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Return ``body`` after checking it has every required and no unknown field."""
    missing = [name for name in required if name not in body]
    if missing:
        raise HTTPError(HTTPStatus.BAD_REQUEST, f"missing fields: {missing}")
    unknown = sorted(set(body) - set(required) - set(optional))
    if unknown:
        raise HTTPError(HTTPStatus.BAD_REQUEST, f"unknown fields: {unknown}")
    return body


def _all_balances(service: EscrowService) -> dict[str, int]:
    # EscrowService exposes no public listing of balances, so read the journal
    # under the service lock, the same way verify_invariants does.
    with service._lock:
        return service._ledger.all_balances()


def create_wsgi_app(
    service: EscrowService, *, webhook_secret: str = "test-secret"
) -> Callable[[dict[str, Any], Callable[..., Any]], Iterable[bytes]]:
    """Return a WSGI application serving the escrow JSON API for ``service``."""
    if not isinstance(webhook_secret, str) or not webhook_secret:
        raise ValueError("webhook_secret must be a non-empty string")

    def credit(body: dict[str, Any], key: str) -> tuple[HTTPStatus, Any]:
        _fields(body, ("account", "amount_micros"))
        balance = service.credit_account(body["account"], body["amount_micros"], key)
        return HTTPStatus.OK, {"account": body["account"], "balance_micros": balance}

    def fund(body: dict[str, Any], key: str) -> tuple[HTTPStatus, Any]:
        _fields(body, ("escrow_id", "buyer_account", "amount_micros"))
        try:
            record = service.create_and_fund(
                body["escrow_id"], body["buyer_account"], body["amount_micros"], key
            )
        except ValueError as exc:
            if isinstance(body["escrow_id"], str) and service.get_escrow(body["escrow_id"]):
                raise HTTPError(HTTPStatus.CONFLICT, str(exc)) from None
            raise
        return HTTPStatus.CREATED, asdict(record)

    def lease(escrow_id: str, body: dict[str, Any], key: str) -> Any:
        _fields(body, ("miner_account", "lease_ttl_s"))
        return service.lease(escrow_id, body["miner_account"], body["lease_ttl_s"], key)

    def deliver(escrow_id: str, body: dict[str, Any], key: str) -> Any:
        _fields(body, ("delivery_ref",), ("cost_micros", "cost_known"))
        return service.deliver(
            escrow_id,
            body["delivery_ref"],
            key,
            cost_micros=body.get("cost_micros"),
            cost_known=body.get("cost_known", False),
        )

    def settle_paid(escrow_id: str, body: dict[str, Any], key: str) -> Any:
        _fields(body, ())
        return service.settle_paid(escrow_id, key)

    def settle_refund(escrow_id: str, body: dict[str, Any], key: str) -> Any:
        _fields(body, (), ("reason",))
        return service.settle_refund(escrow_id, key, reason=body.get("reason", ""))

    def dispute(escrow_id: str, body: dict[str, Any], key: str) -> Any:
        _fields(body, (), ("reason",))
        return service.open_dispute(escrow_id, key, reason=body.get("reason", ""))

    def resolve(escrow_id: str, body: dict[str, Any], key: str) -> Any:
        _fields(body, ("decision",))
        return service.resolve_dispute(escrow_id, body["decision"], key)

    escrow_actions = {
        "lease": lease,
        "deliver": deliver,
        "settle-paid": settle_paid,
        "settle-refund": settle_refund,
        "dispute": dispute,
        "resolve": resolve,
    }

    def audit() -> dict[str, Any]:
        invariants_ok, problems = service.verify_invariants()
        return {
            "invariants_ok": invariants_ok,
            "problems": problems,
            "balances": _all_balances(service),
            "metrics": asdict(compute_metrics(service.list_escrows())),
        }

    def get_escrow(escrow_id: str) -> dict[str, Any]:
        record = service.get_escrow(escrow_id)
        if record is None:
            raise HTTPError(HTTPStatus.NOT_FOUND, f"unknown escrow {escrow_id!r}")
        return asdict(record)

    def dispatch(method: str, path: str, environ: dict[str, Any]) -> tuple[HTTPStatus, Any]:
        if method == "GET":
            if path == "/health":
                return HTTPStatus.OK, {"status": "ok"}
            if path == "/audit":
                return HTTPStatus.OK, audit()
            if match := _ESCROW_RE.fullmatch(path):
                return HTTPStatus.OK, get_escrow(match.group(1))
            if match := _BALANCE_RE.fullmatch(path):
                account = match.group(1)
                return HTTPStatus.OK, {
                    "account": account,
                    "balance_micros": service.balance_micros(account),
                }
        elif method == "POST":
            if path == "/accounts/credit":
                return credit(_read_json(environ), _idempotency_key(environ))
            if path == "/escrows":
                return fund(_read_json(environ), _idempotency_key(environ))
            match = _ESCROW_ACTION_RE.fullmatch(path)
            if match and match.group(2) in escrow_actions:
                action = escrow_actions[match.group(2)]
                record = action(match.group(1), _read_json(environ), _idempotency_key(environ))
                return HTTPStatus.OK, asdict(record)
        if _is_known_path(path, escrow_actions):
            raise HTTPError(HTTPStatus.METHOD_NOT_ALLOWED, f"method {method} not allowed")
        raise HTTPError(HTTPStatus.NOT_FOUND, f"no route for {path!r}")

    def app(environ: dict[str, Any], start_response: Callable[..., Any]) -> Iterable[bytes]:
        method = environ.get("REQUEST_METHOD", "GET")
        path = environ.get("PATH_INFO", "") or "/"
        try:
            status, payload = dispatch(method, path, environ)
        except HTTPError as exc:
            status, payload = exc.status, {"error": exc.message}
        except _CONFLICT_ERRORS as exc:
            status, payload = HTTPStatus.CONFLICT, {"error": str(exc)}
        except KeyError as exc:
            status, payload = HTTPStatus.NOT_FOUND, {"error": exc.args[0] if exc.args else ""}
        except (ValueError, TypeError) as exc:
            status, payload = HTTPStatus.BAD_REQUEST, {"error": str(exc)}

        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        start_response(
            f"{status.value} {status.phrase}",
            [
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(body))),
                ("X-Signature", sign_webhook(webhook_secret, int(time.time()), body)),
            ],
        )
        return [body]

    return app


def _idempotency_key(environ: dict[str, Any]) -> str:
    key = environ.get("HTTP_IDEMPOTENCY_KEY")
    return uuid.uuid4().hex if key is None else key


def _is_known_path(path: str, escrow_actions: dict[str, Any]) -> bool:
    if path in ("/health", "/audit", "/accounts/credit", "/escrows"):
        return True
    if _ESCROW_RE.fullmatch(path) or _BALANCE_RE.fullmatch(path):
        return True
    match = _ESCROW_ACTION_RE.fullmatch(path)
    return bool(match and match.group(2) in escrow_actions)


class _ThreadingWSGIServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True


class _QuietHandler(WSGIRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


def start_http_server(
    service: EscrowService, host: str = "127.0.0.1", port: int = 0
) -> tuple[HTTPServer, threading.Thread, str]:
    """Serve the API on a background thread; return ``(server, thread, base_url)``.

    Stop it with ``server.shutdown()`` followed by ``server.server_close()``.
    """
    server = make_server(
        host,
        port,
        create_wsgi_app(service),
        server_class=_ThreadingWSGIServer,
        handler_class=_QuietHandler,
    )
    thread = threading.Thread(target=server.serve_forever, name="ledger-http-api", daemon=True)
    thread.start()
    bound_host, bound_port = server.server_address[:2]
    return server, thread, f"http://{bound_host}:{bound_port}"
