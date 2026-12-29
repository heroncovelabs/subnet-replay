"""Pure-stdlib WSGI JSON API over :class:`EscrowService`.

Routes (request and response bodies are JSON objects)::

    GET  /health                       -> 200 {"status": "ok"}
    POST /accounts/credit              -> 200 {"account", "balance_micros"}
    POST /escrows                      -> 201 escrow record (create and fund)
    POST /escrows/<id>/lease           -> 200 escrow record
    POST /escrows/<id>/deliver         -> 200 escrow record
    POST /escrows/<id>/settle-paid     -> 200 escrow record
    POST /escrows/<id>/settle-refund   -> 200 escrow record
    POST /escrows/<id>/dispute         -> 200 escrow record
    POST /escrows/<id>/resolve         -> 200 escrow record
    GET  /escrows/<id>                 -> 200 escrow record
    GET  /balances/<account>           -> 200 {"account", "balance_micros"}
    GET  /audit                        -> 200 {"invariants_ok", "violations", "balances", "metrics"}

Mutating requests use the ``Idempotency-Key`` header; replaying a key with the
same payload returns the original response and status, reusing it with a
different payload is ``409``. Without the header every request gets a fresh
key. Malformed JSON or invalid fields are ``400``, an unknown escrow ``404``,
and idempotency conflicts, invalid transitions, insufficient funds or a
duplicate escrow ``409``. Every response carries an ``X-Ormas-Signature``
header signing its body with ``webhook_secret``.
"""
from __future__ import annotations

import dataclasses
import json
import re
import sqlite3
import threading
import uuid
from contextlib import closing
from http import HTTPStatus
from http.server import HTTPServer
from typing import Any, Callable, Iterable
from wsgiref.simple_server import WSGIRequestHandler, make_server

from subnet_replay.ledger_sim.escrow_service import EscrowRecord, EscrowService
from subnet_replay.ledger_sim.idempotency import IdempotencyConflictError
from subnet_replay.ledger_sim.ledger_store import InsufficientFundsError, LedgerStore
from subnet_replay.ledger_sim.metrics_rollup import compute_metrics
from subnet_replay.ledger_sim.state_machine import InvalidTransitionError
from subnet_replay.ledger_sim.webhook_signer import sign_webhook

__all__ = ["MAX_BODY_BYTES", "create_wsgi_app", "start_http_server"]

MAX_BODY_BYTES = 1 << 20

_CONTENT_LENGTH_RE = re.compile(r"[0-9]+")

_CONFLICT_ERRORS = (IdempotencyConflictError, InvalidTransitionError, InsufficientFundsError)

Response = tuple[HTTPStatus, dict]


class _HttpError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


# -- request parsing ---------------------------------------------------------


def _reject_constant(name: str) -> None:
    raise ValueError(f"non-finite number {name} is not valid JSON")


def _read_json(environ: dict) -> dict:
    """Return the request body as a JSON object; an empty body is ``{}``."""
    raw_length = environ.get("CONTENT_LENGTH") or "0"
    if not _CONTENT_LENGTH_RE.fullmatch(raw_length):
        raise _HttpError(HTTPStatus.BAD_REQUEST, f"invalid Content-Length {raw_length!r}")
    length = int(raw_length)
    if length > MAX_BODY_BYTES:
        raise _HttpError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"body exceeds {MAX_BODY_BYTES} bytes")
    raw = environ["wsgi.input"].read(length) if length else b""
    if not raw:
        return {}
    try:
        body = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as exc:
        raise _HttpError(HTTPStatus.BAD_REQUEST, f"malformed JSON body: {exc}") from exc
    if not isinstance(body, dict):
        raise _HttpError(HTTPStatus.BAD_REQUEST, "JSON body must be an object")
    return body


def _fields(body: dict, *, required: Iterable[str] = (), optional: Iterable[str] = ()) -> dict:
    """Reject bodies with missing required or unexpected fields."""
    required = set(required)
    missing = required - body.keys()
    if missing:
        raise _HttpError(HTTPStatus.BAD_REQUEST, f"missing fields: {sorted(missing)}")
    unexpected = body.keys() - required - set(optional)
    if unexpected:
        raise _HttpError(HTTPStatus.BAD_REQUEST, f"unexpected fields: {sorted(unexpected)}")
    return body


def _idempotency_key(environ: dict) -> str:
    return environ.get("HTTP_IDEMPOTENCY_KEY", uuid.uuid4().hex)


def _escrow_json(record: EscrowRecord) -> dict:
    return dataclasses.asdict(record)


# -- handlers ----------------------------------------------------------------


def _health(service: EscrowService, environ: dict) -> Response:
    return HTTPStatus.OK, {"status": "ok"}


def _credit(service: EscrowService, environ: dict) -> Response:
    body = _fields(_read_json(environ), required=("account", "amount_micros"))
    balance = service.credit_account(
        body["account"], body["amount_micros"], _idempotency_key(environ)
    )
    return HTTPStatus.OK, {"account": body["account"], "balance_micros": balance}


def _fund(service: EscrowService, environ: dict) -> Response:
    body = _fields(_read_json(environ), required=("escrow_id", "buyer_account", "amount_micros"))
    escrow_id = body["escrow_id"]
    try:
        record = service.create_and_fund(
            escrow_id, body["buyer_account"], body["amount_micros"], _idempotency_key(environ)
        )
    except ValueError as exc:
        if (
            not isinstance(exc, _CONFLICT_ERRORS)
            and isinstance(escrow_id, str)
            and service.get_escrow(escrow_id) is not None
        ):
            raise _HttpError(HTTPStatus.CONFLICT, f"escrow {escrow_id!r} already exists") from exc
        raise
    return HTTPStatus.CREATED, _escrow_json(record)


def _get_escrow(service: EscrowService, environ: dict, escrow_id: str) -> Response:
    record = service.get_escrow(escrow_id)
    if record is None:
        raise _HttpError(HTTPStatus.NOT_FOUND, f"unknown escrow {escrow_id!r}")
    return HTTPStatus.OK, _escrow_json(record)


def _lease(service: EscrowService, escrow_id: str, body: dict, key: str) -> EscrowRecord:
    _fields(body, required=("miner_account", "lease_ttl_s"))
    return service.lease(escrow_id, body["miner_account"], body["lease_ttl_s"], key)


def _deliver(service: EscrowService, escrow_id: str, body: dict, key: str) -> EscrowRecord:
    _fields(body, required=("delivery_ref",), optional=("cost_micros", "cost_known"))
    return service.deliver(
        escrow_id,
        body["delivery_ref"],
        key,
        cost_micros=body.get("cost_micros"),
        cost_known=body.get("cost_known", False),
    )


def _settle_paid(service: EscrowService, escrow_id: str, body: dict, key: str) -> EscrowRecord:
    _fields(body)
    return service.settle_paid(escrow_id, key)


def _settle_refund(service: EscrowService, escrow_id: str, body: dict, key: str) -> EscrowRecord:
    _fields(body, optional=("reason",))
    return service.settle_refund(escrow_id, key, reason=body.get("reason", ""))


def _dispute(service: EscrowService, escrow_id: str, body: dict, key: str) -> EscrowRecord:
    _fields(body, optional=("reason",))
    return service.open_dispute(escrow_id, key, reason=body.get("reason", ""))


def _resolve(service: EscrowService, escrow_id: str, body: dict, key: str) -> EscrowRecord:
    _fields(body, required=("decision",))
    return service.resolve_dispute(escrow_id, body["decision"], key)


_ESCROW_ACTIONS: dict[str, Callable[[EscrowService, str, dict, str], EscrowRecord]] = {
    "lease": _lease,
    "deliver": _deliver,
    "settle-paid": _settle_paid,
    "settle-refund": _settle_refund,
    "dispute": _dispute,
    "resolve": _resolve,
}


def _escrow_action(service: EscrowService, environ: dict, escrow_id: str, action: str) -> Response:
    body = _read_json(environ)
    if service.get_escrow(escrow_id) is None:
        raise _HttpError(HTTPStatus.NOT_FOUND, f"unknown escrow {escrow_id!r}")
    record = _ESCROW_ACTIONS[action](service, escrow_id, body, _idempotency_key(environ))
    return HTTPStatus.OK, _escrow_json(record)


def _balance(service: EscrowService, environ: dict, account: str) -> Response:
    return HTTPStatus.OK, {"account": account, "balance_micros": service.balance_micros(account)}


def _audit(service: EscrowService, environ: dict) -> Response:
    invariants_ok, violations = service.verify_invariants()
    with closing(sqlite3.connect(service.db_path)) as conn:
        balances = LedgerStore(conn).all_balances()
    metrics = compute_metrics(service.list_escrows())
    return HTTPStatus.OK, {
        "invariants_ok": invariants_ok,
        "violations": violations,
        "balances": balances,
        "metrics": dataclasses.asdict(metrics),
    }


_ROUTES: list[tuple[re.Pattern[str], dict[str, Callable[..., Response]]]] = [
    (re.compile(r"/health"), {"GET": _health}),
    (re.compile(r"/accounts/credit"), {"POST": _credit}),
    (re.compile(r"/escrows"), {"POST": _fund}),
    (re.compile(r"/escrows/([^/]+)"), {"GET": _get_escrow}),
    (
        re.compile(r"/escrows/([^/]+)/(" + "|".join(map(re.escape, _ESCROW_ACTIONS)) + ")"),
        {"POST": _escrow_action},
    ),
    (re.compile(r"/balances/([^/]+)"), {"GET": _balance}),
    (re.compile(r"/audit"), {"GET": _audit}),
]


def _dispatch(service: EscrowService, environ: dict) -> Response:
    path = environ.get("PATH_INFO") or "/"
    for pattern, handlers in _ROUTES:
        match = pattern.fullmatch(path)
        if match is None:
            continue
        handler = handlers.get(environ["REQUEST_METHOD"])
        if handler is None:
            raise _HttpError(HTTPStatus.METHOD_NOT_ALLOWED, f"method not allowed for {path!r}")
        return handler(service, environ, *match.groups())
    raise _HttpError(HTTPStatus.NOT_FOUND, f"no route for {path!r}")


# -- public API --------------------------------------------------------------


def create_wsgi_app(service: EscrowService, *, webhook_secret: str = "test-secret") -> Callable:
    """Return a WSGI application serving the escrow JSON API for ``service``."""

    def app(environ: dict, start_response: Callable) -> list[bytes]:
        try:
            status, payload = _dispatch(service, environ)
        except _HttpError as exc:
            status, payload = exc.status, {"error": str(exc)}
        except _CONFLICT_ERRORS as exc:
            status, payload = HTTPStatus.CONFLICT, {"error": str(exc)}
        except (TypeError, ValueError) as exc:
            status, payload = HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        headers = [
            ("Content-Type", "application/json"),
            ("Content-Length", str(len(body))),
            ("X-Ormas-Signature", sign_webhook(webhook_secret, int(service.clock.now()), body)),
        ]
        start_response(f"{status.value} {status.phrase}", headers)
        return [body]

    return app


class _QuietHandler(WSGIRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


def start_http_server(
    service: EscrowService, host: str = "127.0.0.1", port: int = 0
) -> tuple[HTTPServer, threading.Thread, str]:
    """Serve the API on a daemon thread; return ``(server, thread, base_url)``.

    Stop it with ``server.shutdown()``, ``server.server_close()`` and
    ``thread.join()``.
    """
    server = make_server(host, port, create_wsgi_app(service), handler_class=_QuietHandler)
    thread = threading.Thread(target=server.serve_forever, name="ledger-http-api", daemon=True)
    thread.start()
    return server, thread, f"http://{host}:{server.server_port}"
