"""SQLite-backed escrow ledger simulator: money, journal, escrow lifecycle, webhooks, API and CLI."""
from typing import Any

from .audit_exporter import build_audit_bundle, render_audit_json, render_audit_markdown
from .clock_and_retry import (
    ManualClock,
    RetryPolicy,
    SystemClock,
    is_lease_expired,
    next_retry_delay_s,
)
from .escrow_service import EscrowRecord, EscrowService
from .http_api import create_wsgi_app, start_http_server
from .idempotency import (
    IdempotencyConflictError,
    IdempotencyRecord,
    IdempotencyStore,
    payload_digest,
)
from .ledger_store import InsufficientFundsError, JournalEntry, LedgerStore, UnbalancedJournalError
from .metrics_rollup import MetricsSnapshot, compute_metrics
from .money import CurrencyMismatchError, Money
from .reconciler import ReconcileReport, reconcile_database
from .state_machine import (
    TERMINAL_STATES,
    EscrowState,
    InvalidTransitionError,
    can_transition,
    require_transition,
)
from .webhook_queue import WebhookEvent, WebhookQueue
from .webhook_signer import sign_webhook, verify_webhook

__all__ = [
    "TERMINAL_STATES",
    "CurrencyMismatchError",
    "EscrowRecord",
    "EscrowService",
    "EscrowState",
    "IdempotencyConflictError",
    "IdempotencyRecord",
    "IdempotencyStore",
    "InsufficientFundsError",
    "InvalidTransitionError",
    "JournalEntry",
    "LedgerStore",
    "ManualClock",
    "MetricsSnapshot",
    "Money",
    "ReconcileReport",
    "RetryPolicy",
    "SystemClock",
    "UnbalancedJournalError",
    "WebhookEvent",
    "WebhookQueue",
    "build_audit_bundle",
    "can_transition",
    "compute_metrics",
    "create_wsgi_app",
    "is_lease_expired",
    "main",
    "next_retry_delay_s",
    "payload_digest",
    "reconcile_database",
    "render_audit_json",
    "render_audit_markdown",
    "require_transition",
    "sign_webhook",
    "start_http_server",
    "verify_webhook",
]


def __getattr__(name: str) -> Any:
    # ``cli`` is imported lazily so ``python -m subnet_replay.ledger_sim.cli``
    # does not find the module already loaded by its own package.
    if name == "main":
        from .cli import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
