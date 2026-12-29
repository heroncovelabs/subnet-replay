"""Idempotent database reconciler for expired leases, missing outbox events, and invariants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .clock_and_retry import ManualClock, is_lease_expired
from .escrow_service import EscrowService
from .state_machine import EscrowState, TERMINAL_STATES
from .webhook_queue import WebhookQueue


@dataclass(frozen=True)
class ReconcileReport:
    """Summary of reconciliation repairs and post-reconcile invariant verification."""

    expired_leases_refunded: int
    webhooks_enqueued: int
    invariants_ok: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report into a JSON-compatible dictionary."""
        return {
            "expired_leases_refunded": self.expired_leases_refunded,
            "webhooks_enqueued": self.webhooks_enqueued,
            "invariants_ok": self.invariants_ok,
            "violations": list(self.violations),
        }


def _table_exists(service: EscrowService, table_name: str) -> bool:
    row = service.connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def reconcile_database(db_path: str | Path, *, now_s: float) -> ReconcileReport:
    """Refund expired leases, recover missing terminal webhooks, and audit invariants."""
    clock = ManualClock(start_s=float(now_s))
    with EscrowService(db_path, clock=clock) as service:
        expired_refunded = 0
        leased_escrows = service.list_escrows(state=EscrowState.LEASED.value)
        for escrow in leased_escrows:
            if is_lease_expired(escrow.lease_expires_at_s, now_s):
                service.settle_refund(
                    escrow.escrow_id,
                    reason="lease_expired_reconcile",
                )
                expired_refunded += 1

        webhooks_enqueued = 0
        if _table_exists(service, "webhook_outbox"):
            queue = WebhookQueue(service.connection, secret="")
            existing_pairs = {
                (ev.escrow_id, ev.event_type) for ev in queue.list_events()
            }
            for escrow in service.list_escrows():
                if escrow.state in TERMINAL_STATES:
                    event_type = f"escrow.{escrow.state}"
                    if (escrow.escrow_id, event_type) not in existing_pairs:
                        queue.enqueue(
                            escrow_id=escrow.escrow_id,
                            event_type=event_type,
                            payload=escrow.to_dict(),
                            now_s=float(now_s),
                        )
                        existing_pairs.add((escrow.escrow_id, event_type))
                        webhooks_enqueued += 1

        invariants_ok, violations = service.verify_invariants()
        return ReconcileReport(
            expired_leases_refunded=expired_refunded,
            webhooks_enqueued=webhooks_enqueued,
            invariants_ok=invariants_ok,
            violations=tuple(violations),
        )
