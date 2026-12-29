"""Metrics aggregation with strict Cost Honesty enforcement."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .escrow_service import EscrowRecord
from .state_machine import EscrowState, TERMINAL_STATES

_PAID_STATES = frozenset(
    {EscrowState.SETTLED_PAID.value, EscrowState.RESOLVED_PAID.value}
)
_REFUNDED_STATES = frozenset(
    {EscrowState.SETTLED_REFUNDED.value, EscrowState.RESOLVED_REFUNDED.value}
)


@dataclass(frozen=True)
class MetricsSnapshot:
    """Aggregated escrow counts, volumes, acceptance rate, and honest cost statistics."""

    total_escrows: int
    paid_count: int
    refunded_count: int
    disputed_count: int
    active_count: int
    settled_paid_micros: int
    refunded_micros: int
    known_cost_count: int
    unknown_cost_count: int
    total_cost_micros: int | None
    avg_cost_per_paid_usd: float | None
    acceptance_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the metrics snapshot into a JSON-compatible dictionary."""
        return {
            "total_escrows": self.total_escrows,
            "paid_count": self.paid_count,
            "refunded_count": self.refunded_count,
            "disputed_count": self.disputed_count,
            "active_count": self.active_count,
            "settled_paid_micros": self.settled_paid_micros,
            "refunded_micros": self.refunded_micros,
            "known_cost_count": self.known_cost_count,
            "unknown_cost_count": self.unknown_cost_count,
            "total_cost_micros": self.total_cost_micros,
            "avg_cost_per_paid_usd": self.avg_cost_per_paid_usd,
            "acceptance_rate": self.acceptance_rate,
        }


def compute_metrics(escrows: Iterable[EscrowRecord]) -> MetricsSnapshot:
    """Compute escrow KPIs while enforcing Cost Honesty for unknown settled costs."""
    total_escrows = 0
    paid_count = 0
    refunded_count = 0
    disputed_count = 0
    active_count = 0
    settled_paid_micros = 0
    refunded_micros = 0
    known_cost_count = 0
    unknown_cost_count = 0
    known_cost_sum = 0

    for escrow in escrows:
        total_escrows += 1
        state = escrow.state

        if state in _PAID_STATES:
            paid_count += 1
            settled_paid_micros += escrow.amount_micros
            if escrow.cost_known and escrow.settled_cost_micros is not None:
                known_cost_count += 1
                known_cost_sum += escrow.settled_cost_micros
            else:
                unknown_cost_count += 1
        elif state in _REFUNDED_STATES:
            refunded_count += 1
            refunded_micros += escrow.amount_micros

        if state == EscrowState.DISPUTED.value:
            disputed_count += 1
        if state not in TERMINAL_STATES:
            active_count += 1

    if unknown_cost_count > 0:
        total_cost_micros: int | None = None
        avg_cost_per_paid_usd: float | None = None
    elif paid_count == 0:
        total_cost_micros = 0
        avg_cost_per_paid_usd = None
    else:
        total_cost_micros = known_cost_sum
        avg_cost_per_paid_usd = (known_cost_sum / paid_count) / 1_000_000.0

    terminal_count = paid_count + refunded_count
    acceptance_rate: float | None = (
        None if terminal_count == 0 else paid_count / terminal_count
    )

    return MetricsSnapshot(
        total_escrows=total_escrows,
        paid_count=paid_count,
        refunded_count=refunded_count,
        disputed_count=disputed_count,
        active_count=active_count,
        settled_paid_micros=settled_paid_micros,
        refunded_micros=refunded_micros,
        known_cost_count=known_cost_count,
        unknown_cost_count=unknown_cost_count,
        total_cost_micros=total_cost_micros,
        avg_cost_per_paid_usd=avg_cost_per_paid_usd,
        acceptance_rate=acceptance_rate,
    )
