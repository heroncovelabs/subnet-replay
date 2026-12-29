"""Roll up escrow records into a single metrics snapshot (pure stdlib).

Each escrow may be a dataclass (or any object with attributes) or a mapping
with these fields:

* ``state`` -- an :class:`EscrowState` or its exact lowercase string value.
  Paid, refunded and disputed states are counted as such; ``created``,
  ``funded``, ``leased`` and ``delivered`` count as active.
* ``amount_micros`` -- the escrowed amount as a non-negative ``int``.
* ``cost_known`` -- ``True`` only when the settled cost is actually known.
* ``settled_cost_micros`` -- the cost as a non-negative ``int``, or ``None``.

Cost Honesty: an escrow's cost counts as known only when ``cost_known`` is
``True`` and ``settled_cost_micros`` is not ``None``; a missing field counts as
unknown. If any escrow's cost is unknown, ``total_cost_micros`` and
``avg_cost_per_paid_usd`` are ``None`` rather than a fabricated ``0``. A known
cost of ``0`` is legitimate and is reported as ``0``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Sequence

from subnet_replay.ledger_sim.state_machine import EscrowState

__all__ = ["MetricsSnapshot", "compute_metrics"]

MICROS_PER_USD = 1_000_000

PAID_STATES = frozenset({EscrowState.SETTLED_PAID, EscrowState.RESOLVED_PAID})
REFUNDED_STATES = frozenset({EscrowState.SETTLED_REFUNDED, EscrowState.RESOLVED_REFUNDED})

_MISSING = object()


@dataclass(frozen=True)
class MetricsSnapshot:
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


def _field(escrow: Any, name: str, default: Any = _MISSING) -> Any:
    if isinstance(escrow, Mapping):
        value = escrow.get(name, default)
    else:
        value = getattr(escrow, name, default)
    if value is _MISSING:
        raise ValueError(f"escrow is missing required field {name!r}: {escrow!r}")
    return value


def _state(escrow: Any) -> EscrowState:
    value = _field(escrow, "state")
    if isinstance(value, EscrowState):
        return value
    if type(value) is not str:
        raise TypeError(f"state must be an EscrowState or str, got {type(value).__name__}")
    try:
        return EscrowState(value)
    except ValueError:
        raise ValueError(f"unknown escrow state: {value!r}") from None


def _micros(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return value


def _known_cost(escrow: Any) -> int | None:
    """Return the escrow's cost in micros, or ``None`` when it is not known."""
    cost_known = _field(escrow, "cost_known", None)
    cost = _field(escrow, "settled_cost_micros", None)
    if cost_known is not None and not isinstance(cost_known, bool):
        raise TypeError(f"cost_known must be a bool, got {type(cost_known).__name__}")
    if cost is not None:
        cost = _micros("settled_cost_micros", cost)
    if cost_known is not True or cost is None:
        return None
    return cost


def compute_metrics(escrows: Sequence[Any]) -> MetricsSnapshot:
    """Summarise ``escrows`` by state, settled amounts and cost."""
    if isinstance(escrows, (str, bytes)) or not isinstance(escrows, Sequence):
        raise TypeError(f"escrows must be a sequence, got {type(escrows).__name__}")

    paid_count = refunded_count = disputed_count = active_count = 0
    settled_paid_micros = refunded_micros = 0
    known_cost_count = unknown_cost_count = 0
    known_cost_micros = 0

    for escrow in escrows:
        state = _state(escrow)
        amount = _micros("amount_micros", _field(escrow, "amount_micros"))
        if state in PAID_STATES:
            paid_count += 1
            settled_paid_micros += amount
        elif state in REFUNDED_STATES:
            refunded_count += 1
            refunded_micros += amount
        elif state is EscrowState.DISPUTED:
            disputed_count += 1
        else:
            active_count += 1

        cost = _known_cost(escrow)
        if cost is None:
            unknown_cost_count += 1
        else:
            known_cost_count += 1
            known_cost_micros += cost

    total_cost_micros: int | None = None
    avg_cost_per_paid_usd: float | None = None
    if unknown_cost_count == 0:
        total_cost_micros = known_cost_micros
        if paid_count:
            avg_cost_per_paid_usd = total_cost_micros / paid_count / MICROS_PER_USD

    settled_count = paid_count + refunded_count
    acceptance_rate = paid_count / settled_count if settled_count else None

    return MetricsSnapshot(
        total_escrows=len(escrows),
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
