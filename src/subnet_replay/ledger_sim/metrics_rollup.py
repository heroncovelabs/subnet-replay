"""Aggregate escrow metrics for the ledger simulator (stdlib only).

Each escrow may be a dataclass (or any object) exposing attributes, or a
mapping with keys, named:

  state                ``EscrowState`` member or its string value
  amount_micros        escrowed amount as a non-negative int
  cost_known           bool; whether the settled cost is actually known
  settled_cost_micros  non-negative int, or None when not (yet) known

Cost Honesty: if any escrow has ``cost_known=False`` or
``settled_cost_micros=None``, the rollup's ``total_cost_micros`` and
``avg_cost_per_paid_usd`` are None. An unknown cost is never reported as 0.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Sequence

from subnet_replay.ledger_sim.money import MICROS_PER_UNIT
from subnet_replay.ledger_sim.state_machine import EscrowState

__all__ = ["MetricsSnapshot", "compute_metrics"]

_PAID = frozenset({EscrowState.SETTLED_PAID.value, EscrowState.RESOLVED_PAID.value})
_REFUNDED = frozenset(
    {EscrowState.SETTLED_REFUNDED.value, EscrowState.RESOLVED_REFUNDED.value}
)
_DISPUTED = frozenset({EscrowState.DISPUTED.value})
_ACTIVE = frozenset(
    {
        EscrowState.CREATED.value,
        EscrowState.FUNDED.value,
        EscrowState.LEASED.value,
        EscrowState.DELIVERED.value,
    }
)
_ALL_STATES = _PAID | _REFUNDED | _DISPUTED | _ACTIVE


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


def _field(escrow: Any, name: str) -> Any:
    if isinstance(escrow, Mapping):
        if name not in escrow:
            raise ValueError(f"escrow is missing field {name!r}")
        return escrow[name]
    if not hasattr(escrow, name):
        raise ValueError(f"escrow is missing field {name!r}")
    return getattr(escrow, name)


def _state(escrow: Any) -> str:
    state = _field(escrow, "state")
    if isinstance(state, EscrowState):
        return state.value
    if type(state) is str and state in _ALL_STATES:
        return state
    raise ValueError(f"unknown escrow state: {state!r}")


def _micros(value: Any, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _known_cost(escrow: Any) -> int | None:
    """Return the escrow's settled cost in micros, or None if it is unknown."""
    cost_known = _field(escrow, "cost_known")
    if type(cost_known) is not bool:
        raise TypeError(f"cost_known must be a bool, got {type(cost_known).__name__}")
    cost = _field(escrow, "settled_cost_micros")
    if cost is not None:
        _micros(cost, "settled_cost_micros")
    return cost if cost_known else None


def compute_metrics(escrows: Sequence[Any]) -> MetricsSnapshot:
    """Roll up counts, amounts and costs across ``escrows``."""
    if isinstance(escrows, (str, bytes, Mapping)):
        raise TypeError("escrows must be a sequence of escrow records")

    paid_count = refunded_count = disputed_count = active_count = 0
    settled_paid_micros = refunded_micros = 0
    known_costs: list[int] = []
    unknown_cost_count = 0

    for escrow in escrows:
        state = _state(escrow)
        amount = _micros(_field(escrow, "amount_micros"), "amount_micros")
        if state in _PAID:
            paid_count += 1
            settled_paid_micros += amount
        elif state in _REFUNDED:
            refunded_count += 1
            refunded_micros += amount
        elif state in _DISPUTED:
            disputed_count += 1
        else:
            active_count += 1

        cost = _known_cost(escrow)
        if cost is None:
            unknown_cost_count += 1
        else:
            known_costs.append(cost)

    total_cost_micros = sum(known_costs) if unknown_cost_count == 0 else None
    avg_cost_per_paid_usd = (
        total_cost_micros / paid_count / MICROS_PER_UNIT
        if total_cost_micros is not None and paid_count > 0
        else None
    )
    decided = paid_count + refunded_count
    acceptance_rate = paid_count / decided if decided > 0 else None

    return MetricsSnapshot(
        total_escrows=paid_count + refunded_count + disputed_count + active_count,
        paid_count=paid_count,
        refunded_count=refunded_count,
        disputed_count=disputed_count,
        active_count=active_count,
        settled_paid_micros=settled_paid_micros,
        refunded_micros=refunded_micros,
        known_cost_count=len(known_costs),
        unknown_cost_count=unknown_cost_count,
        total_cost_micros=total_cost_micros,
        avg_cost_per_paid_usd=avg_cost_per_paid_usd,
        acceptance_rate=acceptance_rate,
    )
