"""Escrow lifecycle state machine for the ledger simulator (stdlib only).

Allowed transitions:
  created   -> funded
  funded    -> leased | settled_refunded
  leased    -> delivered | settled_refunded
  delivered -> settled_paid | settled_refunded | disputed
  disputed  -> resolved_paid | resolved_refunded

Terminal states (settled_*, resolved_*) have no outgoing transitions.
States may be given as ``EscrowState`` members or their plain string values;
anything else is treated as an unknown state.
"""
from __future__ import annotations

from enum import Enum
from typing import Any

__all__ = [
    "EscrowState",
    "TERMINAL_STATES",
    "InvalidTransitionError",
    "can_transition",
    "require_transition",
]


class EscrowState(str, Enum):
    CREATED = "created"
    FUNDED = "funded"
    LEASED = "leased"
    DELIVERED = "delivered"
    SETTLED_PAID = "settled_paid"
    SETTLED_REFUNDED = "settled_refunded"
    DISPUTED = "disputed"
    RESOLVED_PAID = "resolved_paid"
    RESOLVED_REFUNDED = "resolved_refunded"


TERMINAL_STATES: frozenset[str] = frozenset(
    {
        EscrowState.SETTLED_PAID.value,
        EscrowState.SETTLED_REFUNDED.value,
        EscrowState.RESOLVED_PAID.value,
        EscrowState.RESOLVED_REFUNDED.value,
    }
)

_TRANSITIONS: dict[str, frozenset[str]] = {
    EscrowState.CREATED.value: frozenset({EscrowState.FUNDED.value}),
    EscrowState.FUNDED.value: frozenset(
        {EscrowState.LEASED.value, EscrowState.SETTLED_REFUNDED.value}
    ),
    EscrowState.LEASED.value: frozenset(
        {EscrowState.DELIVERED.value, EscrowState.SETTLED_REFUNDED.value}
    ),
    EscrowState.DELIVERED.value: frozenset(
        {
            EscrowState.SETTLED_PAID.value,
            EscrowState.SETTLED_REFUNDED.value,
            EscrowState.DISPUTED.value,
        }
    ),
    EscrowState.DISPUTED.value: frozenset(
        {EscrowState.RESOLVED_PAID.value, EscrowState.RESOLVED_REFUNDED.value}
    ),
    **{state: frozenset() for state in TERMINAL_STATES},
}

_VALUES: frozenset[str] = frozenset(state.value for state in EscrowState)


class InvalidTransitionError(ValueError):
    """Raised when an escrow state change is not an allowed edge."""


def _normalize(state: Any) -> str | None:
    if isinstance(state, EscrowState):
        return state.value
    if type(state) is str and state in _VALUES:
        return state
    return None


def can_transition(current: Any, target: Any) -> bool:
    """Return True if ``current -> target`` is an allowed transition."""
    src = _normalize(current)
    dst = _normalize(target)
    if src is None or dst is None:
        return False
    return dst in _TRANSITIONS[src]


def require_transition(current: Any, target: Any) -> str:
    """Return the target state value, or raise ``InvalidTransitionError``."""
    src = _normalize(current)
    if src is None:
        raise InvalidTransitionError(f"unknown current state: {current!r}")
    dst = _normalize(target)
    if dst is None:
        raise InvalidTransitionError(f"unknown target state: {target!r}")
    if src in TERMINAL_STATES:
        raise InvalidTransitionError(
            f"state {src!r} is terminal; cannot transition to {dst!r}"
        )
    if dst not in _TRANSITIONS[src]:
        raise InvalidTransitionError(f"illegal transition: {src!r} -> {dst!r}")
    return dst
