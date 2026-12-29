"""Escrow lifecycle state machine for the ledger simulator (pure stdlib).

States are lowercase strings exposed through :class:`EscrowState`, a ``str``
enum, so each member compares equal to its exact lowercase value.  Only the
edges listed in ``_ALLOWED_TRANSITIONS`` are legal; terminal states have no
outgoing edges.

Arguments must be ``EscrowState`` members or exact ``str`` values.  Any other
type raises ``TypeError``; a string that is not a known state raises
``InvalidTransitionError``.
"""
from __future__ import annotations

from enum import Enum

__all__ = [
    "EscrowState",
    "InvalidTransitionError",
    "TERMINAL_STATES",
    "can_transition",
    "require_transition",
]


class EscrowState(str, Enum):
    """Lifecycle states of an escrow, with lowercase string values."""

    CREATED = "created"
    FUNDED = "funded"
    LEASED = "leased"
    DELIVERED = "delivered"
    SETTLED_PAID = "settled_paid"
    SETTLED_REFUNDED = "settled_refunded"
    DISPUTED = "disputed"
    RESOLVED_PAID = "resolved_paid"
    RESOLVED_REFUNDED = "resolved_refunded"

    def __str__(self) -> str:
        return self.value


TERMINAL_STATES = frozenset({
    EscrowState.SETTLED_PAID,
    EscrowState.SETTLED_REFUNDED,
    EscrowState.RESOLVED_PAID,
    EscrowState.RESOLVED_REFUNDED,
})

_ALLOWED_TRANSITIONS = {
    EscrowState.CREATED: frozenset({EscrowState.FUNDED}),
    EscrowState.FUNDED: frozenset({EscrowState.LEASED, EscrowState.SETTLED_REFUNDED}),
    EscrowState.LEASED: frozenset({EscrowState.DELIVERED, EscrowState.SETTLED_REFUNDED}),
    EscrowState.DELIVERED: frozenset({
        EscrowState.SETTLED_PAID,
        EscrowState.SETTLED_REFUNDED,
        EscrowState.DISPUTED,
    }),
    EscrowState.DISPUTED: frozenset({EscrowState.RESOLVED_PAID, EscrowState.RESOLVED_REFUNDED}),
    EscrowState.SETTLED_PAID: frozenset(),
    EscrowState.SETTLED_REFUNDED: frozenset(),
    EscrowState.RESOLVED_PAID: frozenset(),
    EscrowState.RESOLVED_REFUNDED: frozenset(),
}


class InvalidTransitionError(ValueError):
    """Raised when an escrow move is not allowed or a state is unknown."""


def _coerce_state(value: object, role: str) -> EscrowState:
    if isinstance(value, EscrowState):
        return value
    if type(value) is not str:
        raise TypeError(f"{role} must be an EscrowState or str, got {type(value).__name__}")
    try:
        return EscrowState(value)
    except ValueError:
        raise InvalidTransitionError(f"unknown escrow state: {value!r}") from None


def can_transition(current: object, target: object) -> bool:
    """Return True when the escrow may move from ``current`` to ``target``."""
    src = _coerce_state(current, "current")
    dst = _coerce_state(target, "target")
    return dst in _ALLOWED_TRANSITIONS[src]


def require_transition(current: object, target: object) -> str:
    """Return the target state's value if the move is allowed.

    Raises ``InvalidTransitionError`` for an illegal move, including any move
    out of a terminal state.
    """
    src = _coerce_state(current, "current")
    dst = _coerce_state(target, "target")
    if dst not in _ALLOWED_TRANSITIONS[src]:
        raise InvalidTransitionError(
            f"illegal escrow transition: {src.value!r} -> {dst.value!r}"
        )
    return dst.value
