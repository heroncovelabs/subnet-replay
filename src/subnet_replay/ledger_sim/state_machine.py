"""Escrow lifecycle state machine and strict transition guards."""

from __future__ import annotations

from enum import Enum


class EscrowState(str, Enum):
    """All valid states in the escrow lifecycle."""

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


TERMINAL_STATES: frozenset[str] = frozenset(
    {
        EscrowState.SETTLED_PAID.value,
        EscrowState.SETTLED_REFUNDED.value,
        EscrowState.RESOLVED_PAID.value,
        EscrowState.RESOLVED_REFUNDED.value,
    }
)

VALID_TRANSITIONS: dict[str, frozenset[str]] = {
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
    EscrowState.SETTLED_PAID.value: frozenset(),
    EscrowState.SETTLED_REFUNDED.value: frozenset(),
    EscrowState.RESOLVED_PAID.value: frozenset(),
    EscrowState.RESOLVED_REFUNDED.value: frozenset(),
}


class InvalidTransitionError(ValueError):
    """Raised when an attempted escrow state transition is disallowed."""


def _normalize_state(state: str | EscrowState) -> str:
    if isinstance(state, EscrowState):
        return state.value
    if not isinstance(state, str):
        raise InvalidTransitionError(
            f"state must be a str or EscrowState, got {type(state).__name__}"
        )
    return state


def can_transition(current: str | EscrowState, target: str | EscrowState) -> bool:
    """Return True if transitioning from current to target is allowed."""
    if not isinstance(current, (str, EscrowState)) or not isinstance(
        target, (str, EscrowState)
    ):
        return False
    cur = _normalize_state(current)
    tgt = _normalize_state(target)
    allowed = VALID_TRANSITIONS.get(cur)
    if allowed is None:
        return False
    return tgt in allowed


def require_transition(current: str | EscrowState, target: str | EscrowState) -> str:
    """Validate a state transition and return the normalized target state."""
    cur = _normalize_state(current)
    tgt = _normalize_state(target)
    if not can_transition(cur, tgt):
        raise InvalidTransitionError(
            f"invalid escrow transition: {cur!r} -> {tgt!r}"
        )
    return tgt
