"""Unit tests for EscrowState and transition guards (P8-02)."""

from __future__ import annotations

import pytest

from subnet_replay.ledger_sim.state_machine import (
    EscrowState,
    InvalidTransitionError,
    TERMINAL_STATES,
    VALID_TRANSITIONS,
    can_transition,
    require_transition,
)


def test_terminal_states_and_enum_values() -> None:
    expected_states = {
        "created",
        "funded",
        "leased",
        "delivered",
        "settled_paid",
        "settled_refunded",
        "disputed",
        "resolved_paid",
        "resolved_refunded",
    }
    assert {s.value for s in EscrowState} == expected_states
    assert TERMINAL_STATES == frozenset(
        {"settled_paid", "settled_refunded", "resolved_paid", "resolved_refunded"}
    )
    for state in TERMINAL_STATES:
        assert VALID_TRANSITIONS[state] == frozenset()


def test_allowed_edges_pass() -> None:
    allowed = [
        ("created", "funded"),
        ("funded", "leased"),
        ("funded", "settled_refunded"),
        ("leased", "delivered"),
        ("leased", "settled_refunded"),
        ("delivered", "settled_paid"),
        ("delivered", "settled_refunded"),
        ("delivered", "disputed"),
        ("disputed", "resolved_paid"),
        ("disputed", "resolved_refunded"),
    ]
    for src, dst in allowed:
        assert can_transition(src, dst) is True
        assert require_transition(src, dst) == dst
        assert can_transition(EscrowState(src), EscrowState(dst)) is True
        assert require_transition(EscrowState(src), EscrowState(dst)) == dst


def test_terminal_states_allow_zero_outgoing_edges() -> None:
    for term in TERMINAL_STATES:
        for target in EscrowState:
            assert can_transition(term, target.value) is False
            with pytest.raises(InvalidTransitionError):
                require_transition(term, target.value)


def test_disallowed_and_unknown_transitions_rejected() -> None:
    disallowed = [
        ("created", "leased"),
        ("created", "delivered"),
        ("created", "settled_paid"),
        ("funded", "delivered"),
        ("funded", "settled_paid"),
        ("funded", "disputed"),
        ("leased", "settled_paid"),
        ("leased", "disputed"),
        ("delivered", "leased"),
        ("disputed", "settled_paid"),
        ("disputed", "delivered"),
        ("unknown", "funded"),
        ("funded", "unknown"),
    ]
    for src, dst in disallowed:
        assert can_transition(src, dst) is False
        with pytest.raises(InvalidTransitionError):
            require_transition(src, dst)
