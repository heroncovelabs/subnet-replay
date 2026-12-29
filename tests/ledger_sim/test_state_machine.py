import itertools

import pytest

from subnet_replay.ledger_sim.state_machine import (
    TERMINAL_STATES,
    EscrowState,
    InvalidTransitionError,
    can_transition,
    require_transition,
)

ALL_STATES = [
    "created",
    "funded",
    "leased",
    "delivered",
    "settled_paid",
    "settled_refunded",
    "disputed",
    "resolved_paid",
    "resolved_refunded",
]

LEGAL_EDGES = {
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
}

ILLEGAL_EDGES = sorted(
    set(itertools.product(ALL_STATES, ALL_STATES)) - LEGAL_EDGES
)


def test_escrow_state_values():
    assert [state.value for state in EscrowState] == ALL_STATES
    assert EscrowState.CREATED == "created"


def test_terminal_states():
    assert TERMINAL_STATES == frozenset(
        {"settled_paid", "settled_refunded", "resolved_paid", "resolved_refunded"}
    )
    assert isinstance(TERMINAL_STATES, frozenset)


def test_invalid_transition_error_is_value_error():
    assert issubclass(InvalidTransitionError, ValueError)


@pytest.mark.parametrize("current,target", sorted(LEGAL_EDGES))
def test_legal_edges(current, target):
    assert can_transition(current, target) is True
    assert can_transition(EscrowState(current), EscrowState(target)) is True
    result = require_transition(current, target)
    assert result == target and type(result) is str
    assert type(require_transition(EscrowState(current), EscrowState(target))) is str


@pytest.mark.parametrize("current,target", ILLEGAL_EDGES)
def test_illegal_edges(current, target):
    assert can_transition(current, target) is False
    with pytest.raises(InvalidTransitionError):
        require_transition(current, target)


@pytest.mark.parametrize("terminal", sorted(TERMINAL_STATES))
def test_terminal_states_have_no_outgoing_transitions(terminal):
    for target in ALL_STATES:
        assert can_transition(terminal, target) is False
        with pytest.raises(InvalidTransitionError, match="terminal"):
            require_transition(terminal, target)


@pytest.mark.parametrize(
    "bad", ["", "Created", "created ", "created\n", "unknown", None, 1, ["created"]]
)
def test_unknown_states_rejected(bad):
    assert can_transition(bad, "funded") is False
    assert can_transition("created", bad) is False
    with pytest.raises(InvalidTransitionError):
        require_transition(bad, "funded")
    with pytest.raises(InvalidTransitionError):
        require_transition("created", bad)
