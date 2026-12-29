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
    "created", "funded", "leased", "delivered", "settled_paid",
    "settled_refunded", "disputed", "resolved_paid", "resolved_refunded",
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

TERMINAL = ["settled_paid", "settled_refunded", "resolved_paid", "resolved_refunded"]


def test_all_nine_states_have_lowercase_values():
    assert [s.value for s in EscrowState] == ALL_STATES
    for s in EscrowState:
        assert s.value == s.value.lower()
        assert s == s.value


def test_terminal_states_exact_set():
    assert TERMINAL_STATES == frozenset(TERMINAL)
    assert isinstance(TERMINAL_STATES, frozenset)
    assert all(isinstance(s, EscrowState) for s in TERMINAL_STATES)


def test_invalid_transition_error_is_value_error():
    assert issubclass(InvalidTransitionError, ValueError)


@pytest.mark.parametrize("src,dst", sorted(LEGAL_EDGES))
def test_legal_edge_is_allowed(src, dst):
    assert can_transition(src, dst) is True
    assert require_transition(src, dst) == dst
    assert type(require_transition(src, dst)) is str


@pytest.mark.parametrize(
    "src,dst",
    [(s, d) for s, d in itertools.product(ALL_STATES, ALL_STATES) if (s, d) not in LEGAL_EDGES],
)
def test_illegal_edge_is_rejected(src, dst):
    assert can_transition(src, dst) is False
    with pytest.raises(InvalidTransitionError):
        require_transition(src, dst)


@pytest.mark.parametrize("state", TERMINAL)
def test_terminal_states_have_no_outgoing_moves(state):
    for dst in ALL_STATES:
        assert can_transition(state, dst) is False
        with pytest.raises(InvalidTransitionError):
            require_transition(state, dst)


def test_enum_members_are_accepted():
    assert can_transition(EscrowState.CREATED, EscrowState.FUNDED) is True
    assert require_transition(EscrowState.DISPUTED, EscrowState.RESOLVED_PAID) == "resolved_paid"


def test_self_transition_is_illegal():
    assert can_transition("funded", "funded") is False
    with pytest.raises(InvalidTransitionError):
        require_transition("funded", "funded")


def test_unknown_state_raises_invalid_transition():
    with pytest.raises(InvalidTransitionError):
        can_transition("bogus", "funded")
    with pytest.raises(InvalidTransitionError):
        require_transition("created", "Funded")
    with pytest.raises(InvalidTransitionError):
        require_transition("created", "")


@pytest.mark.parametrize("bad", [None, 1, ["created"], ("created",), b"created", 1.0])
def test_non_string_arguments_raise_type_error(bad):
    with pytest.raises(TypeError):
        can_transition(bad, "funded")
    with pytest.raises(TypeError):
        can_transition("created", bad)
    with pytest.raises(TypeError):
        require_transition(bad, "funded")
    with pytest.raises(TypeError):
        require_transition("created", bad)


def test_public_exports():
    import subnet_replay.ledger_sim.state_machine as sm

    for name in ["EscrowState", "TERMINAL_STATES", "InvalidTransitionError",
                 "can_transition", "require_transition"]:
        assert name in sm.__all__
