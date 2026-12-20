import dataclasses

import pytest

from subnet_replay.gamma_mint_batch_burn_down import BatchCharge, BurnRow, burn_down


def test_remaining_is_minted_minus_spent():
    [row] = burn_down([BatchCharge("b1", 100, 40)])
    assert row == BurnRow("b1", 60, 40.0, "active")


def test_remaining_clamps_at_zero_when_overspent():
    [row] = burn_down([BatchCharge("b1", 50, 80)])
    assert row.remaining_gamma == 0
    assert row.burn_pct == 100.0
    assert row.status == "complete"


def test_burn_pct_rounded_to_two_decimals():
    [row] = burn_down([BatchCharge("b1", 3, 1)])
    assert row.burn_pct == 33.33
    assert row.remaining_gamma == 2


def test_status_complete_at_exactly_full_burn():
    [row] = burn_down([BatchCharge("b1", 25, 25)])
    assert (row.remaining_gamma, row.burn_pct, row.status) == (0, 100.0, "complete")


def test_status_active_for_tiny_burn():
    [row] = burn_down([BatchCharge("b1", 1_000_000, 1)])
    assert row.status == "active"
    assert row.burn_pct == 0.0


def test_status_active_just_below_full_burn():
    [row] = burn_down([BatchCharge("b1", 100_000, 99_999)])
    assert row.status == "active"
    assert row.remaining_gamma == 1


def test_status_idle_when_nothing_spent():
    [row] = burn_down([BatchCharge("b1", 10, 0)])
    assert (row.remaining_gamma, row.burn_pct, row.status) == (10, 0.0, "idle")


def test_zero_minted_and_zero_spent_is_idle():
    [row] = burn_down([BatchCharge("b1", 0, 0)])
    assert (row.remaining_gamma, row.burn_pct, row.status) == (0, 0.0, "idle")


def test_zero_minted_with_spend_is_complete():
    [row] = burn_down([BatchCharge("b1", 0, 5)])
    assert (row.remaining_gamma, row.burn_pct, row.status) == (0, 100.0, "complete")


def test_sorted_by_descending_remaining_then_ascending_batch_id():
    charges = [
        BatchCharge("c", 10, 5),
        BatchCharge("a", 10, 5),
        BatchCharge("z", 100, 0),
        BatchCharge("b", 10, 10),
        BatchCharge("d", 30, 0),
    ]
    assert [row.batch_id for row in burn_down(charges)] == ["z", "d", "a", "c", "b"]


def test_empty_input_returns_empty_list():
    assert burn_down([]) == []


def test_input_is_not_mutated_and_result_is_deterministic():
    charges = [BatchCharge("b", 5, 1), BatchCharge("a", 9, 3)]
    snapshot = list(charges)
    first = burn_down(charges)
    assert burn_down(charges) == first
    assert charges == snapshot


def test_rows_are_read_only():
    [row] = burn_down([BatchCharge("b1", 10, 1)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.remaining_gamma = 0


@pytest.mark.parametrize("minted, spent", [(-1, 0), (0, -1), (-0.5, -0.5)])
def test_negative_values_raise_value_error(minted, spent):
    with pytest.raises(ValueError):
        BatchCharge("bad", minted, spent)
