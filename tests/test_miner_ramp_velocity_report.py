import math
import random

import pytest

from subnet_replay.miner_ramp_velocity_report import (
    DEFAULT_WINDOW_S,
    BidEvent,
    MinerRampVelocityReport,
    SlotAdmission,
    SlotRampVelocity,
    build_miner_ramp_velocity_report,
)

AS_OF = 1_700_000_000.0
HOUR = 3600.0
DAY = 24 * HOUR


def bid(slot, offset, accepted=False):
    """A bid ``offset`` seconds away from ``AS_OF``."""
    return BidEvent(slot, AS_OF + offset, accepted)


def admit(slot, offset):
    return SlotAdmission(slot, AS_OF + offset)


def build(admissions, events, **kwargs):
    kwargs.setdefault("as_of_s", AS_OF)
    return build_miner_ramp_velocity_report(admissions, events, **kwargs)


def test_default_window_is_24_hours():
    assert DEFAULT_WINDOW_S == DAY
    assert build([], []).window_s == DAY


def test_time_to_first_bid_and_acceptance():
    report = build(
        [admit("slot-001", -10 * HOUR)],
        [
            bid("slot-001", -7 * HOUR, accepted=True),
            bid("slot-001", -9 * HOUR),
            bid("slot-001", -8 * HOUR),
        ],
    )
    (row,) = report.slots
    assert row.slot_id == "slot-001"
    assert row.admitted_at_s == AS_OF - 10 * HOUR
    assert row.time_to_first_bid_s == HOUR
    assert row.time_to_first_acceptance_s == 3 * HOUR


def test_slot_without_bids_or_wins_reports_none():
    report = build(
        [admit("slot-001", -HOUR), admit("slot-002", -HOUR)],
        [bid("slot-002", -30 * 60)],
    )
    quiet, bidder = report.slots
    assert quiet.time_to_first_bid_s is None
    assert quiet.time_to_first_acceptance_s is None
    assert quiet.win_share is None
    assert bidder.time_to_first_bid_s == 30 * 60
    assert bidder.time_to_first_acceptance_s is None
    assert bidder.window_bids == 1 and bidder.window_wins == 0


def test_bid_at_admission_instant_has_zero_ramp():
    (row,) = build([admit("slot-001", -HOUR)], [bid("slot-001", -HOUR, True)]).slots
    assert row.time_to_first_bid_s == 0
    assert row.time_to_first_acceptance_s == 0


def test_win_share_counts_incumbent_wins_in_denominator():
    report = build(
        [admit("slot-010", -2 * DAY)],
        [
            bid("slot-010", -HOUR, True),
            bid("slot-010", -2 * HOUR),
            bid("slot-900", -HOUR, True),
            bid("slot-900", -3 * HOUR, True),
            bid("slot-901", -4 * HOUR, True),
        ],
    )
    (row,) = report.slots
    assert row.window_bids == 2
    assert row.window_wins == 1
    assert row.window_total_wins == 4
    assert row.win_share == pytest.approx(0.25)


def test_rolling_window_is_half_open():
    report = build(
        [admit("slot-001", -3 * DAY)],
        [
            bid("slot-001", -DAY, True),  # exactly on the start: excluded
            bid("slot-001", -DAY + 1, True),  # just inside
            bid("slot-001", 0, True),  # exactly at as_of: included
            bid("slot-002", -DAY - 1, True),  # outside
        ],
    )
    (row,) = report.slots
    assert row.window_wins == 2
    assert row.window_total_wins == 2
    assert row.win_share == 1.0
    # Ramp metrics still see wins outside the rolling window.
    assert row.time_to_first_acceptance_s == 2 * DAY


def test_custom_window():
    report = build(
        [admit("slot-001", -DAY)],
        [bid("slot-001", -2 * HOUR, True), bid("slot-002", -30 * 60, True)],
        window_s=HOUR,
    )
    (row,) = report.slots
    assert row.window_wins == 0
    assert row.window_total_wins == 1
    assert row.win_share == 0.0


def test_events_after_as_of_are_ignored():
    report = build(
        [admit("slot-001", -HOUR)],
        [bid("slot-001", HOUR, True), bid("slot-002", HOUR, True)],
    )
    (row,) = report.slots
    assert row.time_to_first_bid_s is None
    assert row.window_total_wins == 0
    assert row.win_share is None


def test_admissions_after_as_of_are_excluded():
    report = build([admit("slot-002", HOUR), admit("slot-001", 0)], [])
    assert [row.slot_id for row in report.slots] == ["slot-001"]


def test_rows_are_sorted_and_independent_of_input_order():
    admissions = [admit(f"slot-{n:03d}", -n * HOUR) for n in range(1, 9)]
    events = [
        bid(f"slot-{n:03d}", -n * HOUR + k * 60, accepted=k % 3 == 0)
        for n in range(1, 9)
        for k in range(1, 6)
    ] + [bid("slot-500", -HOUR, True)]
    expected = build(admissions, events)
    rng = random.Random(7)
    for _ in range(5):
        rng.shuffle(admissions)
        rng.shuffle(events)
        assert build(admissions, events) == expected
    assert [row.slot_id for row in expected.slots] == sorted(row.slot_id for row in expected.slots)
    assert math.fsum(row.win_share for row in expected.slots) < 1.0


def test_accepts_generators():
    report = build(
        (a for a in [admit("slot-001", -HOUR)]),
        (e for e in [bid("slot-001", 0, True)]),
    )
    assert report.slots[0].win_share == 1.0


def test_render_is_markdown_and_signed():
    report = build(
        [admit("slot-001", -2 * HOUR), admit("slot-002", -HOUR)],
        [bid("slot-001", -HOUR, True), bid("slot-003", -HOUR, True)],
    )
    text = report.render()
    assert text == (
        "# Miner ramp velocity (as of 1700000000, window 24h)\n"
        "\n"
        "| Slot | First bid | First acceptance | Window bids | Window wins | Win share |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |\n"
        "| slot-001 | 3600.0s | 3600.0s | 1 | 1 | 50.0% |\n"
        "| slot-002 | n/a | n/a | 0 | 0 | 0.0% |\n"
        "\n"
        "Prepared by The Ormas team.\n"
    )
    assert report.render() == text


def test_render_empty_report():
    text = build([], []).render()
    assert text.endswith("| --- | ---: | ---: | ---: | ---: | ---: |\n\nPrepared by The Ormas team.\n")


def test_win_share_property_without_wins():
    row = SlotRampVelocity("slot-001", AS_OF, None, None, 0, 0, 0)
    assert row.win_share is None
    report = MinerRampVelocityReport(AS_OF, DAY, (row,))
    assert "| slot-001 | n/a | n/a | 0 | 0 | n/a |" in report.render()


@pytest.mark.parametrize(
    "slot_id",
    ["", "slot-", "slot-1a", "Slot-1", "miner-1", " slot-1", "slot-1\n", None, 7],
)
def test_rejects_non_neutral_slot_ids(slot_id):
    with pytest.raises(ValueError, match="slot_id"):
        SlotAdmission(slot_id, AS_OF)
    with pytest.raises(ValueError, match="slot_id"):
        BidEvent(slot_id, AS_OF, False)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_rejects_non_finite_timestamps(value):
    with pytest.raises(ValueError, match="admitted_at_s"):
        SlotAdmission("slot-1", value)
    with pytest.raises(ValueError, match="at_s"):
        BidEvent("slot-1", value, True)
    with pytest.raises(ValueError, match="as_of_s"):
        build_miner_ramp_velocity_report([], [], as_of_s=value)


@pytest.mark.parametrize("value", ["1", None, True])
def test_rejects_non_numeric_timestamps(value):
    with pytest.raises(TypeError, match="admitted_at_s"):
        SlotAdmission("slot-1", value)
    with pytest.raises(TypeError, match="at_s"):
        BidEvent("slot-1", value, True)
    with pytest.raises(TypeError, match="as_of_s"):
        build_miner_ramp_velocity_report([], [], as_of_s=value)


@pytest.mark.parametrize("value", [1, 0, None, "yes"])
def test_rejects_non_bool_accepted(value):
    with pytest.raises(TypeError, match="accepted"):
        BidEvent("slot-1", AS_OF, value)


@pytest.mark.parametrize("window_s", [0, -1.0, math.nan, math.inf, True, "86400", None])
def test_rejects_invalid_window(window_s):
    with pytest.raises(ValueError, match="window_s"):
        build([], [], window_s=window_s)


@pytest.mark.parametrize("bad", [None, "slot-1", b"slot-1", 5])
def test_rejects_non_iterable_inputs(bad):
    with pytest.raises(TypeError, match="admissions"):
        build(bad, [])
    with pytest.raises(TypeError, match="events"):
        build([], bad)


def test_rejects_wrong_item_types():
    with pytest.raises(TypeError, match="admission 1: expected SlotAdmission"):
        build([admit("slot-1", 0), ("slot-2", AS_OF)], [])
    with pytest.raises(TypeError, match="event 0: expected BidEvent"):
        build([], [{"slot_id": "slot-1", "at_s": AS_OF, "accepted": True}])


def test_rejects_duplicate_admission():
    with pytest.raises(ValueError, match="slot-1 is admitted more than once"):
        build([admit("slot-1", -HOUR), admit("slot-1", -2 * HOUR)], [])


def test_rejects_bid_before_admission():
    with pytest.raises(ValueError, match="event 0: slot slot-1 bid .* before its admission"):
        build([admit("slot-1", -HOUR)], [bid("slot-1", -2 * HOUR)])


def test_incumbent_bids_before_any_admission_are_allowed():
    report = build([admit("slot-1", -HOUR)], [bid("slot-9", -2 * HOUR, True)])
    assert report.slots[0].window_total_wins == 1
