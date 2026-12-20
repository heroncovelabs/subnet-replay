import dataclasses
import math
import random
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from subnet_replay.cold_start_miner_ramp_analyzer import (
    ACCEPTANCE,
    ACCEPTED,
    BID,
    DELIVERY,
    EVENT_KINDS,
    RAMP_PERCENTILES,
    REJECTED,
    REJECTION,
    MinerRamp,
    RampSummary,
    analyzeColdStartRamp,
)

T0 = 1_700_000_000
SECRET = "sk-" + "secret" * 4


@dataclasses.dataclass
class Record:
    """Plain object exposing the same fields as a mapping record."""

    miner: str
    timestamp: object
    kind: str | None = None
    accepted: object = None


def bid(miner, offset, **extra):
    return {"miner": miner, "kind": BID, "timestamp": T0 + offset, **extra}


def delivery(miner, offset, accepted, kind=DELIVERY):
    return {"miner": miner, "kind": kind, "timestamp": T0 + offset, "accepted": accepted}


def accepted(miner, offset, **extra):
    return {"miner": miner, "kind": ACCEPTANCE, "timestamp": T0 + offset, **extra}


def rejected(miner, offset, **extra):
    return {"miner": miner, "kind": REJECTION, "timestamp": T0 + offset, **extra}


def expected_rank(ordered, percentile):
    return ordered[math.ceil(percentile / 100 * len(ordered)) - 1]


# --- happy paths -----------------------------------------------------------


def test_single_miner_ramp_happy_path():
    summary = analyzeColdStartRamp(
        [
            bid("miner-a", 0),
            delivery("miner-a", 10, False),
            delivery("miner-a", 30, True),
        ]
    )
    assert isinstance(summary, RampSummary)
    assert summary.ramped_count == 1
    assert summary.unramped_count == 0
    assert summary.miner_count == 1
    [row] = summary.miners
    assert isinstance(row, MinerRamp)
    assert row.miner == "miner-a"
    assert row.first_bid_at == float(T0)
    assert row.first_accepted_at == float(T0 + 30)
    assert row.ramp_seconds == 30.0
    assert row.ramped is True
    assert (row.bid_count, row.accepted_count, row.rejected_count) == (1, 1, 1)
    assert row.accepted_before_bid is False


def test_ramp_measures_first_bid_to_first_accepted_delivery():
    records = [
        bid("m", 100),
        bid("m", 50),
        bid("m", 80),
        bid("m", 20),  # the true first bid
        delivery("m", 70, True),  # an early acceptance that is not the first
        delivery("m", 40, True),  # earliest accepted delivery, after the bid
        delivery("m", 10, False),
    ]
    [row] = analyzeColdStartRamp(records).miners
    assert row.first_bid_at == float(T0 + 20)
    assert row.first_accepted_at == float(T0 + 40)
    assert row.ramp_seconds == 20.0
    assert row.ramped is True
    assert row.accepted_before_bid is False
    assert (row.bid_count, row.accepted_count, row.rejected_count) == (4, 2, 1)
    assert "ramp_seconds" in {field.name for field in dataclasses.fields(MinerRamp)}


def test_ramp_is_zero_when_bid_and_acceptance_share_an_instant():
    [row] = analyzeColdStartRamp([bid("m", 5), delivery("m", 5, True)]).miners
    assert row.ramped is True
    assert row.ramp_seconds == 0.0
    assert row.accepted_before_bid is False


def test_miners_are_ordered_by_name_not_by_input_order():
    records = [
        bid("zeta", 0),
        accepted("zeta", 5),
        bid("alpha", 0),
        accepted("alpha", 9),
        bid("mid", 0),
        accepted("mid", 1),
    ]
    summary = analyzeColdStartRamp(records)
    assert [row.miner for row in summary.miners] == ["alpha", "mid", "zeta"]
    assert summary.ramp_seconds == (9.0, 1.0, 5.0)
    assert summary.ramped_count == 3
    assert list(summary.by_miner()) == ["alpha", "mid", "zeta"]
    assert summary.by_miner()["mid"].ramp_seconds == 1.0


def test_kind_aliases_and_case_insensitive_kinds():
    records = [
        {"miner": "m", "kind": " BID ", "timestamp": T0},
        {"miner": "m", "kind": "REJECTED", "timestamp": T0 + 1},
        {"miner": "m", "kind": "Accepted", "timestamp": T0 + 2},
        {"miner": "m", "kind": "Rejection", "timestamp": T0 + 3},
        {"miner": "m", "kind": "ACCEPTANCE", "timestamp": T0 + 4, "accepted": True},
        {"miner": "m", "kind": "rejected", "timestamp": T0 + 5, "accepted": False},
    ]
    [row] = analyzeColdStartRamp(records).miners
    assert row.first_accepted_at == float(T0 + 2)
    assert row.ramp_seconds == 2.0
    assert (row.bid_count, row.accepted_count, row.rejected_count) == (1, 2, 3)
    assert row.miner == "m"


def test_delivery_kind_is_the_default_and_acceptance_counts():
    records = [
        bid("m", 0),
        {"miner": "m", "timestamp": T0 + 10, "accepted": True},
        {"miner": "m", "kind": None, "timestamp": T0 + 20, "accepted": False, "delivery_id": "d-1"},
    ]
    [row] = analyzeColdStartRamp(records).miners
    assert row.first_accepted_at == float(T0 + 10)
    assert row.ramp_seconds == 10.0
    assert (row.bid_count, row.accepted_count, row.rejected_count) == (1, 1, 1)
    assert DELIVERY == "delivery"


def test_extra_fields_never_reach_the_result():
    records = [
        {"miner": "m", "kind": BID, "timestamp": T0, "hotkey": SECRET, "payload": SECRET},
        {"miner": "m", "timestamp": T0 + 5, "accepted": True, "hotkey": SECRET, "secret": SECRET},
    ]
    summary = analyzeColdStartRamp(records)
    assert SECRET not in repr(summary)
    assert SECRET not in repr(summary.miners)
    assert summary.miners[0].ramped is True


# --- summaries and percentiles --------------------------------------------


def test_percentiles_are_nearest_rank_over_ramped_miners_only():
    # Durations 1..10 seconds, plus an unramped miner that must not count.
    records = []
    for index in range(10):
        records.append(bid(f"m{index:02d}", 0))
        records.append(accepted(f"m{index:02d}", index + 1))
    records.append(bid("never-accepted", 0))
    records.append(accepted("never-bid", 500))
    summary = analyzeColdStartRamp(records)
    assert summary.ramp_seconds == tuple(float(i) for i in range(1, 11))
    assert summary.ramped_count == 10
    assert summary.unramped_count == 2
    assert summary.ramp_count == 10
    assert summary.percentiles == {50: 5.0, 90: 9.0, 95: 10.0, 99: 10.0}
    assert list(summary.percentiles) == list(RAMP_PERCENTILES)
    ordered = sorted(summary.ramp_seconds)
    for percentile in RAMP_PERCENTILES:
        assert summary.percentiles[percentile] == expected_rank(ordered, percentile)


def test_percentiles_always_are_observed_values():
    records = []
    for index, duration in enumerate([3, 1, 4, 1, 5, 9, 2, 6]):
        records.append(bid(f"m{index}", 0))
        records.append(accepted(f"m{index}", duration))
    summary = analyzeColdStartRamp(records)
    observed = set(summary.ramp_seconds)
    assert set(summary.percentiles.values()) <= observed
    # Sorted: [1, 1, 2, 3, 4, 5, 6, 9]; nearest-rank ranks 4, 8, 8, 8.
    assert summary.percentiles[50] == 3.0
    assert summary.percentiles[90] == 9.0
    assert summary.percentiles[95] == 9.0
    assert summary.percentiles[99] == 9.0


def test_single_ramped_miner_repeats_for_every_percentile():
    summary = analyzeColdStartRamp([bid("m", 0), accepted("m", 12.5)])
    assert summary.percentiles == {50: 12.5, 90: 12.5, 95: 12.5, 99: 12.5}


def test_no_ramped_miners_yield_none_percentiles():
    summary = analyzeColdStartRamp([bid("m", 0), rejected("m", 5), delivery("m", 9, False)])
    assert summary.ramped_count == 0
    assert summary.unramped_count == 1
    assert summary.ramp_seconds == ()
    assert summary.percentiles == {50: None, 90: None, 95: None, 99: None}


def test_empty_records_yield_empty_summary():
    summary = analyzeColdStartRamp([])
    assert summary.miners == ()
    assert summary.miner_count == 0
    assert summary.ramped_count == 0
    assert summary.unramped_count == 0
    assert summary.by_miner() == {}
    assert summary.percentiles == {percentile: None for percentile in RAMP_PERCENTILES}
    assert analyzeColdStartRamp(iter(())) == summary


# --- incomplete and anomalous ramps ---------------------------------------


def test_miner_with_only_bids_has_no_ramp():
    [row] = analyzeColdStartRamp(
        [bid("m", 0), bid("m", 3), delivery("m", 4, False)]
    ).miners
    assert row.first_bid_at == float(T0)
    assert row.first_accepted_at is None
    assert row.ramp_seconds is None
    assert row.ramped is False
    assert row.accepted_before_bid is False
    assert (row.bid_count, row.accepted_count, row.rejected_count) == (2, 0, 1)


def test_miner_with_only_acceptance_has_no_ramp():
    [row] = analyzeColdStartRamp([delivery("m", 7, True), accepted("m", 2)]).miners
    assert row.first_bid_at is None
    assert row.first_accepted_at == float(T0 + 2)
    assert row.ramp_seconds is None
    assert row.ramped is False
    assert row.accepted_before_bid is False
    assert (row.accepted_count, row.rejected_count) == (2, 0)


def test_miner_with_only_rejections_is_reported():
    summary = analyzeColdStartRamp([rejected("m", 1), delivery("m", 2, False)])
    [row] = summary.miners
    assert row.first_bid_at is None and row.first_accepted_at is None
    assert row.ramped is False
    assert row.rejected_count == 2
    assert summary.unramped_count == 1
    assert summary.percentiles[50] is None


def test_acceptance_strictly_before_bid_is_flagged_and_not_a_ramp():
    summary = analyzeColdStartRamp([accepted("m", 0), bid("m", 1), accepted("m", 5)])
    [row] = summary.miners
    assert row.first_accepted_at == float(T0)
    assert row.first_bid_at == float(T0 + 1)
    assert row.accepted_before_bid is True
    assert row.ramped is False
    assert row.ramp_seconds is None
    assert summary.ramped_count == 0
    assert summary.percentiles == {50: None, 90: None, 95: None, 99: None}


def test_accepted_before_bid_only_holds_for_the_earliest_acceptance():
    # An early acceptance precedes the bid, but the later first bid is accepted too.
    records = [accepted("m", 0), bid("m", 10), accepted("m", 15)]
    [row] = analyzeColdStartRamp(records).miners
    assert row.first_accepted_at == float(T0)
    assert row.accepted_before_bid is True
    assert row.ramped is False
    assert row.ramp_seconds is None


# --- determinism -----------------------------------------------------------


def test_results_are_independent_of_record_order():
    records = []
    for index, duration in enumerate([7, 70, 1, 30, 12, 95]):
        records.append(bid(f"m{index}", 1000 + index))
        records.append(rejected(f"m{index}", 1005 + index))
        records.append(delivery(f"m{index}", 1000 + index + duration, True))
    records += [bid("b-idle", 4), accepted("a-first", 9), accepted("a-first", 3)]
    baseline = analyzeColdStartRamp(records)
    rng = random.Random(20261220)
    for _ in range(25):
        shuffled = list(records)
        rng.shuffle(shuffled)
        assert analyzeColdStartRamp(shuffled) == baseline
    assert analyzeColdStartRamp(reversed(records)) == baseline


def test_summary_and_rows_are_frozen_and_hashable():
    summary = analyzeColdStartRamp([bid("m", 0), accepted("m", 5)])
    row = summary.miners[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.ramp_seconds = 1.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        summary.ramped_count = 0  # type: ignore[misc]
    assert hash(row) == hash(MinerRamp("m", float(T0), float(T0 + 5), 5.0, True, 1, 1))
    assert len({row, MinerRamp("m", float(T0), float(T0 + 5), 5.0, True, 1, 1)}) == 1
    assert hash(summary) == hash(analyzeColdStartRamp([accepted("m", 5), bid("m", 0)]))
    with pytest.raises(TypeError):
        summary.percentiles[50] = 0.0  # type: ignore[index]


def test_miner_ramp_and_summary_construct_directly():
    row = MinerRamp("m", None, None, None, False)
    assert row.bid_count == 0 and row.accepted_count == 0 and row.rejected_count == 0
    assert row.accepted_before_bid is False
    summary = RampSummary(miners=(row,), ramped_count=0, unramped_count=1, percentiles={50: None})
    assert summary.miner_count == 1
    assert summary.by_miner() == {"m": row}
    assert summary.ramp_seconds == () and summary.ramp_count == 0


def test_event_kind_constants_are_exported():
    assert EVENT_KINDS == (BID, DELIVERY, ACCEPTANCE, REJECTION, ACCEPTED, REJECTED)
    assert RAMP_PERCENTILES == (50, 90, 95, 99)


# --- timestamps ------------------------------------------------------------


def test_datetime_timestamps_are_normalized_to_utc_and_naive_is_utc():
    base = datetime(2023, 11, 14, 22, 13, 20, tzinfo=timezone.utc)
    shifted = base.astimezone(timezone(timedelta(hours=5)))
    records = [
        {"miner": "m", "kind": BID, "timestamp": base},
        {"miner": "m", "kind": ACCEPTANCE, "timestamp": shifted + timedelta(seconds=30)},
    ]
    [row] = analyzeColdStartRamp(records).miners
    assert row.first_bid_at == float(T0)
    assert row.first_accepted_at == float(T0 + 30)
    assert row.ramp_seconds == 30.0


def test_naive_datetime_is_taken_as_utc():
    naive = datetime(2023, 11, 14, 22, 13, 20)
    aware = datetime(2023, 11, 14, 23, 13, 20, tzinfo=timezone(timedelta(hours=1)))
    records = [
        {"miner": "m", "kind": BID, "timestamp": naive},
        {"miner": "m", "kind": ACCEPTANCE, "timestamp": aware},
    ]
    [row] = analyzeColdStartRamp(records).miners
    assert row.first_bid_at == float(T0)
    assert row.ramp_seconds == 0.0


def test_zero_timestamp_is_accepted():
    [row] = analyzeColdStartRamp([bid("m", -T0), accepted("m", -T0 + 4)]).miners
    assert row.first_bid_at == 0.0
    assert row.ramp_seconds == 4.0


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (1_700_000_000.1, 1_700_000_000.3, 0.2),
        (0.1, 0.3, 0.2),
        (1_000_000_000.05, 1_000_000_000.15, 0.1),
        (100, 100.25, 0.25),
        (Decimal("1.5"), Decimal("2.75"), 1.25),
        (1, 1_000_000_003, 1_000_000_002.0),
    ],
)
def test_ramp_duration_is_computed_from_exact_timestamps(start, end, expected):
    [row] = analyzeColdStartRamp(
        [
            {"miner": "m", "kind": BID, "timestamp": start},
            {"miner": "m", "kind": ACCEPTANCE, "timestamp": end},
        ]
    ).miners
    assert row.ramp_seconds == expected


def test_decimal_timestamps_are_accepted():
    records = [
        {"miner": "m", "kind": BID, "timestamp": Decimal("1700000000.5")},
        {"miner": "m", "kind": ACCEPTANCE, "timestamp": Decimal("1700000010.75")},
    ]
    [row] = analyzeColdStartRamp(records).miners
    assert row.first_bid_at == 1_700_000_000.5
    assert row.ramp_seconds == 10.25


def test_boundary_timestamps_compare_across_numeric_types():
    records = [
        {"miner": "m", "kind": BID, "timestamp": T0},
        {"miner": "m", "kind": ACCEPTANCE, "timestamp": Decimal(T0) + Decimal("0.5")},
        {"miner": "m", "kind": ACCEPTANCE, "timestamp": T0 + 0.25},
    ]
    [row] = analyzeColdStartRamp(records).miners
    assert row.first_accepted_at == T0 + 0.25
    assert row.ramp_seconds == 0.25


def test_summary_equals_for_same_ramps_regardless_of_miner_names():
    first = analyzeColdStartRamp([bid("a", 0), accepted("a", 3)])
    second = analyzeColdStartRamp([bid("b", 0), accepted("b", 3)])
    assert first.percentiles == second.percentiles
    assert first.miners != second.miners


# --- record objects --------------------------------------------------------


def test_object_records_are_supported():
    records = [
        Record("m", T0, kind=BID),
        Record("m", T0 + 8, kind=DELIVERY, accepted=True),
    ]
    summary = analyzeColdStartRamp(iter(records))
    [row] = summary.miners
    assert row.ramp_seconds == 8.0
    assert row.ramped is True


def test_object_record_without_kind_defaults_to_delivery():
    records = [Record("m", T0 + 1, accepted=True)]
    [row] = analyzeColdStartRamp(records).miners
    assert row.accepted_count == 1 and row.ramped is False


def test_mapping_takes_precedence_over_object_attributes():
    class Both(dict):
        kind = BID

        @property
        def miner(self):
            return "attr-miner"

        @property
        def timestamp(self):
            return T0

    record = Both(miner="key-miner", kind=ACCEPTANCE, timestamp=T0 + 2)
    [row] = analyzeColdStartRamp([record]).miners
    assert row.miner == "key-miner"
    assert row.first_accepted_at == float(T0 + 2)


# --- malformed input -------------------------------------------------------


@pytest.mark.parametrize("records", [None, "records", b"records", {"miner": "m"}, 5])
def test_non_iterable_records_raise_type_error(records):
    with pytest.raises(TypeError):
        analyzeColdStartRamp(records)


@pytest.mark.parametrize("record", [None, 5, 1.5, True, "m", b"m", Decimal(1), object()])
def test_invalid_record_types_raise_type_error(record):
    with pytest.raises(TypeError):
        analyzeColdStartRamp([record])


@pytest.mark.parametrize("miner", ["", "   ", None, 7, b"miner", ["m"]])
def test_invalid_miner_raises_value_error(miner):
    with pytest.raises(ValueError):
        analyzeColdStartRamp([{"miner": miner, "kind": BID, "timestamp": T0}])


@pytest.mark.parametrize("field_name", ["miner", "timestamp"])
def test_missing_required_field_raises_value_error(field_name):
    record = {"miner": "m", "kind": BID, "timestamp": T0}
    del record[field_name]
    with pytest.raises(ValueError):
        analyzeColdStartRamp([record])


@pytest.mark.parametrize("kind", ["quote", "accept", "deliver", "", "   ", 1, 1.0, True, b"bid"])
def test_unknown_kind_raises_value_error(kind):
    with pytest.raises(ValueError):
        analyzeColdStartRamp([{"miner": "m", "kind": kind, "timestamp": T0, "accepted": True}])


@pytest.mark.parametrize("kind", [BID, DELIVERY, ACCEPTANCE, REJECTION])
@pytest.mark.parametrize(
    "timestamp", [-1, -0.001, math.nan, math.inf, -math.inf, True, False, "1", None, object()]
)
def test_invalid_timestamps_raise_value_error(kind, timestamp):
    record = {"miner": "m", "kind": kind, "timestamp": timestamp}
    if kind != BID:
        record["accepted"] = kind != REJECTION
    with pytest.raises(ValueError):
        analyzeColdStartRamp([record])


@pytest.mark.parametrize(
    "timestamp", [Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("-1"), Decimal("-0.5")]
)
def test_invalid_decimal_timestamps_raise_value_error(timestamp):
    with pytest.raises(ValueError):
        analyzeColdStartRamp([{"miner": "m", "kind": BID, "timestamp": timestamp}])


def test_delivery_requires_a_boolean_verdict():
    with pytest.raises(ValueError):
        analyzeColdStartRamp([{"miner": "m", "kind": DELIVERY, "timestamp": T0}])
    with pytest.raises(ValueError):
        analyzeColdStartRamp([{"miner": "m", "timestamp": T0}])
    with pytest.raises(ValueError):
        analyzeColdStartRamp([{"miner": "m", "kind": DELIVERY, "timestamp": T0, "accepted": None}])


@pytest.mark.parametrize("verdict", [1, 0, "true", "yes", [], {}])
def test_delivery_rejects_non_boolean_verdict(verdict):
    with pytest.raises(ValueError):
        analyzeColdStartRamp([{"miner": "m", "kind": DELIVERY, "timestamp": T0, "accepted": verdict}])


@pytest.mark.parametrize("kind", [ACCEPTANCE, REJECTION])
@pytest.mark.parametrize("verdict", [1, 0, "true", "false", []])
def test_acceptance_and_rejection_reject_non_boolean_verdict(kind, verdict):
    with pytest.raises(ValueError):
        analyzeColdStartRamp([{"miner": "m", "kind": kind, "timestamp": T0, "accepted": verdict}])


def test_acceptance_and_rejection_verdict_must_agree_when_given():
    with pytest.raises(ValueError):
        analyzeColdStartRamp([{"miner": "m", "kind": ACCEPTANCE, "timestamp": T0, "accepted": False}])
    with pytest.raises(ValueError):
        analyzeColdStartRamp([{"miner": "m", "kind": REJECTION, "timestamp": T0, "accepted": True}])


def test_bid_ignores_the_accepted_field():
    [row] = analyzeColdStartRamp(
        [
            {"miner": "m", "kind": BID, "timestamp": T0, "accepted": "anything"},
            rejected("m", 3),
        ]
    ).miners
    assert row.bid_count == 1 and row.ramped is False


@pytest.mark.parametrize("kind", [ACCEPTANCE, REJECTION])
def test_acceptance_rejection_verdict_is_optional(kind):
    [row] = analyzeColdStartRamp([{"miner": "m", "kind": kind, "timestamp": T0}]).miners
    assert (row.accepted_count, row.rejected_count) == ((1, 0) if kind == ACCEPTANCE else (0, 1))


def test_error_messages_do_not_echo_extra_fields():
    with pytest.raises(ValueError) as excinfo:
        analyzeColdStartRamp([{"miner": "m", "timestamp": SECRET, "hotkey": SECRET}])
    assert SECRET not in str(excinfo.value)


def test_other_miners_do_not_affect_a_miners_ramp():
    without = analyzeColdStartRamp([bid("m", 0), rejected("m", 4), accepted("m", 9)])
    with_busy_peer = analyzeColdStartRamp(
        [
            bid("m", 0),
            rejected("m", 4),
            accepted("m", 9),
            bid("peer", 0),
            accepted("peer", 2),
            accepted("peer", 100),
            rejected("peer", 101),
        ]
    )
    assert without.by_miner()["m"] == with_busy_peer.by_miner()["m"]
    assert with_busy_peer.percentiles[50] == expected_rank([2.0, 9.0], 50)
