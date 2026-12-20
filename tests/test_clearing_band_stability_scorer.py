import dataclasses
import decimal
from decimal import Decimal

import pytest

from subnet_replay.clearing_band_stability_scorer import (
    ClearingBandStabilityScore,
    scoreClearingBandStability,
)

TOLERANCE = Decimal("1e-20")


def band(band_id, epoch, low, high):
    return {"band_id": band_id, "epoch": epoch, "low": low, "high": high}


class BandRecord:
    """Object-form record, mirroring TraceRecord-style inputs."""

    def __init__(self, band_id, epoch, low, high):
        self.band_id = band_id
        self.epoch = epoch
        self.low = low
        self.high = high


def assert_close(actual, expected):
    assert abs(actual - Decimal(expected)) < TOLERANCE


def test_empty_input_returns_empty_tuple():
    assert scoreClearingBandStability([]) == ()


def test_unchanging_band_scores_exactly_one():
    (score,) = scoreClearingBandStability(
        [band("sn1", epoch, 10, 12) for epoch in range(4)]
    )
    assert score == ClearingBandStabilityScore(
        band_id="sn1",
        epoch_count=4,
        first_epoch=0,
        last_epoch=3,
        midpoint_spread=Decimal(0),
        width_spread=Decimal(0),
        flip_count=0,
        stability_score=Decimal(1),
    )


def test_single_epoch_band_is_fully_stable():
    (score,) = scoreClearingBandStability([band("sn1", 7, 3, 9)])
    assert score.epoch_count == 1
    assert score.first_epoch == score.last_epoch == 7
    assert score.flip_count == 0
    assert score.stability_score == 1


def test_two_epoch_drift_uses_spread_ratio_only():
    (score,) = scoreClearingBandStability([band("sn1", 0, 9, 11), band("sn1", 1, 29, 31)])
    assert score.midpoint_spread == 20
    assert score.flip_count == 0
    # spread 20 over mean midpoint 20 -> ratio 1 -> 1 / (1 + 1)
    assert score.stability_score == Decimal("0.5")


def test_mixed_moves_count_spread_width_and_flips():
    (score,) = scoreClearingBandStability(
        [
            band("sn1", 0, 10, 12),
            band("sn1", 1, 11, 13),
            band("sn1", 2, 10, 12),
            band("sn1", 3, 9, 13),
        ]
    )
    assert score.midpoint_spread == 1
    assert score.width_spread == 2
    assert score.flip_count == 1
    # spread_ratio = 1 / 11.25, flip_ratio = 1 / 2
    assert_close(score.stability_score, Decimal(11.25) / Decimal(17.875))


def test_oscillating_band_counts_every_reversal():
    (score,) = scoreClearingBandStability(
        [band("sn1", epoch, mid - 1, mid + 1) for epoch, mid in enumerate([10, 20, 10, 20])]
    )
    assert score.flip_count == 2
    # spread_ratio = 10 / 15, flip_ratio = 2 / 2
    assert_close(score.stability_score, "0.375")


def test_flat_steps_do_not_break_or_create_flips():
    mids = [10, 12, 12, 12, 8, 8, 9]
    (score,) = scoreClearingBandStability(
        [band("sn1", epoch, mid, mid) for epoch, mid in enumerate(mids)]
    )
    # up, flat, flat, down, flat, up -> two reversals
    assert score.flip_count == 2


def test_monotonic_trend_has_no_flips_but_lower_score_than_flat():
    trend = scoreClearingBandStability(
        [band("sn1", epoch, 10 + epoch, 12 + epoch) for epoch in range(5)]
    )[0]
    assert trend.flip_count == 0
    assert trend.midpoint_spread == 4
    assert 0 < trend.stability_score < 1


def test_epochs_are_ordered_before_counting_flips():
    records = [
        band("sn1", 2, 10, 10),
        band("sn1", 0, 10, 10),
        band("sn1", 1, 20, 20),
        band("sn1", 3, 20, 20),
    ]
    (score,) = scoreClearingBandStability(records)
    assert (score.first_epoch, score.last_epoch) == (0, 3)
    assert score.flip_count == 2


def test_result_is_independent_of_input_order():
    records = [
        band("b", 0, 1, 3),
        band("a", 1, 5, 6),
        band("b", 1, 2, 3),
        band("a", 0, 4, 6),
        band("b", 2, 1, 2),
    ]
    forward = scoreClearingBandStability(records)
    backward = scoreClearingBandStability(list(reversed(records)))
    assert forward == backward
    assert [score.band_id for score in forward] == ["a", "b"]


def test_gapped_epochs_are_treated_as_consecutive_observations():
    (score,) = scoreClearingBandStability([band("sn1", 0, 9, 11), band("sn1", 10, 29, 31)])
    assert score.epoch_count == 2
    assert (score.first_epoch, score.last_epoch) == (0, 10)
    assert score.stability_score == Decimal("0.5")


def test_accepts_objects_generators_and_ignores_extra_fields():
    records = (BandRecord("sn1", epoch, 10, 12) for epoch in range(3))
    (score,) = scoreClearingBandStability(records)
    assert score.epoch_count == 3

    extra = dict(band("sn1", 0, 1, 2), requester="hunter2")
    (score,) = scoreClearingBandStability([extra])
    assert "hunter2" not in repr(score)


def test_floats_are_converted_exactly():
    (score,) = scoreClearingBandStability([band("sn1", 0, 0.1, 0.2), band("sn1", 1, 0.1, 0.3)])
    assert score.width_spread == Decimal("0.1")
    assert score.midpoint_spread == Decimal("0.05")


def test_zero_prices_are_stable():
    (score,) = scoreClearingBandStability([band("sn1", 0, 0, 0), band("sn1", 1, -0.0, 0)])
    assert score.midpoint_spread == 0
    assert score.stability_score == 1


def test_results_ignore_global_decimal_context():
    records = [band("sn1", epoch, mid, mid) for epoch, mid in enumerate([3, 7, 3, 11])]
    expected = scoreClearingBandStability(records)
    with decimal.localcontext() as context:
        context.prec = 2
        context.rounding = decimal.ROUND_DOWN
        assert scoreClearingBandStability(records) == expected


def test_scores_are_frozen():
    (score,) = scoreClearingBandStability([band("sn1", 0, 1, 2)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        score.flip_count = 5


@pytest.mark.parametrize("bands", [None, "bands", b"bands", {"band_id": "sn1"}, 42])
def test_rejects_non_iterable_input(bands):
    with pytest.raises(TypeError):
        scoreClearingBandStability(bands)


@pytest.mark.parametrize("record", [None, "sn1", 3, 1.5, Decimal(1)])
def test_rejects_non_record_items(record):
    with pytest.raises(TypeError, match="record 0"):
        scoreClearingBandStability([record])


@pytest.mark.parametrize("missing", ["band_id", "epoch", "low", "high"])
def test_rejects_missing_fields(missing):
    record = band("sn1", 0, 1, 2)
    del record[missing]
    with pytest.raises(ValueError, match=missing):
        scoreClearingBandStability([record])


@pytest.mark.parametrize(
    "record, error",
    [
        (band(7, 0, 1, 2), TypeError),
        (band("  ", 0, 1, 2), ValueError),
        (band("sn1", 1.0, 1, 2), TypeError),
        (band("sn1", True, 1, 2), TypeError),
        (band("sn1", -1, 1, 2), ValueError),
        (band("sn1", 0, "1", 2), TypeError),
        (band("sn1", 0, False, 2), TypeError),
        (band("sn1", 0, 1, float("inf")), ValueError),
        (band("sn1", 0, float("nan"), 2), ValueError),
        (band("sn1", 0, Decimal("NaN"), 2), ValueError),
        (band("sn1", 0, -1, 2), ValueError),
        (band("sn1", 0, 3, 2), ValueError),
    ],
)
def test_rejects_invalid_fields(record, error):
    with pytest.raises(error, match="record 0"):
        scoreClearingBandStability([record])


def test_rejects_duplicate_epoch_within_band():
    with pytest.raises(ValueError, match="duplicate epoch 0"):
        scoreClearingBandStability([band("sn1", 0, 1, 2), band("sn1", 0, 1, 2)])


def test_same_epoch_in_different_bands_is_allowed():
    scores = scoreClearingBandStability([band("sn1", 0, 1, 2), band("sn2", 0, 1, 2)])
    assert [score.band_id for score in scores] == ["sn1", "sn2"]
