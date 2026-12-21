import dataclasses
import decimal
from decimal import Decimal

import pytest

from subnet_replay.clearing_band_volatility_index import (
    DEFAULT_HIGH_VOLATILITY_THRESHOLD,
    DIVISION_PRECISION,
    INDEX_PRECISION,
    ROUNDING,
    BandVolatilityRow,
    computeBandVolatilityIndex,
    compute_band_volatility_index,
    renderVolatilityIndexMarkdown,
)


def obs(band_id, epoch, low, high):
    return {"band_id": band_id, "epoch": epoch, "low": low, "high": high}


class Observation:
    """Object-form observation, mirroring mapping inputs."""

    def __init__(self, band_id, epoch, low, high):
        self.band_id = band_id
        self.epoch = epoch
        self.low = low
        self.high = high


def band(rows, band_id):
    [row] = [r for r in rows if r.band_id == band_id]
    return row


# --- happy path and hand-computed measures ---------------------------------


def test_empty_input_yields_empty_list():
    assert computeBandVolatilityIndex([]) == []


def test_flat_band_has_zero_iqr_and_zero_volatility():
    rows = computeBandVolatilityIndex(
        [obs("sn1", epoch, 10, 14) for epoch in range(4)]
    )
    assert rows == [
        BandVolatilityRow(
            band_id="sn1",
            observation_count=4,
            iqr=Decimal(0),
            volatility=Decimal(0),
            relative_volatility=Decimal(0),
            volatility_index=None,
            high_volatility=False,
        )
    ]


def test_single_observation_band_has_zero_iqr_and_no_volatility():
    [row] = computeBandVolatilityIndex([obs("sn1", 7, 3, 9)])
    assert row.observation_count == 1
    assert row.iqr == 0
    assert row.volatility is None
    assert row.relative_volatility is None
    assert row.volatility_index is None
    assert row.high_volatility is False


def test_midpoint_series_hand_computed_iqr_and_volatility():
    # Midpoints 1, 2, 3, 4, 5 -> p25 = 2, p75 = 4, iqr = 2;
    # mean absolute step = (1 + 1 + 1 + 1) / 4 = 1.
    rows = computeBandVolatilityIndex(
        [obs("sn1", i, mid - 1, mid + 1) for i, mid in enumerate([1, 2, 3, 4, 5])]
    )
    [row] = rows
    assert row.observation_count == 5
    assert row.iqr == Decimal(2)
    assert row.volatility == Decimal(1)
    # mean midpoint is 3 -> relative volatility 1 / 3
    assert row.relative_volatility == Decimal(1) / Decimal(3)
    assert row.volatility_index == Decimal("1.000000")


def test_linear_interpolation_quartiles_and_volatility():
    # Midpoints 1, 2, 3, 10 -> position 0.75 gives 1.75, 2.25 gives 4.75.
    rows = computeBandVolatilityIndex(
        [obs("sn1", i, mid, mid) for i, mid in enumerate([1, 2, 3, 10])]
    )
    [row] = rows
    assert row.iqr == Decimal("3")
    assert row.volatility == Decimal(3)  # (1 + 1 + 7) / 3
    assert row.relative_volatility == Decimal(3) / Decimal(4)
    assert row.high_volatility is True


def test_two_observation_band_uses_both_midpoints():
    rows = computeBandVolatilityIndex(
        [obs("sn1", 0, 9, 11), obs("sn1", 1, 29, 31)]
    )
    [row] = rows
    # Midpoints 10 and 30: p25 (position 0.25) = 15, p75 (0.75) = 25,
    # so iqr = 10; the single step is 20.
    assert row.iqr == Decimal(10)
    assert row.volatility == Decimal(20)
    assert row.relative_volatility == Decimal(1)  # 20 / mean midpoint 20
    assert row.high_volatility is True


# --- per-band and cohort aggregates ----------------------------------------


def test_rows_are_sorted_by_ascending_band_id():
    rows = computeBandVolatilityIndex(
        [obs("zeta", 0, 1, 2), obs("alpha", 0, 1, 2), obs("mid", 0, 1, 2)]
    )
    assert [r.band_id for r in rows] == ["alpha", "mid", "zeta"]


def test_results_are_independent_of_input_order():
    records = [
        obs("b", 2, 1, 2),
        obs("a", 0, 4, 6),
        obs("b", 0, 1, 3),
        obs("a", 1, 5, 6),
        obs("b", 1, 2, 3),
    ]
    forward = computeBandVolatilityIndex(records)
    backward = computeBandVolatilityIndex(list(reversed(records)))
    assert forward == backward
    assert [r.band_id for r in forward] == ["a", "b"]


def test_gapped_epochs_are_consecutive_observations():
    rows = computeBandVolatilityIndex(
        [obs("sn1", 0, 9, 11), obs("sn1", 10, 29, 31)]
    )
    [row] = rows
    assert row.observation_count == 2
    assert row.volatility == Decimal(20)


def test_volatility_index_is_share_of_the_peak_band():
    records = (
        [obs("calm", epoch, 10, 10) for epoch in range(3)]
        + [obs("wild", epoch, 10 + 10 * epoch, 10 + 10 * epoch) for epoch in range(3)]
        + [obs("half", epoch, 10 + 5 * epoch, 10 + 5 * epoch) for epoch in range(3)]
    )
    rows = {r.band_id: r for r in computeBandVolatilityIndex(records)}
    assert rows["calm"].volatility == 0
    assert rows["calm"].volatility_index == Decimal("0.000000")
    assert rows["half"].volatility == 5
    assert rows["half"].volatility_index == Decimal("0.500000")
    assert rows["wild"].volatility == 10
    assert rows["wild"].volatility_index == Decimal("1.000000")
    # the most volatile band always scores exactly one
    assert max(r.volatility_index for r in rows.values()) == Decimal("1.000000")


def test_volatility_index_is_none_when_every_band_is_flat():
    rows = computeBandVolatilityIndex(
        [obs("a", 0, 1, 1), obs("a", 1, 1, 1), obs("b", 0, 2, 2), obs("b", 1, 2, 2)]
    )
    assert [r.volatility for r in rows] == [0, 0]
    assert [r.volatility_index for r in rows] == [None, None]


def test_relative_volatility_is_none_for_a_zero_mean_midpoint():
    rows = computeBandVolatilityIndex(
        [obs("sn1", 0, 0, 0), obs("sn1", 1, 0, 0)]
    )
    [row] = rows
    assert row.volatility == 0
    assert row.relative_volatility is None
    assert row.volatility_index is None


def test_volatility_index_is_rounded_to_index_precision():
    records = (
        [obs("a", 0, 0, 0), obs("a", 1, 0, 6)]
        + [obs("b", 0, 0, 0), obs("b", 1, 0, 20)]
    )
    rows = {r.band_id: r for r in computeBandVolatilityIndex(records)}
    # a volatility 3, b volatility 10 -> 0.3 exactly
    assert rows["a"].volatility_index == Decimal("0.300000")
    assert rows["a"].volatility_index.as_tuple().exponent == -INDEX_PRECISION
    assert rows["b"].volatility_index == Decimal("1.000000")


def test_volatility_index_rounds_half_up():
    records = (
        [obs("a", 0, 0, 0), obs("a", 1, 0, 2)]  # volatility 1
        + [obs("b", 0, 0, 0), obs("b", 1, 0, 2_000_001)]  # volatility 1000000.5
    )
    rows = {r.band_id: r for r in computeBandVolatilityIndex(records)}
    assert ROUNDING == decimal.ROUND_HALF_UP
    # 1 / 1000000.5 = 0.0000009999995..., which rounds up to 0.000001
    # at six decimal places.
    assert rows["a"].volatility_index == Decimal("0.000001")
    assert rows["b"].volatility_index == Decimal("1.000000")


# --- threshold flagging ----------------------------------------------------


def test_default_threshold_flags_strictly_above_the_constant():
    assert DEFAULT_HIGH_VOLATILITY_THRESHOLD == Decimal(1)
    rows = computeBandVolatilityIndex(
        [
            obs("at", 0, 0, 0),
            obs("at", 1, 0, 2),  # volatility 1, equal to the default threshold
            obs("above", 0, 0, 0),
            obs("above", 1, 0, 4),  # volatility 2
        ]
    )
    assert band(rows, "at").high_volatility is False
    assert band(rows, "above").high_volatility is True


def test_threshold_boundary_is_strictly_greater():
    records = [obs("sn1", 0, 0, 0), obs("sn1", 1, 0, 4)]  # volatility 2
    at_boundary = computeBandVolatilityIndex(records, high_volatility_threshold=2)
    below_boundary = computeBandVolatilityIndex(records, high_volatility_threshold=Decimal("1.999"))
    assert at_boundary[0].high_volatility is False
    assert below_boundary[0].high_volatility is True


def test_zero_threshold_flags_every_positive_volatility():
    rows = computeBandVolatilityIndex(
        [
            obs("a", 0, 0, 0),
            obs("a", 1, 0, 2),  # volatility 1
            obs("b", 0, 5, 5),
            obs("b", 1, 5, 5),  # volatility 0
        ],
        high_volatility_threshold=0,
    )
    assert band(rows, "a").high_volatility is True
    assert band(rows, "b").high_volatility is False


def test_band_without_volatility_is_never_flagged():
    [row] = computeBandVolatilityIndex(
        [obs("sn1", 0, 10, 20)], high_volatility_threshold=0
    )
    assert row.volatility is None
    assert row.high_volatility is False


def test_threshold_accepts_float_and_negative_zero():
    records = [obs("sn1", 0, 0, 0), obs("sn1", 1, 0, 2)]  # volatility 1
    rows = computeBandVolatilityIndex(records, high_volatility_threshold=0.5)
    assert rows[0].high_volatility is True
    rows = computeBandVolatilityIndex(records, high_volatility_threshold=-0.0)
    assert rows[0].high_volatility is True


# --- exact arithmetic, context independence, immutability ------------------


def test_floats_are_converted_exactly():
    rows = computeBandVolatilityIndex(
        [obs("sn1", 0, 0.1, 0.2), obs("sn1", 1, 0.1, 0.3)]
    )
    [row] = rows
    # Midpoints 0.15 and 0.2: p25 (position 0.25) = 0.1625 and p75
    # (position 0.75) = 0.1875, so iqr = 0.025 and the step is 0.05.
    assert row.iqr == Decimal("0.025")
    assert row.volatility == Decimal("0.05")


def test_signed_zero_edges_are_normalized():
    rows = computeBandVolatilityIndex(
        [obs("sn1", 0, -0.0, 0), obs("sn1", 1, -0.0, -0.0)]
    )
    [row] = rows
    assert row.volatility == 0
    assert row.iqr == 0
    assert str(row.volatility) == "0"


def test_results_ignore_global_decimal_context():
    records = [
        obs("sn1", 0, Decimal("1.000000001"), Decimal("2.000000003")),
        obs("sn1", 1, Decimal("1.500000002"), Decimal("2.500000004")),
        obs("sn1", 2, Decimal("0.500000000"), Decimal("1.000000000")),
    ]
    expected = computeBandVolatilityIndex(records)
    with decimal.localcontext() as context:
        context.prec = 3
        context.rounding = decimal.ROUND_DOWN
        assert computeBandVolatilityIndex(records) == expected


def test_division_precision_is_at_least_twenty_eight():
    assert DIVISION_PRECISION >= 28
    rows = computeBandVolatilityIndex(
        [obs("a", 0, 0, 0), obs("a", 1, 0, 0), obs("b", 0, 0, 0), obs("b", 1, 0, 2)]
    )
    # Band "a" is flat at a zero midpoint -> no relative ratio.
    # Band "b" moves by 1 between midpoints 0 and 1 (mean 0.5) -> ratio 2.
    assert band(rows, "a").relative_volatility is None
    assert band(rows, "b").relative_volatility == Decimal(2)


def test_rows_are_frozen():
    [row] = computeBandVolatilityIndex([obs("sn1", 0, 1, 3)])
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.iqr = Decimal(5)
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.band_id = "other"


def test_accepts_objects_generators_and_ignores_extra_fields():
    records = (Observation("sn1", epoch, 10, 12) for epoch in range(3))
    rows = computeBandVolatilityIndex(records)
    assert rows[0].observation_count == 3

    extra = dict(obs("sn1", 0, 1, 2), requester="hidden-value", notes="private")
    [row] = computeBandVolatilityIndex([extra])
    text = repr(row) + renderVolatilityIndexMarkdown([row])
    assert "hidden-value" not in text
    assert "private" not in text


def test_band_id_is_stripped():
    rows = computeBandVolatilityIndex([obs("  sn1  ", 0, 1, 2)])
    assert rows[0].band_id == "sn1"


def test_same_epoch_in_different_bands_is_allowed():
    rows = computeBandVolatilityIndex([obs("sn1", 0, 1, 2), obs("sn2", 0, 1, 2)])
    assert [r.band_id for r in rows] == ["sn1", "sn2"]


def test_snake_case_alias_points_at_the_same_function():
    assert compute_band_volatility_index is computeBandVolatilityIndex


# --- Markdown rendering ----------------------------------------------------


def test_render_markdown_has_header_and_rows_in_order():
    records = [
        obs("b", 0, 0, 0),
        obs("b", 1, 0, 4),
        obs("a", 0, 10, 12),
    ]
    rows = computeBandVolatilityIndex(records)
    text = renderVolatilityIndexMarkdown(rows)
    lines = text.splitlines()
    assert lines[0].startswith("| band_id |")
    assert lines[1] == "| --- | --- | --- | --- | --- | --- | --- |"
    assert lines[2] == "| a | 1 | 0 | - | - | - | false |"
    assert lines[3] == "| b | 2 | 1.00 | 2 | 2 | 1.000000 | true |"
    assert len(lines) == 4


def test_render_markdown_is_deterministic_and_handles_empty_rows():
    assert renderVolatilityIndexMarkdown([]).splitlines()[1].startswith("| --- |")
    records = [obs("sn1", 0, 1, 2), obs("sn1", 1, 2, 3)]
    rows = computeBandVolatilityIndex(records)
    assert renderVolatilityIndexMarkdown(rows) == renderVolatilityIndexMarkdown(rows)


def test_render_markdown_renders_booleans_and_none_markers():
    rows = computeBandVolatilityIndex(
        [
            obs("a", 0, 0, 0),
            obs("a", 1, 0, 10),  # volatility 5 > default threshold
            obs("b", 0, 1, 2),  # lone observation -> missing volatility
        ]
    )
    lines = renderVolatilityIndexMarkdown(rows).splitlines()
    assert lines[2] == "| a | 2 | 2.50 | 5 | 2 | 1.000000 | true |"
    assert lines[3] == "| b | 1 | 0 | - | - | - | false |"


def test_render_markdown_rejects_non_rows():
    with pytest.raises(TypeError, match="BandVolatilityRow"):
        renderVolatilityIndexMarkdown([{"band_id": "sn1"}])


def test_render_markdown_shows_dash_for_missing_volatility():
    rows = computeBandVolatilityIndex([obs("sn1", 0, 1, 2)])
    text = renderVolatilityIndexMarkdown(rows)
    cells = [cell.strip() for cell in text.splitlines()[2].strip("|").split("|")]
    assert cells[:2] == ["sn1", "1"]
    assert cells[3:] == ["-", "-", "-", "false"]
    assert Decimal(cells[2]) == 0  # iqr of a lone observation is zero


# --- invalid input: container and record shape -----------------------------


@pytest.mark.parametrize(
    "observations", [None, "observations", b"observations", {"band_id": "sn1"}, 42]
)
def test_rejects_non_iterable_input(observations):
    with pytest.raises(TypeError):
        computeBandVolatilityIndex(observations)


@pytest.mark.parametrize("record", [None, "sn1", 3, 1.5, Decimal(1), True])
def test_rejects_non_record_items(record):
    with pytest.raises(TypeError, match="record 0"):
        computeBandVolatilityIndex([record])


@pytest.mark.parametrize("missing", ["band_id", "epoch", "low", "high"])
def test_rejects_missing_fields(missing):
    record = obs("sn1", 0, 1, 2)
    del record[missing]
    with pytest.raises(ValueError, match=missing):
        computeBandVolatilityIndex([record])


@pytest.mark.parametrize(
    "record, error",
    [
        (obs(7, 0, 1, 2), TypeError),
        (obs("  ", 0, 1, 2), ValueError),
        (obs("sn1", 1.0, 1, 2), TypeError),
        (obs("sn1", True, 1, 2), TypeError),
        (obs("sn1", -1, 1, 2), ValueError),
        (obs("sn1", 0, "1", 2), TypeError),
        (obs("sn1", 0, False, 2), TypeError),
        (obs("sn1", 0, 1, float("inf")), ValueError),
        (obs("sn1", 0, float("nan"), 2), ValueError),
        (obs("sn1", 0, Decimal("NaN"), 2), ValueError),
        (obs("sn1", 0, -1, 2), ValueError),
        (obs("sn1", 0, 3, 2), ValueError),
    ],
)
def test_rejects_invalid_fields(record, error):
    with pytest.raises(error, match="record 0"):
        computeBandVolatilityIndex([record])


def test_rejects_duplicate_epoch_within_band():
    with pytest.raises(ValueError, match="duplicate epoch 0"):
        computeBandVolatilityIndex([obs("sn1", 0, 1, 2), obs("sn1", 0, 1, 2)])


def test_rejects_duplicate_epoch_only_for_the_same_band():
    with pytest.raises(ValueError, match="duplicate epoch 1"):
        computeBandVolatilityIndex(
            [obs("sn1", 1, 1, 2), obs("sn1", 1, 1, 2), obs("sn2", 0, 1, 2)]
        )


def test_reports_first_offending_record_index():
    with pytest.raises(ValueError, match="record 1"):
        computeBandVolatilityIndex([obs("sn1", 0, 1, 2), obs("sn1", 0, 1, 2)])


# --- invalid input: threshold ----------------------------------------------


@pytest.mark.parametrize(
    "threshold",
    [-1, -0.5, float("nan"), float("inf"), Decimal("NaN"), Decimal("-Infinity")],
)
def test_rejects_negative_or_non_finite_threshold(threshold):
    with pytest.raises(ValueError, match="high_volatility_threshold"):
        computeBandVolatilityIndex([obs("sn1", 0, 1, 2)], high_volatility_threshold=threshold)


@pytest.mark.parametrize("threshold", ["1", None, True, [1]])
def test_rejects_non_numeric_threshold(threshold):
    with pytest.raises(TypeError, match="high_volatility_threshold"):
        computeBandVolatilityIndex([obs("sn1", 0, 1, 2)], high_volatility_threshold=threshold)


def test_threshold_is_validated_before_observations_are_consumed():
    def boom():
        raise AssertionError("observations should not be consumed")
        yield obs("sn1", 0, 1, 2)

    with pytest.raises(ValueError, match="high_volatility_threshold"):
        computeBandVolatilityIndex(boom(), high_volatility_threshold=-1)


# --- mixed and larger scenarios --------------------------------------------


def test_multiple_bands_share_one_index_scale():
    records = [
        obs("a", 0, 100, 110),
        obs("a", 1, 120, 130),
        obs("b", 0, 1, 3),
        obs("b", 1, 1, 3),
        obs("b", 2, 5, 5),
    ]
    rows = {r.band_id: r for r in computeBandVolatilityIndex(records)}
    # Band a: midpoints 105 and 125 -> volatility 20.
    assert rows["a"].observation_count == 2
    assert rows["a"].volatility == Decimal(20)
    assert rows["a"].volatility_index == Decimal("1.000000")
    # Band b: midpoints 2, 2, 5 -> steps |0| + |3| over 2 steps = 1.5.
    assert rows["b"].volatility == Decimal("1.5")
    assert rows["b"].volatility_index == Decimal("0.075000")


def test_reversing_a_midpoint_series_keeps_volatility_and_iqr():
    rising = computeBandVolatilityIndex(
        [obs("sn1", i, mid, mid) for i, mid in enumerate([1, 2, 4, 8])]
    )
    falling = computeBandVolatilityIndex(
        [obs("sn1", i, mid, mid) for i, mid in enumerate([8, 4, 2, 1])]
    )
    # IQR is order-free and never negative, and volatility is a mean of
    # absolute steps, so reversing the epoch order changes nothing.
    assert rising[0].volatility == falling[0].volatility
    assert rising[0].iqr == falling[0].iqr == Decimal("3.25")
    assert rising[0].relative_volatility == falling[0].relative_volatility


def test_large_int_prices_stay_exact():
    big = 10**40
    rows = computeBandVolatilityIndex(
        [obs("sn1", 0, big, big + 2), obs("sn1", 1, big + 2, big + 4)]
    )
    [row] = rows
    assert row.volatility == Decimal(2)
    assert row.iqr == Decimal("1")


def test_count_and_identity_are_reported_for_each_band():
    records = [obs("sn1", 0, 1, 2), obs("sn1", 3, 1, 2), obs("sn2", 5, 2, 2)]
    rows = computeBandVolatilityIndex(records)
    assert [(r.band_id, r.observation_count) for r in rows] == [("sn1", 2), ("sn2", 1)]


def test_decimal_edges_and_threshold_are_accepted():
    records = [
        obs("sn1", 0, Decimal("0.10"), Decimal("0.20")),
        obs("sn1", 1, Decimal("0.30"), Decimal("0.40")),
    ]
    [row] = computeBandVolatilityIndex(records, high_volatility_threshold=Decimal("0.1"))
    assert row.volatility == Decimal("0.2")
    assert row.high_volatility is True


def test_band_ids_are_case_sensitive():
    rows = computeBandVolatilityIndex([obs("Sn1", 0, 1, 2), obs("sn1", 0, 1, 2)])
    assert [r.band_id for r in rows] == ["Sn1", "sn1"]


def test_lone_observation_band_does_not_raise_the_peak():
    records = [obs("lone", 0, 1_000_000, 1_000_000)] + [
        obs("moving", 0, 0, 0),
        obs("moving", 1, 0, 2),
    ]
    rows = {r.band_id: r for r in computeBandVolatilityIndex(records)}
    assert rows["lone"].volatility is None
    assert rows["lone"].volatility_index is None
    assert rows["moving"].volatility_index == Decimal("1.000000")


def test_render_markdown_accepts_any_iterable_of_rows():
    rows = computeBandVolatilityIndex([obs("sn1", 0, 1, 2), obs("sn1", 1, 2, 3)])
    assert renderVolatilityIndexMarkdown(iter(rows)) == renderVolatilityIndexMarkdown(rows)
