import dataclasses
import decimal
import inspect
from decimal import Decimal

import pytest

from subnet_replay.bid_vs_settled_compression_tracker import (
    DEFAULT_OUTLIER_THRESHOLD,
    PERCENT_PRECISION,
    ROUNDING,
    BidSettlement,
    track_bid_settlement_compression,
)


def job(job_id, reserve, settled):
    return {"job_id": job_id, "bid_reserve": reserve, "settled_amount": settled}


class Job:
    """Object-form record, mirroring how TraceRecord-style inputs look."""

    def __init__(self, job_id, bid_reserve, settled_amount, extra=None):
        self.job_id = job_id
        self.bid_reserve = bid_reserve
        self.settled_amount = settled_amount
        if extra:
            self.__dict__.update(extra)


def test_happy_path_reports_compression_median_and_flags():
    # Percent compressions 20, 20, 20, 30, 40: median 20, deviations
    # 0, 0, 0, 10, 20 -> MAD 0; a zero MAD means nothing is strictly more
    # than threshold * MAD away, so no record is flagged.
    rows = track_bid_settlement_compression(
        [
            job("a", 100, 60),   # 40%
            job("b", 100, 80),   # 20%
            job("c", 100, 80),   # 20%
            job("d", 100, 80),   # 20%
            job("e", 100, 70),   # 30%
        ]
    )
    assert [r.job_id for r in rows] == ["a", "b", "c", "d", "e"]
    assert rows == [
        BidSettlement(
            "a", Decimal(100), Decimal(60), Decimal(40), Decimal("40.000000"),
            Decimal("20.000000"), False, False, True,
        ),
        BidSettlement(
            "b", Decimal(100), Decimal(80), Decimal(20), Decimal("20.000000"),
            Decimal("20.000000"), False, False, False,
        ),
        BidSettlement(
            "c", Decimal(100), Decimal(80), Decimal(20), Decimal("20.000000"),
            Decimal("20.000000"), False, False, False,
        ),
        BidSettlement(
            "d", Decimal(100), Decimal(80), Decimal(20), Decimal("20.000000"),
            Decimal("20.000000"), False, False, False,
        ),
        BidSettlement(
            "e", Decimal(100), Decimal(70), Decimal(30), Decimal("30.000000"),
            Decimal("20.000000"), False, False, True,
        ),
    ]
    assert all(isinstance(r, BidSettlement) for r in rows)


def test_outlier_flags_mark_the_upper_tail_under_the_default_threshold():
    rows = track_bid_settlement_compression(
        [
            job("low", 100, 90),  # 10%
            job("mid-low", 100, 80),  # 20%
            job("mid", 100, 75),  # 25%
            job("mid-high", 100, 20),  # 80%
            job("high", 100, 10),  # 90%
        ]
    )
    by_id = {r.job_id: r for r in rows}
    # Percentages (10, 20, 25, 80, 90): median 25; deviations from it are
    # (15, 5, 0, 55, 65) with median 15 (MAD); default band is 3.5 * 15 =
    # 52.5, so 80 and 90 are outliers and 10 is inside the band.
    assert by_id["low"].below_median is True and by_id["low"].above_median is False
    assert by_id["low"].outlier is False
    assert by_id["mid-low"].outlier is False and by_id["mid-low"].below_median is True
    assert by_id["mid"].outlier is False
    assert by_id["mid"].below_median is False and by_id["mid"].above_median is False
    assert by_id["mid-high"].outlier is True and by_id["mid-high"].above_median is True
    assert by_id["high"].outlier is True and by_id["high"].above_median is True
    assert all(r.median_compression_pct == Decimal("25.000000") for r in rows)


def test_mad_band_and_threshold_are_configurable():
    records = [
        job("low", 100, 90),
        job("mid-low", 100, 80),
        job("mid", 100, 75),
        job("mid-high", 100, 20),
        job("high", 100, 10),
    ]
    flagged = lambda threshold: [  # noqa: E731
        r.job_id
        for r in track_bid_settlement_compression(records, outlier_threshold=threshold)
        if r.outlier
    ]
    # Median 25, MAD 15: |x - 25| must exceed threshold * 15 to flag.
    assert flagged(Decimal("0.3")) == ["low", "mid-low", "mid-high", "high"]  # band 4.5
    assert flagged(Decimal("1")) == ["mid-high", "high"]  # band 15
    assert flagged(Decimal("3.5")) == ["mid-high", "high"]  # band 52.5
    assert flagged(Decimal("4.4")) == []  # band 66 covers every point
    # Threshold 0 flags every record that differs from the median.
    assert flagged(0) == ["low", "mid-low", "mid-high", "high"]
    # The threshold is keyword-only.
    with pytest.raises(TypeError):
        track_bid_settlement_compression(records, Decimal("1"))


def test_outlier_flag_requires_strictly_more_than_the_band():
    # Percentages 0, 50, 100: median 50, deviations 50, 0, 50 -> MAD 50.
    records = [job("none", 50, 50), job("half", 50, 25), job("all", 50, 0)]
    # At the boundary (threshold == deviation / MAD == 1) nothing is flagged.
    assert not any(
        r.outlier for r in track_bid_settlement_compression(records, outlier_threshold=1)
    )
    # Just below the boundary the extreme records flag on both tails.
    rows = track_bid_settlement_compression(records, outlier_threshold=Decimal("0.999999"))
    assert [(r.job_id, r.outlier, r.below_median, r.above_median) for r in rows] == [
        ("none", True, True, False),
        ("half", False, False, False),
        ("all", True, False, True),
    ]


def test_zero_mad_flags_nothing_even_with_zero_threshold():
    # 80% is far above the 20% median, but the majority at 20% make the MAD
    # zero, and a zero band only flags points that differ from a non-zero MAD.
    rows = track_bid_settlement_compression(
        [job("a", 100, 20), job("b", 100, 80), job("c", 100, 80), job("d", 100, 80)],
        outlier_threshold=0,
    )
    assert [r.compression_pct for r in rows] == [
        Decimal("80.000000"),
        Decimal("20.000000"),
        Decimal("20.000000"),
        Decimal("20.000000"),
    ]
    assert all(r.median_compression_pct == Decimal("20.000000") for r in rows)
    assert rows[0].above_median is True and rows[0].outlier is False
    assert all(r.outlier is False for r in rows)
    # A single job is its own median and has a zero MAD.
    [only] = track_bid_settlement_compression([job("a", 100, 60)], outlier_threshold=0)
    assert only.median_compression_pct == Decimal("40.000000")
    assert only.outlier is False


def test_even_count_median_averages_the_middle_two_exactly():
    rows = track_bid_settlement_compression(
        [job("a", 100, 90), job("b", 100, 60)]  # 10% and 40%
    )
    assert rows[0].median_compression_pct == Decimal("25.000000")
    assert rows[0].below_median is True and rows[0].above_median is False
    assert rows[1].above_median is True and rows[1].below_median is False
    # Deviations are 15 and 15, so MAD is 15 and the band is 25 +/- 52.5.
    assert all(r.outlier is False for r in rows)

    # Three-way median is the middle value itself; tie handling unchanged.
    rows = track_bid_settlement_compression(
        [job("a", 100, 100), job("b", 100, 50), job("c", 100, 0)]
    )
    assert rows[0].median_compression_pct == Decimal("50.000000")


def test_median_average_may_need_more_than_six_decimals():
    # Different reserves give 0.000001 % and 0.000004 %; their average is
    # 0.0000025, which is exact rather than rounded to PERCENT_PRECISION.
    rows = track_bid_settlement_compression(
        [
            job("a", Decimal("100000000"), Decimal("99999999")),  # 0.000001 %
            job("b", Decimal("25000000"), Decimal("24999999")),  # 0.000004 %
        ]
    )
    assert [r.compression_pct for r in rows] == [
        Decimal("0.000001"),
        Decimal("0.000004"),
    ]
    assert rows[0].median_compression_pct == Decimal("0.0000025")


def test_zero_reserve_job_has_no_percentage_and_never_flags():
    rows = track_bid_settlement_compression(
        [job("zero", 0, 0), job("a", 100, 60), job("b", 100, 80)]
    )
    zero = rows[0]
    assert zero.absolute_compression == Decimal(0)
    assert zero.compression_pct is None
    assert zero.outlier is False
    assert zero.below_median is False and zero.above_median is False
    # The zero-reserve job does not enter the median of defined percentages.
    assert zero.median_compression_pct == Decimal("30.000000")


def test_all_zero_reserves_yield_none_median_and_no_flags():
    rows = track_bid_settlement_compression([job("a", 0, 0), job("b", 0, 0)])
    assert [r.compression_pct for r in rows] == [None, None]
    assert all(r.median_compression_pct is None for r in rows)
    assert all(not r.outlier and not r.below_median and not r.above_median for r in rows)


def test_zero_compression_job_beside_outliers_is_flagged_below_median():
    # Percentages 0, 50, 52, 54, 56, 60, 100: median 54, deviations
    # 54, 4, 2, 0, 2, 6, 46 -> MAD 4, default band 54 +/- 14.
    records = [
        job("pct0", 100, 100),
        job("half", 100, 50),
        job("52", 100, 48),
        job("54", 100, 46),
        job("56", 100, 44),
        job("sixty", 100, 40),
        job("all", 100, 0),
    ]
    rows = track_bid_settlement_compression(records)
    by_id = {r.job_id: r for r in rows}
    assert by_id["pct0"].outlier is True
    assert by_id["pct0"].below_median is True
    assert by_id["pct0"].above_median is False
    assert by_id["all"].outlier is True
    assert by_id["all"].above_median is True
    assert by_id["all"].below_median is False
    for job_id in ("half", "52", "54", "56", "sixty"):
        assert by_id[job_id].outlier is False


def test_float_inputs_convert_through_shortest_repr():
    [row] = track_bid_settlement_compression([job("a", 0.3, 0.1)])
    assert row.bid_reserve == Decimal("0.3")
    assert row.settled_amount == Decimal("0.1")
    assert row.absolute_compression == Decimal("0.2")
    # 0.2 / 0.3 * 100 = 66.666... rounds half up to six places.
    assert row.compression_pct == Decimal("66.666667")
    [row] = track_bid_settlement_compression([job("b", 1e2, 2.5e1)])
    assert (row.bid_reserve, row.settled_amount) == (Decimal("100"), Decimal("25"))
    assert row.compression_pct == Decimal("75.000000")


def test_percentage_rounds_half_up_to_configured_precision():
    assert ROUNDING is decimal.ROUND_HALF_UP
    assert PERCENT_PRECISION == 6
    rows = track_bid_settlement_compression(
        [
            job("exact", 8, 7),  # 12.5 exactly
            job("third", 3, 2),  # 33.333...
            job("twothirds", 6, 2),  # 66.666...
            job("tiny", 2_000_000, 1_999_999),  # 0.00005 exactly
        ],
        outlier_threshold=Decimal("10"),
    )
    assert [r.compression_pct for r in rows] == [
        Decimal("12.500000"),
        Decimal("33.333333"),
        Decimal("66.666667"),
        Decimal("0.000050"),
    ]


def test_half_up_tie_at_the_seventh_decimal_rounds_away_from_zero():
    # 1 / 20_000_000 = 0.000005 % and 3 / 20_000_000 = 0.000015 %.
    rows = track_bid_settlement_compression(
        [
            job("a", 20_000_000, 20_000_000 - 1),  # 0.000005 %
            job("b", 20_000_000, 20_000_000 - 3),  # 0.000015 %
        ],
        outlier_threshold=Decimal("10"),
    )
    assert [r.compression_pct for r in rows] == [Decimal("0.000005"), Decimal("0.000015")]
    # 0.0000005 % = 1 / 200_000_000 exactly; the seventh decimal is a tie -> up.
    [row] = track_bid_settlement_compression([job("tie", 200_000_000, 200_000_000 - 1)])
    assert row.compression_pct == Decimal("0.000001")
    # 0.0000004 % is not a tie and stays below the tie.
    [row] = track_bid_settlement_compression([job("below", 250_000_000, 250_000_000 - 1)])
    assert row.compression_pct == Decimal("0.000000")


def test_decimal_precision_is_unaffected_by_global_context():
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_DOWN
        rows = track_bid_settlement_compression(
            [
                job("big", Decimal("12345678901234567890"), Decimal("1")),
                job("half", 100, 50),
            ],
            outlier_threshold=Decimal("10"),
        )
    assert rows[0].absolute_compression == Decimal("12345678901234567889")
    assert rows[0].compression_pct == Decimal("100.000000")
    assert rows[1].absolute_compression == Decimal(50)
    assert rows[1].compression_pct == Decimal("50.000000")
    assert rows[1].median_compression_pct == Decimal("75.000000")


def test_negative_zero_amounts_are_normalized():
    rows = track_bid_settlement_compression([job("a", Decimal("-0"), Decimal("-0.0"))])
    assert rows[0].bid_reserve == 0
    assert rows[0].settled_amount == 0
    assert rows[0].compression_pct is None


def test_full_settlement_means_zero_compression_and_full_compression_is_hundred():
    rows = track_bid_settlement_compression(
        [job("none", 50, 50), job("all", 50, 0), job("half", 50, 25)]
    )
    by_id = {r.job_id: r for r in rows}
    assert by_id["none"].absolute_compression == Decimal(0)
    assert by_id["none"].compression_pct == Decimal("0.000000")
    assert by_id["all"].absolute_compression == Decimal(50)
    assert by_id["all"].compression_pct == Decimal("100.000000")
    assert by_id["half"].compression_pct == Decimal("50.000000")
    # Percentages 0, 50, 100: median 50, MAD 50, band 50 +/- 175 covers all.
    assert by_id["none"].outlier is by_id["all"].outlier is by_id["half"].outlier is False


def test_records_may_be_objects_with_attributes_and_extra_fields_are_ignored():
    rows = track_bid_settlement_compression(
        [
            Job("obj", 100, 80, extra={"private_note": "do not leak"}),
            {"job_id": "map", "bid_reserve": 100, "settled_amount": 80, "secret": 1},
        ]
    )
    assert [r.job_id for r in rows] == ["obj", "map"]
    assert rows[0].compression_pct == Decimal("20.000000")
    assert all(not hasattr(r, "private_note") and not hasattr(r, "secret") for r in rows)


def test_mixed_mapping_and_object_records_share_the_cohort():
    # 10%, 10%, 90%: median 10, MAD 0, so the 90% job is above the median but
    # not an outlier under zero MAD.
    rows = track_bid_settlement_compression(
        [Job("obj", 100, 90), job("map", 100, 10), job("third", 100, 90)]
    )
    assert rows[0].median_compression_pct == Decimal("10.000000")
    assert rows[1].above_median is True and rows[1].outlier is False
    # 10%, 20%, 30%, 80%: median 25, deviations 15, 5, 5, 55 -> MAD 5.
    rows = track_bid_settlement_compression(
        [Job("obj", 100, 90), job("map", 100, 80), job("a", 100, 70), job("b", 100, 20)]
    )
    assert rows[0].median_compression_pct == Decimal("25.000000")
    assert rows[3].outlier is True and rows[3].above_median is True
    assert rows[1].outlier is False


def test_input_order_is_preserved_and_generator_inputs_work():
    rows = track_bid_settlement_compression(job(f"j{i}", 100, 100 - i) for i in range(4))
    assert [r.job_id for r in rows] == ["j0", "j1", "j2", "j3"]
    assert [r.compression_pct for r in rows] == [
        Decimal("0.000000"),
        Decimal("1.000000"),
        Decimal("2.000000"),
        Decimal("3.000000"),
    ]
    # A tuple input works the same way.
    assert rows == track_bid_settlement_compression(tuple(job(f"j{i}", 100, 100 - i) for i in range(4)))


def test_rows_are_frozen_dataclasses_with_documented_defaults():
    [row] = track_bid_settlement_compression([job("a", 100, 60)])
    assert dataclasses.is_dataclass(row)
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.outlier = True
    defaults = {
        f.name: f.default for f in dataclasses.fields(BidSettlement) if f.default is not dataclasses.MISSING
    }
    assert defaults == {
        "median_compression_pct": None,
        "outlier": False,
        "below_median": False,
        "above_median": False,
    }
    assert BidSettlement("a", Decimal(1), Decimal(1), Decimal(0), None).outlier is False


def test_public_signature_and_exports():
    params = inspect.signature(track_bid_settlement_compression).parameters
    assert list(params) == ["records", "outlier_threshold"]
    assert params["outlier_threshold"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["outlier_threshold"].default == DEFAULT_OUTLIER_THRESHOLD
    assert DEFAULT_OUTLIER_THRESHOLD == Decimal("3.5")
    from subnet_replay import bid_vs_settled_compression_tracker as module

    assert module.__all__ == [
        "DEFAULT_OUTLIER_THRESHOLD",
        "PERCENT_PRECISION",
        "ROUNDING",
        "BidSettlement",
        "track_bid_settlement_compression",
    ]


def test_module_uses_only_standard_library():
    from subnet_replay import bid_vs_settled_compression_tracker as module

    source = inspect.getsource(module)
    imports = {
        line.strip()
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) and "__future__" not in line
    }
    assert imports == {
        "import decimal",
        "import math",
        "from collections.abc import Iterable, Mapping",
        "from dataclasses import dataclass",
        "from decimal import Decimal, ROUND_HALF_UP",
        "from typing import Any",
    }


def test_empty_input_returns_empty_list():
    assert track_bid_settlement_compression([]) == []
    assert track_bid_settlement_compression(iter(())) == []


@pytest.mark.parametrize("records", [None, 42, "not-a-list", b"bytes", bytearray(b"x"), {"job_id": "a"}])
def test_non_iterable_or_mapping_records_are_type_errors(records):
    with pytest.raises(TypeError):
        track_bid_settlement_compression(records)


@pytest.mark.parametrize("record", [None, 7, "text", 3.5, Decimal(1), True, b"bytes"])
def test_record_that_is_not_mapping_or_object_is_type_error(record):
    with pytest.raises(TypeError, match="must be a mapping or object"):
        track_bid_settlement_compression([record])


def test_missing_fields_raise_value_error():
    for record in (
        {"bid_reserve": 1, "settled_amount": 1},
        {"job_id": "a", "settled_amount": 1},
        {"job_id": "a", "bid_reserve": 1},
    ):
        with pytest.raises(ValueError, match="missing required field"):
            track_bid_settlement_compression([record])
    with pytest.raises(ValueError, match="missing required field"):
        track_bid_settlement_compression([object()])


@pytest.mark.parametrize("job_id", ["", "   ", "\t\n", 5, None, True, 1.5])
def test_invalid_job_ids_are_rejected(job_id):
    with pytest.raises((TypeError, ValueError)):
        track_bid_settlement_compression([job(job_id, 1, 1)])


def test_duplicate_job_ids_raise_value_error():
    with pytest.raises(ValueError, match="duplicate job_id"):
        track_bid_settlement_compression([job("a", 100, 50), job("a", 200, 100)])
    # Duplicates are detected before any later record is evaluated for values.
    with pytest.raises(ValueError, match="duplicate job_id"):
        track_bid_settlement_compression([job("a", 1, 1), job("a", -5, 0)])


@pytest.mark.parametrize("field", ["bid_reserve", "settled_amount"])
@pytest.mark.parametrize(
    "bad",
    [
        -1,
        -0.01,
        Decimal("-1"),
        "100",
        None,
        True,
        [1],
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("sNaN"),
    ],
)
def test_invalid_amounts_are_rejected(field, bad):
    record = job("a", 100, 50)
    record[field] = bad
    with pytest.raises((TypeError, ValueError)):
        track_bid_settlement_compression([record])


def test_huge_integers_are_supported_exactly():
    reserve = 10**400
    rows = track_bid_settlement_compression([job("huge", reserve, reserve - 10**399)])
    assert rows[0].absolute_compression == 10**399
    assert rows[0].compression_pct == Decimal("10.000000")


def test_settled_above_reserve_raises_value_error():
    with pytest.raises(ValueError, match="exceeds bid_reserve"):
        track_bid_settlement_compression([job("a", 100, 100.01)])
    with pytest.raises(ValueError, match="exceeds bid_reserve"):
        track_bid_settlement_compression([job("a", 0, 0.000001)])


@pytest.mark.parametrize(
    "threshold",
    [-1, -0.5, Decimal("-0.1"), float("nan"), float("inf"), float("-inf"), Decimal("NaN"), Decimal("Infinity")],
)
def test_invalid_threshold_values_raise_value_error(threshold):
    with pytest.raises(ValueError):
        track_bid_settlement_compression([job("a", 100, 60)], outlier_threshold=threshold)


@pytest.mark.parametrize("threshold", ["3.5", None, True, [1], object()])
def test_non_numeric_threshold_raises_type_error(threshold):
    with pytest.raises(TypeError):
        track_bid_settlement_compression([job("a", 100, 60)], outlier_threshold=threshold)
