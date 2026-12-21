import decimal
import json
from dataclasses import dataclass
from decimal import Decimal

import pytest

from subnet_replay.settled_price_band_drift import (
    DAY_SECONDS,
    WEEK_SECONDS,
    DriftReport,
    render_markdown,
    track_settled_price_drift,
)

AS_OF = 1_700_000_000
HOUR = 3_600


def tape(size_class, prices, age_hours):
    return [
        {"settled_at": AS_OF - age_hours * HOUR, "size_class": size_class, "settled_price": p}
        for p in prices
    ]


def test_compares_24h_against_7d_coarse_medians():
    records = tape("small", [10, 11, 12], 2) + tape("small", [8, 8, 9, 9], 72)
    row = track_settled_price_drift(records, AS_OF).by_size_class()["small"]
    assert (row.samples_24h, row.samples_7d) == (3, 7)
    assert row.median_24h == Decimal("11.00")
    assert row.median_7d == Decimal("9.00")
    assert row.drift == Decimal("2.00")
    assert row.drift_pct == Decimal("22.22")
    assert row.direction == "up"


def test_even_count_median_averages_middle_pair_and_snaps_to_step():
    records = tape("m", [Decimal("1.00"), Decimal("1.05")], 1)
    report = track_settled_price_drift(records, AS_OF, price_step="0.1", min_samples=2)
    row = report.rows[0]
    # 1.025 snaps half-up to the 0.1 grid.
    assert row.median_24h == Decimal("1.0")
    assert row.median_7d == Decimal("1.0")
    assert row.direction == "flat"
    assert row.drift == 0 and row.drift_pct == 0


def test_downward_drift_and_negative_percentage():
    records = tape("large", [90, 90, 90], 1) + tape("large", [110] * 4, 100)
    row = track_settled_price_drift(records, AS_OF, price_step=5).rows[0]
    assert row.median_7d == Decimal("110")
    assert row.drift == Decimal("-20")
    assert row.drift_pct == Decimal("-18.18")
    assert row.direction == "down"


def test_window_boundaries_are_half_open():
    records = [
        {"settled_at": AS_OF, "size_class": "s", "settled_price": 1},
        {"settled_at": AS_OF - DAY_SECONDS + 1, "size_class": "s", "settled_price": 1},
        {"settled_at": AS_OF - DAY_SECONDS, "size_class": "s", "settled_price": 1},
        {"settled_at": AS_OF - WEEK_SECONDS + 1, "size_class": "s", "settled_price": 1},
        {"settled_at": AS_OF - WEEK_SECONDS, "size_class": "s", "settled_price": 1},
        {"settled_at": AS_OF + 1, "size_class": "s", "settled_price": 1},
    ]
    row = track_settled_price_drift(records, AS_OF, min_samples=1).rows[0]
    assert (row.samples_24h, row.samples_7d) == (2, 4)


def test_sparse_windows_are_suppressed():
    records = tape("tiny", [5], 1) + tape("tiny", [5, 6, 7], 50)
    row = track_settled_price_drift(records, AS_OF).rows[0]
    assert row.median_24h is None
    assert row.median_7d == Decimal("5.50")
    assert row.drift is None and row.drift_pct is None
    assert row.direction == "insufficient"


def test_zero_seven_day_median_has_no_percentage():
    records = tape("free", [0, 0, 0], 1) + tape("free", [0, 0], 30)
    row = track_settled_price_drift(records, AS_OF).rows[0]
    assert row.drift == 0 and row.drift_pct is None and row.direction == "flat"


def test_rows_sorted_and_stale_classes_dropped():
    records = tape("b", [1] * 3, 1) + tape("a", [2] * 3, 1) + tape("old", [3] * 3, 24 * 8)
    report = track_settled_price_drift(list(reversed(records)), AS_OF)
    assert [row.size_class for row in report.rows] == ["a", "b"]


def test_private_fields_never_reach_output():
    records = [
        dict(r, reserve_price=Decimal("7.77"), private_margin="0.42")
        for r in tape("s", [10, 10, 10], 1)
    ]
    report = track_settled_price_drift(records, AS_OF)
    dumped = json.dumps(report.to_dict()) + render_markdown(report)
    assert "7.77" not in dumped and "0.42" not in dumped
    assert "reserve" not in dumped and "margin" not in dumped


def test_accepts_objects_and_float_prices_exactly():
    @dataclass
    class Settlement:
        settled_at: float
        size_class: str
        settled_price: float

    records = [Settlement(AS_OF - 10.5, "s", 0.1) for _ in range(3)]
    row = track_settled_price_drift(records, AS_OF, price_step="0.001").rows[0]
    assert row.median_24h == Decimal("0.100")


def test_deterministic_regardless_of_order_and_global_context():
    records = tape("s", [3, 1, 2, 7], 5) + tape("s", [4, 9, 1], 90)
    first = track_settled_price_drift(records, AS_OF).to_dict()
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = decimal.ROUND_DOWN
        second = track_settled_price_drift(list(reversed(records)), AS_OF).to_dict()
    assert first == second


def test_empty_input_and_markdown_signature():
    report = track_settled_price_drift([], AS_OF)
    assert isinstance(report, DriftReport) and report.rows == ()
    text = render_markdown(report)
    assert "no settlements" in text
    assert "public repo" in text and "private repo" in text
    assert text.rstrip().endswith("The Ormas team")


def test_to_dict_uses_plain_decimal_text():
    report = track_settled_price_drift(tape("s", [1, 2, 3], 1), AS_OF)
    assert report.to_dict() == {
        "as_of": AS_OF,
        "price_step": "0.01",
        "min_samples": 3,
        "rows": [
            {
                "size_class": "s",
                "samples_24h": 3,
                "samples_7d": 3,
                "median_24h": "2.00",
                "median_7d": "2.00",
                "drift": "0.00",
                "drift_pct": "0.00",
                "direction": "flat",
            }
        ],
    }


@pytest.mark.parametrize(
    "settlements",
    [None, "abc", b"abc", {"settled_at": 1}, 42],
)
def test_rejects_non_iterable_settlements(settlements):
    with pytest.raises(TypeError):
        track_settled_price_drift(settlements, AS_OF)


@pytest.mark.parametrize(
    "record, error",
    [
        ("row", TypeError),
        (None, TypeError),
        ({"size_class": "s", "settled_price": 1}, ValueError),
        ({"settled_at": AS_OF, "settled_price": 1}, ValueError),
        ({"settled_at": AS_OF, "size_class": "s"}, ValueError),
        ({"settled_at": "now", "size_class": "s", "settled_price": 1}, TypeError),
        ({"settled_at": True, "size_class": "s", "settled_price": 1}, TypeError),
        ({"settled_at": float("nan"), "size_class": "s", "settled_price": 1}, ValueError),
        ({"settled_at": AS_OF, "size_class": 3, "settled_price": 1}, TypeError),
        ({"settled_at": AS_OF, "size_class": "  ", "settled_price": 1}, ValueError),
        ({"settled_at": AS_OF, "size_class": "s", "settled_price": "1"}, TypeError),
        ({"settled_at": AS_OF, "size_class": "s", "settled_price": False}, TypeError),
        ({"settled_at": AS_OF, "size_class": "s", "settled_price": -1}, ValueError),
        ({"settled_at": AS_OF, "size_class": "s", "settled_price": float("inf")}, ValueError),
        ({"settled_at": AS_OF, "size_class": "s", "settled_price": Decimal("NaN")}, ValueError),
    ],
)
def test_rejects_invalid_records(record, error):
    with pytest.raises(error, match="settlement 0"):
        track_settled_price_drift([record], AS_OF)


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"as_of": "today"}, TypeError),
        ({"as_of": float("inf")}, ValueError),
        ({"as_of": AS_OF, "price_step": 0}, ValueError),
        ({"as_of": AS_OF, "price_step": "-0.5"}, ValueError),
        ({"as_of": AS_OF, "price_step": "coarse"}, ValueError),
        ({"as_of": AS_OF, "price_step": 0.5}, TypeError),
        ({"as_of": AS_OF, "min_samples": 0}, ValueError),
        ({"as_of": AS_OF, "min_samples": 2.0}, TypeError),
        ({"as_of": AS_OF, "min_samples": True}, TypeError),
    ],
)
def test_rejects_invalid_arguments(kwargs, error):
    with pytest.raises(error):
        track_settled_price_drift([], **kwargs)
