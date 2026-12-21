from decimal import Decimal

import pytest

from subnet_replay.clearing_tape_band_analyzer import (
    ClearingTapeCell,
    analyzeClearingTapeBands,
)


def row(tape_id, bucket, price, volume):
    return {"tape_id": tape_id, "bucket": bucket, "settled_price": price, "volume": volume}


class Row:
    def __init__(self, tape_id, bucket, price, volume):
        self.tape_id = tape_id
        self.bucket = bucket
        self.settled_price = price
        self.volume = volume


def test_empty():
    assert analyzeClearingTapeBands([]) == ()


def test_rolling_band_and_density():
    rows = [
        row("t", 0, 10, 1), row("t", 0, 20, 1),
        row("t", 1, 30, 2), row("t", 1, 30, 2),
        row("t", 2, 50, 4), row("t", 2, 70, 4),
        row("t", 3, 5, 1), row("t", 3, 5, 1),
    ]
    out = analyzeClearingTapeBands(rows, window=2)
    assert [c.bucket for c in out] == [0, 1, 2, 3]
    assert out[0].cell_median == Decimal(15)
    assert out[0].band_median == Decimal(15)
    assert out[0].volume_density == Decimal(1)
    assert out[1].band_median == Decimal(22.5)
    assert (out[1].band_low, out[1].band_high) == (Decimal(15), Decimal(30))
    assert out[1].volume_density == Decimal(4) / Decimal(6)
    assert out[2].window_cells == 2
    assert out[2].band_median == Decimal(45)
    assert out[3].band_low == Decimal(5) and out[3].band_high == Decimal(60)
    assert out[3].volume_density == Decimal("0.2")
    assert all(not c.sparse and c.warning is None for c in out)


def test_gap_excluded_from_window():
    out = analyzeClearingTapeBands(
        [row("t", 0, 1, 1), row("t", 5, 9, 1)], window=3, min_rows=1
    )
    assert out[1].window_cells == 1
    assert out[1].band_median == Decimal(9)


def test_sparse_warning():
    out = analyzeClearingTapeBands([row("t", 0, 1, 1)], min_rows=2)
    assert out[0].sparse
    assert out[0].warning == "sparse cell: tape 't' bucket 0 has 1 row(s), fewer than 2"
    assert not analyzeClearingTapeBands([row("t", 0, 1, 1)], min_rows=1)[0].sparse


def test_zero_volume_density():
    out = analyzeClearingTapeBands([row("t", 0, 1, 0)])
    assert out[0].volume_density == Decimal(0)


def test_ordering_float_and_objects():
    out = analyzeClearingTapeBands([Row("b", 1, 0.1, 1), Row("a", 2, Decimal("0.3"), 1), row("a", 0, 1, 1)])
    assert [(c.tape_id, c.bucket) for c in out] == [("a", 0), ("a", 2), ("b", 1)]
    assert out[2].cell_median == Decimal("0.1")
    assert isinstance(out[0], ClearingTapeCell)


def test_deterministic_input_order():
    rows = [row("t", 0, 3, 1), row("t", 1, 1, 2), row("t", 0, 2, 3)]
    assert analyzeClearingTapeBands(rows) == analyzeClearingTapeBands(rows[::-1])


@pytest.mark.parametrize("bad", [None, "x", b"x", {"a": 1}, 5])
def test_bad_rows_container(bad):
    with pytest.raises(TypeError):
        analyzeClearingTapeBands(bad)


@pytest.mark.parametrize("bad", [None, "x", 3, 1.5])
def test_bad_record(bad):
    with pytest.raises(TypeError):
        analyzeClearingTapeBands([bad])


@pytest.mark.parametrize(
    "kwargs,exc",
    [
        ({"window": 0}, ValueError),
        ({"min_rows": 0}, ValueError),
        ({"window": True}, TypeError),
        ({"min_rows": 1.0}, TypeError),
    ],
)
def test_bad_args(kwargs, exc):
    with pytest.raises(exc):
        analyzeClearingTapeBands([row("t", 0, 1, 1)], **kwargs)


@pytest.mark.parametrize(
    "bad,exc",
    [
        (row("", 0, 1, 1), ValueError),
        (row(" ", 0, 1, 1), ValueError),
        (row(3, 0, 1, 1), TypeError),
        (row("t", -1, 1, 1), ValueError),
        (row("t", True, 1, 1), TypeError),
        (row("t", 1.0, 1, 1), TypeError),
        (row("t", 0, -1, 1), ValueError),
        (row("t", 0, float("nan"), 1), ValueError),
        (row("t", 0, 1, float("inf")), ValueError),
        (row("t", 0, Decimal("NaN"), 1), ValueError),
        (row("t", 0, 1, -2), ValueError),
        (row("t", 0, "1", 1), TypeError),
        (row("t", 0, True, 1), TypeError),
        ({"tape_id": "t", "bucket": 0, "volume": 1}, ValueError),
    ],
)
def test_invalid_rows(bad, exc):
    with pytest.raises(exc):
        analyzeClearingTapeBands([bad])
