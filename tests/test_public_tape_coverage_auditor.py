import dataclasses
import decimal
import json
from decimal import Decimal

import pytest

from subnet_replay.public_tape_coverage_auditor import (
    auditPublicTapeCoverage,
    renderPublicTapeCoverage,
)


def clear(shape, epoch, price):
    return {"task_shape": shape, "epoch": epoch, "clearing_price": price}


def series(shape, prices):
    """One clear per epoch."""
    return [clear(shape, epoch, price) for epoch, price in enumerate(prices)]


def audit(tape, **kwargs):
    kwargs.setdefault("min_clears", 1)
    kwargs.setdefault("min_epochs", 1)
    return auditPublicTapeCoverage(tape, **kwargs)


class Clear:
    def __init__(self, task_shape, epoch, clearing_price):
        self.task_shape = task_shape
        self.epoch = epoch
        self.clearing_price = clearing_price


def test_empty_tape():
    report = auditPublicTapeCoverage([])
    assert report.buckets == ()
    assert report.sparse_shapes == ()
    assert report.coverage_ratio is None
    assert report.median_band_stability is None
    assert "Median band stability: n/a" in renderPublicTapeCoverage(report)


def test_default_thresholds_apply_to_clears_and_epochs():
    tape = (
        series("dense", [10] * 5)
        + series("few-clears", [10] * 4)
        + [clear("few-epochs", epoch % 2, 10) for epoch in range(8)]
    )
    report = auditPublicTapeCoverage(tape)
    assert report.sparse_shapes == ("few-clears", "few-epochs")
    dense, few_clears, few_epochs = report.buckets
    assert (dense.clear_count, dense.epoch_count, dense.stability_score) == (5, 5, 1)
    assert few_clears.stability_score is None
    assert (few_epochs.clear_count, few_epochs.epoch_count) == (8, 2)


def test_expected_shapes_missing_from_tape_are_sparse():
    report = audit(series("a", [1]), expected_shapes=["b", "a", "b"])
    assert [b.task_shape for b in report.buckets] == ["a", "b"]
    assert report.sparse_shapes == ("b",)
    assert report.buckets[1].clear_count == 0
    assert report.coverage_ratio == Decimal("0.5")


def test_cell_band_uses_lowest_and_highest_price():
    # Midpoints 10 then 30: spread 20 over mean 20 gives 1 / (1 + 1).
    tape = [clear("a", 0, p) for p in (11, 9, 10)] + [clear("a", 1, p) for p in (29, 31)]
    (bucket,) = audit(tape).buckets
    assert (bucket.clear_count, bucket.epoch_count) == (5, 2)
    assert bucket.stability_score == Decimal("0.5")


def test_median_of_odd_count():
    tape = series("flat", [10, 10]) + series("drift", [10, 30]) + series("same", [5, 5])
    assert audit(tape).median_band_stability == 1


def test_median_of_even_count_averages_middle_scores():
    tape = series("flat", [10, 10]) + series("drift", [10, 30])
    assert audit(tape).median_band_stability == Decimal("0.75")


def test_sparse_buckets_do_not_affect_median():
    tape = series("drift", [10, 30]) + series("thin", [10])
    report = audit(tape, min_epochs=2)
    assert report.median_band_stability == Decimal("0.5")


def test_all_sparse_has_no_median():
    report = auditPublicTapeCoverage(series("a", [1]))
    assert report.median_band_stability is None
    assert report.coverage_ratio == 0


def test_order_and_record_form_do_not_matter():
    tape = series("b", [3, 9, 3]) + series("a", [1, 2, 4])
    objects = (Clear(**record) for record in reversed(tape))
    assert audit(tape) == audit(objects)


def test_result_ignores_global_decimal_context():
    tape = series("a", [3, 7, 3, 11]) + series("b", [1, 2])
    expected = audit(tape)
    with decimal.localcontext() as context:
        context.prec = 2
        assert audit(tape) == expected
        assert expected.coverage_ratio == audit(tape).coverage_ratio


def test_output_carries_no_prices_or_extra_fields():
    tape = [
        dict(record, private_note="SECRET-SENTINEL")
        for record in series("a", [987654, 987654, 987654]) + series("thin", [123457])
    ]
    report = audit(tape, min_epochs=2)
    for text in (repr(report), json.dumps(report.to_dict()), renderPublicTapeCoverage(report)):
        assert "SECRET-SENTINEL" not in text
        assert "987654" not in text
        assert "123457" not in text


def test_to_dict_and_render():
    report = audit(series("a", [10, 30]) + series("thin", [1]), min_epochs=2)
    data = json.loads(json.dumps(report.to_dict()))
    assert data["grade"] == "Graded"
    assert data["sparse_shapes"] == ["thin"]
    assert data["median_band_stability"] == "0.5"
    assert data["buckets"][1]["stability_score"] is None
    assert renderPublicTapeCoverage(report) == (
        "Graded clearing-tape coverage audit\n"
        "Thresholds: 1 clears, 2 epochs\n"
        "Coverage ratio: 0.5\n"
        "Median band stability: 0.5\n"
        "Sparse buckets: 1 of 2\n"
        "- a: 2 clears, 2 epochs, stability 0.5\n"
        "- thin: 1 clears, 1 epochs, sparse\n"
        "The Ormas team\n"
    )


def test_report_is_frozen():
    report = audit([])
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.min_clears = 2


@pytest.mark.parametrize("tape", [None, "tape", b"tape", {}, 3])
def test_rejects_bad_tape(tape):
    with pytest.raises(TypeError, match="tape"):
        audit(tape)


@pytest.mark.parametrize("record", [None, "a", 1, 1.5, Decimal(1)])
def test_rejects_non_record(record):
    with pytest.raises(TypeError, match="record 0"):
        audit([record])


@pytest.mark.parametrize("missing", ["task_shape", "epoch", "clearing_price"])
def test_rejects_missing_field(missing):
    record = clear("a", 0, 1)
    del record[missing]
    with pytest.raises(ValueError, match=missing):
        audit([record])


@pytest.mark.parametrize(
    "record, error",
    [
        (clear(1, 0, 1), TypeError),
        (clear(" ", 0, 1), ValueError),
        (clear("a\nb", 0, 1), ValueError),
        (clear("a", True, 1), TypeError),
        (clear("a", 1.0, 1), TypeError),
        (clear("a", -1, 1), ValueError),
        (clear("a", 0, "1"), TypeError),
        (clear("a", 0, False), TypeError),
        (clear("a", 0, -1), ValueError),
        (clear("a", 0, float("nan")), ValueError),
        (clear("a", 0, float("inf")), ValueError),
        (clear("a", 0, Decimal("NaN")), ValueError),
    ],
)
def test_rejects_invalid_field(record, error):
    with pytest.raises(error, match="record 0"):
        audit([record])


def test_price_errors_do_not_echo_the_price():
    with pytest.raises(ValueError) as caught:
        audit([clear("a", 0, -424242)])
    assert "424242" not in str(caught.value)


@pytest.mark.parametrize("name", ["min_clears", "min_epochs"])
@pytest.mark.parametrize("value, error", [(0, ValueError), (True, TypeError), (1.5, TypeError)])
def test_rejects_bad_threshold(name, value, error):
    with pytest.raises(error, match=name):
        auditPublicTapeCoverage([], **{name: value})


@pytest.mark.parametrize(
    "shapes, error", [("ab", TypeError), (None, TypeError), ([1], TypeError), ([""], ValueError)]
)
def test_rejects_bad_expected_shapes(shapes, error):
    with pytest.raises(error, match="expected_shapes"):
        auditPublicTapeCoverage([], expected_shapes=shapes)
