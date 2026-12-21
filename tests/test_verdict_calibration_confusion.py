import pytest

from subnet_replay.verdict_calibration_confusion import computeVerdictConfusion


def _rec(run, predicted, expected):
    return {"run_id": run, "predicted": predicted, "expected": expected}


def _records():
    return [
        _rec("run-b", "accept", "accept"),
        _rec("run-a", "accept", "reject"),
        _rec("run-a", "accept", "accept"),
        _rec("run-a", "reject", "accept"),
        _rec("run-a", "reject", "reject"),
        _rec("run-a", "inconclusive", "accept"),
        _rec("run-b", "inconclusive", "reject"),
    ]


def test_overall_metrics():
    o = computeVerdictConfusion(_records()).overall
    assert (o.true_positive, o.false_positive, o.false_negative, o.true_negative) == (2, 1, 1, 1)
    assert o.inconclusive == 2 and o.total == 7
    assert o.precision == pytest.approx(2 / 3)
    assert o.recall == pytest.approx(2 / 3)
    assert o.f1 == pytest.approx(2 / 3)
    assert o.inconclusive_rate == pytest.approx(2 / 7)
    assert o.run_id is None


def test_per_run_sorted_and_independent_of_order():
    rep = computeVerdictConfusion(_records())
    assert [r.run_id for r in rep.runs] == ["run-a", "run-b"]
    a, b = rep.runs
    assert (a.true_positive, a.false_positive, a.false_negative, a.true_negative) == (1, 1, 1, 1)
    assert a.inconclusive_rate == pytest.approx(1 / 5)
    assert b.precision == 1.0 and b.recall == 1.0 and b.f1 == 1.0
    assert b.inconclusive_rate == 0.5
    assert computeVerdictConfusion(reversed(_records())) == rep


def test_empty_input():
    rep = computeVerdictConfusion([])
    assert rep.runs == ()
    assert rep.overall.total == 0
    assert rep.overall.precision is None and rep.overall.inconclusive_rate is None


def test_zero_denominators_are_none():
    o = computeVerdictConfusion([_rec("r", "reject", "reject")]).overall
    assert o.precision is None and o.recall is None and o.f1 is None
    assert o.inconclusive_rate == 0.0
    o = computeVerdictConfusion([_rec("r", "inconclusive", "accept")]).overall
    assert o.inconclusive_rate == 1.0 and o.f1 is None


def test_labels_normalised():
    o = computeVerdictConfusion([_rec(" r ", " ACCEPT ", "Accept")]).overall
    assert o.true_positive == 1


@pytest.mark.parametrize(
    "bad",
    [
        _rec("", "accept", "accept"),
        _rec(None, "accept", "accept"),
        _rec("r", "maybe", "accept"),
        _rec("r", "accept", "inconclusive"),
        _rec("r", None, "accept"),
        {"run_id": "r", "predicted": "accept"},
        "not a mapping",
    ],
)
def test_invalid_records_raise(bad):
    with pytest.raises(ValueError):
        computeVerdictConfusion([bad])


def test_invalid_container_raises():
    with pytest.raises(ValueError):
        computeVerdictConfusion("abc")
