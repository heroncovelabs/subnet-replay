import dataclasses
import decimal
from decimal import Decimal

import pytest

from subnet_replay.margin_curve_calibration_verifier import (
    ERROR_BANDS,
    OVERFLOW_BAND,
    CalibrationVerificationResult,
    verifyMarginCurveCalibration,
)

CURVE = [(100, Decimal("0.2")), (200, Decimal("0.3"))]


def obs(job_id, reserve, settled):
    return {"job_id": job_id, "bid_reserve": reserve, "settled_amount": settled}


class Observation:
    def __init__(self, job_id, bid_reserve, settled_amount):
        self.job_id = job_id
        self.bid_reserve = bid_reserve
        self.settled_amount = settled_amount


class Point:
    def __init__(self, bid_reserve, margin):
        self.bid_reserve = bid_reserve
        self.margin = margin


def test_happy_path_reports_predictions_errors_and_bands():
    rows = verifyMarginCurveCalibration(
        CURVE,
        [
            obs("exact", 100, 80),       # observed 20%, predicted 20%
            obs("mid", 150, 105),        # observed 30%, predicted 25%
            obs("loose", 200, 120),      # observed 40%, predicted 30%
            obs("bad", 200, 160),        # observed 20%, predicted 30%
        ],
    )
    assert [r.job_id for r in rows] == ["exact", "mid", "loose", "bad"]
    assert all(isinstance(r, CalibrationVerificationResult) for r in rows)

    exact, mid, loose, bad = rows
    assert exact.predicted_margin_pct == Decimal("20")
    assert exact.observed_margin_pct == Decimal("20")
    assert exact.margin_error_pct == 0
    assert exact.predicted_settled == Decimal("80")
    assert exact.band == "tight"
    assert exact.extrapolated is False

    assert mid.predicted_margin_pct == Decimal("25")
    assert mid.predicted_settled == Decimal("112.5")
    assert mid.margin_error_pct == Decimal("5")
    assert mid.band == "moderate"

    assert loose.margin_error_pct == Decimal("10")
    assert loose.band == "loose"

    assert bad.margin_error_pct == Decimal("-10")
    assert bad.band == "loose"


def test_band_boundaries_are_inclusive_and_overflow_is_miscalibrated():
    curve = [(100, 0)]
    rows = verifyMarginCurveCalibration(
        curve,
        [
            obs("t", 100, 99),
            obs("t+", 100, Decimal("98.999999")),
            obs("m", 100, 95),
            obs("l", 100, 90),
            obs("x", 100, Decimal("89.999999")),
        ],
    )
    assert [r.band for r in rows] == ["tight", "moderate", "moderate", "loose", OVERFLOW_BAND]
    assert [name for name, _ in ERROR_BANDS] == ["tight", "moderate", "loose"]


def test_flat_extrapolation_outside_curve_range():
    rows = verifyMarginCurveCalibration(CURVE, [obs("low", 50, 40), obs("high", 400, 280)])
    low, high = rows
    assert low.predicted_margin_pct == Decimal("20") and low.extrapolated
    assert high.predicted_margin_pct == Decimal("30") and high.extrapolated
    assert low.band == high.band == "tight"


def test_single_point_curve_applies_everywhere():
    rows = verifyMarginCurveCalibration([(100, Decimal("0.1"))], [obs("on", 100, 90), obs("off", 10, 9)])
    assert [r.predicted_margin_pct for r in rows] == [Decimal("10"), Decimal("10")]
    assert [r.extrapolated for r in rows] == [False, True]


def test_curve_order_and_point_forms_do_not_matter():
    observations = [obs("a", 150, 100)]
    tuples = verifyMarginCurveCalibration(list(reversed(CURVE)), observations)
    mappings = verifyMarginCurveCalibration(
        [{"bid_reserve": 200, "margin": Decimal("0.3")}, {"bid_reserve": 100, "margin": 0.2}],
        observations,
    )
    objects = verifyMarginCurveCalibration([Point(100, 0.2), Point(200, 0.3)], observations)
    assert tuples == mappings == objects


def test_object_observations_and_extra_fields_ignored():
    record = obs("a", 100, 80)
    record["secret"] = "hunter2"
    from_mapping = verifyMarginCurveCalibration(CURVE, [record])
    from_object = verifyMarginCurveCalibration(CURVE, [Observation("a", 100, 80)])
    assert from_mapping == from_object
    assert "secret" not in {f.name for f in dataclasses.fields(CalibrationVerificationResult)}


def test_repeating_division_is_rounded_deterministically():
    rows = verifyMarginCurveCalibration([(3, 0)], [obs("third", 3, 2)])
    assert rows[0].observed_margin_pct == Decimal("33.333333")
    curve = [(100, 0), (400, 1)]
    rows = verifyMarginCurveCalibration(curve, [obs("interp", 200, 200)])
    assert rows[0].predicted_margin_pct == Decimal("33.333333")


def test_results_independent_of_global_decimal_context():
    expected = verifyMarginCurveCalibration(CURVE, [obs("a", 3, 2), obs("b", 170, 111)])
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = decimal.ROUND_DOWN
        assert verifyMarginCurveCalibration(CURVE, [obs("a", 3, 2), obs("b", 170, 111)]) == expected


def test_floats_converted_through_repr():
    rows = verifyMarginCurveCalibration([(1, 0.1)], [obs("a", 0.3, 0.27)])
    assert rows[0].bid_reserve == Decimal("0.3")
    assert rows[0].settled_amount == Decimal("0.27")
    assert rows[0].margin_error_pct == 0


def test_empty_observations_yield_empty_list():
    assert verifyMarginCurveCalibration(CURVE, []) == []


def test_results_are_frozen():
    row = verifyMarginCurveCalibration(CURVE, [obs("a", 100, 80)])[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.band = "tight"


@pytest.mark.parametrize(
    "curve",
    [[], [(100, Decimal("0.2")), (100, Decimal("0.3"))], [(0, 0)], [(100, Decimal("1.1"))], [(100, -1)], [(1, 2, 3)]],
)
def test_invalid_curves_raise_value_error(curve):
    with pytest.raises(ValueError):
        verifyMarginCurveCalibration(curve, [obs("a", 100, 80)])


@pytest.mark.parametrize("curve", [None, "abc", {"bid_reserve": 1}, [5], [("100", 0)], [(100, True)]])
def test_invalid_curve_types_raise_type_error(curve):
    with pytest.raises(TypeError):
        verifyMarginCurveCalibration(curve, [obs("a", 100, 80)])


@pytest.mark.parametrize(
    "observations",
    [
        [obs("a", 100, 80), obs("a", 100, 80)],
        [obs("", 100, 80)],
        [{"bid_reserve": 100, "settled_amount": 80}],
        [{"job_id": "a", "settled_amount": 80}],
        [obs("a", 0, 0)],
        [obs("a", 100, 101)],
        [obs("a", 100, -1)],
        [obs("a", float("nan"), 1)],
        [obs("a", Decimal("Infinity"), 1)],
    ],
)
def test_invalid_observations_raise_value_error(observations):
    with pytest.raises(ValueError):
        verifyMarginCurveCalibration(CURVE, observations)


@pytest.mark.parametrize(
    "observations",
    [None, "abc", 42, [None], [obs(7, 100, 80)], [obs("a", "100", 80)], [obs("a", 100, False)]],
)
def test_invalid_observation_types_raise_type_error(observations):
    with pytest.raises(TypeError):
        verifyMarginCurveCalibration(CURVE, observations)
