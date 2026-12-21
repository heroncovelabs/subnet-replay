import math
from types import SimpleNamespace

import pytest

from subnet_replay.task_complexity_calibration_bins import (
    METRICS,
    SIGNATURE,
    SIZE_CLASSES,
    CalibrationReport,
    OrderingViolation,
    SizeClassBin,
    format_calibration_report,
    validate_calibration_bins,
)


def obs(size_class, wall_time_s, settled_low, settled_high, **extra):
    return {
        "size_class": size_class,
        "wall_time_s": wall_time_s,
        "settled_low": settled_low,
        "settled_high": settled_high,
        **extra,
    }


def ordered_sample():
    return [
        obs("S", 10, 1, 2),
        obs("S", 12, 1, 3),
        obs("M", 30, 2, 4),
        obs("M", 40, 3, 5),
        obs("M", 50, 3, 6),
        obs("L", 90, 5, 9),
    ]


def test_constants():
    assert SIZE_CLASSES == ("S", "M", "L")
    assert METRICS == ("wall_time_s", "settled_low", "settled_high")
    assert SIGNATURE == "The Ormas team"


def test_ordered_sample_is_calibrated_with_medians():
    report = validate_calibration_bins(ordered_sample())
    assert report.calibrated
    assert report.violations == ()
    assert report.missing_classes == ()
    assert report.bins == (
        SizeClassBin("S", 2, 11.0, 1.0, 2.5),
        SizeClassBin("M", 3, 40.0, 3.0, 5.0),
        SizeClassBin("L", 1, 90.0, 5.0, 9.0),
    )


def test_input_order_does_not_matter():
    forward = validate_calibration_bins(ordered_sample())
    backward = validate_calibration_bins(list(reversed(ordered_sample())))
    assert forward == backward
    assert forward.to_dict() == backward.to_dict()


def test_wall_time_inversion_is_reported():
    rows = [obs("S", 50, 1, 2), obs("M", 30, 2, 3), obs("L", 90, 3, 4)]
    report = validate_calibration_bins(rows)
    assert not report.calibrated
    assert report.violations == (OrderingViolation("wall_time_s", "S", "M", 50.0, 30.0),)


def test_settled_band_inversions_are_reported_per_metric():
    rows = [obs("S", 10, 1, 9), obs("M", 20, 4, 5), obs("L", 30, 3, 6)]
    report = validate_calibration_bins(rows)
    assert report.violations == (
        OrderingViolation("settled_low", "M", "L", 4.0, 3.0),
        OrderingViolation("settled_high", "S", "M", 9.0, 5.0),
    )


def test_ties_pass_by_default_and_fail_when_strict():
    rows = [obs("S", 10, 1, 2), obs("M", 10, 1, 2), obs("L", 20, 2, 3)]
    assert validate_calibration_bins(rows).calibrated
    strict = validate_calibration_bins(rows, strict=True)
    assert strict.strict
    assert [(v.metric, v.smaller_class, v.larger_class) for v in strict.violations] == [
        ("wall_time_s", "S", "M"),
        ("settled_low", "S", "M"),
        ("settled_high", "S", "M"),
    ]


def test_missing_class_is_skipped_but_not_calibrated():
    rows = [obs("S", 10, 1, 2), obs("L", 5, 2, 3)]
    report = validate_calibration_bins(rows)
    assert report.missing_classes == ("M",)
    assert [b.size_class for b in report.bins] == ["S", "L"]
    assert report.violations == (OrderingViolation("wall_time_s", "S", "L", 10.0, 5.0),)
    assert not report.calibrated


def test_empty_input_reports_all_classes_missing():
    report = validate_calibration_bins([])
    assert report.bins == ()
    assert report.missing_classes == SIZE_CLASSES
    assert not report.calibrated


def test_size_class_is_normalised_and_objects_are_accepted():
    rows = [
        SimpleNamespace(size_class=" s ", wall_time_s=1.5, settled_low=0, settled_high=1),
        SimpleNamespace(size_class="m", wall_time_s=2.5, settled_low=1, settled_high=2),
        obs("L", 3.5, 2, 3, repo="private repo"),
    ]
    report = validate_calibration_bins(iter(rows))
    assert report.calibrated
    assert [b.size_class for b in report.bins] == ["S", "M", "L"]


def test_inputs_are_not_mutated():
    rows = ordered_sample()
    snapshot = [dict(row) for row in rows]
    validate_calibration_bins(rows)
    assert rows == snapshot


def test_to_dict_shape():
    report = validate_calibration_bins([obs("S", 1, 0, 1), obs("M", 2, 1, 1)])
    assert report.to_dict() == {
        "calibrated": False,
        "strict": False,
        "bins": [
            {"size_class": "S", "count": 1, "wall_time_s": 1.0, "settled_low": 0.0, "settled_high": 1.0},
            {"size_class": "M", "count": 1, "wall_time_s": 2.0, "settled_low": 1.0, "settled_high": 1.0},
        ],
        "missing_classes": ["L"],
        "violations": [],
    }


def test_format_report_calibrated():
    text = format_calibration_report(validate_calibration_bins(ordered_sample()))
    assert text.splitlines() == [
        "Graded size-class calibration: calibrated",
        "- S: n=2 wall_time_s=11 settled_band=[1, 2.5]",
        "- M: n=3 wall_time_s=40 settled_band=[3, 5]",
        "- L: n=1 wall_time_s=90 settled_band=[5, 9]",
        "-- The Ormas team",
    ]


def test_format_report_lists_missing_and_violations():
    report = validate_calibration_bins([obs("S", 10, 1, 2), obs("L", 5, 2, 3)])
    text = format_calibration_report(report)
    assert text.startswith("Graded size-class calibration: NOT calibrated")
    assert "Missing classes: M" in text
    assert "Violation: wall_time_s S=10 vs L=5" in text
    assert text.endswith("-- The Ormas team")


def test_report_is_frozen():
    report = validate_calibration_bins(ordered_sample())
    assert isinstance(report, CalibrationReport)
    with pytest.raises(AttributeError):
        report.strict = True


@pytest.mark.parametrize("bad", [None, "S", b"S", {"size_class": "S"}, {1, 2}, frozenset(), 42])
def test_rejects_non_sequence_observations(bad):
    with pytest.raises(TypeError):
        validate_calibration_bins(bad)


@pytest.mark.parametrize("entry", [None, "S", 3, 1.5, True])
def test_rejects_scalar_observation(entry):
    with pytest.raises(TypeError, match="observation 0"):
        validate_calibration_bins([entry])


def test_rejects_non_bool_strict():
    with pytest.raises(TypeError, match="strict"):
        validate_calibration_bins([], strict=1)


@pytest.mark.parametrize("field", ["size_class", "wall_time_s", "settled_low", "settled_high"])
def test_rejects_missing_field(field):
    row = obs("S", 1, 0, 1)
    del row[field]
    with pytest.raises(ValueError, match=f"missing required field '{field}'"):
        validate_calibration_bins([row])


def test_rejects_none_field():
    with pytest.raises(ValueError, match="missing required field 'wall_time_s'"):
        validate_calibration_bins([obs("S", None, 0, 1)])


@pytest.mark.parametrize("size_class", ["XL", "", "  ", "small"])
def test_rejects_unknown_size_class(size_class):
    with pytest.raises(ValueError, match="size_class"):
        validate_calibration_bins([obs(size_class, 1, 0, 1)])


def test_rejects_non_string_size_class():
    with pytest.raises(TypeError, match="size_class"):
        validate_calibration_bins([obs(1, 1, 0, 1)])


@pytest.mark.parametrize("value", ["1", True, [1]])
def test_rejects_non_numeric_values(value):
    with pytest.raises(TypeError, match="wall_time_s"):
        validate_calibration_bins([obs("S", value, 0, 1)])


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 10**400])
def test_rejects_non_finite_values(value):
    with pytest.raises(ValueError, match="finite"):
        validate_calibration_bins([obs("S", 1, 0, value)])


@pytest.mark.parametrize("value", [0, -1, -0.5])
def test_rejects_non_positive_wall_time(value):
    with pytest.raises(ValueError, match="wall_time_s must be positive"):
        validate_calibration_bins([obs("S", value, 0, 1)])


def test_rejects_negative_settled_low():
    with pytest.raises(ValueError, match="settled_low must be non-negative"):
        validate_calibration_bins([obs("S", 1, -1, 1)])


def test_rejects_inverted_band_with_index():
    rows = [obs("S", 1, 0, 1), obs("M", 2, 3, 2)]
    with pytest.raises(ValueError, match="observation 1: settled_low 3.0 exceeds settled_high 2.0"):
        validate_calibration_bins(rows)
