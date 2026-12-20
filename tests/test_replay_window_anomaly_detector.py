import dataclasses

import pytest

from subnet_replay.replay_window_anomaly_detector import (
    DEFAULT_MIN_HISTORY,
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW,
    FLAT_WINDOW_BREAK,
    REASONS,
    STEP_CHANGE,
    Z_SCORE_HIGH,
    Z_SCORE_LOW,
    ReplayWindowAnomaly,
    detectReplayWindowAnomalies,
)


def test_defaults_are_consistent():
    assert DEFAULT_WINDOW == 5
    assert DEFAULT_MIN_HISTORY == 3
    assert DEFAULT_THRESHOLD == 3.0
    assert REASONS == (Z_SCORE_HIGH, Z_SCORE_LOW, FLAT_WINDOW_BREAK, STEP_CHANGE)


def test_high_z_score_is_flagged_inclusively_with_window_details():
    # Trailing window [2, 4, 2, 4]: mean 3, population stddev 1, so 6 is exactly z=3.
    result = detectReplayWindowAnomalies([2, 4, 2, 4, 6])
    assert result == [
        ReplayWindowAnomaly(
            index=4,
            id=4,
            value=6.0,
            window_start=0,
            window_end=3,
            mean=3.0,
            stddev=1.0,
            z_score=3.0,
            reasons=(Z_SCORE_HIGH,),
        )
    ]


def test_low_z_score_is_flagged():
    (anomaly,) = detectReplayWindowAnomalies([2, 4, 2, 4, 0])
    assert anomaly.index == 4
    assert anomaly.z_score == -3.0
    assert anomaly.reasons == (Z_SCORE_LOW,)


def test_values_within_threshold_are_not_flagged():
    assert detectReplayWindowAnomalies([2, 4, 2, 4, 5, 3, 4, 2]) == []


def test_threshold_option_changes_sensitivity():
    assert detectReplayWindowAnomalies([2, 4, 2, 4, 5]) == []
    (anomaly,) = detectReplayWindowAnomalies([2, 4, 2, 4, 5], {"threshold": 2})
    assert anomaly.z_score == 2.0
    assert anomaly.reasons == (Z_SCORE_HIGH,)


def test_flat_window_break_has_no_z_score():
    (anomaly,) = detectReplayWindowAnomalies([10, 10, 10, 10, 50])
    assert anomaly.index == 4
    assert anomaly.stddev == 0.0
    assert anomaly.z_score is None
    assert anomaly.reasons == (FLAT_WINDOW_BREAK,)


def test_constant_series_is_never_anomalous():
    assert detectReplayWindowAnomalies([7] * 20) == []


def test_window_only_uses_trailing_points():
    # The early spike has left the 3-point window by the time index 7 is evaluated,
    # so the window is flat again and the small bump breaks it.
    series = [1, 1, 100, 1, 1, 1, 1, 5]
    (anomaly,) = detectReplayWindowAnomalies(series, {"window": 3})
    assert anomaly.index == 7
    assert (anomaly.window_start, anomaly.window_end) == (4, 6)
    assert anomaly.reasons == (FLAT_WINDOW_BREAK,)
    # With a wider window the spike still inflates the spread and masks the bump.
    assert detectReplayWindowAnomalies(series, {"window": 6}) == []


def test_min_history_suppresses_early_points():
    series = [1, 1, 9]
    assert [a.index for a in detectReplayWindowAnomalies(series, {"min_history": 2})] == [2]
    assert detectReplayWindowAnomalies(series) == []


def test_min_history_defaults_to_window_when_window_is_smaller():
    (anomaly,) = detectReplayWindowAnomalies([1, 1, 9], {"window": 2})
    assert anomaly.index == 2
    assert (anomaly.window_start, anomaly.window_end) == (0, 1)


def test_step_change_reason_combines_with_z_score():
    result = detectReplayWindowAnomalies([2, 4, 2, 4, 6], {"max_step": 1.5})
    assert [(a.index, a.reasons) for a in result] == [
        (3, (STEP_CHANGE,)),
        (4, (Z_SCORE_HIGH, STEP_CHANGE)),
    ]


def test_step_change_is_strict():
    assert detectReplayWindowAnomalies([1, 2, 3, 4, 5], {"max_step": 1}) == []
    (anomaly,) = detectReplayWindowAnomalies([1, 2, 3, 4, 5.5], {"max_step": 1})
    assert anomaly.reasons == (STEP_CHANGE,)


def test_mapping_points_carry_ids():
    series = [{"id": f"w{i}", "value": v, "extra": "ignored"} for i, v in enumerate([2, 4, 2, 4, 6])]
    (anomaly,) = detectReplayWindowAnomalies(series)
    assert anomaly.id == "w4"
    assert anomaly.value == 6.0


def test_mapping_without_id_falls_back_to_position():
    (anomaly,) = detectReplayWindowAnomalies([{"value": v} for v in [2, 4, 2, 4, 6]])
    assert anomaly.id == 4


def test_accepts_generators_and_empty_or_short_series():
    assert detectReplayWindowAnomalies(iter([])) == []
    assert detectReplayWindowAnomalies([1, 100]) == []
    assert len(detectReplayWindowAnomalies(v for v in [2, 4, 2, 4, 6])) == 1


def test_results_are_deterministic_and_frozen():
    series = [((i * 37) % 11) for i in range(60)] + [80]
    first = detectReplayWindowAnomalies(series, {"window": 7, "threshold": 2.5})
    second = detectReplayWindowAnomalies(list(series), {"window": 7, "threshold": 2.5})
    assert first == second
    assert first[-1].index == 60 and first[-1].reasons == (Z_SCORE_HIGH,)
    with pytest.raises(dataclasses.FrozenInstanceError):
        first[0].value = 0.0


def test_input_is_not_mutated():
    series = [{"id": "a", "value": 1}, {"id": "b", "value": 1}, {"id": "c", "value": 1}, {"id": "d", "value": 9}]
    options = {"window": 3}
    snapshot = ([dict(p) for p in series], dict(options))
    detectReplayWindowAnomalies(series, options)
    assert ([dict(p) for p in series], options) == snapshot


@pytest.mark.parametrize("series", [None, "123", b"12", {"value": 1}, 5])
def test_rejects_non_iterable_series(series):
    with pytest.raises(TypeError):
        detectReplayWindowAnomalies(series)


@pytest.mark.parametrize("point", ["1", None, True, [1], {"value": "1"}, {"value": None}])
def test_rejects_non_numeric_points(point):
    with pytest.raises(TypeError):
        detectReplayWindowAnomalies([1, point])


@pytest.mark.parametrize("point", [float("nan"), float("inf"), {"value": float("-inf")}])
def test_rejects_non_finite_points(point):
    with pytest.raises(ValueError, match="finite"):
        detectReplayWindowAnomalies([1, point])


def test_rejects_mapping_without_value():
    with pytest.raises(ValueError, match="value"):
        detectReplayWindowAnomalies([{"id": "a"}])


def test_rejects_non_mapping_options():
    with pytest.raises(TypeError):
        detectReplayWindowAnomalies([1], [("window", 3)])


@pytest.mark.parametrize(
    "options, error",
    [
        ({"windw": 3}, ValueError),
        ({"window": 1}, ValueError),
        ({"window": 3.0}, TypeError),
        ({"window": True}, TypeError),
        ({"window": 3, "min_history": 4}, ValueError),
        ({"min_history": 1}, ValueError),
        ({"threshold": 0}, ValueError),
        ({"threshold": -1}, ValueError),
        ({"threshold": float("nan")}, ValueError),
        ({"threshold": "3"}, TypeError),
        ({"max_step": -0.5}, ValueError),
        ({"max_step": float("inf")}, ValueError),
    ],
)
def test_rejects_invalid_options(options, error):
    with pytest.raises(error):
        detectReplayWindowAnomalies([1, 2, 3], options)
