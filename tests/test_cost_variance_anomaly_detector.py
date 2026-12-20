import copy
import dataclasses
import decimal
import inspect
import math
import random
from decimal import Decimal

import pytest

from subnet_replay.cost_variance_anomaly_detector import (
    DEFAULT_THRESHOLD,
    DEFAULT_WINDOW,
    MIN_HISTORY,
    MODES,
    OVERSPEND,
    PCT_DEVIATION,
    PCT_PLACES,
    ROUNDING,
    SIGNALS,
    UNCERTAINTY,
    UNDERSPEND,
    ZERO_BASELINE_UNIT,
    CostVarianceAnomaly,
    detectCostVarianceAnomalies,
)


def wave(wave_id, settled_cost, **extra):
    row = {"wave_id": wave_id, "settled_cost": settled_cost}
    row.update(extra)
    return row


def waves(*values, prefix="w"):
    """Numbered waves: ('w01', values[0]), ('w02', values[1]), ..."""
    return [wave(f"{prefix}{i:02d}", value) for i, value in enumerate(values, start=1)]


class Wave:
    """Object-form record, mirroring how attribute-bearing inputs look."""

    def __init__(self, wave_id, settled_cost, extra=None):
        self.wave_id = wave_id
        self.settled_cost = settled_cost
        if extra:
            self.__dict__.update(extra)


@dataclasses.dataclass(frozen=True)
class FrozenWave:
    wave_id: str
    settled_cost: Decimal
    private_note: str = "never copied into results"


# --- happy paths ------------------------------------------------------------


def test_clean_steady_waves_report_no_anomalies():
    rows = [wave(f"wave-{i:02d}", 100.0 + (i % 3)) for i in range(12)]
    assert detectCostVarianceAnomalies(rows, 1.0) == []


def test_overspend_against_rolling_median_is_flagged():
    # Baselines (window 5, min_history 2) in ascending wave order:
    # w01, w02 -> no baseline; w03 -> median(100, 100) = 100;
    # w04 -> median(100, 100, 100) = 100.
    result = detectCostVarianceAnomalies(waves(100, 100, 100, 350), 1.0)
    assert result == [
        CostVarianceAnomaly(
            wave_id="w04",
            settled_cost=Decimal(350),
            baseline=Decimal(100),
            deviation=Decimal(250),
            deviation_pct=Decimal("250.000000"),
            signal=OVERSPEND,
            threshold=Decimal("1.0"),
        )
    ]
    assert isinstance(result[0], CostVarianceAnomaly)


def test_underspend_is_flagged_with_signed_deviation():
    result = detectCostVarianceAnomalies(waves(100, 100, 100, 20), 0.5)
    assert result == [
        CostVarianceAnomaly(
            wave_id="w04",
            settled_cost=Decimal(20),
            baseline=Decimal(100),
            deviation=Decimal(-80),
            deviation_pct=Decimal("-80.000000"),
            signal=UNDERSPEND,
            threshold=Decimal("0.5"),
        )
    ]


def test_collapse_to_zero_is_flagged_as_underspend():
    result = detectCostVarianceAnomalies(waves(10, 10, 10, 0), 1.0)
    assert [a.wave_id for a in result] == ["w04"]
    assert result[0].signal == UNDERSPEND
    assert result[0].settled_cost == Decimal(0)
    assert result[0].deviation == Decimal(-10)
    assert result[0].deviation_pct == Decimal("-100.000000")


def test_default_threshold_is_one_and_boundary_is_inclusive():
    assert DEFAULT_THRESHOLD == Decimal("1.0")
    # A deviation equal to threshold * baseline is flagged: the bound is inclusive.
    result = detectCostVarianceAnomalies(waves(100, 100, 200))
    assert result == [
        CostVarianceAnomaly(
            wave_id="w03",
            settled_cost=Decimal(200),
            baseline=Decimal(100),
            deviation=Decimal(100),
            deviation_pct=Decimal("100.000000"),
            signal=OVERSPEND,
            threshold=DEFAULT_THRESHOLD,
        )
    ]
    # Underspend of exactly 100% in the default mode: 100 -> 0.
    assert [a.wave_id for a in detectCostVarianceAnomalies(waves(100, 100, 0))] == ["w03"]


def test_just_below_threshold_is_not_flagged():
    assert detectCostVarianceAnomalies(waves(100, 100, 199.99), 1.0) == []
    assert [a.wave_id for a in detectCostVarianceAnomalies(waves(100, 100, 200.01), 1.0)] == ["w03"]


def test_threshold_just_above_one_requires_more_than_double():
    assert detectCostVarianceAnomalies(waves(100, 100, 200), 1.0001) == []
    assert [a.wave_id for a in detectCostVarianceAnomalies(waves(100, 100, 200.02), 1.0001)] == ["w03"]


def test_min_history_waves_establish_the_baseline_before_any_flag():
    # min_history=2: w01 and w02 never get a baseline, however extreme.
    rows = waves(1, 1000, 1000, 1000)
    result = detectCostVarianceAnomalies(rows, 0.1)
    # w03 -> baseline median(1, 1000) = 500.5, deviation 499.5 >= 50.05 -> flagged.
    # w04 -> baseline median(1, 1000, 1000) = 1000, which equals its own cost -> not flagged.
    assert [(a.wave_id, a.baseline) for a in result] == [("w03", Decimal("500.5"))]
    assert result[0].deviation == Decimal("499.5")
    assert result[0].deviation_pct == Decimal("99.800200")


def test_min_history_three_delays_the_first_comparison():
    rows = waves(1, 1000, 1000, 1000)
    assert detectCostVarianceAnomalies(rows, 0.1, min_history=3) == []
    assert (
        detectCostVarianceAnomalies(waves(1, 1000, 1000, 1000, 1000), 0.1, min_history=3)
        == []
    )
    result = detectCostVarianceAnomalies(waves(1, 1000, 1000, 1000, 1000, 1000), 0.1, min_history=3)
    # w01..w03 -> no baseline; w04..w06 -> median(1, 1000, 1000) = 1000 == own cost.
    assert result == []


def test_first_wave_is_compared_when_min_history_is_one():
    result = detectCostVarianceAnomalies(waves(100, 500), 1.0, min_history=1)
    assert [a.wave_id for a in result] == ["w02"]
    assert result[0].baseline == Decimal(100)
    assert result[0].deviation == Decimal(400)


def test_fewer_waves_than_min_history_yields_empty_report():
    assert detectCostVarianceAnomalies([], 1.0) == []
    assert isinstance(detectCostVarianceAnomalies([], 1.0), list)
    assert detectCostVarianceAnomalies(waves(5), 1.0) == []
    assert detectCostVarianceAnomalies(waves(5, 500), 1.0) == []
    assert detectCostVarianceAnomalies(waves(5, 500, 5000), 1.0, min_history=4) == []


def test_rolling_window_forgets_old_waves():
    # window=3: the 10_000 outlier is still in the window at w03 (median(10_000, 100) = 5050),
    # but by w06 the window holds only clean 100s.
    rows = waves(10_000, 100, 100, 100, 100, 100)
    result = detectCostVarianceAnomalies(rows, 0.5, window=3)
    assert [(a.wave_id, a.baseline, a.signal) for a in result] == [
        ("w03", Decimal("5050"), UNDERSPEND)
    ]
    # w04: median(10_000, 100, 100) = 100 -> clean; w05 and w06 are clean too.
    assert "w04" not in [a.wave_id for a in result]
    assert "w06" not in [a.wave_id for a in result]


def test_window_width_changes_the_baseline():
    # window=1 truncates the history to one wave, so with min_history=2 no wave is
    # ever compared; window=2 gives w04 baseline median(100, 100) = 100.
    rows = waves(100, 100, 100, 250)
    assert detectCostVarianceAnomalies(rows, 1.5, window=1) == []
    assert [
        (a.wave_id, a.baseline)
        for a in detectCostVarianceAnomalies(rows, 1.5, window=2)
    ] == [("w04", Decimal(100))]
    # The same flag appears for any window wide enough to hold two predecessors.
    for width in (2, 3, 10):
        assert [a.wave_id for a in detectCostVarianceAnomalies(rows, 1.5, window=width)] == ["w04"]
        assert detectCostVarianceAnomalies(rows, 1.6, window=width) == []


def test_a_spike_inside_the_window_shifts_later_baselines():
    rows = waves(100, 100, 1000, 100, 250)
    # window=5: w03 (1000) -> baseline median(100, 100) = 100 -> flagged;
    # w04 (100) -> baseline median(100, 100, 1000) = 100 -> clean;
    # w05 (250) -> baseline median(100, 100, 1000, 100) = 100 -> flagged.
    assert [a.wave_id for a in detectCostVarianceAnomalies(rows, 1.0, window=5)] == ["w03", "w05"]
    # window=3 sees the same medians for w04 and w05.
    assert [a.wave_id for a in detectCostVarianceAnomalies(rows, 1.0, window=3)] == ["w03", "w05"]
    # window=2 dilutes the spike at w04 and w05: baseline median(100, 1000) = 550,
    # so 100 (deviation 450 < 550) and 250 (deviation 300 < 550) are clean.
    assert [a.wave_id for a in detectCostVarianceAnomalies(rows, 1.0, window=2)] == ["w03"]


def test_rolling_baseline_recomputes_after_each_wave():
    rows = waves(100, 100, 1000, 100, 100, 100, 100, 100)
    result = detectCostVarianceAnomalies(rows, 1.0, window=2)
    # w03 -> median(100, 100) = 100 -> flagged.
    # w04 -> median(100, 1000) = 550, deviation 450 < 550 -> clean.
    # w05 -> median(1000, 100) = 550, deviation 450 < 550 -> clean.
    # w06 onwards -> median(100, 100) = 100 -> clean.
    assert [a.wave_id for a in result] == ["w03"]


def test_results_are_sorted_by_wave_id_regardless_of_input_order():
    rows = [
        wave("w9", 1000),
        wave("w2", 100),
        wave("w10", 100),
        wave("w1", 100),
        wave("w3", 100),
        wave("w4", 100),
        wave("w5", 100),
    ]
    expected = detectCostVarianceAnomalies(sorted(rows, key=lambda r: r["wave_id"]), 1.0)
    # Text order is w1 < w10 < w2 < w3 < w4 < w5 < w9; w9 is the only outlier.
    assert [a.wave_id for a in expected] == ["w9"]
    for seed in range(5):
        shuffled = rows[:]
        random.Random(seed).shuffle(shuffled)
        assert detectCostVarianceAnomalies(shuffled, 1.0) == expected


def test_flagged_waves_are_returned_in_ascending_wave_id_order():
    rows = waves(100, 100, 100, 500, 900)
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert [a.wave_id for a in result] == ["w04", "w05"]
    assert all(a.signal == OVERSPEND for a in result)


def test_every_detected_wave_is_reported():
    rows = waves(100, 100, 10_000, 100, 100, 10_000, 100)
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert [a.wave_id for a in result] == ["w03", "w06"]


def test_signals_match_deviation_direction():
    rows = waves(100, 100, 400, 100, 100, 40)
    result = {a.wave_id: a for a in detectCostVarianceAnomalies(rows, 0.1)}
    # w03 (400 vs 100) is above its baseline; w06 sees median(400, 100, 100) = 100, so 40 is below.
    assert set(result) == {"w03", "w06"}
    assert result["w03"].signal == OVERSPEND and result["w03"].deviation > 0
    assert result["w06"].signal == UNDERSPEND and result["w06"].deviation < 0
    assert result["w06"].baseline == Decimal(100)


# --- modes: uncertainty vs pct_deviation ------------------------------------


def test_pct_deviation_threshold_expresses_percent_off_baseline():
    rows = waves(100, 100, 100, 124, 126, 74, 76)
    # w04: baseline median(100, 100, 100) = 100, +24% -> below 25.
    # w05: baseline median(100, 100, 100, 124) = 100, +26% -> flagged.
    # w06: baseline median(100, 100, 100, 124, 126) = 100, -26% -> flagged.
    # w07: baseline median(100, 100, 124, 126, 74) = 100, -24% -> below 25.
    result = detectCostVarianceAnomalies(rows, 25, mode=PCT_DEVIATION)
    assert [(a.wave_id, a.signal, a.deviation_pct) for a in result] == [
        ("w05", OVERSPEND, Decimal("26.000000")),
        ("w06", UNDERSPEND, Decimal("-26.000000")),
    ]
    assert all(a.threshold == Decimal("25") for a in result)
    # The same numeric threshold in uncertainty mode (25x the baseline) flags nothing.
    assert detectCostVarianceAnomalies(rows, 25) == []


def test_pct_deviation_boundary_is_inclusive_and_not_rounded_first():
    rows = waves(100, 100, 100)
    assert [
        a.wave_id
        for a in detectCostVarianceAnomalies(rows + [wave("w04", 125)], 25, mode=PCT_DEVIATION)
    ] == ["w04"]
    # 24.999999% stays below the bound: the percentage is not rounded to 25 first.
    assert detectCostVarianceAnomalies(rows + [wave("w04", 124.999999)], 25, mode=PCT_DEVIATION) == []
    # Exactly 25% below.
    assert [
        a.wave_id
        for a in detectCostVarianceAnomalies(rows + [wave("w04", 75)], 25, mode=PCT_DEVIATION)
    ] == ["w04"]
    assert detectCostVarianceAnomalies(rows + [wave("w04", 75.000001)], 25, mode=PCT_DEVIATION) == []


def test_pct_deviation_mode_ignores_baseline_magnitude():
    small = waves(10_000, 10_000, 15_000)
    large = waves(100, 100, 150)
    for rows in (small, large):
        result = detectCostVarianceAnomalies(rows, 50, mode=PCT_DEVIATION)
        assert [a.wave_id for a in result] == ["w03"]
        assert result[0].deviation_pct == Decimal("50.000000")
        assert result[0].signal == OVERSPEND
    # A relative threshold at 1.0x sees a 50% deviation as clean for both baselines.
    assert detectCostVarianceAnomalies(small, 1.0) == []
    assert detectCostVarianceAnomalies(large, 1.0) == []
    # At 0.4x both are flagged: 50% is above 40% of any baseline.
    assert [a.wave_id for a in detectCostVarianceAnomalies(small, 0.4)] == ["w03"]
    assert [a.wave_id for a in detectCostVarianceAnomalies(large, 0.4)] == ["w03"]


def test_pct_deviation_zero_threshold_flags_every_comparable_wave():
    # A zero threshold makes the bound zero; the inclusive comparison (>=) flags even
    # a zero deviation, and the blank-deviation signal is underspend.
    steady = waves(100, 100, 100, 100, 100)
    assert [(a.wave_id, a.signal) for a in detectCostVarianceAnomalies(steady, 0, mode=PCT_DEVIATION)] == [
        ("w03", UNDERSPEND),
        ("w04", UNDERSPEND),
        ("w05", UNDERSPEND),
    ]
    assert all(a.deviation == 0 for a in detectCostVarianceAnomalies(steady, 0, mode=PCT_DEVIATION))
    rows = waves(100, 100, 100, 100.000001, 99.999999)
    result = detectCostVarianceAnomalies(rows, 0, mode=PCT_DEVIATION)
    # w04: +0.000001% above 100; w05: baseline median(100, 100, 100.000001) = 100, -0.000001% below.
    assert [(a.wave_id, a.signal) for a in result] == [
        ("w03", UNDERSPEND),
        ("w04", OVERSPEND),
        ("w05", UNDERSPEND),
    ]


def test_pct_deviation_zero_baseline_never_flags():
    rows = [wave("a", 0), wave("b", 0), wave("c", 50)]
    assert detectCostVarianceAnomalies(rows, 25, mode=PCT_DEVIATION) == []
    assert detectCostVarianceAnomalies(rows, 0, mode=PCT_DEVIATION) == []


def test_zero_threshold_in_uncertainty_mode_flags_any_change_from_baseline():
    steady = waves(100, 100, 100, 100, 100)
    # With threshold 0 the bound is 0 and an equal cost still satisfies deviation >= 0,
    # but the signal of a zero deviation is underspend (deviation is not > 0).
    assert [a.wave_id for a in detectCostVarianceAnomalies(steady, 0)] == ["w03", "w04", "w05"]
    rows = waves(100, 100, 100, 100.5)
    result = detectCostVarianceAnomalies(rows, 0)
    assert [(a.wave_id, a.signal) for a in result] == [
        ("w03", UNDERSPEND),
        ("w04", OVERSPEND),
    ]
    assert all(a.threshold == Decimal(0) for a in result)


def test_mode_constants_are_exported_and_distinct():
    assert UNCERTAINTY == "uncertainty"
    assert PCT_DEVIATION == "pct_deviation"
    assert set(MODES) == {UNCERTAINTY, PCT_DEVIATION}
    assert set(SIGNALS) == {OVERSPEND, UNDERSPEND}
    assert OVERSPEND != UNDERSPEND


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies(waves(1, 2, 3), 1.0, mode="bogus")
    with pytest.raises(TypeError):
        detectCostVarianceAnomalies(waves(1, 2, 3), 1.0, mode=1)


def test_mode_defaults_to_uncertainty():
    rows = waves(100, 100, 250)
    assert detectCostVarianceAnomalies(rows, 1.0) == detectCostVarianceAnomalies(
        rows, 1.0, mode=UNCERTAINTY
    )


# --- zero baselines ---------------------------------------------------------


def test_zero_baseline_uses_the_absolute_unit():
    # A zero baseline cannot be scaled, so the deviation is compared against
    # threshold * ZERO_BASELINE_UNIT instead.
    assert ZERO_BASELINE_UNIT == Decimal("1.0")
    rows = [wave("a", 0), wave("b", 0), wave("c", 1)]
    assert detectCostVarianceAnomalies(rows, 1.0) == [
        CostVarianceAnomaly(
            wave_id="c",
            settled_cost=Decimal(1),
            baseline=Decimal(0),
            deviation=Decimal(1),
            deviation_pct=None,
            signal=OVERSPEND,
            threshold=Decimal("1.0"),
        )
    ]
    # Just below the unit leaves the wave unflagged...
    assert detectCostVarianceAnomalies([wave("a", 0), wave("b", 0), wave("c", Decimal("0.999"))], 1.0) == []
    # ...while a smaller threshold scales the bound down.
    assert [
        a.wave_id
        for a in detectCostVarianceAnomalies(
            [wave("a", 0), wave("b", 0), wave("c", Decimal("0.6"))], 0.5
        )
    ] == ["c"]
    assert (
        detectCostVarianceAnomalies(
            [wave("a", 0), wave("b", 0), wave("c", Decimal("0.49"))], 0.5
        )
        == []
    )


def test_zero_baseline_anomaly_has_no_percentage():
    rows = [wave("a", 0), wave("b", 0), wave("c", 5)]
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert result == [
        CostVarianceAnomaly(
            wave_id="c",
            settled_cost=Decimal(5),
            baseline=Decimal(0),
            deviation=Decimal(5),
            deviation_pct=None,
            signal=OVERSPEND,
            threshold=Decimal("1.0"),
        )
    ]


def test_negative_zero_is_treated_as_zero():
    rows = [wave("a", -0.0), wave("b", -0.0), wave("c", 5.0)]
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert len(result) == 1
    assert result[0].baseline == Decimal(0)
    assert result[0].deviation == Decimal(5)
    assert result[0].deviation_pct is None
    # A negative threshold-like cost is still rejected even when written -0.0's cousin.
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies([wave("a", -0.001)], 1.0)


# --- numeric types ----------------------------------------------------------


def test_float_costs_are_compared_exactly_through_repr():
    # Naive float arithmetic gives 0.1 + 0.2 == 0.30000000000000004; through
    # repr the values are exactly Decimal("0.1"), Decimal("0.2"), Decimal("0.3").
    rows = [wave("a", 0.1), wave("b", 0.2), wave("c", 0.3)]
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert result == [
        CostVarianceAnomaly(
            wave_id="c",
            settled_cost=Decimal("0.3"),
            baseline=Decimal("0.15"),
            deviation=Decimal("0.15"),
            deviation_pct=Decimal("100.000000"),
            signal=OVERSPEND,
            threshold=Decimal("1.0"),
        )
    ]


def test_int_float_and_decimal_costs_are_equivalent():
    rows_int = waves(100, 100, 250)
    rows_float = waves(100.0, 100.0, 250.0)
    rows_dec = waves(Decimal("100"), Decimal("100.00"), Decimal("250.000"))
    base = detectCostVarianceAnomalies(rows_int, 1.0)
    assert detectCostVarianceAnomalies(rows_float, 1.0) == base
    assert detectCostVarianceAnomalies(rows_dec, 1.0) == base
    assert base[0].settled_cost == Decimal("250")
    assert base[0].baseline == Decimal("100")


def test_threshold_accepts_int_float_and_decimal():
    rows = waves(100, 100, 151)
    for threshold in (0.5, Decimal("0.5"), Decimal("0.500")):
        result = detectCostVarianceAnomalies(rows, threshold)
        assert len(result) == 1
        assert result[0].threshold == Decimal("0.5")
    assert detectCostVarianceAnomalies(rows, 1) == []  # 151 is only 51% above 100
    assert detectCostVarianceAnomalies(waves(100, 100, 220), 1)[0].threshold == Decimal(1)
    assert detectCostVarianceAnomalies(waves(100, 100, 150), Decimal("0.5"))[0].deviation == Decimal(50)
    assert detectCostVarianceAnomalies(waves(100, 100, 149), 0.5) == []


def test_percentage_is_rounded_half_up_to_six_places():
    # baseline 3, deviation 4 -> 4/3*100 = 133.333333...
    result = detectCostVarianceAnomalies(waves(3, 3, 7), 1.0)
    assert result[0].deviation_pct == Decimal("133.333333")
    # baseline 3, deviation -2 -> -66.666666... rounds away from zero.
    result = detectCostVarianceAnomalies(waves(3, 3, 1), 0.5)
    assert result[0].deviation_pct == Decimal("-66.666667")
    # Half-up rather than half-even: a deviation of 0.0000025% rounds up to 0.000003%.
    rows = [wave("a", 1_000_000), wave("b", 1_000_000), wave("c", Decimal("1000000.025"))]
    assert detectCostVarianceAnomalies(rows, 0.0)[0].deviation_pct == Decimal("0.000003")
    assert PCT_PLACES == 6
    assert ROUNDING == decimal.ROUND_HALF_UP


def test_extreme_exponents_do_not_overflow():
    # Magnitudes at the edge of Decimal's exponent range still compare exactly.
    huge = Decimal("1e1000000")
    rows = [wave("a", huge), wave("b", huge), wave("c", Decimal("3e1000000"))]
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert [(a.wave_id, a.deviation_pct) for a in result] == [("c", Decimal("200.000000"))]
    tiny = Decimal("1e-1000000")
    rows = [wave("a", tiny), wave("b", tiny), wave("c", Decimal("5e-1000000"))]
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert [(a.wave_id, a.deviation_pct) for a in result] == [("c", Decimal("400.000000"))]


def test_huge_and_tiny_costs_do_not_overflow():
    huge = Decimal("1e30")
    rows = [wave("a", huge), wave("b", huge), wave("c", huge * 3)]
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert [a.wave_id for a in result] == ["c"]
    assert result[0].deviation == huge * 2
    assert result[0].deviation_pct == Decimal("200.000000")

    tiny = Decimal("1e-20")
    rows = [wave("a", tiny), wave("b", tiny), wave("c", tiny * 5)]
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert [a.wave_id for a in result] == ["c"]
    assert result[0].deviation_pct == Decimal("400.000000")


def test_large_integers_stay_exact():
    big = 10**40
    # A one-unit deviation is negligible against a 10**40 baseline: not flagged at 1.0x...
    assert detectCostVarianceAnomalies(waves(big, big, big + 1), 1.0) == []
    # ...but the deviation itself is exact, so a tiny threshold still sees it.
    result = detectCostVarianceAnomalies(waves(big, big, big + 1), Decimal("1e-50"))
    assert result == [
        CostVarianceAnomaly(
            wave_id="w03",
            settled_cost=Decimal(big + 1),
            baseline=Decimal(big),
            deviation=Decimal(1),
            deviation_pct=Decimal("0.000000"),
            signal=OVERSPEND,
            threshold=Decimal("1e-50"),
        )
    ]
    # A deviation as large as the baseline itself is flagged at 1.0x.
    assert [a.wave_id for a in detectCostVarianceAnomalies(waves(big, big, big * 3), 1.0)] == ["w03"]


# --- decimal context independence -------------------------------------------


def test_results_do_not_depend_on_global_decimal_context():
    rows = waves(100, 100, 250, 3, 7)
    # w03: 250 vs baseline median(100, 100) = 100 -> +150%.
    # w04: 3 vs baseline median(100, 100, 250) = 100 -> -97%.
    # w05: 7 vs baseline median(100, 100, 250, 3) = 100 -> -93%.
    expected = detectCostVarianceAnomalies(rows, 1.0)
    assert [(a.wave_id, a.deviation_pct) for a in expected] == [
        ("w03", Decimal("150.000000")),
    ]
    for prec, rounding, emax, emin in (
        (3, decimal.ROUND_FLOOR, 999999, -999999),
        (1, decimal.ROUND_CEILING, 999999, -999999),
        (2, decimal.ROUND_HALF_EVEN, 10, -10),
        (1, decimal.ROUND_FLOOR, 6, -6),
    ):
        with decimal.localcontext() as ctx:
            ctx.prec = prec
            ctx.rounding = rounding
            ctx.Emax = emax
            ctx.Emin = emin
            assert detectCostVarianceAnomalies(rows, 1.0) == expected


def test_extreme_magnitudes_survive_hostile_decimal_context():
    rows = [
        wave("w01", Decimal("1e30")),
        wave("w02", Decimal("1e30")),
        wave("w03", Decimal("3e30")),
        wave("w04", Decimal("2")),
    ]
    # Relative mode: w03 is 200% above its 1e30 baseline. w04 (2) is nearly 100%
    # below it, yet its absolute deviation (1e30 - 2) is a hair under 1.0x the
    # baseline, so the inclusive relative bound does not catch it.
    expected = detectCostVarianceAnomalies(rows, 1.0)
    assert [(a.wave_id, a.deviation_pct) for a in expected] == [
        ("w03", Decimal("200.000000")),
    ]
    assert expected[0].baseline == Decimal("1e30")
    assert expected[0].deviation == Decimal("2e30")
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = decimal.ROUND_FLOOR
        ctx.Emax = 10
        ctx.Emin = -10
        assert detectCostVarianceAnomalies(rows, 1.0) == expected
    # Percentage mode compares 100% deviations directly, so it catches w04 too.
    pct = detectCostVarianceAnomalies(rows, 25, mode=PCT_DEVIATION)
    assert [(a.wave_id, a.deviation_pct, a.signal) for a in pct] == [
        ("w03", Decimal("200.000000"), OVERSPEND),
        ("w04", Decimal("-100.000000"), UNDERSPEND),
    ]
    with decimal.localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = decimal.ROUND_FLOOR
        ctx.Emax = 10
        ctx.Emin = -10
        assert detectCostVarianceAnomalies(rows, 25, mode=PCT_DEVIATION) == pct


# --- record forms and purity ------------------------------------------------


def test_mapping_object_and_dataclass_records_are_equivalent():
    mapping_rows = waves(100, 100, 250)
    object_rows = [Wave(w["wave_id"], w["settled_cost"]) for w in mapping_rows]
    dataclass_rows = [
        FrozenWave(w["wave_id"], Decimal(str(w["settled_cost"]))) for w in mapping_rows
    ]
    expected = detectCostVarianceAnomalies(mapping_rows, 1.0)
    assert detectCostVarianceAnomalies(object_rows, 1.0) == expected
    assert detectCostVarianceAnomalies(dataclass_rows, 1.0) == expected


def test_extra_fields_are_ignored_and_inputs_are_not_mutated():
    rows = [wave("a", 100, note="x"), wave("b", 100, private="secret"), wave("c", 250, budget=1)]
    before = copy.deepcopy(rows)
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert [a.wave_id for a in result] == ["c"]
    assert rows == before
    fields = dataclasses.asdict(result[0])
    assert "private" not in fields and "budget" not in fields
    assert set(fields) == {
        "wave_id",
        "settled_cost",
        "baseline",
        "deviation",
        "deviation_pct",
        "signal",
        "threshold",
    }
    object_rows = [Wave("a", 100, {"secret": "x"}), Wave("b", 100), Wave("c", 250)]
    assert [a.wave_id for a in detectCostVarianceAnomalies(object_rows, 1.0)] == ["c"]
    assert object_rows[0].secret == "x"


def test_single_use_iterables_are_consumed_once():
    rows = waves(100, 100, 250)
    expected = detectCostVarianceAnomalies(rows, 1.0)
    assert detectCostVarianceAnomalies(iter(rows), 1.0) == expected
    assert detectCostVarianceAnomalies((r for r in rows), 1.0) == expected


def test_integer_wave_ids_are_accepted_and_kept_verbatim():
    # Text order is "1" < "2" < "3" < "4": integer id 4 is returned as given.
    rows = [wave(3, 100), wave(1, 500), wave(2, 250), wave(4, 1000)]
    result = detectCostVarianceAnomalies(rows, 1.0)
    # "2" -> baseline median(500) + ... no: predecessors of "2" are "1" only -> no baseline.
    # "3" -> baseline median(500, 250) = 375, deviation 275 < 375 -> clean.
    # "4" -> baseline median(500, 250, 100) = 250, deviation 750 >= 250 -> flagged.
    assert [a.wave_id for a in result] == [4]
    assert isinstance(result[0].wave_id, int)
    assert result[0].settled_cost == Decimal(1000)


def test_mixed_identifier_types_order_by_text_form():
    # Text order is "10" < "9" < "b": "10" and "9" establish the baseline for "b".
    rows = [wave("b", 100), wave("9", 500), wave(10, 100)]
    assert detectCostVarianceAnomalies(rows, 1.0) == []
    rows = [wave("b", 500), wave("9", 100), wave(10, 100)]
    result = detectCostVarianceAnomalies(rows, 1.0)
    assert [(a.wave_id, a.baseline, a.signal) for a in result] == [("b", Decimal(100), OVERSPEND)]


def test_anomaly_is_frozen_and_hashable():
    anomaly = detectCostVarianceAnomalies(waves(100, 100, 250), 1.0)[0]
    assert dataclasses.is_dataclass(anomaly)
    with pytest.raises(dataclasses.FrozenInstanceError):
        anomaly.wave_id = "x"
    clone = CostVarianceAnomaly(**dataclasses.asdict(anomaly))
    assert clone == anomaly
    assert hash(clone) == hash(anomaly)


def test_signature_defaults_match_module_constants():
    params = inspect.signature(detectCostVarianceAnomalies).parameters
    assert params["threshold"].default == DEFAULT_THRESHOLD
    assert params["window"].default == DEFAULT_WINDOW
    assert params["min_history"].default == MIN_HISTORY
    assert params["mode"].default == UNCERTAINTY
    assert params["threshold"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert params["window"].kind == inspect.Parameter.KEYWORD_ONLY
    assert params["min_history"].kind == inspect.Parameter.KEYWORD_ONLY
    assert params["mode"].kind == inspect.Parameter.KEYWORD_ONLY


# --- validation: rows -------------------------------------------------------


@pytest.mark.parametrize("rows", [None, 5, 2.5, "abc", b"abc", {"wave_id": "a", "settled_cost": 1}])
def test_rows_must_be_an_iterable_of_mappings_or_objects(rows):
    with pytest.raises(TypeError):
        detectCostVarianceAnomalies(rows, 1.0)


@pytest.mark.parametrize("record", [None, 3, "wave", [("wave_id", "a")], True, Decimal("1"), b"x"])
def test_each_record_must_be_a_mapping_or_object(record):
    with pytest.raises(TypeError):
        detectCostVarianceAnomalies([record], 1.0)


def test_missing_fields_raise_value_error():
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies([{"settled_cost": 1}], 1.0)
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies([{"wave_id": "a"}], 1.0)
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies([object()], 1.0)


@pytest.mark.parametrize("bad_id", ["", "   ", "\t\n"])
def test_blank_wave_ids_are_rejected(bad_id):
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies([wave(bad_id, 1)], 1.0)


@pytest.mark.parametrize("bad_id", [None, True, 1.5, Decimal("1"), ("a",), b"a"])
def test_non_string_wave_ids_are_rejected(bad_id):
    with pytest.raises(TypeError):
        detectCostVarianceAnomalies([wave(bad_id, 1)], 1.0)


def test_duplicate_wave_ids_are_rejected():
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies([wave("a", 1), wave("a", 2)], 1.0)
    # Numeric identifiers are unique on their text form as well.
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies([wave(1, 1), wave("1", 2)], 1.0)


@pytest.mark.parametrize("bad_cost", [None, "1.0", True, False, [1], {"x": 1}, complex(1, 2)])
def test_non_numeric_costs_are_rejected(bad_cost):
    with pytest.raises(TypeError):
        detectCostVarianceAnomalies([wave("a", bad_cost)], 1.0)


@pytest.mark.parametrize(
    "bad_cost",
    [-1, -0.5, Decimal("-0.0001"), math.nan, math.inf, -math.inf, Decimal("NaN"), Decimal("Infinity")],
)
def test_negative_or_non_finite_costs_are_rejected(bad_cost):
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies([wave("a", bad_cost)], 1.0)


def test_every_cost_is_validated_even_when_not_compared():
    # Validation covers the first waves too, before any baseline exists.
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies([wave("a", 1), wave("b", -1), wave("c", 1), wave("d", 1)], 1.0)
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies([wave("a", 1), wave("b", 1), wave("c", math.nan)], 1.0)


# --- validation: parameters -------------------------------------------------


@pytest.mark.parametrize("bad_threshold", [None, "1.0", True, False, [], {}])
def test_threshold_must_be_a_number(bad_threshold):
    with pytest.raises(TypeError):
        detectCostVarianceAnomalies(waves(1, 2, 3), bad_threshold)


@pytest.mark.parametrize(
    "bad_threshold", [-1, -0.001, Decimal("-1"), math.nan, math.inf, Decimal("Infinity")]
)
def test_threshold_must_be_finite_and_non_negative(bad_threshold):
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies(waves(1, 2, 3), bad_threshold)


@pytest.mark.parametrize("bad_window", [0, -1, -10])
def test_window_must_be_positive(bad_window):
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies(waves(1, 2, 3), 1.0, window=bad_window)


@pytest.mark.parametrize("bad_window", [1.5, "5", None, True, False])
def test_window_must_be_an_int(bad_window):
    with pytest.raises(TypeError):
        detectCostVarianceAnomalies(waves(1, 2, 3), 1.0, window=bad_window)


@pytest.mark.parametrize("bad_history", [0, -1])
def test_min_history_must_be_positive(bad_history):
    with pytest.raises(ValueError):
        detectCostVarianceAnomalies(waves(1, 2, 3), 1.0, min_history=bad_history)


@pytest.mark.parametrize("bad_history", [1.0, "2", None, True, False])
def test_min_history_must_be_an_int(bad_history):
    with pytest.raises(TypeError):
        detectCostVarianceAnomalies(waves(1, 2, 3), 1.0, min_history=bad_history)


def test_parameters_are_validated_before_rows_are_consumed():
    consumed = []

    def generator():
        consumed.append(True)
        yield wave("a", 1)
        raise AssertionError("rows should not be consumed when parameters are invalid")

    for kwargs in (
        {"threshold": -1},
        {"threshold": 1.0, "window": 0},
        {"threshold": 1.0, "min_history": 0},
        {"threshold": 1.0, "mode": "nope"},
    ):
        with pytest.raises(ValueError):
            detectCostVarianceAnomalies(generator(), **kwargs)
    with pytest.raises(TypeError):
        detectCostVarianceAnomalies(generator(), "not a number")
    assert consumed == []


def test_min_history_larger_than_window_never_flags():
    rows = waves(1, 1000, 1000, 1000, 1000, 1000)
    assert detectCostVarianceAnomalies(rows, 0.1, window=2, min_history=3) == []
    # Once the window is wide enough to hold min_history waves, flags appear:
    # w04 -> baseline median(100, 100, 100) = 100, deviation 900 >= 10.
    rows = waves(100, 100, 100, 1000)
    assert [
        a.wave_id for a in detectCostVarianceAnomalies(rows, 0.1, window=3, min_history=3)
    ] == ["w04"]


# --- determinism and report-level invariants --------------------------------


def test_repeated_calls_are_stable():
    rows = waves(100, 100, 250, 50, 90, 95, 400)
    first = detectCostVarianceAnomalies(rows, 1.0)
    for _ in range(3):
        assert detectCostVarianceAnomalies(rows, 1.0) == first


def test_flagged_waves_are_a_subset_of_inputs_in_id_order():
    values = [100, 100, 500, 100, 10, 100, 1000, 100, 100]
    rows = [wave(f"id-{i:03d}", v) for i, v in enumerate(values)]
    result = detectCostVarianceAnomalies(rows, 1.0)
    ids = [a.wave_id for a in result]
    assert ids == sorted(ids)
    assert set(ids) <= {r["wave_id"] for r in rows}
    assert all(a.signal in SIGNALS for a in result)
    for anomaly in result:
        assert abs(anomaly.deviation) >= anomaly.threshold * anomaly.baseline
        assert anomaly.deviation == anomaly.settled_cost - anomaly.baseline
        assert anomaly.deviation_pct is not None
        assert abs(
            anomaly.deviation_pct - anomaly.deviation * 100 / anomaly.baseline
        ) < Decimal("0.000001")
