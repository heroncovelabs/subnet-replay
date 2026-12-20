import pytest

from subnet_replay.sn3_pretrain_bpb_plateau_detector import (
    PlateauReport,
    StepEval,
    detect_plateau,
)


def curve(*bpbs, start=100, stride=100):
    return [StepEval(start + i * stride, 2.0 * bpb, bpb) for i, bpb in enumerate(bpbs)]


# --- statuses ---------------------------------------------------------------

def test_improving_curve():
    report = detect_plateau(curve(1.30, 1.25, 1.20, 1.10, 1.05, 1.00))
    assert report == PlateauReport(improved=True, best_step=600, best_bpb=1.00, status="improving")


def test_plateau_curve():
    report = detect_plateau(curve(1.30, 1.002, 1.001, 1.003, 1.000, 1.002, 1.001))
    assert report == PlateauReport(improved=False, best_step=500, best_bpb=1.000, status="plateau")


def test_regressed_curve():
    report = detect_plateau(curve(1.00, 1.01, 1.02, 1.05, 1.06, 1.07))
    assert report == PlateauReport(improved=False, best_step=100, best_bpb=1.00, status="regressed")


def test_drop_exactly_min_drop_counts_as_improved():
    report = detect_plateau(curve(1.0, 1.0, 1.0, 0.995, 0.995, 0.995))
    assert report.improved is True
    assert report.status == "improving"


def test_drop_just_below_min_drop_is_plateau():
    report = detect_plateau(curve(1.0, 1.0, 1.0, 0.996, 0.996, 0.996))
    assert report.improved is False
    assert report.status == "plateau"


def test_regression_just_below_min_drop_is_plateau():
    report = detect_plateau(curve(1.000, 1.000, 1.000, 1.004, 1.004, 1.004))
    assert report.status == "plateau"
    report = detect_plateau(curve(1.000, 1.000, 1.000, 1.005, 1.005, 1.005))
    assert report.status == "regressed"


def test_only_last_two_windows_are_compared():
    # An early big drop does not count once it falls outside the last two windows.
    report = detect_plateau(curve(3.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0), window=2)
    assert report.improved is False
    assert report.status == "plateau"


def test_custom_window_and_min_drop():
    evals = curve(1.0, 0.9, 0.8, 0.7)
    assert detect_plateau(evals, window=2, min_drop=0.2).improved is True
    assert detect_plateau(evals, window=2, min_drop=0.25).improved is False


def test_short_history_cannot_be_improving():
    report = detect_plateau(curve(1.5, 1.2, 1.0, 0.9, 0.8))
    assert report == PlateauReport(improved=False, best_step=500, best_bpb=0.8, status="plateau")


def test_single_eval():
    report = detect_plateau([StepEval(1, 3.2, 1.6)])
    assert report == PlateauReport(improved=False, best_step=1, best_bpb=1.6, status="plateau")


def test_zero_min_drop_counts_flat_as_improved_and_any_rise_as_regressed():
    report = detect_plateau(curve(1.0, 1.0, 1.0, 1.0), window=2, min_drop=0)
    assert report.improved is True
    assert report.status == "improving"
    report = detect_plateau(curve(0.9, 1.0, 1.0, 1.0), window=2, min_drop=0)
    assert report.status == "regressed"


# --- ordering and tie break -------------------------------------------------

def test_best_step_tie_break_prefers_earliest_step():
    evals = [StepEval(300, 2.0, 1.0), StepEval(100, 2.1, 1.0), StepEval(200, 2.2, 1.1)]
    report = detect_plateau(evals, window=1)
    assert report.best_step == 100
    assert report.best_bpb == 1.0


def test_input_order_does_not_matter():
    evals = curve(1.30, 1.25, 1.20, 1.10, 1.05, 1.00)
    assert detect_plateau(list(reversed(evals))) == detect_plateau(evals)
    assert detect_plateau(iter(evals)) == detect_plateau(evals)


def test_deterministic_across_calls():
    evals = curve(1.0, 1.01, 1.02, 1.05, 1.06, 1.07)
    assert detect_plateau(evals) == detect_plateau(evals)


# --- invalid input ----------------------------------------------------------

def test_empty_evals_rejected():
    with pytest.raises(ValueError, match="empty"):
        detect_plateau([])


@pytest.mark.parametrize("step", [0, -1, 1.5, True])
def test_invalid_step_rejected(step):
    with pytest.raises(ValueError, match="step"):
        detect_plateau([StepEval(step, 2.0, 1.0)])


def test_duplicate_step_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        detect_plateau([StepEval(10, 2.0, 1.0), StepEval(10, 2.0, 0.9)])


@pytest.mark.parametrize("field", ["loss", "bpb"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), "1.0", None])
def test_non_finite_metrics_rejected(field, value):
    kwargs = {"step": 1, "loss": 2.0, "bpb": 1.0, field: value}
    with pytest.raises(ValueError, match=field):
        detect_plateau([StepEval(**kwargs)])


def test_non_step_eval_item_rejected():
    with pytest.raises(TypeError):
        detect_plateau([(1, 2.0, 1.0)])


@pytest.mark.parametrize("window", [0, -1, 1.5, True])
def test_invalid_window_rejected(window):
    with pytest.raises(ValueError, match="window"):
        detect_plateau(curve(1.0), window=window)


@pytest.mark.parametrize("min_drop", [-0.001, float("nan"), float("inf"), "0.1"])
def test_invalid_min_drop_rejected(min_drop):
    with pytest.raises(ValueError, match="min_drop"):
        detect_plateau(curve(1.0), min_drop=min_drop)
