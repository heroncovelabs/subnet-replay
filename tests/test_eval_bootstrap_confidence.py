import random

import pytest

from subnet_replay.eval_bootstrap_confidence import (
    BootstrapDeltaResult,
    bootstrap_pass_rate_delta,
    format_bootstrap_summary,
)


def _outcomes(passed, total):
    return [True] * passed + [False] * (total - passed)


def test_observed_rates_and_delta():
    result = bootstrap_pass_rate_delta(_outcomes(6, 10), _outcomes(16, 20), resamples=200)
    assert result.baseline_label == "public repo"
    assert result.candidate_label == "private repo"
    assert (result.baseline_passed, result.baseline_total) == (6, 10)
    assert (result.candidate_passed, result.candidate_total) == (16, 20)
    assert result.baseline_pass_rate == pytest.approx(0.6)
    assert result.candidate_pass_rate == pytest.approx(0.8)
    assert result.delta == pytest.approx(0.2)
    assert result.ci_lower <= result.delta <= result.ci_upper
    assert result.resamples == 200 and result.seed == 0 and result.confidence == 0.95


def test_same_seed_is_deterministic_and_order_independent():
    baseline = _outcomes(30, 50)
    candidate = _outcomes(35, 50)
    first = bootstrap_pass_rate_delta(baseline, candidate, resamples=500, seed=7)
    shuffled_baseline = list(baseline)
    random.Random(1).shuffle(shuffled_baseline)
    second = bootstrap_pass_rate_delta(shuffled_baseline, iter(candidate), resamples=500, seed=7)
    assert first == second


def test_does_not_touch_global_random_state():
    random.seed(123)
    expected = random.random()
    random.seed(123)
    bootstrap_pass_rate_delta(_outcomes(3, 5), _outcomes(4, 5), resamples=50)
    assert random.random() == expected


def test_different_seeds_change_interval():
    baseline = _outcomes(20, 40)
    candidate = _outcomes(25, 40)
    a = bootstrap_pass_rate_delta(baseline, candidate, resamples=300, seed=1)
    b = bootstrap_pass_rate_delta(baseline, candidate, resamples=300, seed=2)
    assert a.delta == b.delta
    assert (a.ci_lower, a.ci_upper) != (b.ci_lower, b.ci_upper)


def test_unanimous_cohorts_give_degenerate_interval():
    result = bootstrap_pass_rate_delta(_outcomes(0, 8), _outcomes(5, 5), resamples=100)
    assert result.delta == 1.0
    assert result.ci_lower == result.ci_upper == 1.0
    assert result.significant and result.direction == "improved"


def test_clear_regression_is_significant():
    result = bootstrap_pass_rate_delta(_outcomes(95, 100), _outcomes(40, 100), resamples=1000, seed=3)
    assert result.ci_upper < 0.0
    assert result.significant and result.direction == "regressed"


def test_identical_cohorts_are_inconclusive():
    result = bootstrap_pass_rate_delta(_outcomes(10, 20), _outcomes(10, 20), resamples=1000, seed=5)
    assert result.delta == 0.0
    assert result.ci_lower < 0.0 < result.ci_upper
    assert not result.significant and result.direction == "inconclusive"


def test_wider_confidence_gives_wider_interval():
    baseline = _outcomes(12, 30)
    candidate = _outcomes(18, 30)
    narrow = bootstrap_pass_rate_delta(baseline, candidate, resamples=800, confidence=0.5, seed=9)
    wide = bootstrap_pass_rate_delta(baseline, candidate, resamples=800, confidence=0.99, seed=9)
    assert wide.ci_lower <= narrow.ci_lower <= narrow.ci_upper <= wide.ci_upper
    assert wide.ci_upper - wide.ci_lower > narrow.ci_upper - narrow.ci_lower


def test_single_resample_collapses_interval():
    result = bootstrap_pass_rate_delta(_outcomes(1, 3), _outcomes(2, 3), resamples=1, seed=4)
    assert result.ci_lower == result.ci_upper


def test_custom_labels_are_stripped():
    result = bootstrap_pass_rate_delta(
        [True], [False], resamples=10, baseline_label=" Graded run A ", candidate_label="Graded run B"
    )
    assert result.baseline_label == "Graded run A"
    assert result.candidate_label == "Graded run B"


def test_to_dict_includes_derived_fields():
    result = bootstrap_pass_rate_delta(_outcomes(0, 4), _outcomes(4, 4), resamples=20)
    data = result.to_dict()
    assert data["significant"] is True
    assert data["direction"] == "improved"
    assert data["baseline_label"] == "public repo"
    assert data["ci_lower"] == result.ci_lower


def test_summary_text():
    result = bootstrap_pass_rate_delta(_outcomes(5, 10), _outcomes(10, 10), resamples=100, seed=2)
    text = format_bootstrap_summary(result)
    assert text.startswith("## Graded pass-rate delta\n")
    assert "- public repo: 5/10 passed (50.00%)" in text
    assert "- private repo: 10/10 passed (100.00%)" in text
    assert "- Delta: +0.5000 (95% CI" in text
    assert "100 resamples, seed 2" in text
    assert text.endswith("-- The Ormas team\n")


def test_summary_rejects_non_result():
    with pytest.raises(TypeError):
        format_bootstrap_summary({"delta": 0.1})


@pytest.mark.parametrize("bad", ["TTF", b"\x01", 5, None])
def test_rejects_non_iterable_cohort(bad):
    with pytest.raises(TypeError, match="baseline"):
        bootstrap_pass_rate_delta(bad, [True])


@pytest.mark.parametrize("bad", [[True, 0], [True, "yes"], [True, None]])
def test_rejects_non_bool_outcome(bad):
    with pytest.raises(TypeError, match=r"candidate\[1\]"):
        bootstrap_pass_rate_delta([True], bad)


def test_rejects_empty_cohort():
    with pytest.raises(ValueError, match="at least one"):
        bootstrap_pass_rate_delta([], [True])


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"resamples": 0}, ValueError),
        ({"resamples": 2.0}, TypeError),
        ({"resamples": True}, TypeError),
        ({"seed": 1.5}, TypeError),
        ({"seed": False}, TypeError),
        ({"confidence": 0}, ValueError),
        ({"confidence": 1.0}, ValueError),
        ({"confidence": float("nan")}, ValueError),
        ({"confidence": "0.9"}, TypeError),
        ({"confidence": True}, TypeError),
        ({"baseline_label": ""}, ValueError),
        ({"candidate_label": 3}, TypeError),
        ({"baseline_label": "private repo"}, ValueError),
    ],
)
def test_rejects_invalid_parameters(kwargs, error):
    with pytest.raises(error):
        bootstrap_pass_rate_delta([True, False], [True], **kwargs)


def test_result_is_frozen():
    result = bootstrap_pass_rate_delta([True], [True], resamples=5)
    assert isinstance(result, BootstrapDeltaResult)
    with pytest.raises(AttributeError):
        result.delta = 1.0  # type: ignore[misc]
