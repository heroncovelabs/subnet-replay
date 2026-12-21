import math

import pytest

from subnet_replay.teutonic_metric_threshold_gate import (
    BUCKET_MIN_COUNT,
    METRIC_FLOOR,
    SIGNATURE,
    WEIGHTED_SCORE,
    ZERO_REGRESSION,
    GateConfig,
    evaluate_metric_threshold_gate,
    render_markdown,
)

CANDIDATE = {"accuracy": 0.9, "coverage": 0.6, "latency_score": 0.5}
BASELINE = {"accuracy": 0.85, "coverage": 0.6, "latency_score": 0.7}


def full_config(**overrides):
    params = {
        "metric_weights": {"accuracy": 3.0, "coverage": 1.0},
        "weighted_score_floor": 0.8,
        "metric_floors": {"coverage": 0.5},
        "zero_regression_metrics": ("accuracy", "coverage"),
        "bucket_min_counts": {"public repo": 10, "private repo": 5},
    }
    params.update(overrides)
    return GateConfig(**params)


def evaluate(config=None, candidate=CANDIDATE, baseline=BASELINE, counts=None):
    if counts is None:
        counts = {"public repo": 12, "private repo": 5}
    return evaluate_metric_threshold_gate(
        candidate, config or full_config(), baseline_metrics=baseline, bucket_counts=counts
    )


def test_all_checks_pass_in_stable_order():
    result = evaluate()
    assert result.passed
    assert result.failures == ()
    assert result.weighted_score == pytest.approx(0.825)
    assert [(c.kind, c.subject) for c in result.checks] == [
        (WEIGHTED_SCORE, "weighted"),
        (METRIC_FLOOR, "coverage"),
        (ZERO_REGRESSION, "accuracy"),
        (ZERO_REGRESSION, "coverage"),
        (BUCKET_MIN_COUNT, "private repo"),
        (BUCKET_MIN_COUNT, "public repo"),
    ]


def test_weighted_score_below_floor_fails():
    result = evaluate(full_config(weighted_score_floor=0.83))
    assert not result.passed
    assert [(c.kind, c.subject) for c in result.failures] == [(WEIGHTED_SCORE, "weighted")]


def test_weighted_score_floor_is_inclusive():
    config = GateConfig(metric_weights={"a": 1.0, "b": 1.0}, weighted_score_floor=0.5)
    assert evaluate_metric_threshold_gate({"a": 0.25, "b": 0.75}, config).passed


def test_weighted_score_ignores_unweighted_metrics():
    config = GateConfig(metric_weights={"accuracy": 2}, weighted_score_floor=0.9)
    result = evaluate_metric_threshold_gate(CANDIDATE, config)
    assert result.passed
    assert result.weighted_score == 0.9


def test_metric_floor_failure():
    result = evaluate(candidate={**CANDIDATE, "coverage": 0.49, "accuracy": 1.0})
    assert [(c.kind, c.subject) for c in result.failures] == [
        (METRIC_FLOOR, "coverage"),
        (ZERO_REGRESSION, "coverage"),
    ]


def test_zero_regression_rejects_any_decrease():
    result = evaluate(candidate={**CANDIDATE, "accuracy": math.nextafter(0.85, 0.0)}, baseline=BASELINE)
    failures = result.failures
    assert (ZERO_REGRESSION, "accuracy") in [(c.kind, c.subject) for c in failures]
    regression = next(c for c in failures if c.kind == ZERO_REGRESSION)
    assert regression.required == 0.85


def test_zero_regression_allows_equal_and_improved():
    config = GateConfig(zero_regression_metrics=("accuracy", "coverage"))
    result = evaluate_metric_threshold_gate(CANDIDATE, config, baseline_metrics=BASELINE)
    assert result.passed
    assert result.weighted_score is None


def test_zero_regression_only_checks_listed_metrics():
    config = GateConfig(zero_regression_metrics=("accuracy",))
    assert evaluate_metric_threshold_gate(CANDIDATE, config, baseline_metrics=BASELINE).passed


def test_bucket_min_count_failure_and_missing_bucket_counts_as_zero():
    result = evaluate(counts={"public repo": 9})
    assert [(c.subject, c.observed, c.required) for c in result.failures] == [
        ("private repo", 0, 5),
        ("public repo", 9, 10),
    ]


def test_bucket_min_count_without_counts_mapping():
    config = GateConfig(bucket_min_counts={"Graded": 1})
    result = evaluate_metric_threshold_gate({}, config)
    assert not result.passed
    assert result.failures[0].observed == 0


def test_zero_minimum_bucket_passes_when_absent():
    config = GateConfig(bucket_min_counts={"Graded": 0})
    assert evaluate_metric_threshold_gate({}, config, bucket_counts={}).passed


def test_result_is_deterministic_across_input_ordering():
    reordered_candidate = dict(reversed(list(CANDIDATE.items())))
    reordered_counts = {"private repo": 5, "public repo": 12}
    assert evaluate() == evaluate(candidate=reordered_candidate, counts=reordered_counts)


def test_render_markdown_reports_status_and_signature():
    passing = render_markdown(evaluate())
    assert passing.startswith("### SN3 Teutonic metric threshold gate: PASS\n")
    assert passing.rstrip().endswith(f"-- {SIGNATURE}")
    assert SIGNATURE == "The Ormas team"
    failing = render_markdown(evaluate(counts={"public repo": 1, "private repo": 5}))
    assert "FAIL" in failing.splitlines()[0]
    assert "| bucket_min_count | public repo | 1 | >= 10 | **FAIL** |" in failing


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"metric_weights": {"accuracy": 0}}, ValueError),
        ({"metric_weights": {"accuracy": -1.0}}, ValueError),
        ({"metric_weights": {"accuracy": math.inf}}, ValueError),
        ({"metric_weights": {"accuracy": True}}, TypeError),
        ({"metric_weights": {"": 1.0}}, ValueError),
        ({"metric_weights": [("accuracy", 1.0)]}, TypeError),
        ({"weighted_score_floor": math.nan}, ValueError),
        ({"weighted_score_floor": "0.5"}, TypeError),
        ({"metric_floors": {"coverage": None}}, TypeError),
        ({"zero_regression_metrics": ["accuracy"]}, TypeError),
        ({"zero_regression_metrics": ("accuracy", "accuracy")}, ValueError),
        ({"zero_regression_metrics": (3,)}, ValueError),
        ({"bucket_min_counts": {"public repo": -1}}, ValueError),
        ({"bucket_min_counts": {"public repo": 1.5}}, TypeError),
        ({"bucket_min_counts": {"public repo": False}}, TypeError),
    ],
)
def test_invalid_config_rejected(overrides, error):
    with pytest.raises(error):
        full_config(**overrides)


def test_empty_config_rejected():
    with pytest.raises(ValueError, match="at least one check"):
        GateConfig()


def test_config_must_be_gate_config():
    with pytest.raises(TypeError):
        evaluate_metric_threshold_gate(CANDIDATE, {"metric_weights": {"accuracy": 1.0}})


@pytest.mark.parametrize(
    "candidate, error",
    [
        ({"accuracy": 0.9}, ValueError),
        ({**CANDIDATE, "accuracy": math.nan}, ValueError),
        ({**CANDIDATE, "accuracy": "high"}, TypeError),
        ([("accuracy", 0.9)], TypeError),
    ],
)
def test_invalid_candidate_metrics_rejected(candidate, error):
    with pytest.raises(error):
        evaluate(candidate=candidate)


def test_missing_baseline_rejected():
    with pytest.raises(ValueError, match="baseline_metrics is required"):
        evaluate(baseline=None)


def test_baseline_missing_metric_rejected():
    with pytest.raises(ValueError, match="baseline_metrics is missing required metrics: coverage"):
        evaluate(baseline={"accuracy": 0.8})


@pytest.mark.parametrize(
    "counts, error",
    [
        ({"public repo": -1}, ValueError),
        ({"public repo": 2.0}, TypeError),
        ({"public repo": True}, TypeError),
        ({None: 3}, ValueError),
        ([("public repo", 3)], TypeError),
    ],
)
def test_invalid_bucket_counts_rejected(counts, error):
    with pytest.raises(error):
        evaluate(counts=counts)
