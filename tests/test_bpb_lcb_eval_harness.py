import pytest

from subnet_replay.bpb_lcb_eval_harness import (
    EvalSample,
    RegressionVerdict,
    lcb_bpb,
    verify_regression,
)


def _samples(pairs):
    return [EvalSample(f"shard-{i}", bpb, base) for i, (bpb, base) in enumerate(pairs)]


IDENTICAL = _samples([(1.10, 1.10), (0.95, 0.95), (1.32, 1.32), (1.01, 1.01)])
REGRESSION = _samples([(1.25, 1.00), (1.31, 1.05), (1.18, 0.97), (1.29, 1.02), (1.22, 0.99)])
IMPROVEMENT = _samples([(0.80, 1.00), (0.86, 1.05), (0.77, 0.97), (0.83, 1.02), (0.79, 0.99)])
MIXED = _samples(
    [(1.012, 1.000), (0.991, 1.000), (1.034, 1.000), (0.978, 1.000), (1.021, 1.000), (1.003, 1.000)]
)


def test_identical_samples_have_zero_delta():
    assert lcb_bpb(IDENTICAL, seed=7, resamples=200) == 0.0
    assert verify_regression(IDENTICAL, max_bpb_gain=0.0, seed=7, resamples=200) == (
        RegressionVerdict(bpb_gain=0.0, lcb=0.0, passed=True)
    )


def test_clear_regression_fails():
    verdict = verify_regression(REGRESSION, max_bpb_gain=0.05, seed=1, resamples=500)
    assert verdict.bpb_gain == 0.244
    assert 0.2 < verdict.lcb <= verdict.bpb_gain
    assert verdict.passed is False


def test_clear_improvement_passes():
    verdict = verify_regression(IMPROVEMENT, max_bpb_gain=0.0, seed=1, resamples=500)
    assert verdict.bpb_gain == -0.196
    assert verdict.lcb <= verdict.bpb_gain < 0
    assert verdict.passed is True


def test_same_seed_is_deterministic():
    first = lcb_bpb(MIXED, seed=42, resamples=300)
    assert lcb_bpb(MIXED, seed=42, resamples=300) == first
    assert verify_regression(MIXED, 0.0, seed=42, resamples=300).lcb == first


def test_different_seeds_resample_differently():
    results = {lcb_bpb(MIXED, seed=seed, resamples=50) for seed in range(5)}
    assert len(results) > 1


def test_values_are_rounded_to_four_decimals():
    samples = _samples([(1.123456, 1.0), (1.123456, 1.0)])
    assert lcb_bpb(samples, seed=0, resamples=10) == 0.1235
    verdict = verify_regression(samples, max_bpb_gain=1.0, seed=0, resamples=10)
    assert verdict.bpb_gain == 0.1235
    for value in (lcb_bpb(MIXED, seed=3, resamples=100), verdict.lcb):
        assert value == round(value, 4)


def test_pass_fail_boundary_is_inclusive():
    lcb = lcb_bpb(MIXED, seed=9, resamples=200)
    assert verify_regression(MIXED, max_bpb_gain=lcb, seed=9, resamples=200).passed is True
    assert verify_regression(MIXED, max_bpb_gain=lcb - 0.0001, seed=9, resamples=200).passed is False


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        lcb_bpb([], seed=0, resamples=10)
    with pytest.raises(ValueError):
        lcb_bpb(IDENTICAL, seed=0, resamples=0)
    with pytest.raises(ValueError):
        lcb_bpb(_samples([(float("nan"), 1.0)]), seed=0, resamples=10)
