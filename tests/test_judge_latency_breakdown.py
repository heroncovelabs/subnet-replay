import dataclasses
import random

import pytest

from subnet_replay.judge_latency_breakdown import (
    LatencyBuckets,
    PhaseLatency,
    breakDownJudgeLatency,
)

PHASES = ("load", "score", "persist")


def sample(phase, latency, **extra):
    return {"phase": phase, "latency_ms": latency, **extra}


def test_percentiles_use_nearest_rank_over_one_hundred_samples():
    result = breakDownJudgeLatency((sample("score", ms) for ms in range(1, 101)), ["score"])
    bucket = result.bucket("score")
    assert bucket.count == 100
    assert (bucket.min_ms, bucket.max_ms, bucket.mean_ms) == (1.0, 100.0, 50.5)
    assert (bucket.p50_ms, bucket.p90_ms, bucket.p95_ms, bucket.p99_ms) == (50.0, 90.0, 95.0, 99.0)


def test_samples_are_split_into_phase_buckets_in_configured_order():
    samples = [
        sample("score", 30),
        sample("load", 5),
        sample("score", 10),
        sample("load", 15),
        sample("score", 20),
    ]
    result = breakDownJudgeLatency(samples, PHASES)
    assert result.sample_count == 5
    assert result.phases == PHASES
    assert result.bucket("load") == PhaseLatency("load", 2, 5.0, 15.0, 10.0, 5.0, 15.0, 15.0, 15.0)
    assert result.bucket("score") == PhaseLatency("score", 3, 10.0, 30.0, 20.0, 20.0, 30.0, 30.0, 30.0)


def test_phase_without_samples_has_empty_bucket():
    result = breakDownJudgeLatency([sample("load", 4)], PHASES)
    assert result.bucket("persist") == PhaseLatency("persist", 0, None, None, None, None, None, None, None)


def test_no_samples_yields_empty_buckets_for_every_phase():
    result = breakDownJudgeLatency([], PHASES)
    assert result.sample_count == 0
    assert [bucket.count for bucket in result.buckets] == [0, 0, 0]


def test_single_sample_fills_every_statistic():
    result = breakDownJudgeLatency([sample("load", 7.5)], ["load"])
    assert result == LatencyBuckets(1, (PhaseLatency("load", 1, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5, 7.5),))


def test_zero_latency_and_integer_values_are_accepted_as_floats():
    bucket = breakDownJudgeLatency([sample("load", 0), sample("load", 2)], ["load"]).bucket("load")
    assert (bucket.min_ms, bucket.max_ms, bucket.mean_ms) == (0.0, 2.0, 1.0)
    assert isinstance(bucket.min_ms, float)


def test_mean_is_exact_for_float_sums():
    bucket = breakDownJudgeLatency([sample("load", 0.1)] * 10, ["load"]).bucket("load")
    assert bucket.mean_ms == 0.1


def test_extra_keys_are_ignored():
    result = breakDownJudgeLatency([sample("load", 3, judge="j-1", note="x")], ["load"])
    assert result.bucket("load").count == 1


def test_output_is_independent_of_sample_order():
    samples = [sample(PHASES[i % 3], (i * 37) % 101 + 0.25) for i in range(60)]
    expected = breakDownJudgeLatency(samples, PHASES)
    shuffled = list(samples)
    random.Random(1234).shuffle(shuffled)
    assert breakDownJudgeLatency(shuffled, PHASES) == expected


def test_result_is_frozen():
    result = breakDownJudgeLatency([sample("load", 1)], ["load"])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.sample_count = 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.buckets[0].count = 2


def test_unknown_bucket_lookup_raises_key_error():
    result = breakDownJudgeLatency([], ["load"])
    with pytest.raises(KeyError):
        result.bucket("score")


@pytest.mark.parametrize("phases", [None, "load", {"load": 1}, b"load"])
def test_phases_must_be_a_sequence(phases):
    with pytest.raises(TypeError):
        breakDownJudgeLatency([], phases)


@pytest.mark.parametrize("phases", [[], [""], ["load", 3], ["load", "load"]])
def test_invalid_phase_names_are_rejected(phases):
    with pytest.raises(ValueError):
        breakDownJudgeLatency([], phases)


@pytest.mark.parametrize("samples", [None, "load", {"phase": "load"}])
def test_samples_must_be_an_iterable_of_mappings(samples):
    with pytest.raises(TypeError):
        breakDownJudgeLatency(samples, ["load"])


def test_non_mapping_sample_is_rejected():
    with pytest.raises(TypeError, match="sample 1"):
        breakDownJudgeLatency([sample("load", 1), 5], ["load"])


@pytest.mark.parametrize(
    "bad",
    [
        {"latency_ms": 1},
        sample("unknown", 1),
        sample(None, 1),
        {"phase": "load"},
        sample("load", "1"),
        sample("load", True),
        sample("load", None),
        sample("load", -0.5),
        sample("load", float("nan")),
        sample("load", float("inf")),
    ],
)
def test_malformed_samples_are_rejected(bad):
    with pytest.raises(ValueError, match="sample 0"):
        breakDownJudgeLatency([bad], ["load"])


def test_error_messages_do_not_echo_sample_values():
    secret = "hunter2"
    with pytest.raises(ValueError) as excinfo:
        breakDownJudgeLatency([sample(secret, 1)], ["load"])
    assert secret not in str(excinfo.value)
