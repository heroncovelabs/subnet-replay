import random

import pytest

from subnet_replay.deterministic_seed_replay_checker import (
    SeedReplayError,
    assert_deterministic_replay,
    check_deterministic_replay,
    check_recorded_runs,
    digest_output,
    first_divergence,
)


def seeded(seed):
    rng = random.Random(seed)
    return [{"step": i, "v": rng.randint(0, 1000)} for i in range(5)]


def test_digest_is_key_order_independent_and_stable():
    assert digest_output({"a": 1, "b": 2}) == digest_output({"b": 2, "a": 1})
    assert digest_output({"a": 1}) != digest_output({"a": 2})
    assert len(digest_output("x")) == 64
    assert digest_output(b"x") != digest_output("x")


def test_identical_runs():
    res = check_deterministic_replay(seeded, 7, runs=3)
    assert res.identical and res.divergence is None
    assert res.run_count == 3
    assert len(set(res.final_digests)) == 1
    assert res.to_dict()["divergence"] is None


def test_divergence_localized_to_first_step():
    counter = {"n": 0}

    def flaky(seed):
        counter["n"] += 1
        out = seeded(seed)
        if counter["n"] == 2:
            out[3]["v"] += 1
            out[4]["v"] += 1
        return out

    res = check_deterministic_replay(flaky, 1)
    assert not res.identical
    d = res.divergence
    assert (d.step_index, d.baseline_run, d.diverging_run) == (3, 0, 1)
    assert d.reason == "digest_mismatch"
    assert d.baseline_digest != d.diverging_digest


def test_earliest_across_runs_wins():
    a = [1, 2, 3, 4]
    b = [1, 2, 3, 9]
    c = [1, 9, 3, 4]
    d = check_recorded_runs([a, b, c]).divergence
    assert d.step_index == 1 and d.diverging_run == 2


def test_length_mismatch():
    d = check_recorded_runs([[1, 2, 3], [1, 2]]).divergence
    assert d.reason == "length_mismatch"
    assert d.step_index == 2
    assert d.baseline_digest is not None and d.diverging_digest is None
    d2 = check_recorded_runs([[1], [1, 2]]).divergence
    assert d2.baseline_digest is None and d2.diverging_digest is not None


def test_empty_and_single_runs():
    assert check_recorded_runs([[], []]).identical
    assert first_divergence([["a"]]) is None


def test_invalid_run_counts():
    for bad in (1, 0, -1, True, 2.0):
        with pytest.raises(ValueError):
            check_deterministic_replay(seeded, 1, runs=bad)


def test_assert_raises_with_location():
    state = {"n": 0}

    def bad(seed):
        state["n"] += 1
        return [0, state["n"]]

    with pytest.raises(SeedReplayError, match="step 1"):
        assert_deterministic_replay(bad, 5)
    assert assert_deterministic_replay(seeded, 5).identical


def test_different_seeds_differ():
    assert not check_recorded_runs([seeded(1), seeded(2)]).identical
