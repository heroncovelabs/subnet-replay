import math
import random

import pytest

from subnet_replay.deterministic_fixture_shuffler import (
    StratifiedSplit,
    shuffle_fixtures,
    stratified_split,
)


def _corpus() -> list[dict]:
    fixtures = []
    for index in range(30):
        fixtures.append({"id": f"pub-{index}", "source": "public repo"})
    for index in range(10):
        fixtures.append({"id": f"priv-{index}", "source": "private repo"})
    for index in range(5):
        fixtures.append({"id": f"graded-{index}", "source": "Graded"})
    return fixtures


def _ids(fixtures) -> list[str]:
    return [fixture["id"] for fixture in fixtures]


# shuffle_fixtures


def test_shuffle_is_reproducible_for_same_seed():
    fixtures = list(range(50))
    assert shuffle_fixtures(fixtures, seed=7) == shuffle_fixtures(fixtures, seed=7)


def test_shuffle_matches_pinned_order():
    assert shuffle_fixtures(range(10), seed="public repo") == [2, 6, 0, 1, 5, 7, 4, 3, 9, 8]


def test_shuffle_is_a_permutation_and_does_not_mutate_input():
    fixtures = list(range(50))
    shuffled = shuffle_fixtures(fixtures, seed=3)
    assert fixtures == list(range(50))
    assert sorted(shuffled) == fixtures
    assert shuffled != fixtures


def test_shuffle_differs_between_seeds():
    fixtures = list(range(50))
    assert shuffle_fixtures(fixtures, seed=1) != shuffle_fixtures(fixtures, seed=2)


def test_shuffle_ignores_global_random_state():
    random.seed(1)
    first = shuffle_fixtures(range(20), seed="Graded")
    random.seed(999)
    second = shuffle_fixtures(range(20), seed="Graded")
    assert first == second


def test_shuffle_accepts_generators_and_empty_input():
    assert sorted(shuffle_fixtures((n for n in range(5)), seed=0)) == [0, 1, 2, 3, 4]
    assert shuffle_fixtures([], seed=0) == []


@pytest.mark.parametrize("seed", [True, 1.5, None, b"x"])
def test_shuffle_rejects_bad_seed(seed):
    with pytest.raises(TypeError):
        shuffle_fixtures([1, 2], seed=seed)


@pytest.mark.parametrize("fixtures", ["abc", b"abc", {"a": 1}])
def test_shuffle_rejects_string_or_mapping_fixtures(fixtures):
    with pytest.raises(TypeError):
        shuffle_fixtures(fixtures, seed=0)


# stratified_split


def test_split_is_reproducible_for_same_seed():
    first = stratified_split(_corpus(), key="source", validation_fraction=0.2, seed=11)
    second = stratified_split(_corpus(), key="source", validation_fraction=0.2, seed=11)
    assert first == second


def test_split_differs_between_seeds():
    first = stratified_split(_corpus(), key="source", validation_fraction=0.2, seed=1)
    second = stratified_split(_corpus(), key="source", validation_fraction=0.2, seed=2)
    assert set(_ids(first.validation)) != set(_ids(second.validation))


def test_split_partitions_every_fixture_exactly_once():
    corpus = _corpus()
    split = stratified_split(corpus, key="source", validation_fraction=0.3, seed=5)
    combined = _ids(split.train) + _ids(split.validation)
    assert sorted(combined) == sorted(_ids(corpus))
    assert len(set(combined)) == len(corpus)


def test_split_preserves_category_proportions():
    split = stratified_split(_corpus(), key="source", validation_fraction=0.2, seed=5)
    assert split.category_counts("source") == {
        "Graded": (4, 1),
        "private repo": (8, 2),
        "public repo": (24, 6),
    }
    assert isinstance(split, StratifiedSplit)


def test_split_rounds_half_up_per_category():
    fixtures = [{"id": str(n), "source": "public repo"} for n in range(5)]
    split = stratified_split(fixtures, key="source", validation_fraction=0.5, seed=0)
    assert (len(split.train), len(split.validation)) == (2, 3)


def test_split_accepts_callable_key_and_non_mapping_fixtures():
    fixtures = [("public repo", n) for n in range(10)] + [("private repo", n) for n in range(10)]
    split = stratified_split(
        fixtures, key=lambda fixture: fixture[0], validation_fraction=0.1, seed="Graded"
    )
    assert split.category_counts(lambda fixture: fixture[0]) == {
        "private repo": (9, 1),
        "public repo": (9, 1),
    }


def test_split_is_independent_of_input_category_interleaving():
    corpus = _corpus()
    reordered = sorted(corpus, key=lambda fixture: fixture["source"])
    first = stratified_split(corpus, key="source", validation_fraction=0.25, seed=9)
    second = stratified_split(reordered, key="source", validation_fraction=0.25, seed=9)
    assert first == second


def test_split_fraction_bounds():
    corpus = _corpus()
    all_train = stratified_split(corpus, key="source", validation_fraction=0, seed=0)
    all_validation = stratified_split(corpus, key="source", validation_fraction=1.0, seed=0)
    assert (len(all_train.train), len(all_train.validation)) == (45, 0)
    assert (len(all_validation.train), len(all_validation.validation)) == (0, 45)


def test_split_of_empty_input_is_empty():
    split = stratified_split([], key="source", validation_fraction=0.5, seed=0)
    assert split == StratifiedSplit(train=(), validation=())
    assert split.category_counts("source") == {}


@pytest.mark.parametrize("fraction", [-0.1, 1.01, math.nan, math.inf])
def test_split_rejects_out_of_range_fraction(fraction):
    with pytest.raises(ValueError):
        stratified_split(_corpus(), key="source", validation_fraction=fraction, seed=0)


@pytest.mark.parametrize("fraction", [True, "0.2", None])
def test_split_rejects_non_numeric_fraction(fraction):
    with pytest.raises(TypeError):
        stratified_split(_corpus(), key="source", validation_fraction=fraction, seed=0)


def test_split_rejects_bad_seed():
    with pytest.raises(TypeError):
        stratified_split(_corpus(), key="source", validation_fraction=0.2, seed=False)


def test_split_rejects_bad_keys():
    with pytest.raises(ValueError):
        stratified_split(_corpus(), key="", validation_fraction=0.2, seed=0)
    with pytest.raises(TypeError):
        stratified_split(_corpus(), key=3, validation_fraction=0.2, seed=0)


def test_split_rejects_missing_field_and_non_mapping_fixture():
    with pytest.raises(KeyError):
        stratified_split([{"id": "a"}], key="source", validation_fraction=0.2, seed=0)
    with pytest.raises(TypeError):
        stratified_split([("public repo", 1)], key="source", validation_fraction=0.2, seed=0)


def test_split_rejects_non_string_category():
    with pytest.raises(TypeError):
        stratified_split([{"source": 1}], key="source", validation_fraction=0.2, seed=0)


def test_split_rejects_string_fixtures():
    with pytest.raises(TypeError):
        stratified_split("public repo", key="source", validation_fraction=0.2, seed=0)
