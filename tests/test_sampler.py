import copy

import pytest

from subnet_replay.sampler import deduplicate_traces, deterministic_sample


def _rec(i, netuid=1, method="quote", status=200):
    return {"id": i, "netuid": netuid, "method": method, "status": status}


RECORDS = [_rec(i, netuid=i % 3, method=("quote" if i % 2 else "commit")) for i in range(40)]


# --- deduplicate_traces ---------------------------------------------------

def test_dedup_keeps_first_occurrence_and_order():
    recs = [_rec(1), _rec(2), _rec(3, netuid=2), _rec(4)]
    out = deduplicate_traces(recs)
    assert [r["id"] for r in out] == [1, 3]


def test_dedup_custom_key_fields():
    recs = [_rec(1, status=200), _rec(2, status=500), _rec(3, status=200, method="x")]
    out = deduplicate_traces(recs, key_fields=("status",))
    assert [r["id"] for r in out] == [1, 2]


def test_dedup_missing_fields_treated_as_none():
    recs = [{"id": 1}, {"id": 2}, {"id": 3, "netuid": 5}]
    out = deduplicate_traces(recs)
    assert [r["id"] for r in out] == [1, 3]


def test_dedup_unhashable_field_values():
    recs = [{"id": 1, "method": ["a"]}, {"id": 2, "method": ["a"]}, {"id": 3, "method": {"k": 1}}]
    out = deduplicate_traces(recs, key_fields=("method",))
    assert [r["id"] for r in out] == [1, 3]


def test_dedup_empty_and_no_key_fields():
    assert deduplicate_traces([]) == []
    recs = [_rec(1), _rec(2)]
    assert deduplicate_traces(recs, key_fields=()) == [recs[0]]


def test_dedup_does_not_mutate_input():
    recs = [_rec(1), _rec(2)]
    snapshot = copy.deepcopy(recs)
    deduplicate_traces(recs)
    assert recs == snapshot


def test_dedup_rejects_bad_key_fields():
    with pytest.raises(TypeError):
        deduplicate_traces([_rec(1)], key_fields="netuid")
    with pytest.raises(TypeError):
        deduplicate_traces([_rec(1)], key_fields=(1,))


def test_dedup_rejects_non_mapping_record():
    with pytest.raises(TypeError):
        deduplicate_traces([("not", "a dict")])


# --- deterministic_sample -------------------------------------------------

def test_sample_is_reproducible_across_calls():
    a = deterministic_sample(RECORDS, limit=10, seed=7)
    b = deterministic_sample(list(RECORDS), limit=10, seed=7)
    assert a == b
    assert len(a) == 10


def test_sample_returns_unique_subset_of_input():
    out = deterministic_sample(RECORDS, limit=15, seed=3)
    assert len({r["id"] for r in out}) == 15
    assert all(r in RECORDS for r in out)


def test_sample_seed_changes_selection():
    a = deterministic_sample(RECORDS, limit=10, seed=0)
    b = deterministic_sample(RECORDS, limit=10, seed=1)
    assert [r["id"] for r in a] != [r["id"] for r in b]


def test_sample_independent_of_input_order():
    shuffled = list(reversed(RECORDS))
    a = deterministic_sample(RECORDS, limit=12, seed=5)
    b = deterministic_sample(shuffled, limit=12, seed=5)
    assert a == b


def test_sample_limit_larger_than_input_returns_all():
    out = deterministic_sample(RECORDS[:5], limit=100)
    assert len(out) == 5
    assert sorted(r["id"] for r in out) == [0, 1, 2, 3, 4]


def test_sample_limit_zero_and_empty_input():
    assert deterministic_sample(RECORDS, limit=0) == []
    assert deterministic_sample([], limit=3) == []


def test_sample_does_not_touch_global_random_state():
    import random

    random.seed(123)
    before = random.getstate()
    deterministic_sample(RECORDS, limit=5, seed=9)
    assert random.getstate() == before


def test_sample_string_seed_supported():
    a = deterministic_sample(RECORDS, limit=8, seed="ci-run")
    b = deterministic_sample(RECORDS, limit=8, seed="ci-run")
    assert a == b


def test_sample_does_not_mutate_input():
    recs = [dict(r) for r in RECORDS]
    snapshot = copy.deepcopy(recs)
    deterministic_sample(recs, limit=4, seed=1)
    assert recs == snapshot


def test_sample_rejects_invalid_limit():
    with pytest.raises(ValueError):
        deterministic_sample(RECORDS, limit=-1)
    with pytest.raises(TypeError):
        deterministic_sample(RECORDS, limit=2.0)
    with pytest.raises(TypeError):
        deterministic_sample(RECORDS, limit=True)


def test_sample_rejects_invalid_seed_and_records():
    with pytest.raises(TypeError):
        deterministic_sample(RECORDS, limit=2, seed=1.5)
    with pytest.raises(TypeError):
        deterministic_sample("abc", limit=2)
    with pytest.raises(TypeError):
        deterministic_sample([1, 2], limit=2)
