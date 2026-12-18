import copy

import pytest

from subnet_replay.tag_filter import count_tag_frequencies, filter_by_tags

RECORDS = [
    {"id": 1, "tags": ["quote", "sn1"]},
    {"id": 2, "tags": ["quote", "sn76", "slow"]},
    {"id": 3, "tags": ("commit", "sn1")},
    {"id": 4, "tags": {"commit", "sn76", "slow"}},
    {"id": 5},
    {"id": 6, "tags": None},
    {"id": 7, "tags": []},
]


def _ids(records):
    return [r["id"] for r in records]


# --- filter_by_tags -------------------------------------------------------

def test_no_filters_returns_all_records_in_order():
    assert _ids(filter_by_tags(RECORDS)) == [1, 2, 3, 4, 5, 6, 7]


def test_include_match_all_requires_every_tag():
    out = filter_by_tags(RECORDS, include_tags=["quote", "sn76"])
    assert _ids(out) == [2]


def test_include_match_any_requires_one_tag():
    out = filter_by_tags(RECORDS, include_tags=["quote", "sn76"], match_all=False)
    assert _ids(out) == [1, 2, 4]


def test_single_include_tag_same_for_all_and_any():
    assert _ids(filter_by_tags(RECORDS, include_tags=["sn1"])) == [1, 3]
    assert _ids(filter_by_tags(RECORDS, include_tags=["sn1"], match_all=False)) == [1, 3]


def test_exclude_drops_records_with_any_excluded_tag():
    out = filter_by_tags(RECORDS, exclude_tags=["slow", "commit"])
    assert _ids(out) == [1, 5, 6, 7]


def test_exclude_wins_over_include():
    out = filter_by_tags(RECORDS, include_tags=["sn76"], exclude_tags=["commit"])
    assert _ids(out) == [2]


def test_include_and_exclude_same_tag_yields_nothing():
    assert filter_by_tags(RECORDS, include_tags=["quote"], exclude_tags=["quote"]) == []


def test_empty_include_tags_keeps_all():
    assert _ids(filter_by_tags(RECORDS, include_tags=[])) == [1, 2, 3, 4, 5, 6, 7]
    assert _ids(filter_by_tags(RECORDS, include_tags=[], match_all=False)) == [1, 2, 3, 4, 5, 6, 7]


def test_unknown_include_tag_matches_nothing():
    assert filter_by_tags(RECORDS, include_tags=["missing"]) == []


def test_untagged_records_never_match_include():
    out = filter_by_tags(RECORDS, include_tags=["quote", "commit"], match_all=False)
    assert 5 not in _ids(out) and 6 not in _ids(out) and 7 not in _ids(out)


def test_duplicate_tags_in_filter_and_record():
    recs = [{"id": 1, "tags": ["a", "a"]}]
    assert _ids(filter_by_tags(recs, include_tags=["a", "a"])) == [1]


def test_accepts_generators_for_records_and_tags():
    out = filter_by_tags((r for r in RECORDS), include_tags=(t for t in ["sn1"]))
    assert _ids(out) == [1, 3]


def test_empty_records():
    assert filter_by_tags([]) == []
    assert filter_by_tags([], include_tags=["a"], exclude_tags=["b"]) == []


def test_inputs_not_mutated_and_results_are_copies():
    recs = copy.deepcopy(RECORDS)
    snapshot = copy.deepcopy(recs)
    out = filter_by_tags(recs, include_tags=["sn1"])
    out[0]["id"] = 99
    assert recs == snapshot


def test_filter_is_deterministic():
    kwargs = {"include_tags": ["slow", "sn1"], "exclude_tags": ["commit"], "match_all": False}
    assert filter_by_tags(RECORDS, **kwargs) == filter_by_tags(RECORDS, **kwargs)


@pytest.mark.parametrize("kwarg", ["include_tags", "exclude_tags"])
def test_string_tag_argument_rejected(kwarg):
    with pytest.raises(TypeError):
        filter_by_tags(RECORDS, **{kwarg: "quote"})


@pytest.mark.parametrize("kwarg", ["include_tags", "exclude_tags"])
def test_non_string_tag_argument_entry_rejected(kwarg):
    with pytest.raises(TypeError):
        filter_by_tags(RECORDS, **{kwarg: ["quote", 1]})


@pytest.mark.parametrize("bad", ["quote", {"id": 1}, b"x"])
def test_records_must_be_iterable_of_mappings(bad):
    with pytest.raises(TypeError):
        filter_by_tags(bad)


def test_non_mapping_record_rejected():
    with pytest.raises(TypeError):
        filter_by_tags([{"id": 1}, ["not", "a", "mapping"]])


@pytest.mark.parametrize("tags", ["quote", 5, {"a": 1}])
def test_invalid_record_tags_container_rejected(tags):
    with pytest.raises(TypeError, match="record 0"):
        filter_by_tags([{"id": 1, "tags": tags}])


def test_non_string_record_tag_rejected():
    with pytest.raises(TypeError, match="record 1"):
        filter_by_tags([{"id": 1, "tags": ["a"]}, {"id": 2, "tags": ["a", 3]}])


def test_keyword_only_arguments():
    with pytest.raises(TypeError):
        filter_by_tags(RECORDS, ["quote"])


# --- count_tag_frequencies ------------------------------------------------

def test_counts_sorted_by_count_desc_then_name():
    counts = count_tag_frequencies(RECORDS)
    assert counts == {"commit": 2, "quote": 2, "slow": 2, "sn1": 2, "sn76": 2}
    assert list(counts) == ["commit", "quote", "slow", "sn1", "sn76"]


def test_counts_ordering_with_ties_and_distinct_counts():
    recs = [{"tags": ["b", "a"]}, {"tags": ["c", "b"]}, {"tags": ["b"]}, {"tags": ["z", "a"]}]
    counts = count_tag_frequencies(recs)
    assert list(counts.items()) == [("b", 3), ("a", 2), ("c", 1), ("z", 1)]


def test_duplicate_tags_counted_once_per_record():
    assert count_tag_frequencies([{"tags": ["a", "a", "a"]}, {"tags": ["a"]}]) == {"a": 2}


def test_counts_empty_and_untagged():
    assert count_tag_frequencies([]) == {}
    assert count_tag_frequencies([{"id": 1}, {"tags": None}, {"tags": []}]) == {}


def test_counts_independent_of_record_and_tag_order():
    recs = [{"tags": ["x", "y"]}, {"tags": ["y"]}, {"tags": ["z", "x", "y"]}]
    reordered = [{"tags": ["y", "x", "z"]}, {"tags": ["y", "x"]}, {"tags": ["y"]}]
    assert list(count_tag_frequencies(recs).items()) == list(count_tag_frequencies(reordered).items())


def test_counts_do_not_mutate_input():
    recs = copy.deepcopy(RECORDS)
    count_tag_frequencies(recs)
    assert recs == RECORDS


def test_counts_reject_invalid_input():
    with pytest.raises(TypeError):
        count_tag_frequencies("abc")
    with pytest.raises(TypeError):
        count_tag_frequencies([1])
    with pytest.raises(TypeError):
        count_tag_frequencies([{"tags": "abc"}])
    with pytest.raises(TypeError):
        count_tag_frequencies([{"tags": [None]}])
