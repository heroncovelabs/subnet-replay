import math
from types import SimpleNamespace

import pytest

from subnet_replay.flamegraph import build_folded_stacks, top_slowest_paths


def rec(netuid=76, method="quote", step="fetch", duration_us=100):
    return {"netuid": netuid, "method": method, "step": step, "duration_us": duration_us}


def test_folded_stacks_single_record():
    assert build_folded_stacks([rec()]) == "76;quote;fetch 100\n"


def test_folded_stacks_empty_input():
    assert build_folded_stacks([]) == ""
    assert top_slowest_paths([]) == []


def test_folded_stacks_sums_identical_stacks_and_sorts_lines():
    records = [
        rec(netuid=8, method="score", step="rank", duration_us=5),
        rec(duration_us=100),
        rec(step="decode", duration_us=7),
        rec(duration_us=50),
        rec(netuid=1, method="serve", step="axon", duration_us=3),
    ]
    assert build_folded_stacks(records) == (
        "1;serve;axon 3\n"
        "76;quote;decode 7\n"
        "76;quote;fetch 150\n"
        "8;score;rank 5\n"
    )


def test_folded_stacks_is_order_independent():
    records = [rec(step="a", duration_us=1), rec(step="b", duration_us=2), rec(step="a", duration_us=3)]
    assert build_folded_stacks(records) == build_folded_stacks(list(reversed(records)))


def test_nested_steps_become_additional_frames():
    records = [
        rec(step=["fetch", "dns"], duration_us=10),
        rec(step=("fetch", "tls"), duration_us=20),
        rec(step="fetch", duration_us=5),
    ]
    assert build_folded_stacks(records) == (
        "76;quote;fetch 5\n"
        "76;quote;fetch;dns 10\n"
        "76;quote;fetch;tls 20\n"
    )


def test_zero_duration_stacks_are_omitted():
    records = [rec(step="idle", duration_us=0), rec(duration_us=4)]
    assert build_folded_stacks(records) == "76;quote;fetch 4\n"


def test_float_durations_round_to_nearest_integer():
    records = [rec(step="a", duration_us=1.4), rec(step="b", duration_us=2.6), rec(step="c", duration_us=2.5)]
    assert build_folded_stacks(records) == "76;quote;a 1\n76;quote;b 3\n76;quote;c 2\n"


def test_unsafe_frame_characters_are_replaced():
    records = [rec(method="get;set", step="line\none\rtwo", duration_us=9)]
    assert build_folded_stacks(records) == "76;get_set;line_one_two 9\n"


def test_frames_with_spaces_are_preserved():
    assert build_folded_stacks([rec(step="fetch block", duration_us=2)]) == "76;quote;fetch block 2\n"


def test_object_records_are_supported():
    record = SimpleNamespace(netuid=3, method="weights", step="commit", duration_us=12)
    assert build_folded_stacks([record]) == "3;weights;commit 12\n"


def test_generator_input_is_supported():
    assert build_folded_stacks(rec(duration_us=d) for d in (1, 2)) == "76;quote;fetch 3\n"


def test_top_slowest_paths_ranks_by_total_duration():
    records = [
        rec(step="a", duration_us=10),
        rec(step="b", duration_us=40),
        rec(step="a", duration_us=35),
        rec(step="c", duration_us=1),
    ]
    assert top_slowest_paths(records) == [
        {"path": "76;quote;a", "duration_us": 45, "count": 2},
        {"path": "76;quote;b", "duration_us": 40, "count": 1},
        {"path": "76;quote;c", "duration_us": 1, "count": 1},
    ]


def test_top_slowest_paths_breaks_ties_by_path():
    records = [rec(step="z", duration_us=5), rec(step="m", duration_us=5), rec(step="a", duration_us=5)]
    assert [entry["path"] for entry in top_slowest_paths(records)] == [
        "76;quote;a",
        "76;quote;m",
        "76;quote;z",
    ]


def test_top_slowest_paths_respects_limit():
    records = [rec(step=f"s{i:02d}", duration_us=i) for i in range(20)]
    default = top_slowest_paths(records)
    assert len(default) == 10
    assert default[0] == {"path": "76;quote;s19", "duration_us": 19, "count": 1}
    assert [entry["duration_us"] for entry in top_slowest_paths(records, limit=3)] == [19, 18, 17]
    assert top_slowest_paths(records, limit=0) == []
    assert len(top_slowest_paths(records, limit=100)) == 20


@pytest.mark.parametrize("limit", [-1, 1.5, True, "3", None])
def test_top_slowest_paths_rejects_invalid_limit(limit):
    with pytest.raises(ValueError):
        top_slowest_paths([rec()], limit=limit)


@pytest.mark.parametrize(
    "overrides",
    [
        {"netuid": -1},
        {"netuid": True},
        {"netuid": "76"},
        {"method": ""},
        {"method": "   "},
        {"method": 5},
        {"step": ""},
        {"step": []},
        {"step": ["fetch", ""]},
        {"step": None},
        {"duration_us": -1},
        {"duration_us": math.nan},
        {"duration_us": math.inf},
    ],
)
def test_invalid_record_values_raise_value_error(overrides):
    with pytest.raises(ValueError):
        build_folded_stacks([rec(**overrides)])


@pytest.mark.parametrize("duration", ["10", None, False])
def test_non_numeric_duration_raises_type_error(duration):
    with pytest.raises(TypeError):
        build_folded_stacks([rec(duration_us=duration)])


def test_missing_mapping_field_raises_value_error():
    record = rec()
    del record["step"]
    with pytest.raises(ValueError, match="record 0: missing field 'step'"):
        build_folded_stacks([record])


def test_object_missing_field_raises_type_error():
    with pytest.raises(TypeError, match="record 1"):
        build_folded_stacks([rec(), SimpleNamespace(netuid=1, method="m", step="s")])


def test_output_is_repeatable():
    records = [rec(step=["a", "b"], duration_us=3), rec(netuid=9, duration_us=7)]
    assert build_folded_stacks(records) == build_folded_stacks(records)
    assert top_slowest_paths(records) == top_slowest_paths(records)
