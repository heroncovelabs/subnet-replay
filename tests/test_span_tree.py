import pytest

from subnet_replay.span_tree import build_span_trees, compute_critical_path


def rec(trace, span, parent, start, end):
    return {
        "trace_id": trace,
        "span_id": span,
        "parent_span_id": parent,
        "start_ms": start,
        "end_ms": end,
    }


def _ids(nodes):
    return [n["span_id"] for n in nodes]


def test_single_root_tree():
    trees = build_span_trees([rec("t1", "a", None, 0, 10)])
    assert len(trees) == 1
    tree = trees[0]
    assert tree["trace_id"] == "t1"
    assert tree["span_count"] == 1
    assert _ids(tree["roots"]) == ["a"]
    assert tree["roots"][0]["duration_ms"] == 10
    assert tree["roots"][0]["orphan"] is False
    assert tree["orphans"] == [] and tree["cycles"] == []


def test_parent_child_nesting_and_order():
    records = [
        rec("t1", "c2", "a", 5, 7),
        rec("t1", "a", None, 0, 10),
        rec("t1", "c1", "a", 1, 4),
        rec("t1", "g", "c1", 2, 3),
    ]
    root = build_span_trees(records)[0]["roots"][0]
    assert root["span_id"] == "a"
    assert _ids(root["children"]) == ["c1", "c2"]  # ordered by start time
    assert _ids(root["children"][0]["children"]) == ["g"]


def test_traces_are_separated_and_sorted():
    records = [
        rec("tb", "x", None, 0, 1),
        rec("ta", "y", None, 0, 2),
        rec("ta", "z", "y", 0, 1),
    ]
    trees = build_span_trees(records)
    assert [t["trace_id"] for t in trees] == ["ta", "tb"]
    assert trees[0]["span_count"] == 2
    assert trees[1]["span_count"] == 1


def test_input_order_does_not_change_output():
    records = [rec("t", "a", None, 0, 5), rec("t", "b", "a", 1, 3), rec("t", "c", "a", 2, 4)]
    assert build_span_trees(records) == build_span_trees(list(reversed(records)))


def test_empty_input_gives_no_trees():
    assert build_span_trees([]) == []


def test_orphan_becomes_flagged_root():
    trees = build_span_trees([rec("t", "a", None, 0, 5), rec("t", "o", "missing", 1, 2)])
    tree = trees[0]
    assert tree["orphans"] == ["o"]
    assert _ids(tree["roots"]) == ["a", "o"]
    orphan_node = tree["roots"][1]
    assert orphan_node["orphan"] is True
    assert orphan_node["parent_span_id"] == "missing"


def test_child_of_orphan_is_not_itself_orphan():
    tree = build_span_trees([rec("t", "o", "gone", 0, 5), rec("t", "k", "o", 1, 2)])[0]
    assert tree["orphans"] == ["o"]
    assert _ids(tree["roots"][0]["children"]) == ["k"]
    assert tree["roots"][0]["children"][0]["orphan"] is False


def test_two_cycle_is_reported_and_excluded():
    tree = build_span_trees([
        rec("t", "a", "b", 0, 1),
        rec("t", "b", "a", 0, 1),
        rec("t", "r", None, 0, 3),
    ])[0]
    assert tree["cycles"] == [["a", "b"]]
    assert _ids(tree["roots"]) == ["r"]
    assert tree["orphans"] == []


def test_self_loop_is_a_cycle():
    tree = build_span_trees([rec("t", "s", "s", 0, 1)])[0]
    assert tree["cycles"] == [["s"]]
    assert tree["roots"] == []


def test_span_hanging_below_cycle_is_excluded():
    tree = build_span_trees([
        rec("t", "a", "b", 0, 1),
        rec("t", "b", "a", 0, 1),
        rec("t", "below", "a", 0, 1),
    ])[0]
    assert tree["cycles"] == [["a", "b"]]
    assert tree["roots"] == []
    assert tree["orphans"] == []


def test_cycle_detection_with_long_chain_into_loop():
    tree = build_span_trees([
        rec("t", "x", "y", 0, 1),
        rec("t", "y", "z", 0, 1),
        rec("t", "z", "y", 0, 1),
    ])[0]
    assert tree["cycles"] == [["y", "z"]]
    assert tree["roots"] == []


@pytest.mark.parametrize(
    "records",
    [
        [rec("t", "a", None, 0, 1), rec("t", "a", None, 0, 2)],
        [{"trace_id": "", "span_id": "a", "parent_span_id": None, "start_ms": 0, "end_ms": 1}],
        [{"trace_id": "t", "span_id": 3, "parent_span_id": None, "start_ms": 0, "end_ms": 1}],
        [rec("t", "a", "", 0, 1)],
        [rec("t", "a", None, 5, 1)],
        [rec("t", "a", None, float("nan"), 1)],
        [rec("t", "a", None, 0, float("inf"))],
        [rec("t", "a", None, True, 1)],
        [{"trace_id": "t", "span_id": "a", "start_ms": 0, "end_ms": 1, "parent_span_id": 7}],
        [{"span_id": "a", "parent_span_id": None, "start_ms": 0, "end_ms": 1}],
        ["not a mapping"],
    ],
)
def test_invalid_records_rejected(records):
    with pytest.raises(ValueError):
        build_span_trees(records)


def test_rejects_non_iterable_records():
    with pytest.raises(ValueError):
        build_span_trees({"trace_id": "t"})


def test_critical_path_follows_longest_chain():
    tree = build_span_trees([
        rec("t", "root", None, 0, 10),
        rec("t", "fast", "root", 0, 2),
        rec("t", "slow", "root", 2, 9),
        rec("t", "leaf", "slow", 3, 8),
    ])[0]
    result = compute_critical_path(tree)
    # root self = 10 - union([0,2],[2,9]) = 10 - 9 = 1
    # slow self = 7 - 5 = 2; leaf = 5. Via slow: 1 + 2 + 5 = 8 (via fast only: 3)
    assert result["path"] == ["root", "slow", "leaf"]
    assert result["duration_ms"] == pytest.approx(8.0)
    assert result["trace_id"] == "t"


def test_critical_path_overlapping_children_use_union():
    # Children overlap, so the parent's self time must not double count them.
    tree = build_span_trees([
        rec("t", "p", None, 0, 10),
        rec("t", "c1", "p", 0, 6),
        rec("t", "c2", "p", 4, 10),
    ])[0]
    result = compute_critical_path(tree)
    # Children union covers all 10 ms, so parent self time = 0.
    # Best child: c1 (6) and c2 (6) tie -> smaller id "c1" wins.
    assert result["path"] == ["p", "c1"]
    assert result["duration_ms"] == pytest.approx(6.0)


def test_child_is_clipped_to_parent_interval():
    tree = build_span_trees([
        rec("t", "p", None, 0, 5),
        rec("t", "c", "p", 3, 20),
    ])[0]
    result = compute_critical_path(tree)
    # parent self = 5 - 2 = 3; child c has no children, duration 17 (its own length).
    assert result["duration_ms"] == pytest.approx(3.0 + 17.0)
    assert result["path"] == ["p", "c"]


def test_critical_path_single_span():
    tree = build_span_trees([rec("t", "solo", None, 2, 7.5)])[0]
    result = compute_critical_path(tree)
    assert result == {"trace_id": "t", "duration_ms": 5.5, "path": ["solo"]}


def test_critical_path_of_empty_tree():
    tree = build_span_trees([rec("t", "a", "a", 0, 1)])[0]
    assert compute_critical_path(tree) == {"trace_id": "t", "duration_ms": 0.0, "path": []}


def test_critical_path_across_multiple_roots_picks_longest():
    trees = build_span_trees([
        rec("t", "r1", None, 0, 4),
        rec("t", "r2", None, 0, 9),
    ])
    assert compute_critical_path(trees[0])["path"] == ["r2"]
    assert compute_critical_path(trees[0])["duration_ms"] == pytest.approx(9.0)


def test_critical_path_accepts_single_node():
    tree = build_span_trees([rec("t", "p", None, 0, 4), rec("t", "c", "p", 1, 3)])[0]
    result = compute_critical_path(tree["roots"][0])
    assert result["trace_id"] is None
    assert result["path"] == ["p", "c"]
    assert result["duration_ms"] == pytest.approx(4.0)
