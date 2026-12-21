import pytest

from subnet_replay.drift_matrix import build_drift_matrix


def _run(*keys):
    return [{"key": key, "output": {"v": key}} for key in keys]


def test_identical_runs_are_fully_similar():
    report = build_drift_matrix({"a": _run("x", "y"), "b": _run("x", "y")})
    assert report["runs"] == ["a", "b"]
    assert report["similarity"]["a"]["b"] == 1.0
    assert report["divergence"]["a"]["b"] == 0.0
    assert report["most_divergent_run"] == "a"
    assert report["most_divergent_score"] == 0.0
    assert report["ok"] is True


def test_matrix_is_symmetric_with_unit_diagonal():
    report = build_drift_matrix({"a": _run("x", "y"), "b": _run("y", "z"), "c": _run("q")})
    for left in report["runs"]:
        assert report["similarity"][left][left] == 1.0
        assert report["divergence"][left][left] == 0.0
        for right in report["runs"]:
            assert report["similarity"][left][right] == report["similarity"][right][left]
            assert report["divergence"][left][right] == report["divergence"][right][left]


def test_jaccard_similarity_values():
    report = build_drift_matrix({"a": _run("x", "y"), "b": _run("y", "z")})
    pair = report["pairs"][0]
    assert pair["shared_steps"] == 1
    assert pair["left_only_steps"] == 1
    assert pair["right_only_steps"] == 1
    assert pair["similarity"] == pytest.approx(1 / 3)
    assert pair["divergence"] == pytest.approx(2 / 3)


def test_disjoint_runs_are_fully_divergent():
    report = build_drift_matrix({"a": _run("x"), "b": _run("y")})
    assert report["similarity"]["a"]["b"] == 0.0
    assert report["divergence"]["a"]["b"] == 1.0
    assert report["ok"] is False


def test_most_divergent_run_is_deterministic():
    report = build_drift_matrix(
        {
            "stable": _run("x", "y", "z"),
            "near": _run("x", "y", "z", "w"),
            "far": _run("p", "q"),
        }
    )
    assert report["most_divergent_run"] == "far"
    assert report["most_divergent_score"] == pytest.approx(1.0)


def test_ties_break_on_smallest_name():
    report = build_drift_matrix({"zeta": _run("x"), "alpha": _run("y")})
    assert report["mean_divergence"]["alpha"] == report["mean_divergence"]["zeta"]
    assert report["most_divergent_run"] == "alpha"


def test_run_order_does_not_affect_output():
    first = build_drift_matrix({"a": _run("x", "y"), "b": _run("y"), "c": _run("z")})
    second = build_drift_matrix({"c": _run("z"), "b": _run("y"), "a": _run("x", "y")})
    assert first == second


def test_duplicate_steps_are_collapsed():
    report = build_drift_matrix({"a": _run("x", "x", "y"), "b": _run("x", "y")})
    assert report["similarity"]["a"]["b"] == 1.0


def test_empty_runs_are_identical():
    report = build_drift_matrix({"a": [], "b": []})
    assert report["similarity"]["a"]["b"] == 1.0
    assert report["most_divergent_run"] == "a"
    assert report["ok"] is True


def test_empty_run_versus_populated_run():
    report = build_drift_matrix({"a": [], "b": _run("x")})
    assert report["similarity"]["a"]["b"] == 0.0
    assert report["most_divergent_run"] == "a"


def test_single_run_has_no_pairs():
    report = build_drift_matrix({"only": _run("x")})
    assert report["run_count"] == 1
    assert report["pairs"] == []
    assert report["most_divergent_run"] == "only"
    assert report["most_divergent_score"] == 0.0
    assert report["ok"] is True


def test_empty_mapping():
    report = build_drift_matrix({})
    assert report["runs"] == []
    assert report["pairs"] == []
    assert report["most_divergent_run"] is None
    assert report["run_count"] == 0
    assert report["ok"] is True


def test_plain_values_and_alternate_identity_fields():
    report = build_drift_matrix(
        {
            "a": ["x", "y"],
            "b": [{"step_key": "x"}, {"request_digest": "y"}],
            "c": [{"id": "x"}, {"step": "y"}],
        }
    )
    assert report["similarity"]["a"]["b"] == 1.0
    assert report["similarity"]["b"]["c"] == 1.0


def test_pairs_cover_every_unordered_pair():
    report = build_drift_matrix({"a": _run("x"), "b": _run("y"), "c": _run("z")})
    assert [(p["left"], p["right"]) for p in report["pairs"]] == [
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
    ]


def test_invalid_inputs_raise():
    with pytest.raises(TypeError):
        build_drift_matrix([("a", _run("x"))])
    with pytest.raises(ValueError):
        build_drift_matrix({"": _run("x")})
    with pytest.raises(TypeError):
        build_drift_matrix({"a": "not-a-run"})
    with pytest.raises(ValueError):
        build_drift_matrix({"a": [{"output": 1}]})
    with pytest.raises(ValueError):
        build_drift_matrix({"a": [{"key": ["unhashable"]}]})
