import pytest

from subnet_replay.teutonic_eval_scorecard_diff import diffScorecards, formatScorecardDiff


def rows(cat, passed, failed):
    return [{"category": cat, "passed": True}] * passed + [{"category": cat, "passed": False}] * failed


def test_significant_regression_flagged():
    d = diffScorecards(rows("a", 90, 10), rows("a", 60, 40))[0]
    assert d.significant_regression and d.status == "regression"
    assert d.delta == pytest.approx(-0.3)
    assert d.p_value < 0.001


def test_small_decline_not_significant():
    d = diffScorecards(rows("a", 9, 1), rows("a", 8, 2))[0]
    assert not d.significant_regression and d.status == "decline"


def test_improvement_and_unchanged():
    ds = diffScorecards(rows("a", 5, 5) + rows("b", 5, 5), rows("a", 8, 2) + rows("b", 5, 5))
    assert [d.status for d in ds] == ["improvement", "unchanged"]


def test_all_pass_zero_variance():
    d = diffScorecards(rows("a", 5, 0), rows("a", 5, 0))[0]
    assert d.p_value == 1.0 and d.status == "unchanged"


def test_missing_categories_sorted_and_not_flagged():
    ds = diffScorecards(rows("z", 1, 0), rows("b", 1, 0))
    assert [(d.category, d.status) for d in ds] == [
        ("b", "missing_baseline"),
        ("z", "missing_candidate"),
    ]
    assert not any(d.significant_regression for d in ds)


def test_deterministic_and_whitespace():
    a = rows(" x ", 3, 1)
    assert diffScorecards(a, a) == diffScorecards(list(reversed(a)), a)
    assert diffScorecards(a, a)[0].category == "x"


def test_invalid_inputs():
    with pytest.raises(TypeError):
        diffScorecards(None, [])
    with pytest.raises(TypeError):
        diffScorecards("abc", [])
    with pytest.raises(TypeError):
        diffScorecards([1], [])
    with pytest.raises(ValueError):
        diffScorecards([{"category": "", "passed": True}], [])
    with pytest.raises(ValueError):
        diffScorecards([{"category": "a", "passed": 1}], [])
    with pytest.raises(ValueError):
        diffScorecards([], [], alpha=0)
    with pytest.raises(TypeError):
        diffScorecards([], [], alpha="x")


def test_format_output():
    out = formatScorecardDiff(diffScorecards(rows("a", 9, 1), rows("a", 9, 1)))
    assert out.splitlines()[1] == "a | 9/10 | 9/10 | +0.0000 | 0.5000 | unchanged"
    assert "n/a" in formatScorecardDiff(diffScorecards(rows("a", 1, 0), []))
