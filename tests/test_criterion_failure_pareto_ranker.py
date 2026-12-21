import pytest

from subnet_replay.criterion_failure_pareto_ranker import (
    CriterionRank,
    rank_criterion_failures,
    render_pareto_markdown,
)


def d(*names, rejected=True):
    return {"failed_criteria": list(names), "rejected": rejected}


DATA = [d("tests", "lint"), d("tests"), d("tests", "docs"), d("lint"), d("tests", "tests")]


def test_empty():
    assert rank_criterion_failures([]) == []
    assert rank_criterion_failures([d()]) == []


def test_ranking_and_percentages():
    rows = rank_criterion_failures(DATA)
    assert [(r.criterion, r.count) for r in rows] == [("tests", 4), ("lint", 2), ("docs", 1)]
    assert [r.rank for r in rows] == [1, 2, 3]
    assert [r.share_percent for r in rows] == [57.1, 28.6, 14.3]
    assert [r.cumulative_percent for r in rows] == [57.1, 85.7, 100.0]
    assert [r.vital_few for r in rows] == [True, True, False]


def test_duplicate_within_delivery_counted_once():
    assert rank_criterion_failures([d("a", "A", " a ")])[0].count == 1


def test_accepted_skipped():
    assert rank_criterion_failures([d("a", rejected=False)]) == []


def test_tie_break_by_name():
    rows = rank_criterion_failures([d("b"), d("a")])
    assert [r.criterion for r in rows] == ["a", "b"]


def test_top_n_and_min_count():
    assert len(rank_criterion_failures(DATA, top_n=2)) == 2
    rows = rank_criterion_failures(DATA, min_count=2)
    assert [r.criterion for r in rows] == ["tests", "lint"]
    assert rows[-1].cumulative_percent == 85.7


def test_deterministic_and_no_mutation():
    data = [d("x", "y")]
    assert rank_criterion_failures(data) == rank_criterion_failures(iter(data))
    assert data == [d("x", "y")]
    assert isinstance(rank_criterion_failures(data)[0], CriterionRank)


@pytest.mark.parametrize(
    "kw",
    [{"top_n": 0}, {"min_count": 0}, {"threshold": 0}, {"threshold": float("nan")}, {"top_n": True}],
)
def test_bad_options(kw):
    with pytest.raises(ValueError):
        rank_criterion_failures([d("a")], **kw)


@pytest.mark.parametrize(
    "bad",
    [[1], [{"failed_criteria": "abc"}], [{"failed_criteria": [3]}], [{"rejected": 1}]],
)
def test_bad_inputs(bad):
    with pytest.raises(TypeError):
        rank_criterion_failures(bad)


def test_blank_name():
    with pytest.raises(ValueError):
        rank_criterion_failures([d("  ")])


def test_markdown():
    out = render_pareto_markdown(rank_criterion_failures(DATA))
    assert "| 1 | tests | 4 | 57.1 | 57.1 | yes |" in out
    assert "| 3 | docs | 1 | 14.3 | 100.0 | no |" in out
