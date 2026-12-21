from types import SimpleNamespace

import pytest

from subnet_replay.shadow_judge_disagreement_log import logShadowJudgeDisagreements


def rec(c, p, s, lane):
    return {"criterion_id": c, "primary_verdict": p, "shadow_verdict": s, "lane": lane}


DATA = [
    rec("c2", "pass", "fail", "zeta"),
    rec("c1", "pass", "pass", "alpha"),
    rec("c1", "PASS", "fail", "alpha"),
    rec("c2", "pass", "pass", "zeta"),
    rec("c2", "fail", "pass", "alpha"),
]


def test_empty():
    r = logShadowJudgeDisagreements([])
    assert r.total == 0 and r.mismatch_rate is None and r.criteria == ()


def test_grouping_and_rates():
    r = logShadowJudgeDisagreements(DATA)
    assert r.total == 5 and r.mismatches == 3 and r.lane_count == 2
    assert [c.criterion_id for c in r.criteria] == ["c1", "c2"]
    c1, c2 = r.criteria
    assert (c1.total, c1.mismatches, c1.mismatch_rate) == (2, 1, 0.5)
    assert c2.mismatches == 2
    assert [c.criterion_id for c in r.disagreements] == ["c2", "c1"]


def test_lane_tags_anonymized():
    r = logShadowJudgeDisagreements(DATA)
    assert r.criteria[0].lane_tags == ("lane-1",)
    assert r.criteria[1].lane_tags == ("lane-1", "lane-2")
    assert "alpha" not in str(r.to_dict()) and "zeta" not in str(r.to_dict())


def test_order_independent():
    a = logShadowJudgeDisagreements(DATA)
    b = logShadowJudgeDisagreements(list(reversed(DATA)))
    assert a == b


def test_pair_counts_and_objects():
    objs = [SimpleNamespace(**d) for d in DATA]
    r = logShadowJudgeDisagreements(iter(objs))
    assert r.criteria[1].pair_counts == (("fail", "pass", 1), ("pass", "fail", 1))
    assert r.to_dict()["criteria"][0]["pair_counts"][0]["count"] == 1


def test_no_mismatch():
    r = logShadowJudgeDisagreements([rec("c", "pass", "Pass", "x")])
    assert r.disagreements == () and r.mismatch_rate == 0.0


@pytest.mark.parametrize(
    "bad",
    [
        {"criterion_id": "c", "primary_verdict": "a", "shadow_verdict": "b"},
        rec("", "a", "b", "x"),
        rec("c", " ", "b", "x"),
        rec("c", "a", 3, "x"),
        rec("c", "a", "b", None),
    ],
)
def test_invalid_records(bad):
    with pytest.raises(ValueError):
        logShadowJudgeDisagreements([bad])


def test_invalid_container():
    with pytest.raises(TypeError):
        logShadowJudgeDisagreements("abc")
    with pytest.raises(TypeError):
        logShadowJudgeDisagreements(5)
