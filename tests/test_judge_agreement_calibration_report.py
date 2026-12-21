from types import SimpleNamespace

import pytest

from subnet_replay.judge_agreement_calibration_report import (
    PRIMARY_ONLY_ACCEPT,
    SHADOW_ONLY_ACCEPT,
    build_report,
)


def mk(i, p, s, c=None):
    d = {"item": i, "primary": p, "shadow": s}
    if c is not None:
        d["category"] = c
    return d


def test_empty():
    r = build_report([])
    assert r.total == 0
    assert r.cohen_kappa is None
    assert r.observed_agreement is None
    assert r.shadow_false_accept_rate is None


def test_perfect_agreement():
    r = build_report([mk(1, "accept", "accept"), mk(2, "reject", "reject")])
    assert r.cohen_kappa == 1.0
    assert r.observed_agreement == 1.0
    assert r.disagreement_kinds == {}


def test_known_kappa():
    items = (
        [mk(i, "accept", "accept") for i in range(20)]
        + [mk(100 + i, "reject", "accept") for i in range(5)]
        + [mk(200 + i, "accept", "reject") for i in range(10)]
        + [mk(300 + i, "reject", "reject") for i in range(15)]
    )
    r = build_report(items)
    assert r.total == 50
    assert r.observed_agreement == pytest.approx(0.7)
    assert r.expected_agreement == pytest.approx(0.5)
    assert r.cohen_kappa == pytest.approx(0.4)
    assert r.shadow_false_accept_rate == pytest.approx(5 / 20)
    assert r.primary_false_accept_rate == pytest.approx(10 / 25)


def test_single_class_kappa_undefined_when_disagree_possible():
    r = build_report([mk(1, "accept", "accept"), mk(2, "accept", "accept")])
    assert r.cohen_kappa == 1.0
    r = build_report([mk(1, "accept", "reject"), mk(2, "reject", "accept")])
    assert r.cohen_kappa == pytest.approx(-1.0)


def test_categories_and_kinds():
    r = build_report(
        [
            mk(1, "reject", "accept", "format"),
            mk(2, "reject", "accept", "format"),
            mk(3, "accept", "reject", "scope"),
            mk(4, "accept", "reject"),
        ]
    )
    assert r.disagreement_kinds == {PRIMARY_ONLY_ACCEPT: 2, SHADOW_ONLY_ACCEPT: 2}
    assert r.disagreement_categories == {
        f"format|{SHADOW_ONLY_ACCEPT}": 2,
        f"scope|{PRIMARY_ONLY_ACCEPT}": 1,
        f"uncategorized|{PRIMARY_ONLY_ACCEPT}": 1,
    }


def test_bool_verdicts_objects_and_case():
    items = [
        SimpleNamespace(item="a", primary=True, shadow=" ACCEPT "),
        SimpleNamespace(item="b", primary=False, shadow="Reject"),
    ]
    assert build_report(items).cohen_kappa == 1.0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        build_report([mk(1, "maybe", "accept")])
    with pytest.raises(ValueError):
        build_report([mk(1, "accept", "accept"), mk(1, "accept", "accept")])
    with pytest.raises(ValueError):
        build_report([{"primary": "accept", "shadow": "accept"}])
    with pytest.raises(ValueError):
        build_report([mk(1, 1, "accept")])


def test_deterministic():
    items = [mk(i, "accept" if i % 3 else "reject", "accept" if i % 2 else "reject") for i in range(30)]
    assert build_report(items) == build_report(list(items))
    assert build_report(iter(items)) == build_report(items)
