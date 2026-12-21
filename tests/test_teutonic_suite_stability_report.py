import pytest

from subnet_replay.teutonic_suite_stability_report import (
    build_stability_report,
    render_markdown,
)


def rec(t, b, s):
    return {"task_id": t, "batch": b, "score": s}


DATA = [
    rec("a", "b1", 0.0), rec("a", "b2", 1.0),
    rec("b", "b1", 0.5), rec("b", "b2", 0.5),
    rec("c", "b1", 1.0),
]


def test_report_flags_and_orders():
    r = build_stability_report(DATA)
    assert [t.task_id for t in r.tasks] == ["a", "b"]
    assert r.tasks[0].high_variance and r.tasks[0].stddev == 0.5
    assert not r.tasks[1].high_variance
    assert r.skipped_tasks == ("c",)
    assert [t.task_id for t in r.high_variance_tasks] == ["a"]


def test_deterministic_regardless_of_order():
    assert build_stability_report(DATA) == build_stability_report(reversed(DATA))


def test_min_batches():
    r = build_stability_report(DATA, min_batches=3)
    assert r.tasks == () and r.skipped_tasks == ("a", "b", "c")


def test_markdown():
    md = render_markdown(build_stability_report(DATA))
    assert "| a | 2 | 0.5000 | 0.5000 | 0.0000 | 1.0000 | high-variance |" in md
    assert "Skipped (too few batches): c" in md
    assert md.rstrip().endswith("The Ormas team")


@pytest.mark.parametrize(
    "bad",
    [
        [rec("", "b", 0.1)],
        [rec("a", "", 0.1)],
        [rec("a", "b", True)],
        [rec("a", "b", "x")],
        [rec("a", "b", float("nan"))],
        [rec("a", "b", 1.5)],
        [rec("a", "b", -0.1)],
        [rec("a", "b", 0.1), rec("a", "b", 0.2)],
        ["nope"],
    ],
)
def test_invalid_records(bad):
    with pytest.raises(ValueError):
        build_stability_report(bad)


@pytest.mark.parametrize("kw", [{"threshold": -1}, {"threshold": float("inf")},
                                {"threshold": True}, {"min_batches": 1},
                                {"min_batches": 2.0}])
def test_invalid_params(kw):
    with pytest.raises(ValueError):
        build_stability_report(DATA, **kw)
