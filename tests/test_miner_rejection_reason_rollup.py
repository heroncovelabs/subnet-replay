import copy

import pytest

from subnet_replay.miner_rejection_reason_rollup import (
    OTHER,
    SETUP_FAILURE,
    TEST_FAILURE,
    RejectionRollup,
    anonymize_miner,
    classify_reason,
    render_rollup_markdown,
    rollup_rejections,
)


def ev(miner, outcome, reason):
    return {"miner": miner, "outcome": outcome, "reason": reason}


EVENTS = [
    ev("a", "rejected", "Tests failed: pytest exit"),
    ev("b", "no_delivery", "dependency install error"),
    ev("c", "no_delivery", "Setup crashed"),
    ev("a", "rejected", "timed out"),
    ev("d", "rejected", "weird"),
]


def test_classify():
    assert classify_reason("  Pytest   FAILED ") == TEST_FAILURE
    assert classify_reason("install broke") == SETUP_FAILURE
    assert classify_reason("deadline exceeded") == "timeout"
    assert classify_reason("Graded score mismatch") == "grading mismatch"
    assert classify_reason("???") == OTHER
    assert classify_reason("Tests failed in the private repo") == TEST_FAILURE
    assert classify_reason("pytest failed on the public repo") == TEST_FAILURE
    assert classify_reason("nothing in the public repo") == OTHER


def test_rollup_counts_and_order():
    r = rollup_rejections(EVENTS)
    assert r.total == 5
    assert [c.failure_class for c in r.classes] == [SETUP_FAILURE, "other", "test failure", "timeout"]
    assert r.setup_failures == 2 and r.test_failures == 1
    first = r.classes[0]
    assert (first.count, first.rejected, first.no_delivery, first.miners) == (2, 0, 2, 2)
    assert first.percentage == 40.0
    assert len(r.miner_labels) == 4


def test_anonymization_hides_ids():
    label = anonymize_miner("secret-id")
    assert label == anonymize_miner(" secret-id ")
    assert label.startswith("miner-") and "secret" not in label
    text = render_rollup_markdown(rollup_rejections([ev("secret-id", "rejected", "x")]))
    assert "secret" not in text


def test_deterministic_and_no_mutation():
    snapshot = copy.deepcopy(EVENTS)
    assert rollup_rejections(EVENTS) == rollup_rejections(iter(EVENTS))
    assert EVENTS == snapshot


def test_empty():
    r = rollup_rejections([])
    assert r == RejectionRollup(0, (), 0, 0, ())
    assert "_No rejections" in render_rollup_markdown(r)


def test_render():
    text = render_rollup_markdown(rollup_rejections(EVENTS), title="T")
    assert text.startswith("## T\n")
    assert "| setup failure | 2 | 0 | 2 | 2 | 40.0% |" in text
    assert "Setup failures: 2; test failures: 1." in text
    assert text.rstrip().endswith("The Ormas team")


@pytest.mark.parametrize(
    "bad,exc",
    [
        (None, TypeError),
        ("abc", TypeError),
        ({"miner": "a"}, TypeError),
        ([1], TypeError),
        ([ev("", "rejected", "x")], ValueError),
        ([ev(None, "rejected", "x")], TypeError),
        ([ev("a", "bogus", "x")], ValueError),
        ([ev("a", None, "x")], TypeError),
        ([ev("a", "rejected", " ")], ValueError),
        ([ev("a", "rejected", 3)], TypeError),
    ],
)
def test_invalid_inputs(bad, exc):
    with pytest.raises(exc):
        rollup_rejections(bad)


def test_render_invalid():
    with pytest.raises(TypeError):
        render_rollup_markdown("x")
    with pytest.raises(TypeError):
        render_rollup_markdown(rollup_rejections([]), title=1)
