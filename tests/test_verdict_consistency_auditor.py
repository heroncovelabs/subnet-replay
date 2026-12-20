from types import SimpleNamespace

import pytest

from subnet_replay.verdict_consistency_auditor import (
    DigestConsistency,
    VerdictConsistencyReport,
    auditVerdictConsistency,
)


def _verdicts():
    return [
        {"contract_digest": "sha256:bbb", "verdict": "accept"},
        {"contract_digest": "sha256:aaa", "verdict": "accept"},
        {"contract_digest": "sha256:bbb", "verdict": "reject"},
        {"contract_digest": "sha256:aaa", "verdict": "accept"},
        {"contract_digest": "sha256:bbb", "verdict": "accept"},
        {"contract_digest": "sha256:ccc", "verdict": "reject"},
        {"contract_digest": "sha256:ddd", "verdict": "accept"},
        {"contract_digest": "sha256:ddd", "verdict": "reject"},
    ]


def test_happy_path_groups_by_digest_in_sorted_order():
    report = auditVerdictConsistency(_verdicts())

    assert isinstance(report, VerdictConsistencyReport)
    assert [entry.contract_digest for entry in report.digests] == [
        "sha256:aaa",
        "sha256:bbb",
        "sha256:ccc",
        "sha256:ddd",
    ]
    assert report.verdict_count == 8
    assert report.digest_count == 4
    assert report.repeated_digest_count == 3


def test_per_digest_counts_majority_and_score():
    by_digest = auditVerdictConsistency(_verdicts()).by_digest()

    assert by_digest["sha256:aaa"] == DigestConsistency("sha256:aaa", 2, (("accept", 2),), "accept", 1.0)
    bbb = by_digest["sha256:bbb"]
    assert bbb.verdict_counts == (("accept", 2), ("reject", 1))
    assert bbb.majority_verdict == "accept"
    assert bbb.consistency_score == pytest.approx(2 / 3)
    assert bbb.repeated and not bbb.consistent

    ccc = by_digest["sha256:ccc"]
    assert ccc.consistency_score == 1.0
    assert ccc.consistent and not ccc.repeated


def test_tie_has_no_majority_and_counts_sorted_by_label():
    ddd = auditVerdictConsistency(_verdicts()).by_digest()["sha256:ddd"]

    assert ddd.verdict_counts == (("accept", 1), ("reject", 1))
    assert ddd.majority_verdict is None
    assert ddd.consistency_score == 0.5


def test_disagreements_least_consistent_first():
    report = auditVerdictConsistency(_verdicts())

    assert [entry.contract_digest for entry in report.disagreements] == ["sha256:ddd", "sha256:bbb"]
    assert report.disagreement_count == 2


def test_disagreement_ties_break_by_verdict_count_then_digest():
    verdicts = [
        {"contract_digest": "z", "verdict": "accept"},
        {"contract_digest": "z", "verdict": "reject"},
        {"contract_digest": "y", "verdict": "accept"},
        {"contract_digest": "y", "verdict": "reject"},
        {"contract_digest": "x", "verdict": "accept"},
        {"contract_digest": "x", "verdict": "accept"},
        {"contract_digest": "x", "verdict": "reject"},
        {"contract_digest": "x", "verdict": "reject"},
    ]
    report = auditVerdictConsistency(verdicts)

    assert [entry.contract_digest for entry in report.disagreements] == ["x", "y", "z"]


def test_pooled_score_covers_only_repeated_digests():
    report = auditVerdictConsistency(_verdicts())

    # aaa: 2/2, bbb: 2/3, ddd: 1/2; ccc (single grading) is excluded.
    assert report.consistency_score == pytest.approx(5 / 7)


def test_fully_consistent_input_scores_one_with_no_disagreements():
    verdicts = [{"contract_digest": "d1", "verdict": "accept"}] * 3 + [{"contract_digest": "d2", "verdict": "reject"}] * 2
    report = auditVerdictConsistency(verdicts)

    assert report.disagreements == ()
    assert report.consistency_score == 1.0
    assert all(entry.consistent for entry in report.digests)


def test_three_way_split():
    verdicts = [
        {"contract_digest": "d", "verdict": label} for label in ("accept", "reject", "partial", "reject")
    ]
    entry = auditVerdictConsistency(verdicts).digests[0]

    assert entry.verdict_counts == (("reject", 2), ("accept", 1), ("partial", 1))
    assert entry.majority_verdict == "reject"
    assert entry.consistency_score == 0.5


def test_empty_input_yields_empty_report():
    report = auditVerdictConsistency([])

    assert report == VerdictConsistencyReport((), (), 0, 0, 0, None)
    assert report.by_digest() == {}


def test_only_single_gradings_have_no_pooled_score():
    report = auditVerdictConsistency(
        [{"contract_digest": "a", "verdict": "accept"}, {"contract_digest": "b", "verdict": "reject"}]
    )

    assert report.consistency_score is None
    assert report.repeated_digest_count == 0
    assert report.disagreements == ()


def test_labels_and_digests_are_normalized():
    verdicts = [
        {"contract_digest": " d ", "verdict": "ACCEPT"},
        {"contract_digest": "d", "verdict": " accept\n"},
        {"contract_digest": "d", "verdict": "Accept"},
    ]
    report = auditVerdictConsistency(verdicts)

    assert report.digests == (DigestConsistency("d", 3, (("accept", 3),), "accept", 1.0),)


def test_accepts_objects_generators_and_ignores_extra_fields():
    records = (
        SimpleNamespace(contract_digest="d", verdict="accept", grader="g1"),
        {"contract_digest": "d", "verdict": "reject", "notes": "flaky"},
    )
    report = auditVerdictConsistency(record for record in records)

    assert report.verdict_count == 2
    assert report.disagreements[0].verdict_counts == (("accept", 1), ("reject", 1))


def test_result_is_independent_of_input_order():
    forward = auditVerdictConsistency(_verdicts())
    backward = auditVerdictConsistency(list(reversed(_verdicts())))

    assert forward == backward


def test_report_is_immutable():
    report = auditVerdictConsistency(_verdicts())

    with pytest.raises(AttributeError):
        report.consistency_score = 1.0
    with pytest.raises(AttributeError):
        report.digests[0].majority_verdict = "reject"


@pytest.mark.parametrize("verdicts", [None, "accept", b"accept", {"contract_digest": "d"}, 5])
def test_rejects_non_iterable_input(verdicts):
    with pytest.raises(TypeError):
        auditVerdictConsistency(verdicts)


@pytest.mark.parametrize("record", [None, "d:accept", 3, 1.5])
def test_rejects_non_record_items(record):
    with pytest.raises(TypeError, match="verdict 1 must be a mapping or object"):
        auditVerdictConsistency([{"contract_digest": "d", "verdict": "accept"}, record])


@pytest.mark.parametrize(
    ("record", "error", "message"),
    [
        ({"verdict": "accept"}, ValueError, "missing 'contract_digest'"),
        ({"contract_digest": "d"}, ValueError, "missing 'verdict'"),
        ({"contract_digest": "  ", "verdict": "accept"}, ValueError, "contract_digest must be a non-empty"),
        ({"contract_digest": "d", "verdict": ""}, ValueError, "verdict must be a non-empty"),
        ({"contract_digest": 7, "verdict": "accept"}, TypeError, "contract_digest must be a string"),
        ({"contract_digest": "d", "verdict": True}, TypeError, "verdict must be a string"),
        (SimpleNamespace(contract_digest="d"), ValueError, "missing 'verdict'"),
    ],
)
def test_rejects_malformed_fields(record, error, message):
    with pytest.raises(error, match=message):
        auditVerdictConsistency([record])
