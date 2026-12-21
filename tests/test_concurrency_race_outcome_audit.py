import dataclasses
import random
from types import SimpleNamespace

import pytest

from subnet_replay.concurrency_race_outcome_audit import (
    RaceAuditReport,
    RaceFinding,
    audit_race_outcomes,
)


def _attempt(worker_id, claim_key, won, observed_winner):
    return {
        "worker_id": worker_id,
        "claim_key": claim_key,
        "won": won,
        "observed_winner": observed_winner,
    }


def _clean_race(claim_key, winner, losers):
    return [_attempt(winner, claim_key, True, winner)] + [
        _attempt(loser, claim_key, False, winner) for loser in losers
    ]


def _trial(trial_id, cap, attempts):
    return {"trial_id": trial_id, "cap": cap, "attempts": attempts}


def _clean_trials():
    return [
        _trial("t1", 1, _clean_race("slot", "w1", ["w2", "w3"])),
        _trial("t2", 2, _clean_race("a", "w2", ["w1"]) + _clean_race("b", "w3", ["w1"])),
        # Cap of one over two contested keys: exactly one key may be granted.
        _trial("t3", 1, _clean_race("a", "w1", ["w2"]) + [
            _attempt("w2", "b", False, None),
            _attempt("w3", "b", False, None),
        ]),
    ]


def test_clean_trials_pass():
    report = audit_race_outcomes(_clean_trials())
    assert report == RaceAuditReport(trials=3, attempts=11, findings=())
    assert report.passed
    assert report.failed_trials == ()


def test_empty_inputs():
    assert audit_race_outcomes([]) == RaceAuditReport(trials=0, attempts=0, findings=())
    report = audit_race_outcomes([_trial("idle", 3, [])])
    assert report.passed and report.trials == 1 and report.attempts == 0


def test_multiple_winners_reported():
    attempts = [
        _attempt("w2", "slot", True, "w2"),
        _attempt("w1", "slot", True, "w1"),
        _attempt("w3", "slot", False, "w1"),
    ]
    report = audit_race_outcomes([_trial("t1", 2, attempts)])
    assert report.findings == (
        RaceFinding("multiple_winners", "t1", "slot", ("w1", "w2"), 1, 2),
        RaceFinding("split_brain", "t1", "slot", ("w1", "w2", "w3"), 1, 2),
    )
    assert not report.passed


def test_multiple_winners_with_unanimous_view_is_not_split_brain():
    attempts = [_attempt("w1", "slot", True, "w1"), _attempt("w2", "slot", True, "w1")]
    report = audit_race_outcomes([_trial("t1", 2, attempts)])
    assert [finding.kind for finding in report.findings] == ["multiple_winners"]


def test_split_brain_on_divergent_views():
    attempts = [
        _attempt("w1", "slot", True, "w1"),
        _attempt("w2", "slot", False, "w2"),
        _attempt("w3", "slot", False, None),
    ]
    report = audit_race_outcomes([_trial("t1", 1, attempts)])
    assert report.findings == (
        RaceFinding("split_brain", "t1", "slot", ("w1", "w2", "w3"), 1, 3),
    )


def test_split_brain_when_shared_view_contradicts_winner():
    attempts = [_attempt("w1", "slot", True, "w2"), _attempt("w2", "slot", False, "w2")]
    report = audit_race_outcomes([_trial("t1", 1, attempts)])
    assert report.findings == (RaceFinding("split_brain", "t1", "slot", ("w1", "w2"), 1, 2),)


def test_split_brain_when_winner_observed_but_none_granted():
    attempts = [_attempt("w1", "slot", False, "w1"), _attempt("w2", "slot", False, "w1")]
    report = audit_race_outcomes([_trial("t1", 1, attempts)])
    assert [finding.kind for finding in report.findings] == ["split_brain", "cap_shortfall"]


def test_cap_exceeded():
    attempts = (
        _clean_race("a", "w1", ["w2"])
        + _clean_race("b", "w2", ["w1"])
        + _clean_race("c", "w3", ["w1"])
    )
    report = audit_race_outcomes([_trial("t1", 2, attempts)])
    assert report.findings == (RaceFinding("cap_exceeded", "t1", None, (), 2, 3),)


def test_cap_shortfall():
    attempts = _clean_race("a", "w1", ["w2"]) + [
        _attempt("w1", "b", False, None),
        _attempt("w2", "b", False, None),
    ]
    report = audit_race_outcomes([_trial("t1", 2, attempts)])
    assert report.findings == (RaceFinding("cap_shortfall", "t1", None, (), 2, 1),)


def test_double_grant_on_one_key_cannot_mask_shortfall():
    attempts = [
        _attempt("w1", "a", True, "w1"),
        _attempt("w2", "a", True, "w1"),
        _attempt("w1", "b", False, None),
    ]
    report = audit_race_outcomes([_trial("t1", 2, attempts)])
    assert [finding.kind for finding in report.findings] == ["multiple_winners", "cap_shortfall"]


def test_findings_across_trials_are_sorted_and_input_order_independent():
    trials = _clean_trials() + [
        _trial("t0", 1, [_attempt("w1", "x", True, "w1"), _attempt("w2", "x", True, "w2")]),
        _trial("t9", 1, [_attempt("w1", "y", False, None)]),
    ]
    expected = audit_race_outcomes(trials)
    assert [(f.trial_id, f.kind) for f in expected.findings] == [
        ("t0", "multiple_winners"),
        ("t0", "split_brain"),
        ("t0", "cap_exceeded"),
        ("t9", "cap_shortfall"),
    ]
    assert expected.failed_trials == ("t0", "t9")
    rng = random.Random(1234)
    for _ in range(20):
        shuffled = [dict(trial, attempts=list(trial["attempts"])) for trial in trials]
        rng.shuffle(shuffled)
        for trial in shuffled:
            rng.shuffle(trial["attempts"])
        assert audit_race_outcomes(shuffled) == expected


def test_accepts_objects_and_generators():
    attempts = (SimpleNamespace(**record) for record in _clean_race("slot", "w1", ["w2"]))
    trial = SimpleNamespace(trial_id="t1", cap=1, attempts=attempts)
    report = audit_race_outcomes(iter([trial]))
    assert report.passed and report.attempts == 2


def test_report_and_finding_are_frozen():
    report = audit_race_outcomes([])
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.trials = 1
    finding = RaceFinding("cap_exceeded", "t1", None, (), 1, 2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        finding.observed = 1


def test_to_dict():
    attempts = [_attempt("w1", "slot", True, "w1"), _attempt("w2", "slot", True, "w1")]
    report = audit_race_outcomes([_trial("t1", 2, attempts)])
    assert report.to_dict() == {
        "trials": 1,
        "attempts": 2,
        "passed": False,
        "failed_trials": ["t1"],
        "findings": [
            {
                "kind": "multiple_winners",
                "trial_id": "t1",
                "claim_key": "slot",
                "workers": ["w1", "w2"],
                "expected": 1,
                "observed": 2,
            }
        ],
    }


def test_render_markdown_pass_and_fail():
    passed = audit_race_outcomes(_clean_trials()).render_markdown()
    assert passed.startswith("## Graded concurrency race audit\n")
    assert "- Verdict: **PASS**" in passed
    assert "| trial |" not in passed
    assert passed.endswith("Signed: The Ormas team\n")

    failed = audit_race_outcomes([_trial("t1", 1, _clean_race("a", "w1", []) + _clean_race(
        "b", "w2", []
    ))]).render_markdown()
    assert "- Verdict: **FAIL**" in failed
    assert "| t1 | cap_exceeded | - | - | 1 | 2 |" in failed
    assert failed.endswith("Signed: The Ormas team\n")


@pytest.mark.parametrize("trials", [None, "trials", b"x", {"trial_id": "t1"}, 5])
def test_rejects_non_iterable_trials(trials):
    with pytest.raises(TypeError):
        audit_race_outcomes(trials)


@pytest.mark.parametrize("trial", [None, "t1", 3, 1.5])
def test_rejects_non_record_trial(trial):
    with pytest.raises(TypeError):
        audit_race_outcomes([trial])


@pytest.mark.parametrize("attempts", [None, "w1", {"worker_id": "w1"}, 7])
def test_rejects_non_iterable_attempts(attempts):
    with pytest.raises(TypeError):
        audit_race_outcomes([_trial("t1", 1, attempts)])


def test_rejects_non_record_attempt():
    with pytest.raises(TypeError):
        audit_race_outcomes([_trial("t1", 1, ["w1"])])


@pytest.mark.parametrize("missing", ["trial_id", "cap", "attempts"])
def test_rejects_missing_trial_field(missing):
    trial = _trial("t1", 1, [])
    del trial[missing]
    with pytest.raises(ValueError, match=missing):
        audit_race_outcomes([trial])


@pytest.mark.parametrize("missing", ["worker_id", "claim_key", "won", "observed_winner"])
def test_rejects_missing_attempt_field(missing):
    record = _attempt("w1", "slot", True, "w1")
    del record[missing]
    with pytest.raises(ValueError, match=missing):
        audit_race_outcomes([_trial("t1", 1, [record])])


@pytest.mark.parametrize("trial_id", ["", None, 7])
def test_rejects_bad_trial_id(trial_id):
    with pytest.raises(ValueError, match="trial_id"):
        audit_race_outcomes([_trial(trial_id, 1, [])])


@pytest.mark.parametrize("cap", [0, -1, True, 1.0, "2", None])
def test_rejects_bad_cap(cap):
    with pytest.raises(ValueError, match="cap"):
        audit_race_outcomes([_trial("t1", cap, [])])


@pytest.mark.parametrize(
    "record",
    [
        _attempt("", "slot", True, "w1"),
        _attempt(1, "slot", True, "w1"),
        _attempt("w1", "", True, "w1"),
        _attempt("w1", None, True, "w1"),
        _attempt("w1", "slot", 1, "w1"),
        _attempt("w1", "slot", "yes", "w1"),
        _attempt("w1", "slot", True, ""),
        _attempt("w1", "slot", True, 3),
    ],
)
def test_rejects_malformed_attempt(record):
    with pytest.raises(ValueError):
        audit_race_outcomes([_trial("t1", 1, [record])])


def test_rejects_duplicate_trial_id():
    with pytest.raises(ValueError, match="duplicate trial_id"):
        audit_race_outcomes([_trial("t1", 1, []), _trial("t1", 2, [])])


def test_rejects_duplicate_attempt_in_trial():
    attempts = [_attempt("w1", "slot", True, "w1"), _attempt("w1", "slot", False, "w1")]
    with pytest.raises(ValueError, match="duplicate attempt"):
        audit_race_outcomes([_trial("t1", 1, attempts)])


def test_same_worker_and_key_allowed_across_trials():
    trials = [
        _trial("t1", 1, _clean_race("slot", "w1", [])),
        _trial("t2", 1, _clean_race("slot", "w1", [])),
    ]
    assert audit_race_outcomes(trials).passed
