import dataclasses
import hashlib
import random
from types import SimpleNamespace

import pytest

from subnet_replay.delivery_digest_uniqueness_audit import (
    DigestUniquenessReport,
    DuplicateDigestFinding,
    artifact_digest,
    audit_digest_uniqueness,
)

PATCH_A = artifact_digest("diff --git a/public repo/app.py b/public repo/app.py\n+fix\n")
PATCH_B = artifact_digest("diff --git a/private repo/lib.py b/private repo/lib.py\n+fix\n")
PATCH_C = artifact_digest(b"Graded delivery patch C\n")


def _attempt(job_id, attempt, digest):
    return {"job_id": job_id, "attempt": attempt, "digest": digest}


def _mixed_attempts():
    return [
        _attempt("job-public", 1, PATCH_A),
        _attempt("job-public", 2, PATCH_B),
        _attempt("job-public", 3, PATCH_A),
        _attempt("job-public", 4, PATCH_A),
        _attempt("job-private", 1, PATCH_C),
        _attempt("job-private", 2, PATCH_B),
        _attempt("job-private", 3, PATCH_C),
        _attempt("job-graded", 1, PATCH_A),
    ]


def test_artifact_digest_matches_sha256():
    assert artifact_digest("patch") == hashlib.sha256(b"patch").hexdigest()
    assert artifact_digest(b"patch") == artifact_digest("patch")
    assert artifact_digest(bytearray(b"patch")) == artifact_digest("patch")
    assert len(PATCH_A) == 64 and len({PATCH_A, PATCH_B, PATCH_C}) == 3


@pytest.mark.parametrize("artifact", [None, 1, 1.5, ["patch"]])
def test_artifact_digest_rejects_non_text(artifact):
    with pytest.raises(TypeError):
        artifact_digest(artifact)


def test_distinct_patches_are_unique():
    report = audit_digest_uniqueness(
        [_attempt("job", 1, PATCH_A), _attempt("job", 2, PATCH_B), _attempt("job", 3, PATCH_C)]
    )
    assert report == DigestUniquenessReport(findings=(), total_attempts=3, unique_digests=3)
    assert report.unique and report.resubmissions == 0


def test_empty_and_single_attempt():
    assert audit_digest_uniqueness([]).unique
    assert audit_digest_uniqueness([]).total_attempts == 0
    report = audit_digest_uniqueness([_attempt("job", 1, PATCH_A)])
    assert report.unique and report.total_attempts == 1 and report.unique_digests == 1


def test_detects_resubmitted_patches_per_job():
    report = audit_digest_uniqueness(_mixed_attempts())
    assert report.findings == (
        DuplicateDigestFinding(job_id="job-private", digest=PATCH_C, attempts=(1, 3)),
        DuplicateDigestFinding(job_id="job-public", digest=PATCH_A, attempts=(1, 3, 4)),
    )
    assert not report.unique
    assert report.total_attempts == 8
    assert report.unique_digests == 5
    assert report.resubmissions == 3
    assert report.findings[1].first_attempt == 1
    assert report.findings[1].resubmissions == 2


def test_same_digest_across_jobs_is_not_a_resubmission():
    report = audit_digest_uniqueness([_attempt("job-1", 1, PATCH_A), _attempt("job-2", 1, PATCH_A)])
    assert report.unique
    assert report.unique_digests == 2


def test_digest_case_is_normalized():
    report = audit_digest_uniqueness([_attempt("job", 1, PATCH_A), _attempt("job", 2, PATCH_A.upper())])
    assert report.findings == (DuplicateDigestFinding("job", PATCH_A, (1, 2)),)


def test_result_is_independent_of_input_order():
    attempts = _mixed_attempts()
    expected = audit_digest_uniqueness(attempts)
    rng = random.Random(1234)
    for _ in range(20):
        shuffled = attempts[:]
        rng.shuffle(shuffled)
        assert audit_digest_uniqueness(shuffled) == expected


def test_accepts_objects_generators_and_tuples():
    objects = [SimpleNamespace(**entry) for entry in _mixed_attempts()]
    assert audit_digest_uniqueness(objects) == audit_digest_uniqueness(_mixed_attempts())
    assert audit_digest_uniqueness(entry for entry in _mixed_attempts()) == audit_digest_uniqueness(
        tuple(_mixed_attempts())
    )


def test_to_dict_has_fixed_shape():
    report = audit_digest_uniqueness(_mixed_attempts())
    payload = report.to_dict()
    assert list(payload) == ["unique", "total_attempts", "unique_digests", "resubmissions", "findings"]
    assert payload["findings"][0] == {
        "job_id": "job-private",
        "digest": PATCH_C,
        "attempts": [1, 3],
        "resubmissions": 1,
    }


def test_results_are_frozen():
    report = audit_digest_uniqueness(_mixed_attempts())
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.total_attempts = 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.findings[0].digest = PATCH_B


@pytest.mark.parametrize("attempts", [None, "attempts", b"attempts", {"job_id": "job"}, 42])
def test_rejects_non_iterable_input(attempts):
    with pytest.raises(TypeError):
        audit_digest_uniqueness(attempts)


@pytest.mark.parametrize("entry", [None, "entry", b"entry", 3, 2.5])
def test_rejects_non_mapping_entries(entry):
    with pytest.raises(TypeError):
        audit_digest_uniqueness([entry])


@pytest.mark.parametrize(
    "entry",
    [
        {"attempt": 1, "digest": PATCH_A},
        {"job_id": "job", "digest": PATCH_A},
        {"job_id": "job", "attempt": 1},
        _attempt("", 1, PATCH_A),
        _attempt("   ", 1, PATCH_A),
        _attempt(7, 1, PATCH_A),
        _attempt("job", 0, PATCH_A),
        _attempt("job", -1, PATCH_A),
        _attempt("job", True, PATCH_A),
        _attempt("job", 1.0, PATCH_A),
        _attempt("job", "1", PATCH_A),
        _attempt("job", 1, ""),
        _attempt("job", 1, PATCH_A[:-1]),
        _attempt("job", 1, PATCH_A + "0"),
        _attempt("job", 1, "g" * 64),
        _attempt("job", 1, PATCH_A.encode()),
        _attempt("job", 1, None),
    ],
)
def test_rejects_malformed_entries(entry):
    with pytest.raises(ValueError):
        audit_digest_uniqueness([entry])


def test_rejects_repeated_attempt_number():
    with pytest.raises(ValueError, match="duplicate attempt 2"):
        audit_digest_uniqueness([_attempt("job", 2, PATCH_A), _attempt("job", 2, PATCH_B)])


def test_error_names_offending_entry():
    with pytest.raises(ValueError, match="attempt entry 1"):
        audit_digest_uniqueness([_attempt("job", 1, PATCH_A), _attempt("job", 0, PATCH_B)])
