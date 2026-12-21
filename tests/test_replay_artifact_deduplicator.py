"""Unit tests for the content-addressed replay artifact deduplicator."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pytest

from subnet_replay.replay_artifact_deduplicator import (
    ArtifactInputError,
    DeduplicationReport,
    StoredArtifact,
    artifact_digest,
    deduplicate_artifacts,
    duplicate_candidates,
)

PUBLIC_TRACE = b"public repo trace: step=quote status=200\n"
PRIVATE_TRACE = b"private repo trace: step=quote status=200\n"
GRADED_LOG = b"Graded sweep log: 3 accepted of 4\n"


def _art(name: str, content: bytes) -> dict[str, object]:
    return {"name": name, "content": content}


@dataclass(frozen=True)
class _Artifact:
    name: str
    content: bytes


def test_digest_matches_hashlib_lowercase_hex():
    digest = artifact_digest(GRADED_LOG)
    assert digest == hashlib.sha256(GRADED_LOG).hexdigest()
    assert len(digest) == 64
    assert digest == digest.lower()


def test_digest_accepts_bytes_like_inputs():
    expected = hashlib.sha256(PUBLIC_TRACE).hexdigest()
    assert artifact_digest(bytearray(PUBLIC_TRACE)) == expected
    assert artifact_digest(memoryview(PUBLIC_TRACE)) == expected


def test_digest_rejects_non_bytes():
    with pytest.raises(TypeError):
        artifact_digest("public repo text")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        artifact_digest(123)  # type: ignore[arg-type]


def test_empty_input_yields_empty_report():
    report = deduplicate_artifacts([])
    assert isinstance(report, DeduplicationReport)
    assert report.total_artifacts == 0
    assert report.unique_artifact_count == 0
    assert report.duplicate_artifacts == 0
    assert report.logical_bytes == 0
    assert report.stored_bytes == 0
    assert report.saved_bytes == 0
    assert report.savings_ratio == 0.0
    assert report.unique_artifacts == ()
    assert report.digests() == ()


def test_distinct_artifacts_have_no_savings():
    report = deduplicate_artifacts(
        [_art("bundle/trace", PUBLIC_TRACE), _art("logs/graded.log", GRADED_LOG)]
    )
    assert report.total_artifacts == 2
    assert report.unique_artifact_count == 2
    assert report.duplicate_artifacts == 0
    assert report.logical_bytes == len(PUBLIC_TRACE) + len(GRADED_LOG)
    assert report.stored_bytes == report.logical_bytes
    assert report.saved_bytes == 0
    assert report.savings_ratio == 0.0
    assert [item.occurrences for item in report.unique_artifacts] == [1, 1]


def test_repeated_sweeps_deduplicate_identical_content():
    artifacts = [
        _art("sweep-1/trace", PUBLIC_TRACE),
        _art("sweep-2/trace", PUBLIC_TRACE),
        _art("sweep-3/trace", PUBLIC_TRACE),
        _art("sweep-1/log", GRADED_LOG),
        _art("sweep-2/log", GRADED_LOG),
    ]
    report = deduplicate_artifacts(artifacts)
    assert report.total_artifacts == 5
    assert report.unique_artifact_count == 2
    assert report.duplicate_artifacts == 3
    assert report.logical_bytes == 3 * len(PUBLIC_TRACE) + 2 * len(GRADED_LOG)
    assert report.stored_bytes == len(PUBLIC_TRACE) + len(GRADED_LOG)
    assert report.saved_bytes == 2 * len(PUBLIC_TRACE) + len(GRADED_LOG)
    assert report.savings_ratio == round(report.saved_bytes / report.logical_bytes, 6)

    by_name = {item.name: item for item in report.unique_artifacts}
    public_entry = by_name["sweep-1/trace"]
    assert public_entry.digest == hashlib.sha256(PUBLIC_TRACE).hexdigest()
    assert public_entry.occurrences == 3
    assert public_entry.names == ("sweep-1/trace", "sweep-2/trace", "sweep-3/trace")
    assert public_entry.duplicate_count == 2
    assert public_entry.bytes_saved == 2 * len(PUBLIC_TRACE)


def test_saved_bytes_equals_logical_minus_stored():
    artifacts = [
        _art("a", PUBLIC_TRACE),
        _art("b", PRIVATE_TRACE),
        _art("c", PUBLIC_TRACE),
        _art("d", GRADED_LOG),
        _art("e", GRADED_LOG),
        _art("f", GRADED_LOG),
    ]
    report = deduplicate_artifacts(artifacts)
    assert report.saved_bytes == report.logical_bytes - report.stored_bytes
    assert report.total_artifacts == 6
    assert report.unique_artifact_count == 3
    assert report.duplicate_artifacts == 3


def test_unique_artifacts_sorted_by_digest():
    artifacts = [
        _art("z", PRIVATE_TRACE),
        _art("a", GRADED_LOG),
        _art("m", PUBLIC_TRACE),
    ]
    report = deduplicate_artifacts(artifacts)
    digests = [item.digest for item in report.unique_artifacts]
    assert digests == sorted(digests)
    assert report.digests() == tuple(digests)


def test_ordering_of_input_does_not_change_report():
    artifacts = [
        _art("sweep-1/trace", PUBLIC_TRACE),
        _art("sweep-2/trace", PUBLIC_TRACE),
        _art("sweep-1/log", GRADED_LOG),
    ]
    forward = deduplicate_artifacts(artifacts)
    reverse = deduplicate_artifacts(list(reversed(artifacts)))
    assert forward == reverse
    assert forward.unique_artifacts == reverse.unique_artifacts


def test_names_within_group_are_sorted():
    report = deduplicate_artifacts(
        [_art("z", GRADED_LOG), _art("a", GRADED_LOG), _art("m", GRADED_LOG)]
    )
    (entry,) = report.unique_artifacts
    assert entry.names == ("a", "m", "z")
    assert entry.name == "a"


def test_nested_sweeps_are_flattened():
    sweeps = [
        [_art("sweep-1/trace", PUBLIC_TRACE), _art("sweep-1/log", GRADED_LOG)],
        [_art("sweep-2/trace", PUBLIC_TRACE)],
    ]
    report = deduplicate_artifacts(sweeps)
    assert report.total_artifacts == 3
    assert report.unique_artifact_count == 2
    assert report.duplicate_artifacts == 1


def test_objects_exposing_attributes_are_supported():
    report = deduplicate_artifacts(
        [_Artifact("one", PRIVATE_TRACE), _Artifact("two", PRIVATE_TRACE)]
    )
    assert report.total_artifacts == 2
    assert report.unique_artifact_count == 1
    (entry,) = report.unique_artifacts
    assert entry.names == ("one", "two")


def test_empty_content_is_a_single_unique_artifact_of_zero_bytes():
    report = deduplicate_artifacts([_art("empty-1", b""), _art("empty-2", b"")])
    assert report.total_artifacts == 2
    assert report.unique_artifact_count == 1
    (entry,) = report.unique_artifacts
    assert entry.digest == hashlib.sha256(b"").hexdigest()
    assert entry.size == 0
    assert report.logical_bytes == 0
    assert report.stored_bytes == 0
    assert report.savings_ratio == 0.0


def test_declared_sha256_matching_content_is_accepted():
    digest = hashlib.sha256(PRIVATE_TRACE).hexdigest()
    report = deduplicate_artifacts(
        [{"name": "trace", "content": PRIVATE_TRACE, "sha256": digest.upper()}]
    )
    assert report.unique_artifact_count == 1
    assert report.unique_artifacts[0].digest == digest


def test_declared_sha256_mismatch_is_rejected():
    wrong = "0" * 64
    with pytest.raises(ArtifactInputError, match="declares sha256"):
        deduplicate_artifacts([{"name": "trace", "content": PUBLIC_TRACE, "sha256": wrong}])


def test_duplicate_names_are_rejected():
    with pytest.raises(ArtifactInputError, match="duplicate artifact name"):
        deduplicate_artifacts([_art("trace", PUBLIC_TRACE), _art("trace", PRIVATE_TRACE)])


@pytest.mark.parametrize("bad_name", ["", "   ", None, 7])
def test_invalid_names_are_rejected(bad_name):
    with pytest.raises(ArtifactInputError):
        deduplicate_artifacts([{"name": bad_name, "content": PUBLIC_TRACE}])


def test_missing_fields_are_rejected():
    with pytest.raises(ArtifactInputError, match="missing required field 'name'"):
        deduplicate_artifacts([{"content": PUBLIC_TRACE}])
    with pytest.raises(ArtifactInputError, match="missing required field 'content'"):
        deduplicate_artifacts([{"name": "trace"}])


@pytest.mark.parametrize("bad_content", ["public repo text", None, 42, [1, 2]])
def test_non_bytes_content_is_rejected(bad_content):
    with pytest.raises(ArtifactInputError, match="content must be bytes-like"):
        deduplicate_artifacts([{"name": "trace", "content": bad_content}])


def test_non_string_declared_sha256_is_rejected():
    with pytest.raises(ArtifactInputError, match="sha256 must be a string"):
        deduplicate_artifacts([{"name": "trace", "content": PUBLIC_TRACE, "sha256": 1234}])


@pytest.mark.parametrize("bad_input", ["public repo text", b"bytes", 12, None, {"name": "x", "content": b"y"}])
def test_non_iterable_or_mapping_top_level_is_rejected(bad_input):
    with pytest.raises(TypeError):
        deduplicate_artifacts(bad_input)


def test_bare_bytes_item_in_iterable_is_rejected():
    with pytest.raises(TypeError):
        deduplicate_artifacts([b"public repo payload"])


def test_lookup_returns_entry_or_none():
    report = deduplicate_artifacts([_art("trace", PUBLIC_TRACE)])
    digest = hashlib.sha256(PUBLIC_TRACE).hexdigest()
    assert report.lookup(digest) == report.unique_artifacts[0]
    assert report.lookup(digest.upper()) == report.unique_artifacts[0]
    assert report.lookup("f" * 64) is None


def test_lookup_rejects_malformed_digest():
    report = deduplicate_artifacts([_art("trace", PUBLIC_TRACE)])
    with pytest.raises(ValueError):
        report.lookup("not-a-digest")
    with pytest.raises(TypeError):
        report.lookup(123)  # type: ignore[arg-type]


def test_duplicate_candidates_lists_only_repeated_groups():
    groups = duplicate_candidates(
        [
            _art("sweep-1/log", GRADED_LOG),
            _art("sweep-2/log", GRADED_LOG),
            _art("sweep-1/trace", PUBLIC_TRACE),
        ]
    )
    assert groups == (("sweep-1/log", "sweep-2/log"),)


def test_duplicate_candidates_empty_when_all_unique():
    assert duplicate_candidates([_art("a", PUBLIC_TRACE), _art("b", PRIVATE_TRACE)]) == ()


def test_stored_artifact_helpers():
    entry = StoredArtifact(
        digest="a" * 64,
        size=10,
        occurrences=4,
        names=("a", "b", "c", "d"),
    )
    assert entry.name == "a"
    assert entry.duplicate_count == 3
    assert entry.bytes_saved == 30
