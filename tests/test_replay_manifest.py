import copy
import hashlib

import pytest

from subnet_replay.replay_manifest import (
    ALGORITHM,
    MANIFEST_VERSION,
    build_corpus_manifest,
    verify_corpus_manifest,
)

CREATED_AT = "2026-01-01T00:00:00Z"
FILES = {
    "traces/b.jsonl": b'{"step":2}\n',
    "traces/a.jsonl": '{"step":1}\n',
}


def test_build_records_sha256_and_size_sorted_by_path():
    manifest = build_corpus_manifest(FILES, created_at=CREATED_AT)
    assert manifest["version"] == MANIFEST_VERSION
    assert manifest["algorithm"] == ALGORITHM == "sha256"
    assert manifest["created_at"] == CREATED_AT
    assert manifest["file_count"] == 2
    assert list(manifest["files"]) == ["traces/a.jsonl", "traces/b.jsonl"]
    assert manifest["files"]["traces/b.jsonl"] == {
        "sha256": hashlib.sha256(b'{"step":2}\n').hexdigest(),
        "size": 11,
    }
    assert len(manifest["corpus_sha256"]) == 64


def test_str_and_bytes_content_hash_identically():
    m_str = build_corpus_manifest({"a": "héllo"}, created_at=CREATED_AT)
    m_bytes = build_corpus_manifest({"a": "héllo".encode("utf-8")}, created_at=CREATED_AT)
    m_bytearray = build_corpus_manifest({"a": bytearray("héllo", "utf-8")}, created_at=CREATED_AT)
    assert m_str == m_bytes == m_bytearray
    assert m_str["files"]["a"]["size"] == 6


def test_build_is_deterministic_and_order_independent():
    reordered = dict(reversed(list(FILES.items())))
    assert build_corpus_manifest(FILES, created_at=CREATED_AT) == build_corpus_manifest(
        reordered, created_at=CREATED_AT
    )


def test_created_at_does_not_affect_corpus_digest():
    m1 = build_corpus_manifest(FILES, created_at=CREATED_AT)
    m2 = build_corpus_manifest(FILES, created_at="2027-06-30T12:00:00Z")
    assert m1["corpus_sha256"] == m2["corpus_sha256"]
    assert m1["created_at"] != m2["created_at"]


def test_corpus_digest_changes_with_content_or_path():
    base = build_corpus_manifest(FILES, created_at=CREATED_AT)["corpus_sha256"]
    edited = dict(FILES, **{"traces/a.jsonl": '{"step":9}\n'})
    renamed = {"traces/c.jsonl" if k == "traces/a.jsonl" else k: v for k, v in FILES.items()}
    assert build_corpus_manifest(edited, created_at=CREATED_AT)["corpus_sha256"] != base
    assert build_corpus_manifest(renamed, created_at=CREATED_AT)["corpus_sha256"] != base


def test_empty_corpus():
    manifest = build_corpus_manifest({}, created_at=CREATED_AT)
    assert manifest["files"] == {}
    assert manifest["file_count"] == 0
    assert manifest["corpus_sha256"] == hashlib.sha256(b"").hexdigest()
    assert verify_corpus_manifest({}, manifest)["ok"] is True


def test_empty_file_content():
    manifest = build_corpus_manifest({"empty.jsonl": b""}, created_at=CREATED_AT)
    assert manifest["files"]["empty.jsonl"] == {
        "sha256": hashlib.sha256(b"").hexdigest(),
        "size": 0,
    }


def test_verify_round_trip_ok():
    manifest = build_corpus_manifest(FILES, created_at=CREATED_AT)
    result = verify_corpus_manifest(FILES, manifest)
    assert result == {
        "ok": True,
        "missing": [],
        "extra": [],
        "changed": [],
        "corpus_sha256": manifest["corpus_sha256"],
    }


def test_verify_reports_missing_extra_and_changed():
    manifest = build_corpus_manifest(FILES, created_at=CREATED_AT)
    current = {
        "traces/b.jsonl": b'{"step":2, "tampered":true}\n',
        "traces/z.jsonl": b"new\n",
    }
    result = verify_corpus_manifest(current, manifest)
    assert result["ok"] is False
    assert result["missing"] == ["traces/a.jsonl"]
    assert result["extra"] == ["traces/z.jsonl"]
    assert result["changed"] == ["traces/b.jsonl"]
    assert result["corpus_sha256"] != manifest["corpus_sha256"]


def test_verify_detects_size_mismatch_in_manifest():
    manifest = build_corpus_manifest(FILES, created_at=CREATED_AT)
    tampered = copy.deepcopy(manifest)
    tampered["files"]["traces/a.jsonl"]["size"] += 1
    result = verify_corpus_manifest(FILES, tampered)
    assert result["changed"] == ["traces/a.jsonl"]
    assert result["ok"] is False


def test_verify_does_not_mutate_inputs():
    manifest = build_corpus_manifest(FILES, created_at=CREATED_AT)
    snapshot = copy.deepcopy(manifest)
    files_snapshot = dict(FILES)
    verify_corpus_manifest(FILES, manifest)
    assert manifest == snapshot
    assert FILES == files_snapshot


@pytest.mark.parametrize("created_at", ["", None, 1700000000])
def test_build_rejects_invalid_created_at(created_at):
    with pytest.raises(ValueError):
        build_corpus_manifest(FILES, created_at=created_at)


@pytest.mark.parametrize("files_map", [{"": b"x"}, {1: b"x"}])
def test_build_rejects_invalid_paths(files_map):
    with pytest.raises(ValueError):
        build_corpus_manifest(files_map, created_at=CREATED_AT)


def test_build_rejects_non_mapping_and_bad_content():
    with pytest.raises(TypeError):
        build_corpus_manifest([("a", b"x")], created_at=CREATED_AT)
    with pytest.raises(TypeError):
        build_corpus_manifest({"a": 123}, created_at=CREATED_AT)


def test_build_requires_keyword_created_at():
    with pytest.raises(TypeError):
        build_corpus_manifest(FILES, CREATED_AT)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: m.pop("files"),
        lambda m: m.update(files=["traces/a.jsonl"]),
        lambda m: m.update(version=MANIFEST_VERSION + 1),
        lambda m: m.update(algorithm="md5"),
    ],
)
def test_verify_rejects_malformed_manifest(mutate):
    manifest = build_corpus_manifest(FILES, created_at=CREATED_AT)
    mutate(manifest)
    with pytest.raises(ValueError):
        verify_corpus_manifest(FILES, manifest)


def test_verify_rejects_non_mapping_manifest():
    with pytest.raises(ValueError):
        verify_corpus_manifest(FILES, None)
