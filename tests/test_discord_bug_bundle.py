import hashlib
import json

import pytest

from subnet_replay.discord_bug_bundle import (
    DISCORD_SNIPPET_LIMIT,
    MANIFEST_FILE,
    SNIPPET_FILE,
    TRACE_FILE,
    VIEWER_FILE,
    build_discord_bug_bundle,
    render_discord_snippet,
    render_viewer_html,
)

SECRET = "hunter2"
API_KEY = "sk-" + "abcd1234" * 3
PRIVATE_URL = "http://10.0.0.5:8091/axon"
ALL_FILES = {TRACE_FILE, SNIPPET_FILE, VIEWER_FILE, MANIFEST_FILE}


def _records():
    return [
        {
            "subnet_uid": 1,
            "operation": "quote",
            "status_code": 200,
            "latency_ms": 40.0,
            "note": "retried with Bearer " + SECRET,
        },
        {
            "subnet_uid": 76,
            "operation": "score",
            "status_code": 503,
            "latency_ms": 812.5,
            "error": f"upstream {PRIVATE_URL} rejected api_key={API_KEY}",
        },
        {"subnet_uid": 1, "operation": "commit", "status_code": 200, "latency_ms": 7, "password": SECRET},
    ]


def _bundle_text(path):
    return "".join((path / name).read_text(encoding="utf-8") for name in sorted(ALL_FILES))


def test_bundle_writes_all_artifacts_with_manifest_hashes(tmp_path):
    out = tmp_path / "bundle"
    result = build_discord_bug_bundle(_records(), out)

    assert {p.name for p in out.iterdir()} == ALL_FILES
    assert result.output_dir == out
    assert result.record_count == 3
    assert result.error_count == 1
    manifest = json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["record_count"] == 3
    assert manifest["files"] == result.files
    assert set(result.files) == ALL_FILES - {MANIFEST_FILE}
    for name, digest in result.files.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest


def test_bundle_never_contains_secrets(tmp_path):
    out = tmp_path / "bundle"
    build_discord_bug_bundle(_records(), out, title=f"crash with password={SECRET}")
    text = _bundle_text(out)
    for leaked in (SECRET, API_KEY, PRIVATE_URL, "10.0.0.5"):
        assert leaked not in text
    assert "[TOKEN-" in text and "[KEY-" in text and "[URL-" in text


def test_redacted_trace_preserves_order_and_structure(tmp_path):
    out = tmp_path / "bundle"
    build_discord_bug_bundle(_records(), out)
    lines = (out / TRACE_FILE).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert [row["operation"] for row in rows] == ["quote", "score", "commit"]
    assert rows[0]["note"].startswith("retried with Bearer [TOKEN-")
    assert rows[2]["password"].startswith("[KEY-")
    assert rows[1]["latency_ms"] == 812.5


def test_bundle_is_byte_identical_across_runs(tmp_path):
    first = build_discord_bug_bundle(_records(), tmp_path / "a")
    second = build_discord_bug_bundle(_records(), tmp_path / "b")
    assert first.files == second.files
    assert _bundle_text(tmp_path / "a") == _bundle_text(tmp_path / "b")


def test_salt_changes_pseudonyms(tmp_path):
    plain = build_discord_bug_bundle(_records(), tmp_path / "a")
    salted = build_discord_bug_bundle(_records(), tmp_path / "b", salt="private")
    assert plain.files[TRACE_FILE] != salted.files[TRACE_FILE]


def test_bundle_does_not_mutate_input(tmp_path):
    records = _records()
    build_discord_bug_bundle(records, tmp_path / "bundle")
    assert records == _records()


def test_snippet_file_matches_result_and_limit(tmp_path):
    out = tmp_path / "bundle"
    result = build_discord_bug_bundle(_records(), out)
    assert (out / SNIPPET_FILE).read_text(encoding="utf-8") == result.snippet + "\n"
    assert len(result.snippet) <= DISCORD_SNIPPET_LIMIT


def test_snippet_content_summarizes_failures():
    snippet = render_discord_snippet(_records(), title="Replay broke")
    lines = snippet.splitlines()
    assert lines[0] == "**Replay broke**"
    assert lines[1] == "`3 records | 1 error | subnets 1, 76 | 859.5 ms total`"
    assert lines[2] == "Failing steps:"
    assert lines[3].startswith("- #2 subnet 76 `score` → 503 (812.5 ms): upstream ")
    assert TRACE_FILE in lines[-1] and VIEWER_FILE in lines[-1]


def test_snippet_without_failures():
    records = [{"subnet_uid": 3, "operation": "ping", "status_code": 200, "latency_ms": 1}]
    snippet = render_discord_snippet(records)
    assert "No failing steps recorded." in snippet
    assert "1 record | 0 errors | subnets 3 | 1.0 ms total" in snippet


def test_snippet_empty_records_uses_default_title():
    snippet = render_discord_snippet([], title="   ")
    assert snippet.startswith("**Subnet Replay Bug Report**")
    assert "0 records | 0 errors | 0.0 ms total" in snippet


def test_snippet_error_field_without_status_counts_as_failure():
    snippet = render_discord_snippet([{"operation": "sync", "error": "boom"}])
    assert "- #1 `sync`: boom" in snippet
    assert "1 error" in snippet


def test_snippet_ignores_bool_status_and_non_finite_latency():
    records = [{"status_code": True, "latency_ms": float("nan")}, {"latency_ms": True}]
    snippet = render_discord_snippet(records)
    assert "0 errors" in snippet and "0.0 ms total" in snippet


def test_snippet_truncates_many_failures_within_limit():
    records = [
        {"subnet_uid": i, "operation": "op", "status_code": 500, "latency_ms": 1, "error": "x" * 200}
        for i in range(50)
    ]
    snippet = render_discord_snippet(records)
    assert len(snippet) <= DISCORD_SNIPPET_LIMIT
    assert "more" in snippet
    assert "x" * 200 not in snippet
    listed = [line for line in snippet.splitlines() if line.startswith("- #")]
    assert 0 < len(listed) <= 10


def test_snippet_respects_small_limit():
    snippet = render_discord_snippet(_records(), max_chars=240)
    assert len(snippet) <= 240
    assert snippet.endswith(VIEWER_FILE + "` (open offline in a browser).")
    assert "- … and 1 more" in snippet


def test_snippet_hard_truncates_when_header_does_not_fit():
    snippet = render_discord_snippet(_records(), max_chars=10)
    assert len(snippet) == 10
    assert snippet.endswith("…")


def test_snippet_defuses_mentions_and_backticks():
    records = [{"operation": "a`b", "error": "ping @everyone\n```inject```"}]
    snippet = render_discord_snippet(records, title="@here help")
    assert "@everyone" not in snippet and "@here" not in snippet
    assert "```" not in snippet
    assert "a'b" in snippet


@pytest.mark.parametrize("bad", [0, DISCORD_SNIPPET_LIMIT + 1, -5])
def test_snippet_rejects_out_of_range_limit(bad):
    with pytest.raises(ValueError):
        render_discord_snippet([], max_chars=bad)


@pytest.mark.parametrize("bad", [True, 10.0, "100"])
def test_snippet_rejects_non_int_limit(bad):
    with pytest.raises(TypeError):
        render_discord_snippet([], max_chars=bad)


def test_viewer_is_offline_and_escaped():
    records = [{"operation": "<script>alert(1)</script>", "status_code": 500, "latency_ms": 2}]
    page = render_viewer_html(records, title="<b>t</b>")
    assert page.startswith("<!DOCTYPE html>")
    assert "<script" not in page
    assert "&lt;script&gt;" in page
    assert "&lt;b&gt;t&lt;/b&gt;" in page
    assert "http://" not in page and "https://" not in page
    assert '<tr class="error">' in page
    assert "1 record, 1 error." in page


def test_viewer_lists_every_record_in_order():
    page = render_viewer_html(_records())
    assert page.count("<tr><td>") + page.count('<tr class="error"><td>') == 3
    assert page.index("quote") < page.index("score") < page.index("commit")


def test_bundle_refuses_non_empty_directory(tmp_path):
    (tmp_path / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_discord_bug_bundle(_records(), tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"keep.txt"}


def test_bundle_refuses_file_target(tmp_path):
    target = tmp_path / "file"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_discord_bug_bundle(_records(), target)


def test_bundle_accepts_existing_empty_directory(tmp_path):
    result = build_discord_bug_bundle([], tmp_path)
    assert result.record_count == 0 and result.error_count == 0
    assert (tmp_path / TRACE_FILE).read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("bad", [None, "abc", b"abc", {"a": 1}])
def test_bundle_rejects_non_iterable_records(tmp_path, bad):
    with pytest.raises(TypeError):
        build_discord_bug_bundle(bad, tmp_path / "bundle")


def test_bundle_rejects_non_mapping_record_without_writing(tmp_path):
    out = tmp_path / "bundle"
    with pytest.raises(TypeError, match="record 1"):
        build_discord_bug_bundle([{"a": 1}, [1, 2]], out)
    assert not out.exists()


def test_bundle_rejects_unredactable_values_without_writing(tmp_path):
    out = tmp_path / "bundle"
    with pytest.raises(TypeError):
        build_discord_bug_bundle([{"payload": object()}], out)
    assert not out.exists()


def test_bundle_rejects_non_string_title(tmp_path):
    with pytest.raises(TypeError):
        build_discord_bug_bundle([], tmp_path / "bundle", title=None)
