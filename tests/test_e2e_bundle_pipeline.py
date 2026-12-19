import csv
import hashlib
import io
import json

import pytest

from subnet_replay.e2e_bundle_pipeline import (
    CSV_FILE,
    INSPECT_FILE,
    MANIFEST_FILE,
    OTLP_FILE,
    TIMELINE_FILE,
    TRACE_FILE,
    BundlePipelineError,
    build_support_bundle,
    main,
    run_bundle_pipeline,
)

SECRET = "hunter2"
PRIVATE_URL = "http://10.0.0.5:8091/axon"
ALL_FILES = {TRACE_FILE, INSPECT_FILE, TIMELINE_FILE, OTLP_FILE, CSV_FILE, MANIFEST_FILE}


def _records():
    return [
        {
            "subnet_uid": 1,
            "operation": "quote",
            "request_digest": "a" * 64,
            "status_code": 200,
            "latency_ms": 12.5,
            "cost_usd": 0.25,
            "headers": {"Authorization": f"Bearer {SECRET}"},
            "endpoint": PRIVATE_URL,
        },
        {
            "subnet_uid": 2,
            "operation": "infer",
            "request_digest": "b" * 64,
            "status_code": 500,
            "latency_ms": 30.0,
            "cost_usd": 1.0,
            "note": f"retry with api_key={SECRET}",
        },
        {
            "subnet_uid": 1,
            "operation": "quote",
            "request_digest": "c" * 64,
            "status_code": 200,
            "latency_ms": 7.5,
            "cost_usd": 0.25,
        },
    ]


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _read_all(directory):
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir())}


def test_bundle_contains_every_artifact_and_manifest_hashes(tmp_path):
    out = tmp_path / "bundle"
    result = build_support_bundle(_records(), out)

    assert result.output_dir == out
    assert result.record_count == 3
    files = _read_all(out)
    assert set(files) == ALL_FILES
    assert set(result.files) == ALL_FILES - {MANIFEST_FILE}
    manifest = json.loads(files[MANIFEST_FILE])
    assert manifest == {"workflow_id": "support-bundle", "record_count": 3, "files": result.files}
    for name, digest in result.files.items():
        assert hashlib.sha256(files[name]).hexdigest() == digest


def test_no_artifact_leaks_secrets_or_private_urls(tmp_path):
    out = tmp_path / "bundle"
    build_support_bundle(_records(), out)
    for name, data in _read_all(out).items():
        text = data.decode("utf-8")
        assert SECRET not in text, name
        assert "10.0.0.5" not in text, name


def test_redacted_trace_preserves_structure_and_numbers(tmp_path):
    out = tmp_path / "bundle"
    build_support_bundle(_records(), out)
    lines = (out / TRACE_FILE).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == 3
    assert rows[0]["headers"]["Authorization"].startswith("[KEY-")
    assert rows[0]["endpoint"].startswith("[URL-")
    assert rows[1]["note"].startswith("retry with api_key=[KEY-")
    assert [row["latency_ms"] for row in rows] == [12.5, 30.0, 7.5]
    assert rows[2]["request_digest"] == "c" * 64


def test_inspection_summary(tmp_path):
    out = tmp_path / "bundle"
    build_support_bundle(_records(), out)
    summary = json.loads((out / INSPECT_FILE).read_text(encoding="utf-8"))
    assert summary["call_count"] == 3
    assert summary["error_count"] == 1
    assert summary["total_latency_ms"] == 50.0
    assert summary["total_cost_usd"] == 1.5
    assert [sub["subnet_uid"] for sub in summary["by_subnet"]] == [1, 2]
    assert summary["by_subnet"][0]["call_count"] == 2
    assert summary["by_subnet"][1]["error_count"] == 1


def test_timeline_otlp_and_csv_artifacts(tmp_path):
    out = tmp_path / "bundle"
    build_support_bundle(_records(), out, workflow_id="wf-42", title="Ticket <42>")

    html = (out / TIMELINE_FILE).read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    assert "<title>Ticket &lt;42&gt;</title>" in html
    assert "3 records" in html

    otlp = json.loads((out / OTLP_FILE).read_text(encoding="utf-8"))
    spans = otlp["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert [span["name"] for span in spans] == ["workflow", "quote", "infer", "quote"]
    root_attrs = {attr["key"]: attr["value"] for attr in spans[0]["attributes"]}
    assert root_attrs["subnet_replay.workflow_id"] == {"stringValue": "wf-42"}

    rows = list(csv.DictReader(io.StringIO((out / CSV_FILE).read_text(encoding="utf-8"))))
    assert [row["operation"] for row in rows] == ["quote", "infer", "quote"]
    assert rows[0]["headers.Authorization"].startswith("[KEY-")
    assert json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))["workflow_id"] == "wf-42"


def test_bundle_is_byte_identical_across_runs(tmp_path):
    build_support_bundle(_records(), tmp_path / "one")
    build_support_bundle(_records(), tmp_path / "two")
    assert _read_all(tmp_path / "one") == _read_all(tmp_path / "two")


def test_salt_changes_pseudonyms(tmp_path):
    build_support_bundle(_records(), tmp_path / "plain")
    build_support_bundle(_records(), tmp_path / "salted", salt="pepper")
    plain = (tmp_path / "plain" / TRACE_FILE).read_text(encoding="utf-8")
    salted = (tmp_path / "salted" / TRACE_FILE).read_text(encoding="utf-8")
    assert plain != salted


def test_input_records_are_not_mutated(tmp_path):
    records = _records()
    build_support_bundle(records, tmp_path / "bundle")
    assert records == _records()


def test_empty_records_produce_valid_bundle(tmp_path):
    out = tmp_path / "bundle"
    result = build_support_bundle([], out)
    assert result.record_count == 0
    assert (out / TRACE_FILE).read_text(encoding="utf-8") == ""
    assert (out / CSV_FILE).read_text(encoding="utf-8") == ""
    assert "No records." in (out / TIMELINE_FILE).read_text(encoding="utf-8")
    assert json.loads((out / INSPECT_FILE).read_text(encoding="utf-8"))["call_count"] == 0


def test_existing_empty_directory_is_accepted(tmp_path):
    build_support_bundle(_records(), tmp_path)
    assert {path.name for path in tmp_path.iterdir()} == ALL_FILES


def test_nested_missing_directory_is_created(tmp_path):
    out = tmp_path / "a" / "b"
    build_support_bundle(_records(), out)
    assert {path.name for path in out.iterdir()} == ALL_FILES


def test_non_empty_directory_is_refused(tmp_path):
    (tmp_path / "stale.txt").write_text("old", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        build_support_bundle(_records(), tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["stale.txt"]


def test_output_path_that_is_a_file_is_refused(tmp_path):
    target = tmp_path / "file"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not a directory"):
        build_support_bundle(_records(), target)


def test_invalid_record_fails_inspection_without_writing(tmp_path):
    records = _records()
    del records[1]["request_digest"]
    out = tmp_path / "bundle"
    with pytest.raises(BundlePipelineError, match=r"^inspection: record 1: missing fields") as info:
        build_support_bundle(records, out)
    assert info.value.stage == "inspection"
    assert not out.exists()


def test_negative_latency_is_rejected(tmp_path):
    records = _records()
    records[0]["latency_ms"] = -1
    with pytest.raises(BundlePipelineError, match="inspection"):
        build_support_bundle(records, tmp_path / "bundle")


def test_non_mapping_record_fails_redaction(tmp_path):
    with pytest.raises(BundlePipelineError, match=r"^redaction: record 0: expected a mapping"):
        build_support_bundle(["not a record"], tmp_path / "bundle")


def test_unredactable_value_fails_redaction(tmp_path):
    records = _records()
    records[0]["extra"] = object()
    with pytest.raises(BundlePipelineError, match="^redaction: cannot redact"):
        build_support_bundle(records, tmp_path / "bundle")


@pytest.mark.parametrize("records", [None, "abc", {"subnet_uid": 1}])
def test_records_must_be_an_iterable_of_mappings(tmp_path, records):
    with pytest.raises(TypeError, match="records must be an iterable"):
        build_support_bundle(records, tmp_path / "bundle")


@pytest.mark.parametrize("workflow_id", ["", "   ", None])
def test_workflow_id_must_be_non_empty(tmp_path, workflow_id):
    with pytest.raises(ValueError, match="workflow_id"):
        build_support_bundle(_records(), tmp_path / "bundle", workflow_id=workflow_id)


def test_title_must_be_a_string(tmp_path):
    with pytest.raises(TypeError, match="title"):
        build_support_bundle(_records(), tmp_path / "bundle", title=None)


def test_run_bundle_pipeline_from_jsonl_file(tmp_path):
    trace = tmp_path / "trace.jsonl"
    _write_jsonl(trace, _records())
    result = run_bundle_pipeline(trace, tmp_path / "from-file")
    build_support_bundle(_records(), tmp_path / "direct")
    assert result.record_count == 3
    assert _read_all(tmp_path / "from-file") == _read_all(tmp_path / "direct")


def test_run_bundle_pipeline_reports_malformed_jsonl(tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text('{"subnet_uid": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(BundlePipelineError, match=r"^load: line 2: invalid JSON"):
        run_bundle_pipeline(trace, tmp_path / "bundle")


def test_main_builds_bundle(tmp_path, capsys):
    trace = tmp_path / "trace.jsonl"
    _write_jsonl(trace, _records())
    out = tmp_path / "bundle"
    code = main([str(trace), str(out), "--workflow-id", "cli-run", "--salt", "pepper"])
    assert code == 0
    assert {path.name for path in out.iterdir()} == ALL_FILES
    stdout = capsys.readouterr().out
    assert "wrote 3 record(s)" in stdout
    assert MANIFEST_FILE in stdout
    assert json.loads((out / MANIFEST_FILE).read_text(encoding="utf-8"))["workflow_id"] == "cli-run"


def test_main_reports_missing_input(tmp_path, capsys):
    code = main([str(tmp_path / "missing.jsonl"), str(tmp_path / "bundle")])
    assert code == 1
    assert capsys.readouterr().err.startswith("error: ")
    assert not (tmp_path / "bundle").exists()


def test_main_reports_non_empty_output_dir(tmp_path, capsys):
    trace = tmp_path / "trace.jsonl"
    _write_jsonl(trace, _records())
    code = main([str(trace), str(tmp_path)])
    assert code == 1
    assert "not empty" in capsys.readouterr().err
