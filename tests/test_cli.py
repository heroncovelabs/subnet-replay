import json

import pytest

from subnet_replay import TraceRecord, canonical_step_key
from subnet_replay.cli import (
    EXIT_ERROR,
    EXIT_OK,
    EXIT_USAGE,
    build_parser,
    load_json_or_jsonl,
    load_records,
    main,
)
from subnet_replay.otlp import export_otlp_json


def _record(subnet_uid, operation, payload, status_code=200, latency_ms=1.0, cost_usd=0.0):
    return {
        "subnet_uid": subnet_uid,
        "operation": operation,
        "request_digest": canonical_step_key(subnet_uid, operation, payload),
        "status_code": status_code,
        "latency_ms": latency_ms,
        "cost_usd": cost_usd,
    }


def _records():
    return [
        _record(76, "quote", {"a": 1}, 200, 40.0, 0.25),
        _record(1, "chat", {"p": "hi"}, 503, 10.5, 0.0),
        _record(76, "fill", {"b": 2}, 200, 9.5, 0.5),
    ]


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return str(path)


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(path)


def _steps():
    return [
        {"subnet_uid": 76, "operation": "quote", "payload": {"a": 1}, "response": {"price": 10}},
        {"subnet_uid": 0, "operation": "ping", "payload": {}, "response": None},
    ]


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


def test_inspect_json_happy_path(tmp_path, capsys):
    trace = _write_json(tmp_path / "trace.json", _records())
    assert main(["inspect", trace, "--json"]) == EXIT_OK
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["call_count"] == 3
    assert payload["error_count"] == 1
    assert payload["total_latency_ms"] == 60.0
    assert payload["total_cost_usd"] == 0.75
    assert [s["subnet_uid"] for s in payload["by_subnet"]] == [1, 76]
    assert payload["by_subnet"][1] == {
        "subnet_uid": 76,
        "call_count": 2,
        "total_latency_ms": 49.5,
        "total_cost_usd": 0.75,
        "error_count": 0,
    }


def test_inspect_jsonl_matches_json_output(tmp_path, capsys):
    rows = _records()
    json_path = _write_json(tmp_path / "trace.json", rows)
    jsonl_path = _write_jsonl(tmp_path / "trace.jsonl", rows)

    assert main(["inspect", json_path, "--json"]) == EXIT_OK
    from_json = capsys.readouterr().out
    assert main(["inspect", jsonl_path, "--json"]) == EXIT_OK
    from_jsonl = capsys.readouterr().out
    assert from_json == from_jsonl


def test_inspect_text_output_is_deterministic(tmp_path, capsys):
    trace = _write_json(tmp_path / "trace.json", _records())
    assert main(["inspect", trace]) == EXIT_OK
    first = capsys.readouterr().out
    assert main(["inspect", trace]) == EXIT_OK
    second = capsys.readouterr().out
    assert first == second
    assert "calls: 3" in first
    assert "errors: 1" in first
    assert "subnet 76: calls=2 errors=0 latency_ms=49.5 cost_usd=0.75" in first


def test_inspect_empty_trace(tmp_path, capsys):
    trace = _write_json(tmp_path / "empty.json", [])
    assert main(["inspect", trace, "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "call_count": 0,
        "total_latency_ms": 0.0,
        "total_cost_usd": 0.0,
        "error_count": 0,
        "by_subnet": [],
    }


def test_inspect_blank_file_is_empty(tmp_path, capsys):
    trace = tmp_path / "blank.jsonl"
    trace.write_text("\n\n   \n", encoding="utf-8")
    assert main(["inspect", str(trace), "--json"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["call_count"] == 0


def test_inspect_missing_file_exits_nonzero(tmp_path, capsys):
    missing = str(tmp_path / "nope.json")
    assert main(["inspect", missing]) == EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "cannot read" in captured.err
    assert "Traceback" not in captured.err


def test_inspect_invalid_json_exits_nonzero(tmp_path, capsys):
    trace = tmp_path / "bad.json"
    trace.write_text("{not json", encoding="utf-8")
    assert main(["inspect", str(trace)]) == EXIT_ERROR
    assert "invalid JSON" in capsys.readouterr().err


def test_inspect_invalid_jsonl_line_reports_line_number(tmp_path, capsys):
    trace = tmp_path / "bad.jsonl"
    trace.write_text('{"subnet_uid": 1}\nnot-json\n', encoding="utf-8")
    assert main(["inspect", str(trace)]) == EXIT_ERROR
    assert "line 2" in capsys.readouterr().err


def test_inspect_rejects_non_object_records(tmp_path, capsys):
    trace = _write_json(tmp_path / "trace.json", [1, 2])
    assert main(["inspect", trace]) == EXIT_ERROR
    assert "expected a JSON object" in capsys.readouterr().err


def test_inspect_rejects_missing_fields(tmp_path, capsys):
    trace = _write_json(tmp_path / "trace.json", [{"subnet_uid": 1}])
    assert main(["inspect", trace]) == EXIT_ERROR
    assert "missing fields" in capsys.readouterr().err


@pytest.mark.parametrize(
    "overrides",
    [
        {"subnet_uid": -1},
        {"subnet_uid": True},
        {"status_code": 200.0},
        {"operation": ""},
        {"latency_ms": -0.5},
        {"cost_usd": "0.1"},
    ],
)
def test_inspect_rejects_malformed_fields(tmp_path, capsys, overrides):
    row = _record(1, "op", {})
    row.update(overrides)
    trace = _write_json(tmp_path / "trace.json", [row])
    assert main(["inspect", trace]) == EXIT_ERROR
    assert "record 0" in capsys.readouterr().err


def test_inspect_does_not_leak_values_in_errors(tmp_path, capsys):
    secret = "sk-live-SECRET"
    row = _record(1, "op", {})
    row["latency_ms"] = secret
    trace = _write_json(tmp_path / "trace.json", [row])
    assert main(["inspect", trace]) == EXIT_ERROR
    assert secret not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------


def _requests():
    return [
        {"subnet_uid": 76, "operation": "quote", "payload": {"a": 1}},
        {"subnet_uid": 0, "operation": "ping", "payload": {}},
    ]


def test_replay_json_happy_path(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", _steps())
    requests = _write_json(tmp_path / "requests.json", _requests())
    assert main(["replay", trace, "--requests", requests, "--json"]) == EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["hits"] == 2
    assert report["misses"] == 0
    assert report["total"] == 2
    assert report["results"][0] == {"index": 0, "hit": True, "response": {"price": 10}}
    assert report["results"][1] == {"index": 1, "hit": True, "response": None}


def test_replay_matches_regardless_of_key_order(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", [{"subnet_uid": 76, "operation": "quote",
                                                   "payload": {"a": 1, "b": 2}, "response": "ok"}])
    requests = _write_json(tmp_path / "requests.json", [{"subnet_uid": 76, "operation": "quote",
                                                         "payload": {"b": 2, "a": 1}}])
    assert main(["replay", trace, "--requests", requests, "--json"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["hits"] == 1


def test_replay_miss_exits_nonzero_and_reports(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", _steps())
    requests = _write_json(tmp_path / "requests.json", [{"subnet_uid": 5, "operation": "nope", "payload": {}}])
    assert main(["replay", trace, "--requests", requests, "--json"]) == EXIT_ERROR
    report = json.loads(capsys.readouterr().out)
    assert report["misses"] == 1
    assert report["results"][0]["hit"] is False
    assert "no recorded step" in report["results"][0]["error"]


def test_replay_allow_miss_exits_zero(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", _steps())
    requests = _write_json(tmp_path / "requests.json", [{"subnet_uid": 5, "operation": "nope", "payload": {}}])
    assert main(["replay", trace, "--requests", requests, "--allow-miss"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "miss" in out
    assert "hits: 0 misses: 1 total: 1" in out


def test_replay_text_output_lists_hits(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", _steps())
    requests = _write_json(tmp_path / "requests.json", _requests())
    assert main(["replay", trace, "--requests", requests]) == EXIT_OK
    out = capsys.readouterr().out
    assert '[0] hit {"price":10}' in out
    assert "[1] hit null" in out
    assert "hits: 2 misses: 0 total: 2" in out


def test_replay_redacts_recorded_secrets(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", [{"subnet_uid": 1, "operation": "chat",
                                                   "payload": {}, "response": {"token": "sk-live-SECRET"}}])
    requests = _write_json(tmp_path / "requests.json", [{"subnet_uid": 1, "operation": "chat", "payload": {}}])
    assert main(["replay", trace, "--requests", requests, "--json"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "sk-live-SECRET" not in out
    assert "[REDACTED]" in out


def test_replay_empty_requests(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", _steps())
    requests = _write_json(tmp_path / "requests.json", [])
    assert main(["replay", trace, "--requests", requests, "--json"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out) == {"hits": 0, "misses": 0, "total": 0, "results": []}


def test_replay_invalid_step_exits_nonzero(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", [{"subnet_uid": 1, "operation": "x"}])
    requests = _write_json(tmp_path / "requests.json", _requests())
    assert main(["replay", trace, "--requests", requests]) == EXIT_ERROR
    assert "missing fields" in capsys.readouterr().err


def test_replay_invalid_request_exits_nonzero(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", _steps())
    requests = _write_json(tmp_path / "requests.json", [{"subnet_uid": 1}])
    assert main(["replay", trace, "--requests", requests]) == EXIT_ERROR
    assert "missing fields" in capsys.readouterr().err


def test_replay_bad_request_payload_exits_nonzero(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", _steps())
    requests = _write_json(tmp_path / "requests.json", [{"subnet_uid": 1, "operation": "x", "payload": [1]}])
    assert main(["replay", trace, "--requests", requests]) == EXIT_ERROR
    assert "payload must be a mapping" in capsys.readouterr().err


def test_replay_requires_requests_flag(tmp_path, capsys):
    trace = _write_json(tmp_path / "steps.json", _steps())
    assert main(["replay", trace]) == EXIT_USAGE
    assert "usage" in capsys.readouterr().err.lower()


# ---------------------------------------------------------------------------
# export-otlp
# ---------------------------------------------------------------------------


def test_export_otlp_stdout_matches_library(tmp_path, capsys):
    rows = _records()
    trace = _write_json(tmp_path / "trace.json", rows)
    assert main(["export-otlp", trace, "--workflow-id", "wf-1"]) == EXIT_OK
    out = capsys.readouterr().out
    expected = export_otlp_json("wf-1", [TraceRecord(**r) for r in rows])
    assert out == expected + "\n"
    document = json.loads(out)
    spans = document["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 4


def test_export_otlp_is_deterministic(tmp_path, capsys):
    trace = _write_json(tmp_path / "trace.json", _records())
    assert main(["export-otlp", trace, "--workflow-id", "wf-1", "--json"]) == EXIT_OK
    first = capsys.readouterr().out
    assert main(["export-otlp", trace, "--workflow-id", "wf-1"]) == EXIT_OK
    second = capsys.readouterr().out
    assert first == second


def test_export_otlp_writes_output_file(tmp_path, capsys):
    trace = _write_json(tmp_path / "trace.json", _records())
    out_path = tmp_path / "out.json"
    assert main(["export-otlp", trace, "--workflow-id", "wf-1", "-o", str(out_path)]) == EXIT_OK
    assert capsys.readouterr().out == ""
    document = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(document["resourceSpans"][0]["scopeSpans"][0]["spans"]) == 4


def test_export_otlp_empty_trace_has_root_span(tmp_path, capsys):
    trace = _write_json(tmp_path / "trace.json", [])
    assert main(["export-otlp", trace, "--workflow-id", "wf"]) == EXIT_OK
    spans = json.loads(capsys.readouterr().out)["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 1
    assert spans[0]["name"] == "workflow"


@pytest.mark.parametrize("workflow_id", ["", "   "])
def test_export_otlp_rejects_blank_workflow_id(tmp_path, capsys, workflow_id):
    trace = _write_json(tmp_path / "trace.json", _records())
    assert main(["export-otlp", trace, "--workflow-id", workflow_id]) == EXIT_ERROR
    assert "workflow_id" in capsys.readouterr().err


def test_export_otlp_requires_workflow_id(tmp_path, capsys):
    trace = _write_json(tmp_path / "trace.json", _records())
    assert main(["export-otlp", trace]) == EXIT_USAGE
    assert "workflow-id" in capsys.readouterr().err


def test_export_otlp_invalid_trace_exits_nonzero(tmp_path, capsys):
    trace = _write_json(tmp_path / "trace.json", [{"subnet_uid": 1}])
    assert main(["export-otlp", trace, "--workflow-id", "wf"]) == EXIT_ERROR
    assert "missing fields" in capsys.readouterr().err


def test_export_otlp_unwritable_output_exits_nonzero(tmp_path, capsys):
    trace = _write_json(tmp_path / "trace.json", _records())
    target = tmp_path / "missing-dir" / "out.json"
    assert main(["export-otlp", trace, "--workflow-id", "wf", "-o", str(target)]) == EXIT_ERROR
    assert "cannot write" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# General CLI behaviour
# ---------------------------------------------------------------------------


def test_no_subcommand_is_usage_error(capsys):
    assert main([]) == EXIT_USAGE
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "subcommand" in captured.err


def test_unknown_subcommand_is_usage_error(capsys):
    assert main(["bogus"]) == EXIT_USAGE
    assert "usage" in capsys.readouterr().err.lower()


def test_help_exits_zero(capsys):
    assert main(["--help"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "inspect" in out and "replay" in out and "export-otlp" in out


def test_subcommand_help_exits_zero(capsys):
    assert main(["inspect", "--help"]) == EXIT_OK
    assert "--json" in capsys.readouterr().out


def test_main_accepts_none_argv(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["subnet-replay", "--help"])
    assert main() == EXIT_OK
    assert "inspect" in capsys.readouterr().out


def test_build_parser_prog_name():
    assert build_parser().prog == "subnet-replay"


def test_load_json_or_jsonl_helpers(tmp_path):
    assert load_json_or_jsonl(_write_json(tmp_path / "a.json", [{"x": 1}])) == [{"x": 1}]
    assert load_json_or_jsonl(_write_jsonl(tmp_path / "a.jsonl", [{"x": 1}, {"x": 2}])) == [{"x": 1}, {"x": 2}]


def test_load_records_returns_trace_records(tmp_path):
    records = load_records(_write_json(tmp_path / "trace.json", _records()))
    assert all(isinstance(r, TraceRecord) for r in records)
    assert [r.subnet_uid for r in records] == [76, 1, 76]


def test_cli_never_raises_on_garbage(tmp_path, capsys):
    garbage = tmp_path / "garbage.bin"
    garbage.write_bytes(b"\xff\xfe\x00binary")
    assert main(["inspect", str(garbage)]) == EXIT_ERROR
    assert "Traceback" not in capsys.readouterr().err
