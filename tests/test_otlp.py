import json
import math
import re

import pytest

from subnet_replay import TraceRecord, canonical_step_key
from subnet_replay.otlp import (
    SubnetSummary,
    WorkflowSummary,
    export_otlp_json,
    summarize_workflow,
)


def _records():
    return [
        TraceRecord(76, "quote", canonical_step_key(76, "quote", {"a": 1}), 200, 40.0, 0.25),
        TraceRecord(1, "chat", canonical_step_key(1, "chat", {"p": "hi"}), 503, 10.5, 0.0),
        TraceRecord(76, "fill", canonical_step_key(76, "fill", {"b": 2}), 200, 9.5, 0.5),
    ]


def _spans(document):
    (resource_spans,) = document["resourceSpans"]
    (scope_spans,) = resource_spans["scopeSpans"]
    return scope_spans["spans"]


def _attrs(span):
    return {a["key"]: a["value"] for a in span["attributes"]}


def test_summarize_workflow_totals_and_by_subnet():
    summary = summarize_workflow(_records())
    assert isinstance(summary, WorkflowSummary)
    assert summary.call_count == 3
    assert summary.total_latency_ms == 60.0
    assert summary.total_cost_usd == 0.75
    assert summary.error_count == 1
    assert list(summary.by_subnet) == [1, 76]
    assert summary.by_subnet[76] == SubnetSummary(76, 2, 49.5, 0.75, 0)
    assert summary.by_subnet[1] == SubnetSummary(1, 1, 10.5, 0.0, 1)


def test_summarize_workflow_empty():
    summary = summarize_workflow([])
    assert summary == WorkflowSummary(0, 0.0, 0.0, 0, {})


def test_summarize_accepts_mappings_and_generators():
    rows = ({"subnet_uid": 5, "operation": "op", "request_digest": "d", "status_code": 404,
             "latency_ms": 1, "cost_usd": 2} for _ in range(2))
    summary = summarize_workflow(rows)
    assert summary.call_count == 2
    assert summary.total_latency_ms == 2.0
    assert summary.total_cost_usd == 4.0
    assert summary.error_count == 2


def test_status_boundaries():
    rows = [TraceRecord(1, "op", "d", code, 1.0, 0.0) for code in (0, 200, 399, 400, 599)]
    assert summarize_workflow(rows).error_count == 2


def test_export_is_valid_otlp_and_deterministic():
    out1 = export_otlp_json("wf-1", _records())
    out2 = export_otlp_json("wf-1", list(_records()))
    assert out1 == out2

    document = json.loads(out1)
    (resource_spans,) = document["resourceSpans"]
    assert _attrs({"attributes": resource_spans["resource"]["attributes"]})["service.name"] == {
        "stringValue": "subnet-replay"
    }
    spans = _spans(document)
    assert len(spans) == 4
    root, *children = spans

    trace_ids = {s["traceId"] for s in spans}
    assert len(trace_ids) == 1
    assert re.fullmatch(r"[0-9a-f]{32}", trace_ids.pop())
    span_ids = [s["spanId"] for s in spans]
    assert len(set(span_ids)) == 4
    assert all(re.fullmatch(r"[0-9a-f]{16}", sid) for sid in span_ids)

    assert "parentSpanId" not in root
    assert all(c["parentSpanId"] == root["spanId"] for c in children)
    assert root["status"] == {"code": 2}
    assert [c["status"]["code"] for c in children] == [0, 2, 0]
    assert [c["name"] for c in children] == ["quote", "chat", "fill"]

    # Child spans are laid out back-to-back and the root covers them all.
    assert [(c["startTimeUnixNano"], c["endTimeUnixNano"]) for c in children] == [
        ("0", "40000000"),
        ("40000000", "50500000"),
        ("50500000", "60000000"),
    ]
    assert (root["startTimeUnixNano"], root["endTimeUnixNano"]) == ("0", "60000000")

    attrs = _attrs(children[0])
    assert attrs["subnet_replay.subnet_uid"] == {"intValue": "76"}
    assert attrs["http.response.status_code"] == {"intValue": "200"}
    assert attrs["subnet_replay.cost_usd"] == {"doubleValue": 0.25}
    assert _attrs(root)["subnet_replay.total_cost_usd"] == {"doubleValue": 0.75}


def test_export_ids_depend_on_workflow_id():
    a = json.loads(export_otlp_json("wf-a", _records()))
    b = json.loads(export_otlp_json("wf-b", _records()))
    assert _spans(a)[0]["traceId"] != _spans(b)[0]["traceId"]
    assert _spans(a)[1]["spanId"] != _spans(b)[1]["spanId"]


def test_export_empty_records_has_only_root_span():
    spans = _spans(json.loads(export_otlp_json("wf", [])))
    assert len(spans) == 1
    assert spans[0]["endTimeUnixNano"] == "0"
    assert spans[0]["status"] == {"code": 0}


def test_export_does_not_include_raw_payloads():
    secret = "sk-live-SECRET"
    digest = canonical_step_key(1, "chat", {"api_key": secret})
    out = export_otlp_json("wf", [TraceRecord(1, "chat", digest, 200, 1.0, 0.0)])
    assert secret not in out


@pytest.mark.parametrize("workflow_id", ["", "   ", None, 7])
def test_export_rejects_bad_workflow_id(workflow_id):
    with pytest.raises(ValueError):
        export_otlp_json(workflow_id, _records())


@pytest.mark.parametrize("records", [None, "abc", b"abc", {"subnet_uid": 1}])
def test_rejects_non_iterable_records(records):
    with pytest.raises(TypeError):
        summarize_workflow(records)


@pytest.mark.parametrize(
    "overrides",
    [
        {"subnet_uid": -1},
        {"subnet_uid": True},
        {"subnet_uid": "76"},
        {"status_code": 200.0},
        {"operation": ""},
        {"request_digest": None},
        {"latency_ms": -0.1},
        {"latency_ms": math.nan},
        {"cost_usd": math.inf},
        {"cost_usd": "0.1"},
    ],
)
def test_rejects_malformed_record_fields(overrides):
    row = {"subnet_uid": 1, "operation": "op", "request_digest": "d", "status_code": 200,
           "latency_ms": 1.0, "cost_usd": 0.0}
    row.update(overrides)
    with pytest.raises(ValueError):
        summarize_workflow([row])
    with pytest.raises(ValueError):
        export_otlp_json("wf", [row])


def test_rejects_missing_fields_and_unknown_types():
    with pytest.raises(ValueError, match="missing fields"):
        summarize_workflow([{"subnet_uid": 1}])
    with pytest.raises(TypeError):
        summarize_workflow([42])


def test_error_messages_do_not_echo_values():
    secret = "sk-live-SECRET"
    row = {"subnet_uid": 1, "operation": "op", "request_digest": "d", "status_code": 200,
           "latency_ms": secret, "cost_usd": 0.0}
    with pytest.raises(ValueError) as excinfo:
        summarize_workflow([row])
    assert secret not in str(excinfo.value)


def test_zero_latency_and_large_values():
    rows = [
        TraceRecord(0, "noop", "d0", 200, 0.0, 0.0),
        TraceRecord(2**31, "big", "d1", 200, 1e9, 1e6),
    ]
    spans = _spans(json.loads(export_otlp_json("wf", rows)))
    assert spans[1]["startTimeUnixNano"] == spans[1]["endTimeUnixNano"] == "0"
    assert spans[2]["endTimeUnixNano"] == str(10**15)
    assert summarize_workflow(rows).by_subnet[2**31].total_cost_usd == 1e6
