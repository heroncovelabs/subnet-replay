import copy
import json

import pytest

from subnet_replay import TraceRecord, export_otlp_json
from subnet_replay.otlp_span_validator import SpanValidationError, validate_otlp_batch

TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
ROOT_ID = "b7ad6b7169203331"
CHILD_ID = "00f067aa0ba902b7"

# Built from parts so no complete credential literal appears in the source.
FAKE_AWS_KEY = "AKIA" + "ABCD" * 4


def _str_attr(key, value):
    return {"key": key, "value": {"stringValue": value}}


def _span(span_id, parent=None, start="100", end="200", attributes=None, trace_id=TRACE_ID):
    span = {
        "traceId": trace_id,
        "spanId": span_id,
        "name": "op",
        "startTimeUnixNano": start,
        "endTimeUnixNano": end,
        "attributes": attributes if attributes is not None else [_str_attr("subnet_replay.operation", "quote")],
    }
    if parent is not None:
        span["parentSpanId"] = parent
    return span


def _batch(*spans, resource_attributes=None):
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": resource_attributes or [_str_attr("service.name", "subnet-replay")]},
                "scopeSpans": [{"scope": {"name": "test"}, "spans": list(spans)}],
            }
        ]
    }


def _valid_batch():
    return _batch(_span(ROOT_ID, start="0", end="500"), _span(CHILD_ID, parent=ROOT_ID))


def _errors(payload):
    with pytest.raises(SpanValidationError) as excinfo:
        validate_otlp_batch(payload)
    return excinfo.value.errors


# --- happy paths -----------------------------------------------------------


def test_valid_batch_returns_span_count():
    assert validate_otlp_batch(_valid_batch()) == 2


def test_accepts_json_text_and_bytes():
    text = json.dumps(_valid_batch())
    assert validate_otlp_batch(text) == 2
    assert validate_otlp_batch(text.encode("utf-8")) == 2


def test_accepts_exporter_output():
    records = [
        TraceRecord(1, "quote", "a" * 64, 200, 12.5, 0.01),
        TraceRecord(76, "score", "b" * 64, 503, 40.0, 0.02),
    ]
    assert validate_otlp_batch(export_otlp_json("wf-1", records)) == 3


def test_accepts_integer_timestamps_and_zero_duration():
    batch = _batch(_span(ROOT_ID, start=7, end=7))
    assert validate_otlp_batch(batch) == 1


def test_empty_parent_span_id_marks_a_root():
    assert validate_otlp_batch(_batch(_span(ROOT_ID, parent=""))) == 1


def test_same_span_id_in_different_traces_is_allowed():
    other_trace = "1" * 32
    batch = _batch(_span(ROOT_ID), _span(ROOT_ID, trace_id=other_trace))
    assert validate_otlp_batch(batch) == 2


def test_parent_may_appear_after_child_and_across_scopes():
    batch = _batch(_span(CHILD_ID, parent=ROOT_ID))
    batch["resourceSpans"].append({"scopeSpans": [{"spans": [_span(ROOT_ID)]}]})
    assert validate_otlp_batch(batch) == 2


def test_redacted_and_nested_attributes_pass():
    attributes = [
        _str_attr("api_key", "[REDACTED]"),
        {"key": "retries", "value": {"intValue": "3"}},
        {"key": "ok", "value": {"boolValue": True}},
        {"key": "ratio", "value": {"doubleValue": 0.5}},
        {"key": "tags", "value": {"arrayValue": {"values": [{"stringValue": "a"}, {"intValue": "1"}]}}},
        {"key": "meta", "value": {"kvlistValue": {"values": [_str_attr("region", "eu")]}}},
    ]
    assert validate_otlp_batch(_batch(_span(ROOT_ID, attributes=attributes))) == 1


def test_validation_does_not_mutate_payload():
    batch = _valid_batch()
    snapshot = copy.deepcopy(batch)
    validate_otlp_batch(batch)
    assert batch == snapshot


# --- document structure ----------------------------------------------------


@pytest.mark.parametrize("payload", ["{not json", b"\xff\xfe", "[]", 42, None])
def test_rejects_non_object_payloads(payload):
    assert len(_errors(payload)) == 1


def test_rejects_missing_resource_spans():
    assert _errors({}) == ("$.resourceSpans: must be a list",)


def test_rejects_batch_without_spans():
    assert _errors({"resourceSpans": []}) == ("$: batch contains no spans",)


def test_rejects_malformed_nesting():
    payload = {"resourceSpans": [1, {"scopeSpans": "x"}, {"scopeSpans": [{"spans": [None]}]}]}
    assert _errors(payload) == (
        "$.resourceSpans[0]: must be an object",
        "$.resourceSpans[1].scopeSpans: must be a list",
        "$.resourceSpans[2].scopeSpans[0].spans[0]: must be an object",
    )


# --- identifiers -----------------------------------------------------------


@pytest.mark.parametrize(
    "trace_id",
    [None, "", TRACE_ID[:-1], TRACE_ID + "0", TRACE_ID.upper(), "g" * 32, 123],
)
def test_rejects_malformed_trace_id(trace_id):
    errors = _errors(_batch(_span(ROOT_ID, trace_id=trace_id)))
    assert errors == ("$.resourceSpans[0].scopeSpans[0].spans[0].traceId: must be 32 lowercase hex characters",)


@pytest.mark.parametrize("span_id", [None, "", ROOT_ID[:-1], ROOT_ID + "a", "ZZZZZZZZZZZZZZZZ"])
def test_rejects_malformed_span_id(span_id):
    errors = _errors(_batch(_span(span_id)))
    assert errors == ("$.resourceSpans[0].scopeSpans[0].spans[0].spanId: must be 16 lowercase hex characters",)


def test_rejects_all_zero_ids():
    errors = _errors(_batch(_span("0" * 16, trace_id="0" * 32)))
    assert errors == (
        "$.resourceSpans[0].scopeSpans[0].spans[0].traceId: must not be all zeros",
        "$.resourceSpans[0].scopeSpans[0].spans[0].spanId: must not be all zeros",
    )


def test_rejects_malformed_parent_span_id():
    errors = _errors(_batch(_span(ROOT_ID, parent="xyz")))
    assert errors == ("$.resourceSpans[0].scopeSpans[0].spans[0].parentSpanId: must be 16 lowercase hex characters",)


def test_rejects_duplicate_span_ids_within_a_trace():
    errors = _errors(_batch(_span(ROOT_ID), _span(ROOT_ID)))
    assert errors == (
        "$.resourceSpans[0].scopeSpans[0].spans[1].spanId: duplicates $.resourceSpans[0].scopeSpans[0].spans[0]",
    )


# --- timestamps ------------------------------------------------------------


def test_rejects_end_before_start():
    errors = _errors(_batch(_span(ROOT_ID, start="200", end="199")))
    assert errors == ("$.resourceSpans[0].scopeSpans[0].spans[0]: endTimeUnixNano precedes startTimeUnixNano",)


@pytest.mark.parametrize("value", [None, "", "-1", -1, "1.5", 1.5, True, "0x10", str(2**64)])
def test_rejects_invalid_timestamp(value):
    errors = _errors(_batch(_span(ROOT_ID, start=value)))
    assert errors == ("$.resourceSpans[0].scopeSpans[0].spans[0].startTimeUnixNano: must be an unsigned 64-bit integer",)


def test_accepts_max_uint64_timestamp():
    assert validate_otlp_batch(_batch(_span(ROOT_ID, start="0", end=str(2**64 - 1)))) == 1


# --- parent-child links ----------------------------------------------------


def test_rejects_dangling_parent():
    errors = _errors(_batch(_span(CHILD_ID, parent=ROOT_ID)))
    assert errors == (
        "$.resourceSpans[0].scopeSpans[0].spans[0].parentSpanId: no span with this id in the same trace",
    )


def test_rejects_parent_in_another_trace():
    batch = _batch(_span(ROOT_ID, trace_id="1" * 32), _span(CHILD_ID, parent=ROOT_ID))
    errors = _errors(batch)
    assert errors == (
        "$.resourceSpans[0].scopeSpans[0].spans[1].parentSpanId: no span with this id in the same trace",
    )


def test_rejects_self_parent():
    errors = _errors(_batch(_span(ROOT_ID, parent=ROOT_ID)))
    assert errors == ("$.resourceSpans[0].scopeSpans[0].spans[0].parentSpanId: parent links form a cycle",)


def test_rejects_parent_cycle():
    errors = _errors(_batch(_span(ROOT_ID, parent=CHILD_ID), _span(CHILD_ID, parent=ROOT_ID)))
    assert errors == (
        "$.resourceSpans[0].scopeSpans[0].spans[0].parentSpanId: parent links form a cycle",
        "$.resourceSpans[0].scopeSpans[0].spans[1].parentSpanId: parent links form a cycle",
    )


# --- secret-free attributes ------------------------------------------------


def test_rejects_known_key_format_in_span_attribute_without_leaking_it():
    errors = _errors(_batch(_span(ROOT_ID, attributes=[_str_attr("note", "key " + FAKE_AWS_KEY)])))
    assert len(errors) == 1
    assert errors[0].startswith("$.resourceSpans[0].scopeSpans[0].spans[0].attributes.note: api_key")
    assert FAKE_AWS_KEY not in errors[0]


def test_rejects_unmasked_value_under_sensitive_key():
    errors = _errors(_batch(_span(ROOT_ID, attributes=[_str_attr("password", "hunter2")])))
    assert len(errors) == 1
    assert "attributes.password: api_key" in errors[0]
    assert "hunter2" not in errors[0]


def test_rejects_bearer_token_in_resource_attribute():
    batch = _batch(_span(ROOT_ID), resource_attributes=[_str_attr("http.header", "Bearer hunter2token")])
    errors = _errors(batch)
    assert len(errors) == 1
    assert errors[0].startswith("$.resourceSpans[0].resource.attributes.http.header: bearer")


def test_rejects_private_url_in_nested_attribute():
    nested = {"key": "meta", "value": {"kvlistValue": {"values": [_str_attr("endpoint", "http://10.0.0.5/api")]}}}
    errors = _errors(_batch(_span(ROOT_ID, attributes=[nested])))
    assert len(errors) == 1
    assert "attributes.meta.endpoint: private_url" in errors[0]


def test_rejects_secrets_in_event_and_link_attributes():
    span = _span(ROOT_ID)
    span["events"] = [{"name": "retry", "attributes": [_str_attr("token", "hunter2")]}]
    span["links"] = [{"traceId": TRACE_ID, "spanId": CHILD_ID, "attributes": [_str_attr("secret", "hunter2")]}]
    errors = _errors(_batch(span))
    assert errors[0].startswith("$.resourceSpans[0].scopeSpans[0].spans[0].events[0].attributes.token: api_key")
    assert errors[1].startswith("$.resourceSpans[0].scopeSpans[0].spans[0].links[0].attributes.secret: api_key")


@pytest.mark.parametrize(
    "attribute",
    [
        "not-an-object",
        {"value": {"stringValue": "x"}},
        {"key": "", "value": {"stringValue": "x"}},
        {"key": "k", "value": {"stringValue": "x", "intValue": "1"}},
        {"key": "k", "value": {"mysteryValue": "x"}},
        {"key": "k", "value": {"arrayValue": {"values": "x"}}},
        {"key": "k", "value": {"kvlistValue": []}},
    ],
)
def test_rejects_malformed_attributes(attribute):
    assert len(_errors(_batch(_span(ROOT_ID, attributes=[attribute])))) == 1


def test_rejects_non_list_attribute_containers():
    span = _span(ROOT_ID)
    span["attributes"] = {"k": "v"}
    span["events"] = {}
    errors = _errors(_batch(span))
    assert errors == (
        "$.resourceSpans[0].scopeSpans[0].spans[0].attributes: must be a list",
        "$.resourceSpans[0].scopeSpans[0].spans[0].events: must be a list",
    )


# --- error reporting -------------------------------------------------------


def test_collects_every_problem_in_one_error():
    batch = _batch(
        _span("bad", start="5", end="1"),
        _span(CHILD_ID, parent=ROOT_ID, attributes=[_str_attr("api_key", "hunter2")]),
    )
    with pytest.raises(SpanValidationError) as excinfo:
        validate_otlp_batch(batch)
    error = excinfo.value
    assert isinstance(error, ValueError)
    assert len(error.errors) == 4
    assert str(error).startswith("invalid OTLP span batch (4 error(s)):")
    assert "hunter2" not in str(error)


def test_results_are_deterministic():
    batch = _batch(_span(ROOT_ID, parent=CHILD_ID), _span(CHILD_ID, parent=ROOT_ID, start="9", end="1"))
    assert _errors(batch) == _errors(copy.deepcopy(batch))
