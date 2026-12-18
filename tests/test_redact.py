import copy
import json

import pytest

from subnet_replay.redact import redact_trace_record, redact_trace_stream
from subnet_replay.replayer import REDACTED

# Credential-shaped values are assembled from parts so no literal secret lives in the source.
HEX64 = "ab12" * 16
OPENAI_KEY = "sk-" + "proj" + "A1b2" * 5
GITHUB_TOKEN = "ghp" + "_" + "Zz09" * 9
AWS_KEY = "AKIA" + "ABCD" * 4
JWT = "eyJ" + "hbGciOi" + ".payload" + ".sig"


def test_sensitive_keys_are_replaced_case_and_separator_insensitively():
    record = {
        "Authorization": "Basic dXNlcjpwYXNz",
        "X-API-Key": "hunter2",
        "api_key": "hunter2",
        "PASSWORD": "hunter2",
        "client-secret": 12345,
        "operation": "quote",
    }
    assert redact_trace_record(record) == {
        "Authorization": REDACTED,
        "X-API-Key": REDACTED,
        "api_key": REDACTED,
        "PASSWORD": REDACTED,
        "client-secret": REDACTED,
        "operation": "quote",
    }


def test_none_under_sensitive_key_is_kept():
    assert redact_trace_record({"password": None}) == {"password": None}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"Bearer {JWT}", f"Bearer {REDACTED}"),
        (f"auth=bearer {JWT} ok", f"auth=bearer {REDACTED} ok"),
        (f"key {OPENAI_KEY} used", f"key {REDACTED} used"),
        (f"push with {GITHUB_TOKEN}", f"push with {REDACTED}"),
        (f"aws {AWS_KEY} region", f"aws {REDACTED} region"),
        (f"seed {HEX64} end", f"seed {REDACTED} end"),
        (f"seed 0x{HEX64.upper()}", f"seed 0x{REDACTED}"),
    ],
)
def test_tokens_inside_strings_are_redacted(text, expected):
    assert redact_trace_record({"body": text}) == {"body": expected}


def test_authorization_header_line_in_text_is_redacted():
    raw = "GET / HTTP/1.1\r\nAuthorization: Basic dXNlcjpwYXNz\r\nAccept: */*"
    out = redact_trace_record({"raw": raw})
    assert out == {"raw": f"GET / HTTP/1.1\r\nAuthorization: {REDACTED}\r\nAccept: */*"}


def test_url_credentials_are_redacted_but_host_kept():
    out = redact_trace_record({"url": "https://alice:hunter2@rpc.example.org:443/v1?x=1"})
    assert out == {"url": f"https://{REDACTED}@rpc.example.org:443/v1?x=1"}


def test_url_without_credentials_is_unchanged():
    urls = ["https://rpc.example.org/v1/a@b", "wss://node.example.org:9944?q=a@b"]
    out = redact_trace_record({"urls": urls})
    assert out == {"urls": urls}


def test_secret_query_params_and_key_value_pairs_are_redacted():
    out = redact_trace_record(
        {"url": "https://api.example.org/q?api_key=hunter2&limit=5", "log": "login password: hunter2 ok"}
    )
    assert out == {
        "url": f"https://api.example.org/q?api_key={REDACTED}&limit=5",
        "log": f"login password: {REDACTED} ok",
    }


def test_hex_of_other_lengths_is_not_redacted():
    record = {"trace_id": "a" * 32, "span_id": "b" * 16, "blob": "c" * 65, "note": "max_tokens: 64"}
    assert redact_trace_record(record) == record


def test_request_digest_and_timestamps_are_preserved():
    record = {
        "request_digest": HEX64,
        "timestamp": "2026-01-02T03:04:05.678Z",
        "start_time_unix_nano": 1767323045678000000,
        "latency_ms": 42.5,
        "cost_usd": 0.0,
        "status_code": 200,
        "ok": True,
    }
    assert redact_trace_record(record) == record


def test_nested_structures_are_scrubbed_and_shape_preserved():
    record = {
        "spans": [
            {"headers": {"authorization": f"Bearer {JWT}", "accept": "json"}},
            ("plain", f"Bearer {JWT}", 7),
        ],
        "meta": {"deep": {"deeper": [{"token": "hunter2"}]}},
    }
    out = redact_trace_record(record)
    assert out == {
        "spans": [
            {"headers": {"authorization": REDACTED, "accept": "json"}},
            ("plain", f"Bearer {REDACTED}", 7),
        ],
        "meta": {"deep": {"deeper": [{"token": REDACTED}]}},
    }
    assert isinstance(out["spans"][1], tuple)


def test_bytes_values_are_decoded_and_scrubbed():
    out = redact_trace_record({"body": f"Bearer {JWT}".encode()})
    assert out == {"body": f"Bearer {REDACTED}"}


def test_extra_keys_are_redacted():
    record = {"Session-Id": "abc", "wallet_seed": ["x"], "other": "abc"}
    out = redact_trace_record(record, extra_keys=("session_id", "WALLET-SEED"))
    assert out == {"Session-Id": REDACTED, "wallet_seed": REDACTED, "other": "abc"}


def test_extra_keys_accepts_any_iterable():
    out = redact_trace_record({"pin": "1234"}, extra_keys=iter(["pin"]))
    assert out == {"pin": REDACTED}


def test_input_is_not_mutated_and_output_is_independent():
    record = {"headers": {"Authorization": f"Bearer {JWT}"}, "spans": [{"body": f"Bearer {JWT}"}]}
    snapshot = copy.deepcopy(record)
    out = redact_trace_record(record)
    assert record == snapshot
    out["spans"][0]["body"] = "changed"
    assert record == snapshot
    assert out["spans"] is not record["spans"]


def test_redaction_is_deterministic_and_idempotent():
    record = {"url": "https://u:p@h/x", "body": f"Bearer {JWT} {HEX64}", "password": "hunter2"}
    once = redact_trace_record(record)
    assert redact_trace_record(record) == once
    assert redact_trace_record(once) == once
    assert json.dumps(once, sort_keys=True) == json.dumps(redact_trace_record(record), sort_keys=True)


def test_non_string_keys_are_supported():
    assert redact_trace_record({1: f"Bearer {JWT}", None: 2}) == {1: f"Bearer {REDACTED}", None: 2}


def test_empty_record():
    assert redact_trace_record({}) == {}


@pytest.mark.parametrize("bad", [None, [], "record", 5])
def test_non_mapping_record_raises(bad):
    with pytest.raises(TypeError):
        redact_trace_record(bad)


@pytest.mark.parametrize("bad", ["password", [1]])
def test_invalid_extra_keys_raise(bad):
    with pytest.raises(TypeError):
        redact_trace_record({}, extra_keys=bad)


def test_self_referencing_record_raises():
    record = {"a": []}
    record["a"].append(record)
    with pytest.raises(ValueError):
        redact_trace_record(record)


def test_shared_subobjects_are_not_treated_as_cycles():
    shared = {"token": "hunter2"}
    out = redact_trace_record({"a": shared, "b": shared})
    assert out == {"a": {"token": REDACTED}, "b": {"token": REDACTED}}


def test_stream_redacts_each_record_in_order():
    records = [
        {"seq": 1, "headers": {"Authorization": "Basic x"}},
        {"seq": 2, "body": f"Bearer {JWT}"},
        {"seq": 3, "body": "clean"},
    ]
    snapshot = copy.deepcopy(records)
    out = redact_trace_stream(records)
    assert out == [
        {"seq": 1, "headers": {"Authorization": REDACTED}},
        {"seq": 2, "body": f"Bearer {REDACTED}"},
        {"seq": 3, "body": "clean"},
    ]
    assert records == snapshot


def test_stream_accepts_generators_and_empty_input():
    assert redact_trace_stream(iter([{"password": "hunter2"}])) == [{"password": REDACTED}]
    assert redact_trace_stream([]) == []


@pytest.mark.parametrize("bad", ["records", b"records", {"a": 1}])
def test_stream_rejects_non_record_iterables(bad):
    with pytest.raises(TypeError):
        redact_trace_stream(bad)


def test_stream_rejects_non_mapping_items():
    with pytest.raises(TypeError):
        redact_trace_stream([{"ok": 1}, "bad"])
