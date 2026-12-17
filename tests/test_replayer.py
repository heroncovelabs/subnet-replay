import json
import socket

import pytest

from subnet_replay import canonical_step_key
from subnet_replay.replayer import (
    REDACTED,
    OfflineTraceReplayer,
    ReplayMissError,
    redact_headers_and_body,
)

SS58 = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_sensitive_headers_are_replaced_case_insensitively():
    out = redact_headers_and_body(
        {"Authorization": "Basic abc", "x-api-key": "k", "X_API_KEY": 1, "Accept": "json"}
    )
    assert out == {"Authorization": REDACTED, "x-api-key": REDACTED, "X_API_KEY": REDACTED, "Accept": "json"}


@pytest.mark.parametrize(
    "secret",
    ["Bearer eyJhbGciOi.payload.sig", "sk-proj_ABC123-xyz", "ghp_abcdEFGH1234", "ormas_live_9f8e7d"],
)
def test_tokens_inside_strings_are_redacted(secret):
    out = redact_headers_and_body({"body": f"token={secret} end"})
    assert out == {"body": f"token={REDACTED} end"}


def test_ss58_address_is_masked_to_six_and_four():
    out = redact_headers_and_body({"hotkey": SS58, "note": f"from {SS58}."})
    assert out == {"hotkey": "5Grwva...utQY", "note": "from 5Grwva...utQY."}


def test_redaction_recurses_and_does_not_mutate_input():
    obj = {"headers": [{"authorization": "x"}], "args": ("sk-secret1", 3, None, True), "raw": b"ghp_tok"}
    snapshot = json.dumps(obj, default=repr)
    out = redact_headers_and_body(obj)
    assert out == {"headers": [{"authorization": REDACTED}], "args": (REDACTED, 3, None, True), "raw": REDACTED}
    assert json.dumps(obj, default=repr) == snapshot


@pytest.mark.parametrize("value", [None, "", {}, [], 0, 1.5, "plain text", "sk-", "Bearer"])
def test_empty_and_boundary_inputs_pass_through(value):
    assert redact_headers_and_body(value) == value


def test_short_base58_and_non_token_words_are_untouched():
    text = "task-force ask-me 5Grwva short"
    assert redact_headers_and_body(text) == text


def test_redaction_is_deterministic():
    obj = {"Authorization": "Bearer t", "who": SS58, "list": ["sk-a", {"X-API-Key": "k"}]}
    assert redact_headers_and_body(obj) == redact_headers_and_body(obj)


def test_self_referencing_structure_raises():
    obj = {"a": 1}
    obj["self"] = obj
    with pytest.raises(ValueError):
        redact_headers_and_body(obj)


def test_shared_non_cyclic_references_are_allowed():
    shared = {"k": "v"}
    assert redact_headers_and_body([shared, shared]) == [{"k": "v"}, {"k": "v"}]


def test_replay_matches_across_subnets_and_key_order():
    replayer = OfflineTraceReplayer()
    replayer.record(76, "quote", {"a": 1, "b": 2}, {"price": 10})
    replayer.record(1, "quote", {"a": 1, "b": 2}, {"price": 99})
    assert replayer.replay(76, "quote", {"b": 2, "a": 1}) == {"price": 10}
    assert replayer.replay(1, "quote", {"a": 1, "b": 2}) == {"price": 99}
    assert len(replayer) == 2


def test_record_returns_canonical_step_key():
    replayer = OfflineTraceReplayer()
    key = replayer.record(76, "quote", {"a": 1}, "ok")
    assert key == canonical_step_key(76, "quote", {"a": 1})
    assert key in replayer


def test_recorded_responses_are_redacted_and_copied():
    replayer = OfflineTraceReplayer()
    replayer.record(5, "query", {}, {"Authorization": "Bearer abc", "miner": SS58, "data": [1]})
    first = replayer.replay(5, "query", {})
    assert first == {"Authorization": REDACTED, "miner": "5Grwva...utQY", "data": [1]}
    first["data"].append(2)
    assert replayer.replay(5, "query", {})["data"] == [1]


def test_payload_secrets_do_not_affect_matching():
    replayer = OfflineTraceReplayer()
    replayer.record(76, "quote", {"headers": {"Authorization": "Bearer recorded"}}, "ok")
    assert replayer.replay(76, "quote", {"headers": {"Authorization": "Bearer ci-token"}}) == "ok"


def test_replay_miss_raises_without_leaking_payload():
    replayer = OfflineTraceReplayer()
    replayer.record(76, "quote", {"a": 1}, "ok")
    with pytest.raises(ReplayMissError) as excinfo:
        replayer.replay(76, "quote", {"api": "sk-leakme"})
    assert "sk-leakme" not in str(excinfo.value)
    with pytest.raises(KeyError):
        replayer.replay(77, "quote", {"a": 1})


def test_rerecording_same_response_is_idempotent_but_conflict_raises():
    replayer = OfflineTraceReplayer()
    replayer.record(76, "quote", {"a": 1}, {"v": 1})
    replayer.record(76, "quote", {"a": 1}, {"v": 1})
    assert len(replayer) == 1
    with pytest.raises(ValueError):
        replayer.record(76, "quote", {"a": 1}, {"v": 2})


@pytest.mark.parametrize(
    "subnet_uid, operation, payload",
    [
        (-1, "quote", {}),
        (True, "quote", {}),
        ("76", "quote", {}),
        (76, "", {}),
        (76, None, {}),
        (76, "quote", ["not", "a", "mapping"]),
        (76, "quote", {"bad": object()}),
        (76, "quote", {1: "a", "b": 2}),
    ],
)
def test_invalid_requests_raise_value_error(subnet_uid, operation, payload):
    with pytest.raises(ValueError):
        OfflineTraceReplayer().replay(subnet_uid, operation, payload)


def test_from_json_loads_steps_and_replays():
    text = json.dumps(
        [
            {"subnet_uid": 76, "operation": "quote", "payload": {"a": 1}, "response": {"token": "ormas_x1"}},
            {"subnet_uid": 0, "operation": "ping", "payload": {}, "response": None},
        ]
    )
    replayer = OfflineTraceReplayer.from_json(text)
    assert replayer.replay(76, "quote", {"a": 1}) == {"token": REDACTED}
    assert replayer.replay(0, "ping", {}) is None


@pytest.mark.parametrize(
    "text",
    ["", "{not json", '{"a": 1}', "[1]", '[{"subnet_uid": 1, "operation": "x"}]', None],
)
def test_from_json_rejects_malformed_input(text):
    with pytest.raises(ValueError):
        OfflineTraceReplayer.from_json(text)
