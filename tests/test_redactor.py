import copy
import hashlib
import json
import re

import pytest

from subnet_replay.redactor import TraceRedactor, redact_for_report

# Secret-looking values are assembled from parts so no credential literal
# appears in the source.
TOKEN = "eyJ" + "hbGciOi" + "abc123" * 3
SK_KEY = "sk" + "-" + "proj" + "A1b2C3d4" * 3
GH_KEY = "gh" + "p_" + "Z9y8X7w6" * 4
AWS_KEY = "AKIA" + "ABCD" * 4
PASSWORD = "hunter2"
BASIC_CREDENTIAL = "dXNl" + "cjpw" + "YXNz"

PSEUDONYM = r"\[[A-Z]+-[0-9a-f]{12}\]"
B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"


def _ss58(pubkey, prefix=42):
    body = bytes([prefix]) + pubkey
    raw = body + hashlib.blake2b(b"SS58PRE" + body, digest_size=64).digest()[:2]
    number = int.from_bytes(raw, "big")
    out = ""
    while number:
        number, rem = divmod(number, 58)
        out = B58[rem] + out
    return out


HOTKEY_A = _ss58(bytes(range(32)))
HOTKEY_B = _ss58(bytes(range(32, 64)))


def _corrupt(address):
    last = address[-1]
    return address[:-1] + ("2" if last != "2" else "3")


# --- pseudonyms -----------------------------------------------------------

def test_pseudonym_is_deterministic_and_salted():
    a = TraceRedactor(salt="s1")
    assert a.pseudonym("TOKEN", "x") == TraceRedactor(salt="s1").pseudonym("TOKEN", "x")
    assert a.pseudonym("TOKEN", "x") != TraceRedactor(salt="s2").pseudonym("TOKEN", "x")
    assert a.pseudonym("TOKEN", "x") != a.pseudonym("TOKEN", "y")
    assert re.fullmatch(PSEUDONYM, a.pseudonym("TOKEN", "x"))


def test_same_secret_maps_to_same_pseudonym_across_records():
    records = [
        {"headers": {"X-Trace": f"Bearer {TOKEN}"}},
        {"note": f"retry with bearer {TOKEN}"},
    ]
    out = redact_for_report(records)
    first = re.search(PSEUDONYM, out[0]["headers"]["X-Trace"]).group(0)
    assert first in out[1]["note"]
    assert TOKEN not in json.dumps(out)


# --- bearer tokens and API keys --------------------------------------------

def test_bearer_and_basic_tokens_in_text():
    r = TraceRedactor()
    out = r.redact_text(f"Authorization: Bearer {TOKEN}\nproxy: Basic {BASIC_CREDENTIAL}")
    assert TOKEN not in out and BASIC_CREDENTIAL not in out
    assert out.startswith("Authorization: Bearer [TOKEN-")
    assert "Basic [TOKEN-" in out


@pytest.mark.parametrize("key", ["Authorization", "x-api-key", "API_KEY", "password", "Cookie", "token"])
def test_sensitive_keys_replaced_wholesale(key):
    out = redact_for_report({key: PASSWORD, "other": "plain"})
    assert re.fullmatch(r"\[KEY-[0-9a-f]{12}\]", out[key])
    assert out["other"] == "plain"


def test_sensitive_key_non_string_values():
    out = redact_for_report({"token": 12345, "secret": {"nested": PASSWORD}, "password": None, "api_key": b"raw"})
    assert out["token"].startswith("[KEY-")
    assert out["secret"].startswith("[KEY-")
    assert out["password"] is None
    assert out["api_key"] == TraceRedactor().pseudonym("KEY", "raw")


def test_extra_keys_are_sensitive():
    out = redact_for_report({"Wallet-Seed": PASSWORD, "seed": "keep"}, extra_keys=["wallet_seed"])
    assert out["Wallet-Seed"].startswith("[KEY-")
    assert out["seed"] == "keep"


@pytest.mark.parametrize("secret", [SK_KEY, GH_KEY, AWS_KEY])
def test_known_api_key_formats(secret):
    out = TraceRedactor().redact_text(f"failed with key {secret} today")
    assert secret not in out
    assert re.fullmatch(r"failed with key \[KEY-[0-9a-f]{12}\] today", out)


def test_key_value_pairs_in_text_and_json():
    r = TraceRedactor()
    out = r.redact_text(f'GET /q?api_key={PASSWORD}&limit=5 body={{"password": "{PASSWORD}"}} token: {PASSWORD}')
    assert PASSWORD not in out
    assert "&limit=5" in out
    assert out.count("[KEY-") == 3


def test_non_secret_lookalikes_untouched():
    text = "max_tokens: 100 tokenizer=gpt2 Bearer"
    assert TraceRedactor().redact_text(text) == text


# --- URLs -----------------------------------------------------------------

@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:8080/v1",
        "http://127.0.0.1:9944",
        "https://10.1.2.3/axon?x=1",
        "http://192.168.0.7:8091/forward",
        "http://172.16.5.4/",
        "http://169.254.169.254/latest/meta-data",
        "ws://[::1]:9944",
        "https://miner.internal/api",
        "http://node.local/rpc",
    ],
)
def test_private_urls_replaced(url):
    out = TraceRedactor().redact_text(f"connect ({url}), then retry.")
    assert url not in out
    assert re.fullmatch(r"connect \(\[URL-[0-9a-f]{12}\]\), then retry\.", out)


def test_public_urls_kept():
    text = "see https://example.com/docs?page=2 and http://8.8.8.8/"
    assert TraceRedactor().redact_text(text) == text


def test_url_credentials_redacted_on_public_url():
    out = TraceRedactor().redact_text(f"https://bob:{PASSWORD}@example.com/x")
    assert PASSWORD not in out and "bob" not in out
    assert re.fullmatch(r"https://\[KEY-[0-9a-f]{12}\]@example\.com/x", out)


def test_malformed_url_fails_closed():
    out = TraceRedactor().redact_text("http://[::1/oops")
    assert out.startswith("[URL-")


def test_bare_private_ips_replaced_public_kept():
    out = TraceRedactor().redact_text("axon 10.0.0.5:8091 peer 1.1.1.1:443 version 1.2.3")
    assert "10.0.0.5" not in out
    assert "1.1.1.1:443" in out and "version 1.2.3" in out


# --- SS58 hotkeys -----------------------------------------------------------

def test_hotkeys_kept_by_default():
    text = f"hotkey {HOTKEY_A}"
    assert TraceRedactor().redact_text(text) == text


def test_hotkeys_pseudonymized_when_enabled():
    r = TraceRedactor(redact_hotkeys=True)
    out = r.redact({"uid": 3, "hotkey": HOTKEY_A, "weights": {HOTKEY_A: 0.5, HOTKEY_B: 0.5}})
    alias_a = r.pseudonym("HOTKEY", HOTKEY_A)
    alias_b = r.pseudonym("HOTKEY", HOTKEY_B)
    assert out == {"uid": 3, "hotkey": alias_a, "weights": {alias_a: 0.5, alias_b: 0.5}}


def test_hotkey_with_bad_checksum_or_length_kept():
    r = TraceRedactor(redact_hotkeys=True)
    bad = _corrupt(HOTKEY_A)
    assert r.redact_text(bad) == bad
    assert r.redact_text(HOTKEY_A + "x") == HOTKEY_A + "x"
    lookalike = "5" + "1" * 46
    assert r.redact_text(lookalike) == lookalike


# --- structure and strictness ----------------------------------------------

def test_input_not_mutated_and_types_preserved():
    record = {
        "subnet_uid": 76,
        "latency_ms": 42.5,
        "ok": True,
        "error": None,
        "tags": ("a", f"Bearer {TOKEN}"),
        "steps": [{"url": "http://10.0.0.1/x"}],
        "body": f"Bearer {TOKEN}".encode(),
    }
    snapshot = copy.deepcopy(record)
    out = redact_for_report(record)
    assert record == snapshot
    assert out["subnet_uid"] == 76 and out["latency_ms"] == 42.5 and out["ok"] is True and out["error"] is None
    assert isinstance(out["tags"], tuple) and out["tags"][0] == "a"
    assert out["steps"][0]["url"].startswith("[URL-")
    assert isinstance(out["body"], str) and TOKEN not in out["body"]


def test_redaction_is_idempotent():
    r = TraceRedactor(redact_hotkeys=True)
    text = f"Authorization: Bearer {TOKEN} api_key={PASSWORD} http://localhost/x {HOTKEY_A} {SK_KEY}"
    once = r.redact_text(text)
    assert r.redact_text(once) == once


def test_unsupported_values_rejected():
    with pytest.raises(TypeError):
        redact_for_report({"obj": object()})
    with pytest.raises(TypeError):
        redact_for_report({frozenset(): 1})
    with pytest.raises(TypeError):
        TraceRedactor().redact_text(b"bytes")


def test_cycles_rejected_but_shared_references_allowed():
    shared = {"v": 1}
    assert redact_for_report([shared, shared]) == [{"v": 1}, {"v": 1}]
    loop = []
    loop.append(loop)
    with pytest.raises(ValueError):
        redact_for_report(loop)


def test_invalid_options_rejected():
    with pytest.raises(TypeError):
        TraceRedactor(salt=b"x")
    with pytest.raises(TypeError):
        TraceRedactor(extra_keys="seed")
    with pytest.raises(TypeError):
        TraceRedactor(extra_keys=[1])


def test_empty_inputs():
    assert redact_for_report({}) == {}
    assert redact_for_report([]) == []
    assert redact_for_report("") == ""
