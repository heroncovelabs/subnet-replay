import hashlib
import json

import pytest

from subnet_replay.trace_pii_leak_scanner import LeakScanFinding, scan_bundle_for_leaks

# Secret-looking values are assembled from parts so no credential literal
# appears in the source.
SK_KEY = "sk" + "-" + "proj" + "A1b2C3d4" * 3
GH_KEY = "gh" + "p_" + "Z9y8X7w6" * 4
SLACK_KEY = "xo" + "xb-" + "1234-abcd" * 2
AWS_KEY = "AKIA" + "ABCD" * 4
BEARER = "Bear" + "er " + "eyJ" + "hbGciOi" + "abc123" * 3
EMAIL = "alice" + "@" + "example.org"
PEM = "-----BEGIN " + "RSA PRIVATE KEY-----\nMIIEow" + "AAAA" * 4 + "\n-----END " + "RSA PRIVATE KEY-----"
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


HOTKEY = _ss58(bytes(range(32)))
ALL_SECRETS = (SK_KEY, GH_KEY, SLACK_KEY, AWS_KEY, BEARER, EMAIL, PEM, HOTKEY)


def _kinds(findings):
    return [finding.kind for finding in findings]


def _fp(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def test_clean_redacted_bundle_has_no_findings():
    payload = {
        "workflow_id": "wf-1",
        "redact_hotkeys": True,
        "records": [
            {
                "headers": {"Authorization": "Bearer [REDACTED]", "x-api-key": "[KEY-0123456789ab]"},
                "url": "https://api.example.org/v1?token=[REDACTED]",
                "hotkey": "[HOTKEY-0123456789ab]",
                "latency_ms": 42.5,
                "ok": True,
                "error": None,
            }
        ],
    }
    assert scan_bundle_for_leaks(payload) == []


@pytest.mark.parametrize(
    "text, kind, secret",
    [
        (f"contact {EMAIL} now", "email", EMAIL),
        (f"Authorization: {BEARER}", "bearer_token", BEARER),
        (f"key {SK_KEY} used", "api_token", SK_KEY),
        (f"key {GH_KEY} used", "api_token", GH_KEY),
        (f"key {SLACK_KEY} used", "api_token", SLACK_KEY),
        ("url ?api_key=hunter2hunter2&x=1", "api_token", "api_key=hunter2hunter2"),
        (f"aws {AWS_KEY} creds", "aws_access_key_id", AWS_KEY),
        (f"pem:\n{PEM}\ntrailer", "private_key", PEM),
    ],
)
def test_detects_each_leak_kind_with_exact_span(text, kind, secret):
    [finding] = scan_bundle_for_leaks({"note": text})
    start = text.index(secret)
    assert finding == LeakScanFinding(kind, "$.note", start, start + len(secret), _fp(secret))


def test_private_key_header_without_end_marker_is_reported():
    text = "-----BEGIN " + "PRIVATE KEY-----\ntruncated"
    [finding] = scan_bundle_for_leaks(text)
    assert finding.kind == "private_key" and finding.path == "$" and finding.start == 0


def test_findings_never_echo_raw_secrets():
    payload = {"records": [{"note": f"{secret} | "} for secret in ALL_SECRETS]}
    findings = scan_bundle_for_leaks(payload, redact_hotkeys=True)
    assert len(findings) == len(ALL_SECRETS)
    rendered = json.dumps([[f.kind, f.path, f.start, f.end, f.fingerprint] for f in findings]) + "".join(
        f"{finding!s}{finding!r}" for finding in findings
    )
    for secret in ALL_SECRETS:
        assert secret not in rendered
        assert secret[4:16] not in rendered


def test_ss58_only_reported_when_redaction_required():
    payload = {"hotkey": HOTKEY}
    assert scan_bundle_for_leaks(payload) == []
    assert scan_bundle_for_leaks(payload, redact_hotkeys=False) == []
    assert _kinds(scan_bundle_for_leaks(payload, redact_hotkeys=True)) == ["ss58_address"]


def test_ss58_policy_read_from_payload_flag_and_overridable():
    payload = {"redact_hotkeys": True, "hotkey": HOTKEY}
    [finding] = scan_bundle_for_leaks(payload)
    assert finding.kind == "ss58_address" and finding.path == "$.hotkey"
    assert scan_bundle_for_leaks(payload, redact_hotkeys=False) == []


def test_ss58_with_bad_checksum_is_ignored():
    broken = HOTKEY[:-1] + ("a" if HOTKEY[-1] != "a" else "b")
    assert scan_bundle_for_leaks({"hotkey": broken}, redact_hotkeys=True) == []


def test_non_bool_flag_is_rejected():
    with pytest.raises(TypeError):
        scan_bundle_for_leaks({"redact_hotkeys": "yes"})
    with pytest.raises(TypeError):
        scan_bundle_for_leaks({}, redact_hotkeys=1)


def test_overlapping_matches_are_reported_once_by_priority():
    text = "Bearer " + SK_KEY
    [finding] = scan_bundle_for_leaks(text)
    assert finding.kind == "bearer_token" and (finding.start, finding.end) == (0, len(text))


def test_findings_in_one_string_are_ordered_by_span():
    text = f"{AWS_KEY} then {EMAIL} then {SK_KEY}"
    findings = scan_bundle_for_leaks(text)
    assert _kinds(findings) == ["aws_access_key_id", "email", "api_token"]
    assert [f.start for f in findings] == sorted(f.start for f in findings)


def test_paths_cover_nested_lists_tuples_keys_and_bytes():
    payload = {
        "files": {"trace.redacted.jsonl": EMAIL.encode()},
        "records": [{"spans": ("ok", f"x {AWS_KEY}")}],
        EMAIL: {"note": AWS_KEY},
    }
    findings = scan_bundle_for_leaks(payload)
    assert [(f.kind, f.path) for f in findings] == [
        ("email", "$.files.trace.redacted.jsonl"),
        ("aws_access_key_id", "$.records[0].spans[1]"),
        ("email", f"$.<key sha256:{_fp(EMAIL)}> (key)"),
        ("aws_access_key_id", f"$.<key sha256:{_fp(EMAIL)}>.note"),
    ]
    assert all(EMAIL not in f.path for f in findings)


def test_same_secret_in_two_places_shares_fingerprint():
    findings = scan_bundle_for_leaks([EMAIL, f"cc: {EMAIL}"])
    assert [f.path for f in findings] == ["$[0]", "$[1]"]
    assert findings[0].fingerprint == findings[1].fingerprint == _fp(EMAIL)


def test_results_are_deterministic():
    payload = {"a": [EMAIL, BEARER], "b": {"c": AWS_KEY}}
    assert scan_bundle_for_leaks(payload) == scan_bundle_for_leaks(payload)


@pytest.mark.parametrize(
    "text",
    [
        "requires a Bearer token in the header",
        "AKIAshort",
        "task-runner sk-short",
        "token=[REDACTED]",
        "user@localhost",
        "version 1.2.3 at path a@b",
        "",
    ],
)
def test_benign_text_is_not_flagged(text):
    assert scan_bundle_for_leaks({"note": text}) == []


def test_scalars_and_empty_containers_are_clean():
    assert scan_bundle_for_leaks(None) == []
    assert scan_bundle_for_leaks(42) == []
    assert scan_bundle_for_leaks({}) == []
    assert scan_bundle_for_leaks([]) == []


def test_unsupported_type_is_rejected():
    with pytest.raises(TypeError, match=r"\$\.bad"):
        scan_bundle_for_leaks({"bad": {1, 2}})


def test_self_referencing_payload_is_rejected():
    payload = {"records": []}
    payload["records"].append(payload)
    with pytest.raises(ValueError):
        scan_bundle_for_leaks(payload)


def test_shared_subtrees_are_scanned_each_time():
    shared = {"email": EMAIL}
    assert len(scan_bundle_for_leaks([shared, shared])) == 2


def test_finding_is_frozen():
    finding = LeakScanFinding("email", "$", 0, 5, "0" * 12)
    with pytest.raises(AttributeError):
        finding.kind = "other"
    assert str(finding) == "$[0:5]: email sha256:000000000000"
