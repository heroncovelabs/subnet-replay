import hashlib
import json

import pytest

from subnet_replay.e2e_bundle_pipeline import build_support_bundle
from subnet_replay.trace_sanitizer_audit import (
    AuditReport,
    Finding,
    SanitizationError,
    audit_bundle,
    audit_text,
    audit_value,
    verify_bundle,
)

# Secret-looking values are assembled from parts so no credential literal
# appears in the source.
SK_KEY = "sk" + "-" + "proj" + "A1b2C3d4" * 3
GH_KEY = "gh" + "p_" + "Z9y8X7w6" * 4
AWS_KEY = "AKIA" + "ABCD" * 4
SLACK_KEY = "xo" + "xb-" + "1234-abcd" * 2
TOKEN = "eyJ" + "hbGciOi" + "abc123" * 3
PASSWORD = "hunter2"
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


def _kinds(findings):
    return [finding.kind for finding in findings]


def _no_secret_in(findings, *secrets):
    rendered = "\n".join(str(finding) for finding in findings)
    return not any(secret in rendered for secret in secrets)


# --- audit_text -------------------------------------------------------------


@pytest.mark.parametrize("key", [SK_KEY, GH_KEY, AWS_KEY, SLACK_KEY])
def test_known_api_key_formats_are_reported(key):
    findings = audit_text(f"using {key} for upstream", location="log")
    assert _kinds(findings) == ["api_key"]
    assert findings[0].location == "log"
    assert _no_secret_in(findings, key)


@pytest.mark.parametrize(
    "text",
    [f"Authorization: Bearer {TOKEN}", f"bearer {TOKEN}", f"Proxy-Authorization: Basic {TOKEN}"],
)
def test_bearer_and_basic_credentials_are_reported(text):
    findings = audit_text(text)
    assert _kinds(findings) == ["bearer"]
    assert _no_secret_in(findings, TOKEN)


@pytest.mark.parametrize(
    "text",
    [f"retry with api_key={PASSWORD}", f"password: {PASSWORD}", f"GET /q?token={PASSWORD}&x=1", f'"secret": "{PASSWORD}"'],
)
def test_key_value_secrets_are_reported(text):
    findings = audit_text(text)
    assert _kinds(findings) == ["api_key"]
    assert _no_secret_in(findings, PASSWORD)


def test_url_userinfo_is_reported():
    findings = audit_text(f"https://bob:{PASSWORD}@example.com/x")
    assert _kinds(findings) == ["api_key"]


@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.5:8091/axon",
        "http://127.0.0.1/health",
        "https://localhost:9944",
        "ws://node.internal/rpc",
        "http://192.168.1.20/metrics",
        "http://[::1]:8080/",
        "http://[fe80::1/broken",
    ],
)
def test_private_urls_are_reported(url):
    findings = audit_text(f"calling {url}.")
    assert "private_url" in _kinds(findings)


def test_bare_private_ipv4_is_reported():
    assert _kinds(audit_text("axon at 172.16.4.2:8091 responded")) == ["private_url"]


def test_public_urls_and_addresses_are_clean():
    assert audit_text("see https://example.com/docs and 8.8.8.8 or https://1.1.1.1/x") == []


def test_ss58_address_is_reported():
    findings = audit_text(f"hotkey={HOTKEY} served")
    assert _kinds(findings) == ["ss58"]
    assert _no_secret_in(findings, HOTKEY)


def test_ss58_with_bad_checksum_is_ignored():
    corrupted = HOTKEY[:-1] + ("2" if HOTKEY[-1] != "2" else "3")
    assert audit_text(f"hotkey {corrupted}") == []


@pytest.mark.parametrize(
    "text",
    [
        "Authorization: Bearer [TOKEN-0123456789ab]",
        "Authorization: [REDACTED]",
        "retry with api_key=[KEY-abcdef012345]",
        "https://[KEY-abcdef012345]@example.com/",
        "endpoint [URL-0123456789ab] hotkey [HOTKEY-0123456789ab]",
        "Bearer [REDACTED]",
        "",
        "plain status 200 in 12.5 ms",
    ],
)
def test_masked_or_benign_text_is_clean(text):
    assert audit_text(text) == []


def test_same_secret_matched_twice_is_reported_once():
    findings = audit_text(f"token={SK_KEY}")
    assert len(findings) == 1


def test_findings_are_in_scan_order_and_deterministic():
    text = f"{SK_KEY} Bearer {TOKEN} http://10.0.0.1/ {HOTKEY}"
    first = audit_text(text)
    assert first == audit_text(text)
    assert _kinds(first) == ["private_url", "bearer", "api_key", "ss58"]


def test_private_ip_inside_url_is_reported_once():
    assert _kinds(audit_text("http://10.0.0.5:8091/axon and 10.0.0.6")) == ["private_url", "private_url"]


def test_audit_text_rejects_non_strings():
    with pytest.raises(TypeError):
        audit_text(b"bytes")


# --- audit_value ------------------------------------------------------------


def test_nested_values_report_json_paths():
    record = {"request": {"headers": {"X-Trace": f"Bearer {TOKEN}"}, "urls": ["https://ok.example", "http://10.1.1.1/"]}}
    findings = audit_value(record)
    assert [(f.kind, f.location) for f in findings] == [
        ("bearer", "$.request.headers.X-Trace"),
        ("private_url", "$.request.urls[1]"),
    ]


def test_unmasked_sensitive_keys_are_reported_even_without_pattern():
    findings = audit_value({"headers": {"Authorization": "opaque", "x-api-key": 12345, "password": ["a"]}})
    assert [(f.kind, f.location) for f in findings] == [
        ("api_key", "$.headers.Authorization"),
        ("api_key", "$.headers.x-api-key"),
        ("api_key", "$.headers.password"),
    ]


@pytest.mark.parametrize("value", ["[REDACTED]", "[KEY-0123456789ab]", None, ""])
def test_masked_sensitive_keys_are_clean(value):
    assert audit_value({"api_key": value, "token": value}) == []


def test_secrets_in_mapping_keys_are_reported():
    findings = audit_value({"cache": {f"user:{SK_KEY}": 1}})
    assert _kinds(findings) == ["api_key"]
    assert findings[0].location.startswith("$.cache.")
    assert findings[0].location.endswith(" (key)")


def test_scalars_tuples_and_bytes_are_supported():
    assert audit_value((1, 2.5, True, None, "fine")) == []
    findings = audit_value([f"key {AWS_KEY}".encode()])
    assert [(f.kind, f.location) for f in findings] == [("api_key", "$[0]")]


def test_unsupported_types_are_rejected():
    with pytest.raises(TypeError):
        audit_value({"x": object()})


def test_self_reference_is_rejected():
    data = []
    data.append(data)
    with pytest.raises(ValueError):
        audit_value(data)


def test_input_is_not_mutated():
    record = {"headers": {"Authorization": f"Bearer {TOKEN}"}}
    snapshot = json.dumps(record, sort_keys=True)
    audit_value(record)
    assert json.dumps(record, sort_keys=True) == snapshot


# --- bundles ----------------------------------------------------------------


def _raw_records():
    return [
        {
            "subnet_uid": 1,
            "operation": "quote",
            "request_digest": "a" * 64,
            "status_code": 200,
            "latency_ms": 12.5,
            "cost_usd": 0.25,
            "headers": {"Authorization": f"Bearer {TOKEN}"},
            "endpoint": "http://10.0.0.5:8091/axon",
            "hotkey": HOTKEY,
        },
        {
            "subnet_uid": 2,
            "operation": "infer",
            "request_digest": "b" * 64,
            "status_code": 500,
            "latency_ms": 30.0,
            "cost_usd": 1.0,
            "note": f"retry with api_key={PASSWORD} via {SK_KEY}",
        },
    ]


def test_redacted_support_bundle_is_clean(tmp_path):
    build_support_bundle(_raw_records(), tmp_path / "bundle", redact_hotkeys=True)
    report = verify_bundle(tmp_path / "bundle")
    assert report.clean
    assert report.findings == ()
    assert report.counts() == {}
    assert "manifest.json" in report.scanned_files
    assert list(report.scanned_files) == sorted(report.scanned_files)


def test_bundle_without_hotkey_redaction_reports_ss58(tmp_path):
    build_support_bundle(_raw_records(), tmp_path / "bundle", redact_hotkeys=False)
    report = audit_bundle(tmp_path / "bundle")
    assert not report.clean
    assert set(report.counts()) == {"ss58"}
    assert _no_secret_in(report.findings, HOTKEY)


def test_unredacted_bundle_reports_every_kind_with_locations(tmp_path):
    bundle = tmp_path / "bundle"
    (bundle / "logs").mkdir(parents=True)
    (bundle / "trace.jsonl").write_text(
        "\n".join(json.dumps(record) for record in _raw_records()) + "\n\nnot json token=abc\n", encoding="utf-8"
    )
    (bundle / "logs" / "run.log").write_text(f"ok\nconnect http://localhost:9944 as {HOTKEY}\n", encoding="utf-8")
    (bundle / "meta.json").write_text(json.dumps({"password": PASSWORD}), encoding="utf-8")

    report = audit_bundle(bundle)
    assert report.scanned_files == ("logs/run.log", "meta.json", "trace.jsonl")
    # The bearer header sits under a sensitive key, so it is reported as an unmasked api_key.
    assert report.counts() == {"api_key": 5, "private_url": 2, "ss58": 2}
    locations = [f.location for f in report.findings]
    assert locations[0] == "logs/run.log:2"
    assert "meta.json:$.password" in locations
    assert "trace.jsonl:1:$.headers.Authorization" in locations
    assert "trace.jsonl:2:$.note" in locations
    assert "trace.jsonl:4" in locations
    assert _no_secret_in(report.findings, TOKEN, PASSWORD, SK_KEY, HOTKEY)
    assert audit_bundle(bundle) == report


def test_invalid_json_file_falls_back_to_text_scan(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"note": "Bearer ' + TOKEN + '"', encoding="utf-8")
    report = audit_bundle(path)
    assert report.scanned_files == ("broken.json",)
    assert [(f.kind, f.location) for f in report.findings] == [("bearer", "broken.json:1")]


def test_binary_content_is_decoded_leniently(tmp_path):
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfe " + AWS_KEY.encode() + b"\x00")
    assert audit_bundle(tmp_path).counts() == {"api_key": 1}


def test_empty_bundle_is_clean(tmp_path):
    report = verify_bundle(tmp_path)
    assert report == AuditReport((), ())


def test_symlinks_are_not_followed(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text(f"Bearer {TOKEN}", encoding="utf-8")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    try:
        (bundle / "link.txt").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unsupported")
    assert audit_bundle(bundle).scanned_files == ()


def test_missing_bundle_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        audit_bundle(tmp_path / "missing")


def test_verify_bundle_raises_with_report(tmp_path):
    (tmp_path / "note.txt").write_text(f"Bearer {TOKEN}\n", encoding="utf-8")
    with pytest.raises(SanitizationError) as excinfo:
        verify_bundle(tmp_path)
    assert excinfo.value.report.counts() == {"bearer": 1}
    message = str(excinfo.value)
    assert "note.txt:1: bearer" in message
    assert TOKEN not in message


def test_finding_str_and_excerpt_masking():
    finding = audit_text(f"Bearer {TOKEN}", location="x")[0]
    assert finding == Finding("bearer", "x", f"{TOKEN[:4]}... ({len(TOKEN)} chars)")
    assert str(finding) == f"x: bearer {TOKEN[:4]}... ({len(TOKEN)} chars)"
