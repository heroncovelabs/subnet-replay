import json
import xml.etree.ElementTree as ET

from subnet_replay.diff import diff_trace_runs
from subnet_replay.export_junit import render_replay_junit_xml


def span(trace_id, span_id, output=None, latency_ms=None):
    record = {"trace_id": trace_id, "span_id": span_id, "output": output}
    if latency_ms is not None:
        record["latency_ms"] = latency_ms
    return record


def parse(xml_text):
    root = ET.fromstring(xml_text)
    assert root.tag == "testsuites"
    (suite,) = root.findall("testsuite")
    return root, suite


def properties(suite):
    return {p.get("name"): p.get("value") for p in suite.find("properties").findall("property")}


def test_clean_diff_renders_single_passing_testcase():
    report = diff_trace_runs([span("t1", "s1", {"a": 1}, 10)], [span("t1", "s1", {"a": 1}, 10)])
    xml_text = render_replay_junit_xml(report)
    assert xml_text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<testsuites ')
    assert xml_text.endswith("</testsuites>\n")
    root, suite = parse(xml_text)
    for element in (root, suite):
        assert element.get("name") == "subnet-replay"
        assert (element.get("tests"), element.get("failures"), element.get("errors"), element.get("skipped")) == (
            "1",
            "0",
            "0",
            "0",
        )
    (case,) = suite.findall("testcase")
    assert case.get("classname") == "subnet-replay"
    assert case.get("name") == "replay diff"
    assert case.find("failure") is None


def test_properties_mirror_span_counts():
    report = diff_trace_runs(
        [span("t1", "s1"), span("t1", "s2")],
        [span("t1", "s1"), span("t1", "s3")],
        latency_regression_pct=10,
    )
    _, suite = parse(render_replay_junit_xml(report))
    assert properties(suite) == {
        "baseline_span_count": "2",
        "candidate_span_count": "2",
        "matched_span_count": "1",
        "latency_regression_pct": "10.0",
    }


def test_each_finding_becomes_failing_testcase_in_sorted_order():
    baseline = [
        span("t2", "s1", {"v": 1}, 10),
        span("t1", "gone"),
        span("t1", "s1", {"v": 1}),
    ]
    candidate = [
        span("t2", "s1", {"v": 2}, 20),
        span("t1", "new"),
        span("t1", "s1", {"v": "1"}),
    ]
    report = diff_trace_runs(baseline, candidate)
    root, suite = parse(render_replay_junit_xml(report))
    assert root.get("tests") == suite.get("tests") == "5"
    assert root.get("failures") == suite.get("failures") == "5"
    cases = suite.findall("testcase")
    assert [(c.get("classname"), c.get("name")) for c in cases] == [
        ("subnet-replay.missing_span", "t1/gone"),
        ("subnet-replay.extra_span", "t1/new"),
        ("subnet-replay.schema_drift", "t1/s1"),
        ("subnet-replay.latency_regression", "t2/s1"),
        ("subnet-replay.output_mismatch", "t2/s1"),
    ]
    for case in cases:
        failure = case.find("failure")
        kind = case.get("classname").split(".", 1)[1]
        assert failure.get("type") == kind
        assert failure.get("message") == f"{kind}: {case.get('name')}"


def test_failure_body_is_json_detail():
    report = diff_trace_runs([span("t1", "s1", {"v": 1}, 10)], [span("t1", "s1", {"v": 2}, 20)])
    _, suite = parse(render_replay_junit_xml(report))
    bodies = {c.find("failure").get("type"): json.loads(c.find("failure").text) for c in suite.findall("testcase")}
    assert bodies["output_mismatch"] == {"baseline": {"v": 1}, "candidate": {"v": 2}}
    assert bodies["latency_regression"] == {"baseline_ms": 10.0, "candidate_ms": 20.0, "regression_pct": 100.0}


def test_markup_in_ids_and_outputs_is_escaped_and_round_trips():
    nasty = "<a href=\"x\">&'</a>]]>"
    report = diff_trace_runs(
        [span(nasty, "s&1", {"html": "<b>"})],
        [span(nasty, "s&1", {"html": "</failure><injected/>"})],
    )
    xml_text = render_replay_junit_xml(report)
    assert "<injected/>" not in xml_text
    assert "&lt;" in xml_text and "&amp;" in xml_text
    _, suite = parse(xml_text)
    (case,) = suite.findall("testcase")
    assert case.get("name") == f"{nasty}/s&1"
    failure = case.find("failure")
    assert failure.get("message") == f"output_mismatch: {nasty}/s&1"
    assert json.loads(failure.text)["candidate"] == {"html": "</failure><injected/>"}
    assert list(failure) == []


def test_newlines_in_attributes_survive_parsing():
    report = diff_trace_runs([span("t\n1", "s\t1")], [])
    _, suite = parse(render_replay_junit_xml(report))
    case = suite.find("testcase")
    assert case.get("name") == "t\n1/s\t1"
    assert case.find("failure").get("message") == "missing_span: t\n1/s\t1"


def test_characters_invalid_in_xml_are_replaced():
    lone_surrogate = chr(0xDC80)
    report = diff_trace_runs(
        [span("t\x00", "s\x1b", {"v": "ok"})],
        [span("t\x00", "s\x1b", {"v": "bad\x07" + lone_surrogate})],
    )
    xml_text = render_replay_junit_xml(report, suite_name="suite\x0b")
    root, suite = parse(xml_text)
    replacement = "\N{REPLACEMENT CHARACTER}"
    assert root.get("name") == suite.get("name") == f"suite{replacement}"
    case = suite.find("testcase")
    assert case.get("name") == f"t{replacement}/s{replacement}"
    # JSON escapes control characters itself; only the lone surrogate needs replacing.
    assert "\x07" not in xml_text
    assert json.loads(case.find("failure").text)["candidate"] == {"v": f"bad\x07{replacement}"}


def test_non_ascii_text_is_preserved():
    report = diff_trace_runs([span("трасса", "スパン", "é")], [span("трасса", "スパン", "ü")])
    _, suite = parse(render_replay_junit_xml(report))
    case = suite.find("testcase")
    assert case.get("name") == "трасса/スパン"
    assert json.loads(case.find("failure").text) == {"baseline": "é", "candidate": "ü"}


def test_custom_suite_name_is_used_for_suite_and_classnames():
    report = diff_trace_runs([], [span("t1", "s1")])
    root, suite = parse(render_replay_junit_xml(report, suite_name="nightly & <ci>"))
    assert root.get("name") == suite.get("name") == "nightly & <ci>"
    assert suite.find("testcase").get("classname") == "nightly & <ci>.extra_span"


def test_unsorted_findings_and_non_json_detail_are_handled():
    report = {
        "baseline_span_count": 2,
        "candidate_span_count": 2,
        "matched_span_count": 2,
        "latency_regression_pct": 25.0,
        "counts": {},
        "findings": [
            {"kind": "output_mismatch", "trace_id": "t2", "span_id": "s1", "detail": {"baseline": {1}, "candidate": 2}},
            {"kind": "output_mismatch", "trace_id": "t1", "span_id": "s1", "detail": {}},
        ],
        "ok": False,
    }
    _, suite = parse(render_replay_junit_xml(report))
    cases = suite.findall("testcase")
    assert [c.get("name") for c in cases] == ["t1/s1", "t2/s1"]
    assert cases[0].find("failure").text == "{}"
    assert cases[1].find("failure").text == repr({"baseline": {1}, "candidate": 2})


def test_rendering_is_deterministic_and_does_not_mutate_input():
    baseline = [span("t1", "s1", {"v": 1}, 10), span("t1", "s2")]
    candidate = [span("t1", "s1", {"v": 2}, 50), span("t1", "s3")]
    report = diff_trace_runs(baseline, candidate)
    snapshot = json.dumps(report, sort_keys=True)
    first = render_replay_junit_xml(report)
    assert render_replay_junit_xml(report) == first
    assert render_replay_junit_xml(diff_trace_runs(list(reversed(baseline)), list(reversed(candidate)))) == first
    assert json.dumps(report, sort_keys=True) == snapshot
