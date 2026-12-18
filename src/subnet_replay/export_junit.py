"""Deterministic JUnit XML export of replay diff reports (stdlib only).

The input is a report from :func:`subnet_replay.diff.diff_trace_runs`. Every
finding becomes a failing ``<testcase>``; a report without findings yields a
single passing test case so CI dashboards still show the replay ran. All
user-controlled text is XML-escaped, and characters that XML 1.0 cannot
represent at all are replaced, so the output always parses.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from typing import Any, Mapping

__all__ = ["render_replay_junit_xml"]

# Characters outside the XML 1.0 ``Char`` production; escaping cannot save them.
_INVALID_XML_CHARS = re.compile(r"[^\t\n\r\x20-\U0000D7FF\U0000E000-\U0000FFFD\U00010000-\U0010FFFF]")
_REPLACEMENT_CHAR = "\N{REPLACEMENT CHARACTER}"

_PROPERTY_KEYS = ("baseline_span_count", "candidate_span_count", "matched_span_count", "latency_regression_pct")


def render_replay_junit_xml(diff_report: Mapping[str, Any], *, suite_name: str = "subnet-replay") -> str:
    """Render a diff report as a JUnit XML document string."""
    findings = sorted(diff_report["findings"], key=lambda f: (f["trace_id"], f["span_id"], f["kind"]))
    totals = _attrs(tests=max(len(findings), 1), failures=len(findings), errors=0, skipped=0)

    suites = ET.Element("testsuites", {**_attrs(name=suite_name), **totals})
    suite = ET.SubElement(suites, "testsuite", {**_attrs(name=suite_name), **totals})

    properties = ET.SubElement(suite, "properties")
    for key in _PROPERTY_KEYS:
        ET.SubElement(properties, "property", _attrs(name=key, value=diff_report[key]))

    if not findings:
        ET.SubElement(suite, "testcase", _attrs(classname=suite_name, name="replay diff"))
    for finding in findings:
        kind = finding["kind"]
        span = f"{finding['trace_id']}/{finding['span_id']}"
        case = ET.SubElement(suite, "testcase", _attrs(classname=f"{suite_name}.{kind}", name=span))
        failure = ET.SubElement(case, "failure", _attrs(type=kind, message=f"{kind}: {span}"))
        failure.text = _clean(_fmt_detail(finding["detail"]))

    ET.indent(suites)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(suites, encoding="unicode") + "\n"


def _attrs(**values: Any) -> dict[str, str]:
    return {name: _clean(str(value)) for name, value in values.items()}


def _clean(text: str) -> str:
    return _INVALID_XML_CHARS.sub(_REPLACEMENT_CHAR, text)


def _fmt_detail(detail: Any) -> str:
    try:
        return json.dumps(detail, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(detail)
