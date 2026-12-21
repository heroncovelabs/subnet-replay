from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from subnet_replay.graded_inconclusive_triage import (
    CAUSES,
    CONFIDENCE_LEVELS,
    SIGNATURE,
    TriageResult,
    classify_inconclusive,
    render_triage_markdown,
    summarize_inconclusive_triage,
)

PUBLIC = "public repo alpha"
PRIVATE = "private repo beta"


def _inc(project=PUBLIC, **fields):
    return {"project": project, "verdict": "inconclusive", **fields}


def test_causes_and_confidence_levels():
    assert CAUSES == ("platform", "artifact", "verifier", "unattributed")
    assert CONFIDENCE_LEVELS == ("high", "medium", "low")
    assert SIGNATURE == "The Ormas team"


@pytest.mark.parametrize(
    "fields, cause, evidence",
    [
        ({"timed_out": True}, "platform", "timed_out"),
        ({"exit_code": 124}, "platform", "exit_code=124"),
        ({"exit_code": 137}, "platform", "exit_code=137"),
        ({"status_code": 429}, "platform", "status_code=429"),
        ({"status_code": 503}, "platform", "status_code=503"),
        ({"artifact_missing": True}, "artifact", "artifact_missing"),
        ({"artifact_errors": ["truncated archive"]}, "artifact", "artifact_errors"),
        ({"artifact_bytes": 0}, "artifact", "artifact_bytes=0"),
        ({"verifier_crashed": True}, "verifier", "verifier_crashed"),
        ({"verifier_errors": ("collection error",)}, "verifier", "verifier_errors"),
        ({"verifier_exit_code": 4}, "verifier", "verifier_exit_code=4"),
    ],
)
def test_structured_signals_are_high_confidence(fields, cause, evidence):
    assert classify_inconclusive(_inc(**fields)) == TriageResult(PUBLIC, cause, "high", evidence)


@pytest.mark.parametrize(
    "text, cause, keyword",
    [
        ("Sandbox timed out after 240s", "platform", "timed out"),
        ("Container killed: out of memory", "platform", "out of memory"),
        ("Rate limit hit on runner", "platform", "rate limit"),
        ("Artifact missing from delivery", "artifact", "artifact missing"),
        ("Corrupt artifact uploaded", "artifact", "corrupt artifact"),
        ("Verifier crashed during setup", "verifier", "verifier crashed"),
        ("pytest: no tests collected", "verifier", "no tests collected"),
    ],
)
def test_keyword_signals_are_medium_confidence(text, cause, keyword):
    result = classify_inconclusive(_inc(reason=text))
    assert result == TriageResult(PUBLIC, cause, "medium", f"text:{keyword}")


def test_detail_field_is_scanned_too():
    result = classify_inconclusive(_inc(detail="Malformed artifact manifest"))
    assert (result.cause, result.confidence) == ("artifact", "medium")


def test_no_signal_is_unattributed_low_confidence():
    result = classify_inconclusive(_inc(reason="something odd"))
    assert result == TriageResult(PUBLIC, "unattributed", "low", "no cause signal")


def test_explicit_cause_wins_over_other_signals():
    result = classify_inconclusive(_inc(cause="verifier", timed_out=True))
    assert result == TriageResult(PUBLIC, "verifier", "high", "cause")


def test_priority_platform_then_artifact_then_verifier():
    record = _inc(timed_out=True, artifact_missing=True, verifier_crashed=True)
    assert classify_inconclusive(record).cause == "platform"
    record = _inc(artifact_missing=True, verifier_crashed=True)
    assert classify_inconclusive(record).cause == "artifact"


def test_structured_signal_beats_keyword():
    result = classify_inconclusive(_inc(verifier_exit_code=2, reason="timed out"))
    assert (result.cause, result.confidence) == ("verifier", "high")


@pytest.mark.parametrize(
    "fields",
    [
        {"timed_out": False},
        {"timed_out": "yes"},
        {"exit_code": 1},
        {"exit_code": True},
        {"status_code": 404},
        {"artifact_bytes": 10},
        {"artifact_bytes": False},
        {"artifact_errors": []},
        {"artifact_errors": "not a list"},
        {"verifier_exit_code": 0},
        {"verifier_errors": ()},
    ],
)
def test_non_signals_are_ignored(fields):
    assert classify_inconclusive(_inc(**fields)).cause == "unattributed"


def test_verdict_is_case_and_whitespace_insensitive_and_project_is_stripped():
    record = {"project": "  private repo beta ", "verdict": " INCONCLUSIVE ", "timed_out": True}
    assert classify_inconclusive(record) == TriageResult(PRIVATE, "platform", "high", "timed_out")


def test_object_records_are_supported():
    record = SimpleNamespace(project=PRIVATE, verdict="inconclusive", artifact_missing=True)
    assert classify_inconclusive(record).cause == "artifact"


def test_result_is_frozen():
    result = classify_inconclusive(_inc())
    with pytest.raises(FrozenInstanceError):
        result.cause = "platform"


def test_none_record_raises_type_error():
    with pytest.raises(TypeError):
        classify_inconclusive(None)


@pytest.mark.parametrize("project", [None, "", "   ", 7])
def test_invalid_project_raises(project):
    with pytest.raises(ValueError, match="project"):
        classify_inconclusive({"project": project, "verdict": "inconclusive"})


@pytest.mark.parametrize("verdict", [None, "", 0])
def test_invalid_verdict_raises(verdict):
    with pytest.raises(ValueError, match="verdict"):
        classify_inconclusive({"project": PUBLIC, "verdict": verdict})


def test_conclusive_verdict_cannot_be_triaged():
    with pytest.raises(ValueError, match="not inconclusive"):
        classify_inconclusive({"project": PUBLIC, "verdict": "accepted"})


def test_unknown_explicit_cause_raises():
    with pytest.raises(ValueError, match="unknown cause"):
        classify_inconclusive(_inc(cause="network"))


def _fixture():
    return [
        {"project": PUBLIC, "verdict": "accepted"},
        {"project": PUBLIC, "verdict": "rejected"},
        _inc(PUBLIC, timed_out=True),
        _inc(PUBLIC, artifact_missing=True),
        {"project": PRIVATE, "verdict": "accepted"},
        _inc(PRIVATE, verifier_crashed=True),
        _inc(PRIVATE, reason="nothing useful"),
    ]


def test_summary_counts_per_project_and_overall():
    summary = summarize_inconclusive_triage(_fixture())
    assert summary == {
        "total": 7,
        "inconclusive": 4,
        "incidence": 0.5714,
        "causes": {"platform": 1, "artifact": 1, "verifier": 1, "unattributed": 1},
        "projects": {
            PRIVATE: {
                "total": 3,
                "inconclusive": 2,
                "incidence": 0.6667,
                "causes": {"platform": 0, "artifact": 0, "verifier": 1, "unattributed": 1},
            },
            PUBLIC: {
                "total": 4,
                "inconclusive": 2,
                "incidence": 0.5,
                "causes": {"platform": 1, "artifact": 1, "verifier": 0, "unattributed": 0},
            },
        },
    }


def test_summary_is_order_independent_and_sorted():
    forward = summarize_inconclusive_triage(_fixture())
    backward = summarize_inconclusive_triage(list(reversed(_fixture())))
    assert forward == backward
    assert list(forward["projects"]) == sorted(forward["projects"])


def test_summary_accepts_generator_and_project_without_inconclusive():
    summary = summarize_inconclusive_triage(
        record for record in [{"project": PUBLIC, "verdict": "accepted"}]
    )
    assert summary["projects"][PUBLIC]["incidence"] == 0.0
    assert summary["causes"] == {cause: 0 for cause in CAUSES}


def test_empty_summary_is_zero_filled():
    assert summarize_inconclusive_triage([]) == {
        "total": 0,
        "inconclusive": 0,
        "incidence": 0.0,
        "causes": {cause: 0 for cause in CAUSES},
        "projects": {},
    }


@pytest.mark.parametrize("records", [None, "public repo", {"project": PUBLIC}])
def test_summary_rejects_non_iterables_of_records(records):
    with pytest.raises(TypeError):
        summarize_inconclusive_triage(records)


def test_summary_propagates_invalid_records():
    with pytest.raises(TypeError):
        summarize_inconclusive_triage([None])
    with pytest.raises(ValueError):
        summarize_inconclusive_triage([{"project": PUBLIC}])
    with pytest.raises(ValueError):
        summarize_inconclusive_triage([_inc(cause="bogus")])


def test_markdown_render_is_deterministic_and_signed():
    summary = summarize_inconclusive_triage(_fixture())
    text = render_triage_markdown(summary)
    assert text == render_triage_markdown(summarize_inconclusive_triage(_fixture()))
    assert text.startswith("# Graded inconclusive-verdict triage\n")
    assert "4 of 7 Graded verdicts were inconclusive (incidence 57.14%)." in text
    assert "| Project | Verdicts | Inconclusive | Incidence | Platform | Artifact | Verifier | Unattributed |" in text
    assert f"| {PRIVATE} | 3 | 2 | 66.67% | 0 | 0 | 1 | 1 |" in text
    assert f"| {PUBLIC} | 4 | 2 | 50.00% | 1 | 1 | 0 | 0 |" in text
    assert text.index(PRIVATE) < text.index(PUBLIC)
    assert text.rstrip().endswith("— The Ormas team")
