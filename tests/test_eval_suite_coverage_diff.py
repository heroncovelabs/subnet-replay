import json

import pytest

from subnet_replay.eval_suite_coverage_diff import (
    UNTAGGED,
    SuiteCoverageDiff,
    diff_eval_suites,
    format_suite_diff_md,
)


def _case(case_id, prompt="p", expected="e", tags=("python",), **extra):
    return {"case_id": case_id, "prompt": prompt, "expected": expected, "tags": list(tags), **extra}


def _before():
    return {
        "version": "public-repo-v1",
        "cases": [
            _case("c1"),
            _case("c2", tags=("rust",)),
            _case("c3", prompt="old prompt"),
            _case("c4", tags=()),
        ],
    }


def _after():
    return {
        "version": "private-repo-graded-v2",
        "cases": [
            _case("c4", tags=()),
            _case("c3", prompt="new prompt", timeout_s=30),
            _case("c1"),
            _case("c5", tags=("rust", "python")),
        ],
    }


def test_reports_added_removed_and_mutated_cases():
    diff = diff_eval_suites(_before(), _after())
    assert diff.before_version == "public-repo-v1"
    assert diff.after_version == "private-repo-graded-v2"
    assert diff.added == ("c5",)
    assert diff.removed == ("c2",)
    assert [m["case_id"] for m in diff.mutated] == ["c3"]
    assert diff.mutated[0]["changed_fields"] == ("prompt", "timeout_s")
    assert diff.mutated[0]["before_fingerprint"] != diff.mutated[0]["after_fingerprint"]
    assert diff.unchanged_count == 2
    assert diff.has_changes


def test_removed_field_counts_as_mutation():
    before = {"version": "v1", "cases": [_case("c1", grader="exact")]}
    after = {"version": "v2", "cases": [_case("c1")]}
    diff = diff_eval_suites(before, after)
    assert diff.mutated[0]["changed_fields"] == ("grader",)


def test_key_order_does_not_cause_mutation():
    before = {"version": "v1", "cases": [{"case_id": "c1", "meta": {"a": 1, "b": 2}}]}
    after = {"version": "v2", "cases": [{"meta": {"b": 2, "a": 1}, "case_id": "c1"}]}
    diff = diff_eval_suites(before, after)
    assert diff.mutated == ()
    assert diff.unchanged_count == 1
    assert not diff.has_changes


def test_identical_suites_have_no_changes():
    diff = diff_eval_suites(_before(), _before())
    assert (diff.added, diff.removed, diff.mutated) == ((), (), ())
    assert diff.unchanged_count == 4
    assert not diff.has_changes


def test_empty_and_missing_cases():
    diff = diff_eval_suites({"version": "v1"}, {"version": "v2", "cases": []})
    assert diff.coverage == ()
    assert not diff.has_changes
    diff = diff_eval_suites({"version": "v1"}, {"version": "v2", "cases": [_case("c1")]})
    assert diff.added == ("c1",)


def test_coverage_by_tag():
    diff = diff_eval_suites(_before(), _after())
    assert diff.coverage == (
        {"tag": UNTAGGED, "before": 1, "after": 1, "delta": 0},
        {"tag": "python", "before": 2, "after": 3, "delta": 1},
        {"tag": "rust", "before": 1, "after": 1, "delta": 0},
    )


def test_duplicate_tags_count_once():
    suite = {"version": "v1", "cases": [_case("c1", tags=("go", "go"))]}
    diff = diff_eval_suites(suite, suite)
    assert diff.coverage == ({"tag": "go", "before": 1, "after": 1, "delta": 0},)


def test_output_is_deterministic_and_independent_of_case_order():
    before, after = _before(), _after()
    shuffled = {**after, "cases": list(reversed(after["cases"]))}
    first = diff_eval_suites(before, after)
    second = diff_eval_suites(before, shuffled)
    assert first.to_json() == second.to_json()
    assert format_suite_diff_md(first) == format_suite_diff_md(second)


def test_to_json_round_trips():
    payload = json.loads(diff_eval_suites(_before(), _after()).to_json())
    assert payload["added"] == ["c5"]
    assert payload["removed"] == ["c2"]
    assert payload["mutated"][0]["changed_fields"] == ["prompt", "timeout_s"]
    assert payload["unchanged_count"] == 2
    assert payload["has_changes"] is True


def test_markdown_report():
    md = format_suite_diff_md(diff_eval_suites(_before(), _after()))
    assert md.startswith("# Evaluation Suite Coverage Diff\n")
    assert "`public-repo-v1` -> `private-repo-graded-v2`" in md
    assert "- Added: 1" in md and "- Removed: 1" in md and "- Mutated: 1" in md
    assert "| c3 | prompt, timeout_s |" in md
    assert "| python | 2 | 3 | +1 |" in md
    assert md.rstrip().endswith("_The Ormas team_")


def test_markdown_report_without_changes():
    md = format_suite_diff_md(diff_eval_suites({"version": "v1"}, {"version": "v1"}))
    assert "## Mutated cases\n\nNone." in md
    assert "No cases." in md


def test_markdown_escapes_pipes():
    suite = {"version": "v1", "cases": [_case("a|b", tags=("x|y",))]}
    md = format_suite_diff_md(diff_eval_suites({"version": "v0"}, suite))
    assert "| x\\|y | 0 | 1 | +1 |" in md


def test_format_rejects_wrong_type():
    with pytest.raises(TypeError):
        format_suite_diff_md({"added": []})


@pytest.mark.parametrize(
    "suite, error",
    [
        (["not", "a", "mapping"], TypeError),
        ({"cases": []}, ValueError),
        ({"version": "", "cases": []}, ValueError),
        ({"version": 2, "cases": []}, ValueError),
        ({"version": "v1", "cases": "c1"}, TypeError),
        ({"version": "v1", "cases": {"c1": {}}}, TypeError),
        ({"version": "v1", "cases": ["c1"]}, TypeError),
        ({"version": "v1", "cases": [{"prompt": "p"}]}, ValueError),
        ({"version": "v1", "cases": [{"case_id": ""}]}, ValueError),
        ({"version": "v1", "cases": [{"case_id": 7}]}, ValueError),
        ({"version": "v1", "cases": [_case("c1"), _case("c1")]}, ValueError),
        ({"version": "v1", "cases": [{"case_id": "c1", "tags": "python"}]}, TypeError),
        ({"version": "v1", "cases": [{"case_id": "c1", "tags": [""]}]}, ValueError),
        ({"version": "v1", "cases": [{"case_id": "c1", "tags": [3]}]}, ValueError),
        ({"version": "v1", "cases": [{"case_id": "c1", "score": float("nan")}]}, ValueError),
        ({"version": "v1", "cases": [{"case_id": "c1", "blob": object()}]}, ValueError),
        ({"version": "v1", "cases": [{"case_id": "c1", 5: "x"}]}, ValueError),
    ],
)
def test_invalid_suites_are_rejected(suite, error):
    with pytest.raises(error):
        diff_eval_suites(suite, {"version": "v2", "cases": []})
    with pytest.raises(error):
        diff_eval_suites({"version": "v0", "cases": []}, suite)


def test_result_is_frozen():
    diff = diff_eval_suites(_before(), _after())
    assert isinstance(diff, SuiteCoverageDiff)
    with pytest.raises(AttributeError):
        diff.added = ()
