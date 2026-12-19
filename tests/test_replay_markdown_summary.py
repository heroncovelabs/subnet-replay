import math
from types import SimpleNamespace

import pytest

from subnet_replay.replay_markdown_summary import REDACTED, render_replay_card_md

DIGEST = "ab" * 32


def trace(**overrides):
    base = {
        "verdict": "fail",
        "wall_time_ms": 12345.6,
        "checks": [{"name": "lint", "exit_code": 0}, {"name": "unit tests", "exit_code": 1}],
        "diff": {"files_changed": 3, "insertions": 10, "deletions": 2},
        "artifact_digest": DIGEST,
    }
    base.update(overrides)
    return base


def test_full_card_is_exact():
    assert render_replay_card_md(trace()) == (
        "### Replay card: FAIL\n"
        "\n"
        "- **Wall time:** 12.346 s\n"
        "- **Checks:** 1/2 passed, 1 failed\n"
        "- **Diff (redacted):** 3 files changed, +10 -2\n"
        f"- **Artifact digest:** `sha256:{DIGEST}`\n"
        "\n"
        "| Check | Exit code |\n"
        "| --- | ---: |\n"
        "| lint | 0 |\n"
        "| unit tests | 1 |\n"
    )


def test_minimal_card_uses_placeholders():
    assert render_replay_card_md({"verdict": "pass", "wall_time_ms": 0}) == (
        "### Replay card: PASS\n"
        "\n"
        "- **Wall time:** 0.000 s\n"
        "- **Checks:** none run\n"
        "- **Diff (redacted):** no changes\n"
        "- **Artifact digest:** none\n"
    )


def test_all_checks_passing_and_singular_file():
    md = render_replay_card_md(
        trace(
            verdict="pass",
            checks=[{"name": "a", "exit_code": 0}, {"name": "b", "exit_code": 0}],
            diff={"files_changed": 1, "insertions": 0, "deletions": 0},
        )
    )
    assert "- **Checks:** 2/2 passed\n" in md
    assert "- **Diff (redacted):** 1 file changed, +0 -0\n" in md


def test_accepts_objects_and_generators():
    obj = SimpleNamespace(
        verdict="pass",
        wall_time_ms=1500,
        checks=(SimpleNamespace(name=n, exit_code=c) for n, c in [("build", 0), ("e2e", -9)]),
        diff=SimpleNamespace(files_changed=0, insertions=0, deletions=0),
        artifact_digest=None,
    )
    md = render_replay_card_md(obj)
    assert "- **Wall time:** 1.500 s\n" in md
    assert "- **Checks:** 1/2 passed, 1 failed\n" in md
    assert "| e2e | -9 |\n" in md
    assert "0 files changed, +0 -0" in md


def test_digest_prefix_and_case_are_normalized():
    md = render_replay_card_md(trace(artifact_digest=f"  SHA256:{DIGEST.upper()} "))
    assert f"`sha256:{DIGEST}`" in md


def test_diff_paths_and_content_are_never_rendered():
    diff = {"files_changed": 1, "insertions": 4, "deletions": 1, "files": ["secrets/hunter2.env"], "patch": "+pw=hunter2"}
    md = render_replay_card_md(trace(diff=diff))
    assert "hunter2" not in md and "secrets" not in md
    assert "1 file changed, +4 -1" in md


def test_model_and_provider_names_never_appear():
    t = trace(
        verdict="pass via AcmeLLM",
        model="acme-large-2",
        provider=["AcmeLLM", "  "],
        checks=[{"name": "eval ACME-LARGE-2 output", "exit_code": 0}],
    )
    md = render_replay_card_md(t)
    assert "acme" not in md.lower()
    assert f"### Replay card: PASS VIA {REDACTED.upper()}\n" in md
    assert f"| eval {REDACTED} output | 0 |\n" in md


def test_longest_sensitive_name_is_redacted_whole():
    md = render_replay_card_md(trace(model="acme-large", provider="acme", checks=[{"name": "acme-large ok", "exit_code": 0}]))
    assert f"| {REDACTED} ok | 0 |" in md


def test_markdown_and_control_characters_are_escaped():
    md = render_replay_card_md(trace(verdict="ok|x", checks=[{"name": "a|b\x1b[31m\\", "exit_code": 2}]))
    assert "### Replay card: OK\\|X\n" in md
    assert "| a\\|b?[31m\\\\ | 2 |\n" in md


def test_rendering_is_deterministic():
    assert render_replay_card_md(trace()) == render_replay_card_md(trace())


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"verdict": ""}, ValueError),
        ({"verdict": None}, ValueError),
        ({"wall_time_ms": -1}, ValueError),
        ({"wall_time_ms": math.nan}, ValueError),
        ({"wall_time_ms": math.inf}, ValueError),
        ({"wall_time_ms": True}, TypeError),
        ({"wall_time_ms": "5"}, TypeError),
        ({"checks": "lint"}, TypeError),
        ({"checks": {"name": "lint", "exit_code": 0}}, TypeError),
        ({"checks": [{"name": "lint"}]}, ValueError),
        ({"checks": [{"name": " ", "exit_code": 0}]}, ValueError),
        ({"checks": [{"name": "lint", "exit_code": False}]}, TypeError),
        ({"checks": [{"name": "lint", "exit_code": "0"}]}, TypeError),
        ({"diff": {"files_changed": 1, "insertions": 1}}, ValueError),
        ({"diff": {"files_changed": 1, "insertions": -1, "deletions": 0}}, ValueError),
        ({"diff": {"files_changed": 1.0, "insertions": 1, "deletions": 0}}, TypeError),
        ({"artifact_digest": "abc"}, ValueError),
        ({"artifact_digest": "md5:" + DIGEST}, ValueError),
        ({"artifact_digest": 123}, TypeError),
    ],
)
def test_invalid_input_raises(overrides, error):
    with pytest.raises(error):
        render_replay_card_md(trace(**overrides))


def test_missing_required_fields_and_bad_trace_type():
    with pytest.raises(ValueError, match="verdict"):
        render_replay_card_md({"wall_time_ms": 1})
    with pytest.raises(ValueError, match="wall_time_ms"):
        render_replay_card_md({"verdict": "pass"})
    for bad in (None, "trace", b"trace"):
        with pytest.raises(TypeError):
            render_replay_card_md(bad)
