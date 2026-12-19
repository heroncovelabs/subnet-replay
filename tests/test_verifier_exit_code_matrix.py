from types import SimpleNamespace

import pytest

from subnet_replay.verifier_exit_code_matrix import (
    EXIT_CODE_LABELS,
    ExitCodeMatrix,
    FailureSignature,
    build_exit_code_matrix,
    label_exit_code,
    render_matrix_markdown,
)

KNOWN_CODES = (0, 1, 86, 98, 124, 125)


def _events():
    return [
        {"category": "python", "exit_code": 0},
        {"category": "python", "exit_code": 0},
        {"category": "python", "exit_code": 1, "signature": "test_add FAILED"},
        {"category": "python", "exit_code": 86, "signature": "assert  x ==\n 2"},
        {"category": "rust", "exit_code": 0},
        {"category": "rust", "exit_code": 124},
        {"category": "rust", "exit_code": 124, "signature": None},
        {"category": "go", "exit_code": 98, "signature": "go: not found"},
        {"category": "go", "exit_code": 1, "signature": "test_add FAILED"},
        {"category": "go", "exit_code": 125, "signature": "   "},
    ]


def test_known_codes_and_labels():
    assert tuple(EXIT_CODE_LABELS) == KNOWN_CODES
    assert label_exit_code(0) == "pass"
    assert label_exit_code(86) == "assertion fail"
    assert label_exit_code(125) == "output cap"
    assert label_exit_code(7) == "unknown"


def test_matrix_counts_per_category_and_code():
    matrix = build_exit_code_matrix(_events())
    assert isinstance(matrix, ExitCodeMatrix)
    assert matrix.categories == ("go", "python", "rust")
    assert matrix.exit_codes == KNOWN_CODES
    assert matrix.cells == (
        (0, 1, 0, 1, 0, 1),
        (2, 1, 1, 0, 0, 0),
        (1, 0, 0, 0, 2, 0),
    )
    assert matrix.count("python", 0) == 2
    assert matrix.count("rust", 124) == 2
    assert matrix.count("missing", 0) == 0
    assert matrix.count("python", 77) == 0
    assert matrix.row_total("go") == 3
    assert matrix.row_total("missing") == 0
    assert matrix.column_total(1) == 2
    assert matrix.column_total(77) == 0
    assert matrix.total == 10


def test_pass_rates():
    matrix = build_exit_code_matrix(_events())
    assert matrix.pass_rate() == pytest.approx(0.3)
    assert matrix.pass_rate("python") == pytest.approx(0.5)
    assert matrix.pass_rate("go") == 0.0
    assert matrix.pass_rate("missing") is None


def test_top_signatures_ranked_and_normalized():
    matrix = build_exit_code_matrix(_events())
    assert matrix.top_signatures == (
        FailureSignature(1, "test_add FAILED", 2, ("go", "python")),
        FailureSignature(124, "timeout", 2, ("rust",)),
        FailureSignature(86, "assert x == 2", 1, ("python",)),
        FailureSignature(98, "go: not found", 1, ("go",)),
        FailureSignature(125, "output cap", 1, ("go",)),
    )


def test_top_n_limits_signatures():
    assert len(build_exit_code_matrix(_events(), top_n=2).top_signatures) == 2
    assert build_exit_code_matrix(_events(), top_n=0).top_signatures == ()
    events = _events() + [{"category": "go", "exit_code": 1, "signature": "test_sub FAILED"}]
    assert len(build_exit_code_matrix(events).top_signatures) == 5
    assert len(build_exit_code_matrix(events, top_n=100).top_signatures) == 6


def test_same_signature_different_codes_are_distinct():
    events = [
        {"category": "a", "exit_code": 1, "signature": "boom"},
        {"category": "a", "exit_code": 86, "signature": "boom"},
    ]
    signatures = build_exit_code_matrix(events).top_signatures
    assert [(item.exit_code, item.signature) for item in signatures] == [(1, "boom"), (86, "boom")]


def test_passing_events_never_produce_signatures():
    matrix = build_exit_code_matrix([{"category": "a", "exit_code": 0, "signature": "ok"}])
    assert matrix.top_signatures == ()
    assert matrix.pass_rate() == 1.0


def test_unknown_codes_get_sorted_extra_columns():
    events = [
        {"category": "a", "exit_code": 139},
        {"category": "a", "exit_code": -9},
        {"category": "b", "exit_code": 139},
    ]
    matrix = build_exit_code_matrix(events)
    assert matrix.exit_codes == (*KNOWN_CODES, -9, 139)
    assert matrix.count("a", -9) == 1
    assert matrix.column_total(139) == 2
    assert matrix.top_signatures[0] == FailureSignature(139, "unknown", 2, ("a", "b"))


def test_empty_input():
    matrix = build_exit_code_matrix([])
    assert matrix.categories == ()
    assert matrix.exit_codes == KNOWN_CODES
    assert matrix.cells == ()
    assert matrix.top_signatures == ()
    assert matrix.total == 0
    assert matrix.pass_rate() is None


def test_accepts_objects_and_generators():
    events = (SimpleNamespace(category="obj", exit_code=code) for code in (0, 124))
    matrix = build_exit_code_matrix(events)
    assert matrix.cells == ((1, 0, 0, 0, 1, 0),)
    assert matrix.top_signatures == (FailureSignature(124, "timeout", 1, ("obj",)),)


def test_category_whitespace_is_stripped():
    matrix = build_exit_code_matrix([{"category": " py ", "exit_code": 0}, {"category": "py", "exit_code": 0}])
    assert matrix.categories == ("py",)
    assert matrix.count("py", 0) == 2


def test_result_is_order_independent():
    events = _events()
    assert build_exit_code_matrix(events) == build_exit_code_matrix(list(reversed(events)))


@pytest.mark.parametrize(
    "event, error",
    [
        ({"exit_code": 0}, ValueError),
        ({"category": "", "exit_code": 0}, ValueError),
        ({"category": "  ", "exit_code": 0}, ValueError),
        ({"category": 3, "exit_code": 0}, ValueError),
        ({"category": "a"}, ValueError),
        ({"category": "a", "exit_code": "1"}, TypeError),
        ({"category": "a", "exit_code": True}, TypeError),
        ({"category": "a", "exit_code": 1.0}, TypeError),
        ({"category": "a", "exit_code": 1, "signature": 5}, TypeError),
        (SimpleNamespace(exit_code=0), ValueError),
    ],
)
def test_malformed_events_raise(event, error):
    with pytest.raises(error, match="event 0"):
        build_exit_code_matrix([event])


@pytest.mark.parametrize("top_n, error", [(-1, ValueError), (1.5, TypeError), (True, TypeError)])
def test_invalid_top_n_raises(top_n, error):
    with pytest.raises(error, match="top_n"):
        build_exit_code_matrix([], top_n=top_n)


def test_render_markdown_full_output():
    events = [
        {"category": "py|thon", "exit_code": 0},
        {"category": "py|thon", "exit_code": 86, "signature": "assert a | b"},
        {"category": "rust", "exit_code": 124},
    ]
    assert render_matrix_markdown(build_exit_code_matrix(events)) == (
        "# Verifier exit-code matrix\n"
        "\n"
        "- Events: 3 (1 passed, 2 failed)\n"
        "- Pass rate: 33.33%\n"
        "\n"
        "## Exit codes by category\n"
        "\n"
        "| Category | 0 pass | 1 test fail | 86 assertion fail | 98 runtime unavailable"
        " | 124 timeout | 125 output cap | Total | Pass rate |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| py\\|thon | 1 | 0 | 1 | 0 | 0 | 0 | 2 | 50.00% |\n"
        "| rust | 0 | 0 | 0 | 0 | 1 | 0 | 1 | 0.00% |\n"
        "| **Total** | 1 | 0 | 1 | 0 | 1 | 0 | 3 | 33.33% |\n"
        "\n"
        "## Top failure signatures\n"
        "\n"
        "| Rank | Exit code | Signature | Count | Categories |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 1 | 86 assertion fail | assert a \\| b | 1 | py\\|thon |\n"
        "| 2 | 124 timeout | timeout | 1 | rust |\n"
    )


def test_render_markdown_empty_and_unknown_code():
    empty = render_matrix_markdown(build_exit_code_matrix([]))
    assert "- Events: 0 (0 passed, 0 failed)" in empty
    assert "- Pass rate: n/a" in empty
    assert empty.count("_None._") == 2

    text = render_matrix_markdown(build_exit_code_matrix([{"category": "a", "exit_code": 2}]))
    assert "| 2 unknown |" in text
    assert "| 1 | 2 unknown | unknown | 1 | a |" in text


def test_render_is_deterministic():
    events = _events()
    first = render_matrix_markdown(build_exit_code_matrix(events))
    assert first == render_matrix_markdown(build_exit_code_matrix(list(reversed(events))))
