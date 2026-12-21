from types import SimpleNamespace

import pytest

from subnet_replay.c1_rejection_pattern_miner import (
    BOUNDS,
    CATEGORIES,
    CLARITY_HINTS,
    EDGE_CASE,
    OTHER,
    PRIVATE_REPO,
    PUBLIC_REPO,
    SIGNATURE,
    TYPING,
    ZERO_VALUE,
    PatternGroup,
    RejectionPatternReport,
    categorize_finding,
    mine_rejection_patterns,
    render_markdown,
)

FINDINGS = [
    {"text": "Returns 0 instead of raising on an empty list", "source": PUBLIC_REPO},
    {"text": "Division by zero when total is 0.0", "source": PRIVATE_REPO},
    {"text": "Accepts bool where an int is required (isinstance check missing)"},
    {"text": "Negative window size is not rejected", "source": PRIVATE_REPO},
    {"text": "Off-by-one at the upper limit"},
    {"text": "Duplicate keys collapse silently", "source": PUBLIC_REPO},
    {"text": "Docstring is unclear", "source": PRIVATE_REPO},
    {"text": "  Returns 0 instead of raising   on an EMPTY list "},
]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("TypeError not raised for a non-string id", TYPING),
        ("bool accepted as a number", TYPING),
        ("returns 0 for zero weight", ZERO_VALUE),
        ("None input crashes", ZERO_VALUE),
        ("value out of range accepted", BOUNDS),
        ("negative price allowed", BOUNDS),
        ("off-by-one in the window", BOUNDS),
        ("NaN propagates into the score", EDGE_CASE),
        ("unhandled corner case with ties", EDGE_CASE),
        ("README wording is vague", OTHER),
    ],
)
def test_categorize_finding_keywords(text, expected):
    assert categorize_finding(text) == expected


def test_categorize_finding_matches_whole_words_only():
    assert categorize_finding("information is incomplete") == OTHER
    assert categorize_finding("the prototype ships") == OTHER
    assert categorize_finding("version 1.0 is pinned") == OTHER
    assert categorize_finding("arrange the output") == OTHER


def test_categorize_finding_priority_follows_category_order():
    assert categorize_finding("empty string passed where an int type is expected") == TYPING
    assert categorize_finding("zero is outside the valid range") == ZERO_VALUE
    assert categorize_finding("negative duplicate entries") == BOUNDS


@pytest.mark.parametrize("bad", [None, 3, b"zero", ["zero"]])
def test_categorize_finding_rejects_non_strings(bad):
    with pytest.raises(TypeError):
        categorize_finding(bad)


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_categorize_finding_rejects_blank(bad):
    with pytest.raises(ValueError):
        categorize_finding(bad)


def test_mine_groups_counts_and_ordering():
    report = mine_rejection_patterns(FINDINGS)
    assert report.total == 8
    assert [(g.category, g.count) for g in report.groups] == [
        (ZERO_VALUE, 3),
        (BOUNDS, 2),
        (TYPING, 1),
        (EDGE_CASE, 1),
        (OTHER, 1),
    ]
    assert [g.share for g in report.groups] == [37.5, 25.0, 12.5, 12.5, 12.5]


def test_mine_sources_and_examples_are_deduplicated():
    zero = mine_rejection_patterns(FINDINGS).groups[0]
    assert zero.sources == (PUBLIC_REPO, PRIVATE_REPO)
    assert zero.examples == (
        "returns 0 instead of raising on an empty list",
        "division by zero when total is 0.0",
    )
    bounds = mine_rejection_patterns(FINDINGS).groups[1]
    assert bounds.sources == (PUBLIC_REPO, PRIVATE_REPO)


def test_mine_max_examples_limits_examples():
    report = mine_rejection_patterns(FINDINGS, max_examples=1)
    assert all(len(group.examples) <= 1 for group in report.groups)
    report = mine_rejection_patterns(FINDINGS, max_examples=0)
    assert all(group.examples == () for group in report.groups)


def test_mine_accepts_objects_and_generators():
    items = (SimpleNamespace(text=f["text"], source=f.get("source")) for f in FINDINGS)
    assert mine_rejection_patterns(items) == mine_rejection_patterns(FINDINGS)


def test_mine_empty_input():
    report = mine_rejection_patterns([])
    assert report == RejectionPatternReport(total=0, groups=())
    assert report.to_dict() == {"total": 0, "groups": []}


def test_mine_is_deterministic_and_does_not_mutate():
    snapshot = [dict(f) for f in FINDINGS]
    first = mine_rejection_patterns(FINDINGS)
    second = mine_rejection_patterns(list(reversed(FINDINGS)))
    assert FINDINGS == snapshot
    assert [(g.category, g.count, g.share) for g in first.groups] == [
        (g.category, g.count, g.share) for g in second.groups
    ]
    assert mine_rejection_patterns(FINDINGS) == first


@pytest.mark.parametrize("bad", [None, "zero", b"zero", {"text": "zero"}, 7])
def test_mine_rejects_non_iterable_findings(bad):
    with pytest.raises(TypeError):
        mine_rejection_patterns(bad)


@pytest.mark.parametrize(
    ("finding", "error"),
    [
        ({}, ValueError),
        ({"text": "  "}, ValueError),
        ({"text": 5}, TypeError),
        ({"text": "zero", "source": "elsewhere"}, ValueError),
        ({"text": "zero", "source": 1}, ValueError),
        (SimpleNamespace(), ValueError),
    ],
)
def test_mine_rejects_invalid_findings(finding, error):
    with pytest.raises(error, match="finding 1"):
        mine_rejection_patterns([{"text": "ok"}, finding])


@pytest.mark.parametrize(("bad", "error"), [(-1, ValueError), (True, TypeError), (1.5, TypeError)])
def test_mine_rejects_bad_max_examples(bad, error):
    with pytest.raises(error):
        mine_rejection_patterns(FINDINGS, max_examples=bad)


def test_group_to_dict_includes_hint():
    group = mine_rejection_patterns(FINDINGS).groups[0]
    assert group.to_dict() == {
        "category": ZERO_VALUE,
        "count": 3,
        "share": 37.5,
        "sources": [PUBLIC_REPO, PRIVATE_REPO],
        "examples": list(group.examples),
        "hint": CLARITY_HINTS[ZERO_VALUE],
    }
    assert set(CLARITY_HINTS) == set(CATEGORIES)


def test_render_markdown_table_and_signature():
    text = render_markdown(mine_rejection_patterns(FINDINGS))
    lines = text.splitlines()
    assert lines[0] == "## Graded C1 rejection patterns"
    assert "8 Graded findings." in lines
    assert f"| zero_value | 3 | 37.5% | public repo, private repo | {CLARITY_HINTS[ZERO_VALUE]} |" in lines
    assert lines[-1] == f"-- {SIGNATURE}"
    assert SIGNATURE == "The Ormas team"
    assert text.endswith("\n")


def test_render_markdown_empty_and_escaped_title():
    text = render_markdown(mine_rejection_patterns([]), title="a|b")
    assert text == "## a\\|b\n\n_No Graded findings._\n\n-- The Ormas team\n"


def test_render_markdown_rejects_bad_input():
    with pytest.raises(TypeError):
        render_markdown({"total": 0, "groups": []})
    with pytest.raises(TypeError):
        render_markdown(mine_rejection_patterns([]), title=None)


def test_pattern_group_hint_property():
    group = PatternGroup(OTHER, 1, 100.0, (PUBLIC_REPO,), ("x",))
    assert group.hint == CLARITY_HINTS[OTHER]
