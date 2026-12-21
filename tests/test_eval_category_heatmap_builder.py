import pytest

from subnet_replay.eval_category_heatmap_builder import (
    HeatmapCell,
    buildEvalCategoryHeatmap,
)


def row(lang, size, cat, passed):
    return {"language": lang, "size_class": size, "category": cat, "passed": passed}


ROWS = [
    row("python", "small", "unit", True),
    row("python", "small", "unit", False),
    row("go", "large", "build", True),
    row("python", "small", "build", True),
]


def test_grouping_and_sorting():
    cells = buildEvalCategoryHeatmap(ROWS)["cells"]
    assert [(c.language, c.size_class, c.category) for c in cells] == [
        ("go", "large", "build"),
        ("python", "small", "build"),
        ("python", "small", "unit"),
    ]
    unit = cells[2]
    assert (unit.total, unit.passed, unit.failed, unit.pass_rate) == (2, 1, 1, 0.5)


def test_order_independent():
    assert buildEvalCategoryHeatmap(ROWS) == buildEvalCategoryHeatmap(ROWS[::-1])


def test_whitespace_stripped():
    cells = buildEvalCategoryHeatmap([row(" go ", "large ", " build", True)])["cells"]
    assert cells == [HeatmapCell("go", "large", "build", 1, 1)]


def test_table():
    table = buildEvalCategoryHeatmap(ROWS)["table"]
    lines = table.splitlines()
    assert lines[0].startswith("| language | size class | category")
    assert lines[-1] == "| **overall** |  |  | 4 | 3 | 1 | 75.00% |"
    assert table.endswith("\n")


def test_table_escapes_pipe():
    table = buildEvalCategoryHeatmap([row("a|b", "s", "c", True)])["table"]
    assert "a\\|b" in table


def test_empty():
    out = buildEvalCategoryHeatmap([])
    assert out["cells"] == []
    assert out["table"].splitlines()[-1].endswith("| 0 | 0 | 0 | n/a |")


def test_generator_input():
    assert len(buildEvalCategoryHeatmap(r for r in ROWS)["cells"]) == 3


@pytest.mark.parametrize("bad", [None, "abc", b"x", {"a": 1}, 5])
def test_bad_container(bad):
    with pytest.raises(TypeError):
        buildEvalCategoryHeatmap(bad)


def test_non_mapping_row():
    with pytest.raises(TypeError):
        buildEvalCategoryHeatmap([["x"]])


@pytest.mark.parametrize("key", ["language", "size_class", "category"])
@pytest.mark.parametrize("value", ["", "  ", None, 3])
def test_bad_label(key, value):
    r = row("go", "s", "c", True)
    r[key] = value
    with pytest.raises(ValueError, match=key):
        buildEvalCategoryHeatmap([r])


@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_bad_passed(value):
    with pytest.raises(ValueError, match="passed"):
        buildEvalCategoryHeatmap([row("go", "s", "c", value)])


def test_missing_key():
    with pytest.raises(ValueError):
        buildEvalCategoryHeatmap([{"language": "go", "passed": True}])
