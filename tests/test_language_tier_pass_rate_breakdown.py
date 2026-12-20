import dataclasses

import pytest

from subnet_replay.language_tier_pass_rate_breakdown import (
    PassRateCell,
    breakdownLanguageTierPassRate,
)


def _row(language, tier, passed):
    return {"language": language, "tier": tier, "passed": passed}


ROWS = [
    _row("python", "hard", False),
    _row("go", "easy", True),
    _row("python", "easy", True),
    _row("python", "hard", True),
    _row("go", "easy", False),
    _row("python", "easy", True),
    _row("python", "hard", False),
]


def test_cells_have_counts_and_pass_rates_sorted_by_language_then_tier():
    cells = breakdownLanguageTierPassRate(ROWS)["cells"]
    assert cells == [
        PassRateCell("go", "easy", total=2, passed=1),
        PassRateCell("python", "easy", total=2, passed=2),
        PassRateCell("python", "hard", total=3, passed=1),
    ]
    assert [cell.failed for cell in cells] == [1, 0, 2]
    assert [cell.pass_rate for cell in cells] == [0.5, 1.0, pytest.approx(1 / 3)]


def test_summary_table_lists_cells_in_order_with_overall_line():
    table = breakdownLanguageTierPassRate(ROWS)["table"]
    assert table == (
        "| language | tier | total | passed | failed | pass rate |\n"
        "|---|---|---|---|---|---|\n"
        "| go | easy | 2 | 1 | 1 | 50.00% |\n"
        "| python | easy | 2 | 2 | 0 | 100.00% |\n"
        "| python | hard | 3 | 1 | 2 | 33.33% |\n"
        "| **overall** |  | 7 | 4 | 3 | 57.14% |\n"
    )


def test_output_is_independent_of_row_order():
    forward = breakdownLanguageTierPassRate(ROWS)
    backward = breakdownLanguageTierPassRate(list(reversed(ROWS)))
    assert forward == backward


def test_accepts_generator_and_strips_label_whitespace():
    rows = (row for row in [_row(" rust ", "medium ", True), _row("rust", " medium", False)])
    assert breakdownLanguageTierPassRate(rows)["cells"] == [PassRateCell("rust", "medium", total=2, passed=1)]


def test_labels_are_case_sensitive():
    cells = breakdownLanguageTierPassRate([_row("Go", "easy", True), _row("go", "easy", False)])["cells"]
    assert [(cell.language, cell.pass_rate) for cell in cells] == [("Go", 1.0), ("go", 0.0)]


def test_empty_input_yields_no_cells_and_na_overall():
    result = breakdownLanguageTierPassRate([])
    assert result["cells"] == []
    assert result["table"].splitlines()[-1] == "| **overall** |  | 0 | 0 | 0 | n/a |"


def test_table_escapes_pipes_in_labels():
    table = breakdownLanguageTierPassRate([_row("c|c++", "easy", True)])["table"]
    assert "| c\\|c++ | easy | 1 | 1 | 0 | 100.00% |" in table


def test_cell_is_frozen():
    cell = PassRateCell("go", "easy", total=1, passed=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cell.total = 2


@pytest.mark.parametrize("rows", [None, "rows", b"rows", {"language": "go"}])
def test_rejects_non_iterable_of_mappings(rows):
    with pytest.raises(TypeError):
        breakdownLanguageTierPassRate(rows)


def test_rejects_non_mapping_row():
    with pytest.raises(TypeError, match="row 1"):
        breakdownLanguageTierPassRate([_row("go", "easy", True), ("go", "easy", True)])


@pytest.mark.parametrize(
    "row, message",
    [
        ({"tier": "easy", "passed": True}, "language"),
        (_row("", "easy", True), "language"),
        (_row("   ", "easy", True), "language"),
        (_row(3, "easy", True), "language"),
        ({"language": "go", "passed": True}, "tier"),
        (_row("go", 1, True), "tier"),
        ({"language": "go", "tier": "easy"}, "passed"),
        (_row("go", "easy", 1), "passed"),
        (_row("go", "easy", "true"), "passed"),
    ],
)
def test_rejects_malformed_rows(row, message):
    with pytest.raises(ValueError, match=message):
        breakdownLanguageTierPassRate([row])
