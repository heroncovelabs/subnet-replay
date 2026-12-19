import math

import pytest

from subnet_replay.markdown_scorecard_exporter import (
    COLUMNS,
    ScorecardRow,
    export_markdown_scorecard,
    sanitize_cell,
)

HEADER = "| Wave | Accepted | Spend | p95 wall time (s) | Pass rate |"
DIVIDER = "| --- | ---: | ---: | ---: | ---: |"


def _rows():
    return [
        ScorecardRow("wave-1", 10, 12.5, 3.25, 0.9),
        ScorecardRow("wave-2", 4, 7.3, 8.0, 0.5),
    ]


def test_happy_path_renders_full_scorecard():
    out = export_markdown_scorecard(_rows(), title="Nightly scorecard")
    assert out == (
        "# Nightly scorecard\n"
        "\n"
        f"{HEADER}\n"
        f"{DIVIDER}\n"
        "| wave-1 | 10 | 12.50 | 3.25 | 90.0% |\n"
        "| wave-2 | 4 | 7.30 | 8.00 | 50.0% |\n"
        "| **Total** | **14** | **19.80** | **8.00** | **70.0%** |\n"
    )


def test_column_order_is_fixed():
    assert COLUMNS == ("Wave", "Accepted", "Spend", "p95 wall time (s)", "Pass rate")
    out = export_markdown_scorecard(_rows(), title="t")
    assert out.splitlines()[2] == HEADER


def test_output_is_deterministic():
    first = export_markdown_scorecard(_rows(), title="t")
    second = export_markdown_scorecard(_rows(), title="t")
    assert first == second


def test_input_order_is_preserved():
    out = export_markdown_scorecard(list(reversed(_rows())), title="t")
    body = out.splitlines()[4:6]
    assert body[0].startswith("| wave-2 ") and body[1].startswith("| wave-1 ")


def test_accepts_mappings_and_generators():
    mappings = (
        {"wave_id": "w", "accepted": 1, "spend": 2, "p95_wall_time_s": 3, "pass_rate": 1}
        for _ in range(1)
    )
    out = export_markdown_scorecard(mappings, title="t")
    assert "| w | 1 | 2.00 | 3.00 | 100.0% |" in out
    assert "| **Total** | **1** | **2.00** | **3.00** | **100.0%** |" in out


def test_empty_rows_render_totals_with_na():
    out = export_markdown_scorecard([], title="Empty")
    assert out == (
        "# Empty\n"
        "\n"
        f"{HEADER}\n"
        f"{DIVIDER}\n"
        "| **Total** | **0** | **0.00** | **n/a** | **n/a** |\n"
    )


def test_spend_total_uses_exact_summation():
    rows = [ScorecardRow(f"w{i}", 0, 0.1, 0, 0) for i in range(10)]
    out = export_markdown_scorecard(rows, title="t")
    assert "| **Total** | **0** | **1.00** | **0.00** | **0.0%** |" in out


def test_negative_zero_is_normalized():
    row = ScorecardRow("w", 0, -0.0, -0.0, -0.0)
    assert math.copysign(1, row.spend) == 1
    out = export_markdown_scorecard([row], title="t")
    assert "-0" not in out


def test_wave_id_and_title_are_sanitized():
    row = ScorecardRow("a|b\n<script>\\x", 1, 1, 1, 1)
    out = export_markdown_scorecard([row], title="  Wave |\r\n report  ")
    lines = out.splitlines()
    assert lines[0] == "# Wave \\| report"
    assert lines[4] == "| a\\|b &lt;script&gt;\\\\x | 1 | 1.00 | 1.00 | 100.0% |"
    assert len(lines) == 6


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("plain", "plain"),
        ("  padded\t", "padded"),
        ("multi\n\nline", "multi line"),
        ("a|b", "a\\|b"),
        ("back\\slash", "back\\\\slash"),
        ("<b>", "&lt;b&gt;"),
    ],
)
def test_sanitize_cell(raw, expected):
    assert sanitize_cell(raw) == expected


def test_scorecard_row_normalizes_numbers_to_float():
    row = ScorecardRow("w", 3, 2, 1, 1)
    assert isinstance(row.spend, float)
    assert isinstance(row.p95_wall_time_s, float)
    assert isinstance(row.pass_rate, float)
    assert row.accepted == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"wave_id": ""},
        {"wave_id": " \n "},
        {"wave_id": 7},
        {"accepted": -1},
        {"accepted": 1.0},
        {"accepted": True},
        {"spend": -0.01},
        {"spend": float("nan")},
        {"spend": "1"},
        {"p95_wall_time_s": -1},
        {"p95_wall_time_s": float("inf")},
        {"pass_rate": 1.01},
        {"pass_rate": -0.1},
        {"pass_rate": False},
    ],
)
def test_scorecard_row_rejects_invalid_values(kwargs):
    fields = {"wave_id": "w", "accepted": 1, "spend": 1.0, "p95_wall_time_s": 1.0, "pass_rate": 0.5}
    fields.update(kwargs)
    with pytest.raises(ValueError):
        ScorecardRow(**fields)


def test_scorecard_row_is_frozen():
    row = ScorecardRow("w", 1, 1, 1, 1)
    with pytest.raises(AttributeError):
        row.accepted = 2


@pytest.mark.parametrize("title", ["", "   ", "\n", None])
def test_rejects_empty_title(title):
    with pytest.raises(ValueError):
        export_markdown_scorecard(_rows(), title=title)


def test_title_is_keyword_only():
    with pytest.raises(TypeError):
        export_markdown_scorecard(_rows(), "t")


def test_rejects_duplicate_wave_ids():
    rows = [ScorecardRow("w", 1, 1, 1, 1), ScorecardRow("w", 2, 2, 2, 0)]
    with pytest.raises(ValueError, match="duplicate"):
        export_markdown_scorecard(rows, title="t")


def test_rejects_mapping_with_missing_fields():
    with pytest.raises(ValueError, match="row 0: missing field"):
        export_markdown_scorecard([{"wave_id": "w"}], title="t")


def test_rejects_unsupported_row_type():
    with pytest.raises(TypeError, match="row 0"):
        export_markdown_scorecard([("w", 1, 1, 1, 1)], title="t")
