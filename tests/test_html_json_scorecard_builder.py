import dataclasses
import inspect
import json
import math
import re
from dataclasses import FrozenInstanceError, dataclass
from types import SimpleNamespace

import pytest

from subnet_replay import html_json_scorecard_builder as module
from subnet_replay.html_json_scorecard_builder import (
    COLUMNS,
    DEFAULT_TITLE,
    SCHEMA_VERSION,
    ScorecardArtifacts,
    ScorecardModel,
    WaveScorecardRow,
    buildHtmlJsonScorecard,
    build_scorecard_model,
    render_scorecard_html,
)


def rows():
    return [
        WaveScorecardRow("wave-1", 10, 12.5, 3.25, 0.9),
        WaveScorecardRow("wave-2", 4, 7.3, 8.0, 0.5),
    ]


def row_dict(wave_id="wave-1", accepted=10, spend=12.5, p95_wall_time_s=3.25, pass_rate=0.9):
    return {
        "wave_id": wave_id,
        "accepted": accepted,
        "spend": spend,
        "p95_wall_time_s": p95_wall_time_s,
        "pass_rate": pass_rate,
    }


@dataclass
class WaveRecord:
    wave_id: str
    accepted: object
    spend: object
    p95_wall_time_s: object
    pass_rate: object


def kpis(page):
    return dict(re.findall(r'<span class="label">([^<]+)</span><span class="value">([^<]+)</span>', page))


def tbody_rows(page):
    body = re.search(r"<tbody>\n(.*?)\n</tbody>", page, re.IGNORECASE | re.DOTALL)
    assert body is not None
    return re.findall(r"<tr>(.*?)</tr>", body.group(1))


def tfoot_cells(page):
    foot = re.search(r"<tfoot><tr>(.*?)</tr></tfoot>", page, re.DOTALL)
    assert foot is not None
    return re.findall(r"<t[hd][^>]*>([^<]*)</t[hd]>", foot.group(1))


def parse(result):
    return json.loads(result.json)


# -- module surface ---------------------------------------------------------


def test_exports_are_exact():
    assert module.__all__ == [
        "COLUMNS",
        "DEFAULT_TITLE",
        "SCHEMA_VERSION",
        "ScorecardArtifacts",
        "ScorecardModel",
        "WaveScorecardRow",
        "buildHtmlJsonScorecard",
        "build_scorecard_model",
        "render_scorecard_html",
    ]
    for name in module.__all__:
        assert hasattr(module, name)


def test_constants_are_stable():
    assert COLUMNS == ("wave_id", "accepted", "spend", "p95_wall_time_s", "pass_rate")
    assert SCHEMA_VERSION == "html_json_scorecard_builder.v1"
    assert isinstance(DEFAULT_TITLE, str) and DEFAULT_TITLE


def test_module_uses_only_standard_library():
    source = inspect.getsource(module)
    imports = {
        line.strip()
        for line in source.splitlines()
        if line.startswith(("import ", "from ")) and "__future__" not in line
    }
    assert imports == {
        "import html",
        "import json",
        "import math",
        "from collections.abc import Iterable, Iterator, Mapping",
        "from dataclasses import dataclass",
        "from typing import Any",
    }


def test_scorecard_model_is_a_dataclass():
    assert dataclasses.is_dataclass(ScorecardModel)
    assert [field.name for field in dataclasses.fields(ScorecardModel)] == ["title", "rows"]


def test_build_signature_is_rows_then_title():
    params = list(inspect.signature(buildHtmlJsonScorecard).parameters.values())
    assert [param.name for param in params] == ["rows", "title"]
    assert params[1].default == DEFAULT_TITLE


# -- happy path: JSON -------------------------------------------------------


def test_happy_path_json_document():
    result = buildHtmlJsonScorecard(rows(), "Nightly scorecard")
    assert parse(result) == {
        "schema_version": SCHEMA_VERSION,
        "title": "Nightly scorecard",
        "columns": list(COLUMNS),
        "wave_count": 2,
        "accepted_total": 14,
        "spend_total": 19.8,
        "worst_p95_wall_time_s": 8.0,
        "mean_pass_rate": 0.7,
        "rows": [
            {"wave_id": "wave-1", "accepted": 10, "spend": 12.5, "p95_wall_time_s": 3.25, "pass_rate": 0.9},
            {"wave_id": "wave-2", "accepted": 4, "spend": 7.3, "p95_wall_time_s": 8.0, "pass_rate": 0.5},
        ],
    }


def test_json_text_is_canonical_sorted_and_newline_terminated():
    result = buildHtmlJsonScorecard(rows(), "Nightly scorecard")
    expected = json.dumps(json.loads(result.json), sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    assert result.json == expected
    assert result.json.endswith("}\n")
    # Top-level keys appear in sorted order in the raw text.
    keys = re.findall(r'^  "([a-z0-9_]+)":', result.json, flags=re.MULTILINE)
    assert keys == sorted(keys)


def test_row_keys_are_sorted_in_json_text():
    result = buildHtmlJsonScorecard(rows(), "t")
    row_keys = re.findall(r'^      "([a-z0-9_]+)":', result.json, flags=re.MULTILINE)
    assert row_keys[:5] == ["accepted", "p95_wall_time_s", "pass_rate", "spend", "wave_id"]
    assert row_keys[:5] == sorted(row_keys[:5])


def test_key_ordering_does_not_depend_on_mapping_insertion_order():
    forward = [dict(row_dict("wave-1")), dict(row_dict("wave-2", 4, 7.3, 8.0, 0.5))]
    backward = [dict(reversed(list(item.items()))) for item in forward]
    assert buildHtmlJsonScorecard(forward, "t").json == buildHtmlJsonScorecard(backward, "t").json
    assert buildHtmlJsonScorecard(forward, "t").html == buildHtmlJsonScorecard(backward, "t").html


def test_fresh_dict_each_to_dict_call():
    model = build_scorecard_model(rows(), "t")
    first = model.to_dict()
    first["rows"].clear()
    first["title"] = "mutated"
    second = model.to_dict()
    assert second["title"] == "t"
    assert len(second["rows"]) == 2


# -- happy path: HTML -------------------------------------------------------


def test_happy_path_html_document():
    page = buildHtmlJsonScorecard(rows(), "Nightly scorecard").html
    assert page.startswith('<!DOCTYPE html>\n<html lang="en">\n')
    assert page.endswith("</body>\n</html>\n")
    assert "<title>Nightly scorecard</title>" in page
    assert "<h1>Nightly scorecard</h1>" in page
    assert "<thead><tr><th>Wave</th><th class=\"num\">Accepted</th><th class=\"num\">Spend</th>" in page
    assert "<th class=\"num\">p95 wall time (s)</th><th class=\"num\">Pass rate</th></tr></thead>" in page


def test_happy_path_kpi_cards():
    page = buildHtmlJsonScorecard(rows(), "Nightly scorecard").html
    assert kpis(page) == {
        "Waves": "2",
        "Accepted": "14",
        "Total spend": "$19.80",
        "Worst p95 wall time": "8.00 s",
        "Mean pass rate": "70.0%",
    }


def test_happy_path_table_rows():
    page = buildHtmlJsonScorecard(rows(), "Nightly scorecard").html
    assert tbody_rows(page) == [
        '<td>wave-1</td><td class="num">10</td><td class="num">12.50</td>'
        '<td class="num">3.25</td><td class="num">90.0%</td>',
        '<td>wave-2</td><td class="num">4</td><td class="num">7.30</td>'
        '<td class="num">8.00</td><td class="num">50.0%</td>',
    ]
    assert tfoot_cells(page) == ["Total", "14", "19.80", "8.00", "70.0%"]


def test_html_is_self_contained():
    page = buildHtmlJsonScorecard(rows(), "Nightly scorecard").html
    lowered = page.lower()
    assert "<script" not in lowered
    assert "<link" not in lowered
    assert "src=" not in lowered
    assert "@import" not in lowered
    assert "url(" not in lowered
    assert page.count("<style>") == 1
    assert page.count("</style>") == 1
    assert "default-src 'none'" in page


# -- determinism and counts -------------------------------------------------


def test_output_is_byte_identical_across_calls():
    first = buildHtmlJsonScorecard(rows(), "Nightly scorecard")
    second = buildHtmlJsonScorecard(rows(), "Nightly scorecard")
    assert first.html == second.html
    assert first.json == second.json


def test_counts_agree_between_json_and_html():
    result = buildHtmlJsonScorecard(rows(), "Nightly scorecard")
    doc = parse(result)
    page = result.html
    cards = kpis(page)
    body = tbody_rows(page)
    assert int(cards["Waves"]) == doc["wave_count"] == len(doc["rows"]) == len(body)
    assert int(cards["Accepted"]) == doc["accepted_total"] == sum(row["accepted"] for row in doc["rows"])
    assert tfoot_cells(page)[1] == str(doc["accepted_total"])
    row_cells = re.findall(r'<td[^>]*>(\d+)</td>', "\n".join(body))
    assert len(row_cells) == len(doc["rows"])
    assert [int(value) for value in row_cells] == [row["accepted"] for row in doc["rows"]]


def test_counts_agree_with_empty_rows():
    result = buildHtmlJsonScorecard([], "Empty")
    doc = parse(result)
    cards = kpis(result.html)
    assert doc["wave_count"] == 0
    assert doc["rows"] == []
    assert doc["accepted_total"] == 0
    assert cards["Waves"] == "0"
    assert cards["Accepted"] == "0"
    assert int(cards["Waves"]) == doc["wave_count"]
    assert "No waves recorded." in result.html
    assert "<table" not in result.html


# -- model -----------------------------------------------------------------


def test_build_scorecard_model_totals():
    model = build_scorecard_model(rows(), "t")
    assert model.title == "t"
    assert model.wave_count == 2
    assert model.accepted_total == 14
    assert model.spend_total == 19.8
    assert model.worst_p95_wall_time_s == 8.0
    assert model.mean_pass_rate == 0.7
    assert all(isinstance(row, WaveScorecardRow) for row in model.rows)


def test_model_totals_use_exact_summation():
    model = build_scorecard_model([WaveScorecardRow(f"w{i}", 0, 0.1, 0, 0) for i in range(10)], "t")
    assert model.spend_total == 1.0
    assert "$1.00" in model.render_html()


def test_model_worst_p95_is_maximum_and_mean_is_unweighted():
    model = build_scorecard_model(
        [
            row_dict("a", accepted=100, spend=0, p95_wall_time_s=1.0, pass_rate=1.0),
            row_dict("b", accepted=1, spend=0, p95_wall_time_s=9.0, pass_rate=0.0),
        ],
        "t",
    )
    assert model.worst_p95_wall_time_s == 9.0
    assert model.mean_pass_rate == 0.5


def test_empty_model_totals_are_none_or_zero():
    model = build_scorecard_model([], "t")
    assert model.rows == ()
    assert model.wave_count == 0
    assert model.accepted_total == 0
    assert model.spend_total == 0.0
    assert model.worst_p95_wall_time_s is None
    assert model.mean_pass_rate is None


def test_build_scorecard_model_equals_direct_construction():
    direct = ScorecardModel("t", list(rows()))
    built = build_scorecard_model(rows(), "t")
    assert direct == built
    assert isinstance(direct.rows, tuple)


def test_model_and_row_are_frozen():
    model = build_scorecard_model(rows(), "t")
    with pytest.raises(FrozenInstanceError):
        model.title = "other"
    with pytest.raises(FrozenInstanceError):
        model.rows[0].accepted = 0


def test_properties_track_rows_not_stale():
    model = build_scorecard_model([row_dict("a", accepted=3, spend=1.5, p95_wall_time_s=2.0, pass_rate=0.5)], "t")
    assert (model.wave_count, model.accepted_total) == (1, 3)
    assert model.spend_total == 1.5
    assert model.worst_p95_wall_time_s == 2.0
    assert model.mean_pass_rate == 0.5


def test_row_to_dict_round_trips():
    row = WaveScorecardRow("w", 3, 2, 1, 1)
    assert row.to_dict() == {"wave_id": "w", "accepted": 3, "spend": 2.0, "p95_wall_time_s": 1.0, "pass_rate": 1.0}


# -- input shapes ----------------------------------------------------------


def test_accepts_mappings_generators_dataclasses_and_objects():
    items = (
        row_dict("plain"),
        WaveRecord("dataclass", 4, 7.3, 8.0, 0.5),
        SimpleNamespace(wave_id="ns", accepted=1, spend=0.5, p95_wall_time_s=2.0, pass_rate=0.25),
    )
    result = buildHtmlJsonScorecard(items, "Mixed")
    doc = parse(result)
    assert [row["wave_id"] for row in doc["rows"]] == ["plain", "dataclass", "ns"]
    assert doc["accepted_total"] == 15


def test_accepts_alias_fields():
    rows_with_aliases = [{"wave_id": "w", "accepted_count": 5, "spend": 1.5, "p95_latency_ms": 120.0, "pass_rate": 0.5}]
    doc = parse(buildHtmlJsonScorecard(rows_with_aliases, "Aliases"))
    assert doc["rows"] == [
        {"wave_id": "w", "accepted": 5, "spend": 1.5, "p95_wall_time_s": 120.0, "pass_rate": 0.5}
    ]


def test_accepts_sibling_markdown_scorecard_row_instances():
    from subnet_replay.markdown_scorecard_exporter import ScorecardRow

    result = buildHtmlJsonScorecard([ScorecardRow("wave-1", 10, 12.5, 3.25, 0.9)], "Sibling")
    doc = parse(result)
    assert doc["rows"][0]["wave_id"] == "wave-1"
    assert doc["accepted_total"] == 10


def test_accepts_sibling_multi_wave_benchmark_wave_instances():
    from subnet_replay.multi_wave_benchmark_exporter import BenchmarkWave

    result = buildHtmlJsonScorecard([BenchmarkWave("w1", "cohort-a", 10, 1.5, 120.0, 0.5)], "Benchmark")
    doc = parse(result)
    assert doc["rows"] == [
        {"wave_id": "w1", "accepted": 10, "spend": 1.5, "p95_wall_time_s": 120.0, "pass_rate": 0.5}
    ]


def test_input_order_is_preserved():
    result = buildHtmlJsonScorecard(list(reversed(rows())), "t")
    assert [row["wave_id"] for row in parse(result)["rows"]] == ["wave-2", "wave-1"]
    assert tbody_rows(result.html)[0].startswith("<td>wave-2</td>")


def test_negative_zero_is_normalized():
    row = WaveScorecardRow("w", 0, -0.0, -0.0, -0.0)
    assert math.copysign(1, row.spend) == 1
    assert math.copysign(1, row.p95_wall_time_s) == 1
    result = buildHtmlJsonScorecard([row], "t")
    assert "-0" not in result.html
    assert "-0.0" not in result.json


def test_unicode_is_preserved_in_json_and_html():
    row = row_dict("wävé-ü", accepted=1, spend=0, p95_wall_time_s=0, pass_rate=1)
    result = buildHtmlJsonScorecard([row], "Ünicode")
    assert "Ünicode" in result.json
    assert parse(result)["title"] == "Ünicode"
    assert "wävé-ü" in result.html
    assert "Ünicode" in result.html


# -- escaping ---------------------------------------------------------------


def test_html_escapes_title_and_wave_id():
    evil = '<script>alert("x")</script>&\''
    escaped = "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;&amp;&#x27;"
    result = buildHtmlJsonScorecard(
        [row_dict(evil, accepted=0, spend=0, p95_wall_time_s=0, pass_rate=0)],
        evil,
    )
    assert "<script" not in result.html
    assert f"<title>{escaped}</title>" in result.html
    assert f"<h1>{escaped}</h1>" in result.html
    assert f"<tr><td>{escaped}</td>" in result.html


def test_json_round_trips_hostile_strings():
    evil = '<script>"x"</script>\n\\&'
    result = buildHtmlJsonScorecard([row_dict(evil, accepted=0, spend=0, p95_wall_time_s=0, pass_rate=0)], evil)
    doc = parse(result)
    assert doc["title"] == evil
    assert doc["rows"][0]["wave_id"] == evil
    assert "<script" not in result.html


# -- artifacts -------------------------------------------------------------


def test_artifacts_unpack_and_expose_attributes():
    result = buildHtmlJsonScorecard(rows(), "t")
    assert isinstance(result, ScorecardArtifacts)
    html_text, json_text = result
    assert html_text == result.html
    assert json_text == result.json
    assert result[0] == result.html
    assert result[1] == result.json
    assert result["html"] == result.html
    assert result["json"] == result.json
    assert result["model"] is result.model
    assert len(result) == 2
    with pytest.raises(KeyError):
        result["nope"]


def test_artifacts_are_rendered_from_same_model():
    result = buildHtmlJsonScorecard(rows(), "t")
    assert result.model.to_json() == result.json
    assert result.model.render_html() == result.html
    assert result.model.to_html() == result.html
    assert result.to_html() == result.html
    assert result.to_json() == result.json
    assert render_scorecard_html(result.model) == result.html


def test_artifacts_are_frozen():
    result = buildHtmlJsonScorecard(rows(), "t")
    with pytest.raises(FrozenInstanceError):
        result.html = "other"


def test_artifacts_compare_equal_to_the_plain_pair():
    result = buildHtmlJsonScorecard(rows(), "t")
    assert result == (result.html, result.json)
    assert (result.html, result.json) == result
    assert result != (result.json, result.html)
    assert result == buildHtmlJsonScorecard(rows(), "t")
    assert result != buildHtmlJsonScorecard(rows(), "other")
    assert result != "not artifacts"


def test_render_scorecard_html_rejects_non_model():
    with pytest.raises(TypeError):
        render_scorecard_html(rows())
    with pytest.raises(TypeError):
        render_scorecard_html("not a model")


def test_default_title_is_used_when_title_omitted():
    result = buildHtmlJsonScorecard(rows())
    assert parse(result)["title"] == DEFAULT_TITLE
    assert f"<h1>{DEFAULT_TITLE}</h1>" in result.html


def test_title_may_be_passed_by_keyword():
    result = buildHtmlJsonScorecard(rows(), title="Keyword")
    assert parse(result)["title"] == "Keyword"


def test_build_scorecard_model_matches_artifacts_model():
    assert build_scorecard_model(rows(), "t") == buildHtmlJsonScorecard(rows(), "t").model


# -- invalid rows ----------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"wave_id": ""},
        {"wave_id": " \n "},
        {"wave_id": 7},
        {"accepted": -1},
        {"accepted": 1.0},
        {"accepted": True},
        {"accepted": "1"},
        {"spend": -0.01},
        {"spend": float("nan")},
        {"spend": float("inf")},
        {"spend": "1"},
        {"p95_wall_time_s": -1},
        {"p95_wall_time_s": float("inf")},
        {"p95_wall_time_s": False},
        {"pass_rate": 1.01},
        {"pass_rate": -0.1},
        {"pass_rate": float("nan")},
        {"pass_rate": False},
    ],
)
def test_invalid_row_values_are_rejected(overrides):
    fields = row_dict()
    fields.update(overrides)
    with pytest.raises(ValueError):
        buildHtmlJsonScorecard([fields], "t")


@pytest.mark.parametrize(
    "fields",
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
def test_wave_scorecard_row_rejects_invalid_values(fields):
    base = {"wave_id": "w", "accepted": 1, "spend": 1.0, "p95_wall_time_s": 1.0, "pass_rate": 0.5}
    base.update(fields)
    with pytest.raises(ValueError):
        WaveScorecardRow(**base)


def test_wave_scorecard_row_normalizes_numbers_to_float():
    row = WaveScorecardRow("w", 3, 2, 1, 1)
    assert isinstance(row.spend, float)
    assert isinstance(row.p95_wall_time_s, float)
    assert isinstance(row.pass_rate, float)
    assert row.accepted == 3


@pytest.mark.parametrize("missing", ["wave_id", "accepted", "spend", "p95_wall_time_s", "pass_rate"])
def test_missing_field_is_reported(missing):
    fields = row_dict()
    del fields[missing]
    with pytest.raises(ValueError, match="row 0: missing field"):
        buildHtmlJsonScorecard([fields], "t")


def test_missing_fields_are_all_listed():
    with pytest.raises(ValueError, match="accepted, pass_rate"):
        buildHtmlJsonScorecard([{"wave_id": "w", "spend": 1, "p95_wall_time_s": 1}], "t")


def test_row_errors_carry_the_row_index():
    with pytest.raises(ValueError, match=r"^row 1: "):
        buildHtmlJsonScorecard([row_dict("a"), row_dict("b", accepted=-5)], "t")


@pytest.mark.parametrize("bad", [None, 5, 1.5, True, "text", ["w"], [1, 2, 3, 4, 5], object(), b"bytes", {1, 2}])
def test_unsupported_row_types_are_rejected(bad):
    with pytest.raises(TypeError, match="row 0"):
        buildHtmlJsonScorecard([bad], "t")


@pytest.mark.parametrize("bad_rows", [None, "abc", b"abc", {"wave_id": "w"}, 42])
def test_rows_must_be_an_iterable_of_rows(bad_rows):
    with pytest.raises(TypeError):
        buildHtmlJsonScorecard(bad_rows, "t")


@pytest.mark.parametrize("bad_title", ["", "   ", "\n", None, 3])
def test_invalid_title_is_rejected(bad_title):
    with pytest.raises(ValueError):
        buildHtmlJsonScorecard(rows(), bad_title)


def test_duplicate_wave_ids_are_rejected():
    with pytest.raises(ValueError, match="duplicate wave_id"):
        buildHtmlJsonScorecard([row_dict("w"), row_dict("w", accepted=1)], "t")


def test_duplicate_wave_ids_rejected_via_direct_model():
    with pytest.raises(ValueError, match="duplicate wave_id"):
        ScorecardModel("t", [row_dict("w"), row_dict("w", accepted=2)])


def test_direct_model_rejects_invalid_title_and_rows():
    with pytest.raises(ValueError):
        ScorecardModel("  ", [])
    with pytest.raises(TypeError):
        ScorecardModel("t", None)
    with pytest.raises(ValueError):
        ScorecardModel("t", [row_dict(accepted=-1)])


def test_generator_of_rows_can_only_be_consumed_once_for_both_outputs():
    source = (row_dict("w1"), row_dict("w2", accepted=1))
    result = buildHtmlJsonScorecard(iter(source), "t")
    assert parse(result)["wave_count"] == 2
    assert len(tbody_rows(result.html)) == 2


def test_single_wave_render():
    row = row_dict("solo", accepted=1, spend=0.5, p95_wall_time_s=0.25, pass_rate=1.0)
    result = buildHtmlJsonScorecard([row], "One")
    doc = parse(result)
    assert doc["wave_count"] == 1
    assert kpis(result.html)["Waves"] == "1"
    assert tfoot_cells(result.html) == ["Total", "1", "0.50", "0.25", "100.0%"]
    assert len(tbody_rows(result.html)) == 1


def test_json_never_contains_nan_or_infinity():
    result = buildHtmlJsonScorecard(rows(), "t")
    assert "NaN" not in result.json and "Infinity" not in result.json
    # allow_nan=False semantics: re-serialising with allow_nan=False succeeds.
    json.dumps(parse(result), allow_nan=False)
