import csv
import io
import json
import math
from dataclasses import FrozenInstanceError, dataclass

import pytest

from subnet_replay.multi_wave_benchmark_exporter import (
    BASE_COLUMNS,
    CSV_COLUMNS,
    DELTA_COLUMNS,
    SCHEMA_VERSION,
    BenchmarkWave,
    export_multi_wave_benchmarks,
    format_cell,
    neutralize_spreadsheet_cell,
    render_multi_wave_benchmarks_csv,
    render_multi_wave_benchmarks_json,
)


def parse(text):
    return list(csv.reader(io.StringIO(text)))


def sample_waves():
    return [
        BenchmarkWave("w1", "cohort-a", 10, 1.5, 120.0, 0.5),
        BenchmarkWave("w2", "cohort-a", 12, 2.0, 100.0, 0.75),
        BenchmarkWave("w3", "cohort-b", 7, 1.25, 130.5, 1.0),
    ]


def wave_dict(wave_id="w1", cohort="cohort-a", accepted_count=10, spend=1.5, p95_latency_ms=120.0, pass_rate=0.5):
    return {
        "wave_id": wave_id,
        "cohort": cohort,
        "accepted_count": accepted_count,
        "spend": spend,
        "p95_latency_ms": p95_latency_ms,
        "pass_rate": pass_rate,
    }


@dataclass
class WaveRecord:
    wave_id: str
    cohort: str
    accepted_count: object
    spend: object
    p95_latency_ms: object
    pass_rate: object


# -- constants --------------------------------------------------------------


def test_column_constants_are_stable_and_ordered():
    assert BASE_COLUMNS == ("wave_id", "cohort", "accepted_count", "spend", "p95_latency_ms", "pass_rate")
    assert DELTA_COLUMNS == ("accepted_count_delta", "spend_delta", "p95_latency_ms_delta")
    assert CSV_COLUMNS == BASE_COLUMNS + DELTA_COLUMNS
    assert SCHEMA_VERSION == "multi_wave_benchmark_exporter.v1"


# -- BenchmarkWave ----------------------------------------------------------


def test_wave_constructs_with_exact_fields():
    wave = BenchmarkWave("w1", "cohort-a", 10, 1.5, 120.0, 0.5)
    assert (wave.wave_id, wave.cohort, wave.accepted_count, wave.spend, wave.p95_latency_ms, wave.pass_rate) == (
        "w1",
        "cohort-a",
        10,
        1.5,
        120.0,
        0.5,
    )
    assert wave == BenchmarkWave("w1", "cohort-a", 10, 1.5, 120.0, 0.5)


def test_wave_is_frozen_and_hashable():
    wave = BenchmarkWave("w1", "c", 0, 0, 0, 0)
    with pytest.raises(FrozenInstanceError):
        wave.wave_id = "w2"
    assert len({wave, BenchmarkWave("w1", "c", 0, 0, 0, 0)}) == 1


def test_wave_accepts_integers_and_boundary_pass_rates():
    low = BenchmarkWave("w1", "c", 0, 0, 0, 0)
    high = BenchmarkWave("w2", "c", 5, 3, 4, 1)
    assert (low.spend, low.pass_rate) == (0, 0)
    assert (high.p95_latency_ms, high.pass_rate) == (4, 1)


def test_wave_normalises_plain_number_text_and_keeps_int_text_int():
    wave = BenchmarkWave("w1", "c", "10", "1.5", "120", "0.5")
    assert wave.accepted_count == 10 and isinstance(wave.accepted_count, int)
    assert wave.spend == 1.5 and isinstance(wave.spend, float)
    assert wave.p95_latency_ms == 120 and isinstance(wave.p95_latency_ms, int)
    assert wave.pass_rate == 0.5 and isinstance(wave.pass_rate, float)
    int_spend = BenchmarkWave("w1", "c", 0, "2", 1, 1)
    assert int_spend.spend == 2 and isinstance(int_spend.spend, int)


@pytest.mark.parametrize("field_name", ["wave_id", "cohort"])
@pytest.mark.parametrize("bad", ["", "   ", None, 7, b"w1"])
def test_wave_rejects_invalid_identifiers(field_name, bad):
    kwargs = {"wave_id": "w1", "cohort": "c"}
    kwargs[field_name] = bad
    with pytest.raises(ValueError, match=field_name):
        BenchmarkWave(**kwargs, accepted_count=0, spend=0, p95_latency_ms=0, pass_rate=0)


@pytest.mark.parametrize("bad", [-1, 1.5, True, None, "abc", "1.0", " 1", "1 ", "1_000", float("nan"), float("inf")])
def test_wave_rejects_invalid_accepted_count(bad):
    with pytest.raises(ValueError, match="accepted_count"):
        BenchmarkWave("w1", "c", bad, 0, 0, 0)


@pytest.mark.parametrize(
    "bad",
    [-0.01, True, False, None, "abc", "1_000", " 1.5", "1.5 ", "nan", "inf", float("nan"), float("inf"), float("-inf")],
)
def test_wave_rejects_invalid_numbers(bad):
    with pytest.raises(ValueError, match="spend"):
        BenchmarkWave("w1", "c", 0, bad, 0, 0)
    with pytest.raises(ValueError, match="p95_latency_ms"):
        BenchmarkWave("w1", "c", 0, 0, bad, 0)
    with pytest.raises(ValueError, match="pass_rate"):
        BenchmarkWave("w1", "c", 0, 0, 0, bad)


@pytest.mark.parametrize("bad", [-1e-9, 1.0001, 2, "abc", float("inf")])
def test_wave_rejects_pass_rate_out_of_range(bad):
    with pytest.raises(ValueError, match="pass_rate"):
        BenchmarkWave("w1", "c", 0, 0, 0, bad)


# -- render_multi_wave_benchmarks_csv --------------------------------------


def test_csv_happy_path_header_order_and_rows():
    rows = parse(render_multi_wave_benchmarks_csv(sample_waves()))
    assert rows == [
        list(CSV_COLUMNS),
        ["w1", "cohort-a", "10", "1.5", "120.0", "0.5", "", "", ""],
        ["w2", "cohort-a", "12", "2.0", "100.0", "0.75", "2", "0.5", "-20.0"],
        ["w3", "cohort-b", "7", "1.25", "130.5", "1.0", "-5", "-0.75", "30.5"],
    ]


def test_csv_empty_input_still_has_header():
    text = render_multi_wave_benchmarks_csv([])
    assert text == ",".join(CSV_COLUMNS) + "\n"
    assert parse(text) == [list(CSV_COLUMNS)]


def test_csv_first_wave_never_has_deltas():
    rows = parse(render_multi_wave_benchmarks_csv(sample_waves()))
    assert rows[1][6:] == ["", "", ""]


def test_csv_decimal_deltas_avoid_binary_float_noise():
    waves = [
        BenchmarkWave("w1", "c", 0, 0.1, 0.2, 0),
        BenchmarkWave("w2", "c", 0, 0.3, 0.4, 0),
    ]
    rows = parse(render_multi_wave_benchmarks_csv(waves))
    assert rows[2][7:9] == ["0.2", "0.2"]


def test_csv_is_byte_identical_uses_lf_and_ends_with_newline():
    first = render_multi_wave_benchmarks_csv(sample_waves())
    second = render_multi_wave_benchmarks_csv(sample_waves())
    assert first == second
    assert "\r" not in first
    assert first.endswith("\n")


def test_csv_accepts_mappings_dataclasses_and_generators():
    from_dataclass = render_multi_wave_benchmarks_csv(
        [
            WaveRecord("w1", "cohort-a", 10, 1.5, 120.0, 0.5),
            WaveRecord("w2", "cohort-a", 12, 2.0, 100.0, 0.75),
            WaveRecord("w3", "cohort-b", 7, 1.25, 130.5, 1.0),
        ]
    )
    assert from_dataclass == render_multi_wave_benchmarks_csv(sample_waves())
    from_dicts = render_multi_wave_benchmarks_csv(w for w in (wave_dict("w1", "c", 1, 1.0, 10.0, 1.0),) if True)
    assert parse(from_dicts)[1] == ["w1", "c", "1", "1.0", "10.0", "1.0", "", "", ""]


def test_csv_custom_mapping_types_are_accepted():
    from collections import OrderedDict
    from types import MappingProxyType

    wave = wave_dict()
    assert render_multi_wave_benchmarks_csv([OrderedDict(wave)]) == render_multi_wave_benchmarks_csv([wave])
    assert render_multi_wave_benchmarks_csv([MappingProxyType(wave)]) == render_multi_wave_benchmarks_csv([wave])


def test_csv_mapping_key_order_does_not_matter_and_extra_keys_ignored():
    base = wave_dict()
    reordered = {key: base[key] for key in reversed(list(base))}
    assert render_multi_wave_benchmarks_csv([base]) == render_multi_wave_benchmarks_csv([reordered])
    assert render_multi_wave_benchmarks_csv([{**base, "note": "ignored"}]) == render_multi_wave_benchmarks_csv([base])


def test_csv_accepts_mixed_input_types_in_one_sequence():
    waves = [
        sample_waves()[0],
        wave_dict("w2", "cohort-a", 12, 2.0, 100.0, 0.75),
        WaveRecord("w3", "cohort-b", 7, 1.25, 130.5, 1.0),
    ]
    assert render_multi_wave_benchmarks_csv(waves) == render_multi_wave_benchmarks_csv(sample_waves())


def test_csv_accepts_numeric_text_values():
    waves = [{"wave_id": "w1", "cohort": "c", "accepted_count": "3", "spend": "0.25", "p95_latency_ms": "9.5", "pass_rate": "1"}]
    assert parse(render_multi_wave_benchmarks_csv(waves))[1] == ["w1", "c", "3", "0.25", "9.5", "1", "", "", ""]


def test_csv_quotes_commas_quotes_and_newlines_safely():
    wave = BenchmarkWave('a,b "c"\nd', "coh,ort", 1, 2, 3, 1)
    text = render_multi_wave_benchmarks_csv([wave])
    rows = parse(text)
    assert rows[1][:2] == ['a,b "c"\nd', "coh,ort"]
    assert text.count('"') >= 8
    assert 'w1' not in text


def test_csv_preserves_unicode():
    rows = parse(render_multi_wave_benchmarks_csv([BenchmarkWave("τ-wave ✓", "cøhort", 1, 1, 1, 1)]))
    assert rows[1][:2] == ["τ-wave ✓", "cøhort"]


def test_csv_neutralizes_formula_like_identifiers_but_json_keeps_them_raw():
    waves = [
        BenchmarkWave("=HYPERLINK(1)", "@cohort", 1, 1, 1, 1),
        BenchmarkWave("+w2", "-cohort", 2, 2, 2, 1),
        BenchmarkWave("\tw3", "\rcohort", 3, 3, 3, 1),
    ]
    rows = parse(render_multi_wave_benchmarks_csv(waves))
    assert rows[1][:2] == ["'=HYPERLINK(1)", "'@cohort"]
    assert rows[2][:2] == ["'+w2", "'-cohort"]
    assert rows[3][:2] == ["'\tw3", "'\rcohort"]
    document = json.loads(render_multi_wave_benchmarks_json(waves))
    assert [w["wave_id"] for w in document["waves"]] == ["=HYPERLINK(1)", "+w2", "\tw3"]
    assert [w["cohort"] for w in document["waves"]] == ["@cohort", "-cohort", "\rcohort"]


def test_csv_neutralizes_identifiers_that_look_numeric():
    rows = parse(render_multi_wave_benchmarks_csv([BenchmarkWave("-1", "1e3", 1, 1, 1, 1)]))
    assert rows[1][:2] == ["'-1", "1e3"]


def test_csv_negative_numeric_deltas_are_escaped_while_json_keeps_numbers():
    rows = parse(render_multi_wave_benchmarks_csv(sample_waves()))
    assert rows[2][6:9] == ["2", "0.5", "-20.0"]
    assert rows[3][6:9] == ["-5", "-0.75", "30.5"]
    document = json.loads(render_multi_wave_benchmarks_json(sample_waves()))
    assert document["waves"][2]["accepted_count_delta"] == -5
    assert document["waves"][2]["spend_delta"] == -0.75
    assert document["waves"][2]["p95_latency_ms_delta"] == 30.5


def test_csv_zero_and_negative_zero_deltas():
    waves = [
        BenchmarkWave("w1", "c", 5, 1.0, 10.0, 0.5),
        BenchmarkWave("w2", "c", 5, 1.0, 10.0, 0.5),
        BenchmarkWave("w3", "c", 5, 0.0, 0.0, 0.5),
    ]
    rows = parse(render_multi_wave_benchmarks_csv(waves))
    assert rows[2][6:] == ["0", "0.0", "0.0"]
    assert rows[3][6:] == ["0", "-1.0", "-10.0"]


def test_csv_deltas_span_cohort_changes():
    waves = [
        BenchmarkWave("w1", "cohort-a", 10, 1.0, 50.0, 1.0),
        BenchmarkWave("w2", "cohort-b", 10, 1.0, 50.0, 1.0),
    ]
    rows = parse(render_multi_wave_benchmarks_csv(waves))
    assert rows[2][6:] == ["0", "0.0", "0.0"]


def test_csv_large_and_small_numbers_render_with_repr():
    waves = [
        BenchmarkWave("w1", "c", 0, 0, 0, 0),
        BenchmarkWave("w2", "c", 10**18, 1e20, 1e-9, 1e-6),
    ]
    rows = parse(render_multi_wave_benchmarks_csv(waves))
    assert rows[2][2:6] == [str(10**18), "1e+20", "1e-09", "1e-06"]
    assert rows[2][6:] == [str(10**18), "1e+20", "1e-09"]


# -- render_multi_wave_benchmarks_json ------------------------------------


def test_json_happy_path_structure_and_values():
    document = json.loads(render_multi_wave_benchmarks_json(sample_waves()))
    assert document["schema_version"] == SCHEMA_VERSION
    assert document["columns"] == list(CSV_COLUMNS)
    assert document["waves"] == [
        {
            "wave_id": "w1",
            "cohort": "cohort-a",
            "accepted_count": 10,
            "spend": 1.5,
            "p95_latency_ms": 120.0,
            "pass_rate": 0.5,
            "accepted_count_delta": None,
            "spend_delta": None,
            "p95_latency_ms_delta": None,
        },
        {
            "wave_id": "w2",
            "cohort": "cohort-a",
            "accepted_count": 12,
            "spend": 2.0,
            "p95_latency_ms": 100.0,
            "pass_rate": 0.75,
            "accepted_count_delta": 2,
            "spend_delta": 0.5,
            "p95_latency_ms_delta": -20.0,
        },
        {
            "wave_id": "w3",
            "cohort": "cohort-b",
            "accepted_count": 7,
            "spend": 1.25,
            "p95_latency_ms": 130.5,
            "pass_rate": 1.0,
            "accepted_count_delta": -5,
            "spend_delta": -0.75,
            "p95_latency_ms_delta": 30.5,
        },
    ]


def test_json_is_canonical_sorted_and_deterministic():
    text = render_multi_wave_benchmarks_json(sample_waves())
    assert text == render_multi_wave_benchmarks_json(sample_waves())
    assert text.endswith("\n")
    assert text == json.dumps(json.loads(text), sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    assert '"waves"' in text and '"columns"' in text and '"schema_version"' in text


def test_json_empty_input():
    document = json.loads(render_multi_wave_benchmarks_json([]))
    assert document == {"schema_version": SCHEMA_VERSION, "columns": list(CSV_COLUMNS), "waves": []}


def test_json_preserves_unicode_and_is_json_native():
    text = render_multi_wave_benchmarks_json([BenchmarkWave("τ", "cø", 1, 1, 1, 1)])
    assert "τ" in text
    document = json.loads(text)
    assert document["waves"][0]["wave_id"] == "τ"
    assert set(document["waves"][0]) == set(CSV_COLUMNS)


def test_json_rejects_missing_field_and_bad_values():
    incomplete = wave_dict()
    del incomplete["pass_rate"]
    with pytest.raises(ValueError, match="missing required field.*pass_rate"):
        render_multi_wave_benchmarks_json([incomplete])
    with pytest.raises(ValueError, match=r"waves\[0\]: p95_latency_ms"):
        render_multi_wave_benchmarks_json([{**wave_dict(), "p95_latency_ms": float("nan")}])


# -- shared validation ------------------------------------------------------


def test_mapping_requires_all_fields_and_reports_indices():
    with pytest.raises(ValueError, match=r"waves\[1\]: missing required field\(s\) 'cohort', 'spend'"):
        render_multi_wave_benchmarks_csv([wave_dict("w1"), {"wave_id": "w2", "accepted_count": 1, "p95_latency_ms": 1, "pass_rate": 0}])
    with pytest.raises(ValueError, match=r"waves\[1\]: wave_id"):
        render_multi_wave_benchmarks_json([wave_dict("w1"), wave_dict("", "c", 1, 1, 1, 1)])
    with pytest.raises(ValueError, match=r"waves\[1\]: cohort"):
        render_multi_wave_benchmarks_csv([wave_dict("w1"), wave_dict("w2", "  ", 1, 1, 1, 1)])


@pytest.mark.parametrize("field_name", ["accepted_count", "spend", "p95_latency_ms", "pass_rate"])
def test_mapping_rejects_invalid_numbers(field_name):
    for bad in (True, None, "abc", float("inf"), float("nan"), -1):
        with pytest.raises(ValueError, match=rf"waves\[0\]: {field_name}"):
            render_multi_wave_benchmarks_json([{**wave_dict(), field_name: bad}])


def test_mapping_rejects_pass_rate_above_one():
    with pytest.raises(ValueError, match=r"waves\[0\]: pass_rate"):
        render_multi_wave_benchmarks_csv([{**wave_dict(), "pass_rate": 1.5}])


def test_duplicate_wave_ids_are_rejected_with_index():
    with pytest.raises(ValueError, match=r"waves\[1\]: duplicate wave_id 'w1'"):
        render_multi_wave_benchmarks_csv([wave_dict("w1"), wave_dict("w1")])
    with pytest.raises(ValueError, match=r"waves\[2\]: duplicate wave_id 'w2'"):
        render_multi_wave_benchmarks_json([wave_dict("w1"), wave_dict("w2"), BenchmarkWave("w2", "c", 0, 0, 0, 0)])


@pytest.mark.parametrize("waves", [None, 5, 1.5, "abc", b"abc", bytearray(b"x"), wave_dict()])
def test_non_iterable_waves_are_rejected(waves):
    with pytest.raises(TypeError, match="waves must be an iterable"):
        render_multi_wave_benchmarks_csv(waves)
    with pytest.raises(TypeError, match="waves must be an iterable"):
        render_multi_wave_benchmarks_json(waves)
    with pytest.raises(TypeError, match="waves must be an iterable"):
        export_multi_wave_benchmarks(waves)


@pytest.mark.parametrize("bad", [None, 5, "abcd", b"abcd", ["w1", "c", 1, 1, 1, 1]])
def test_unsupported_wave_entries_are_rejected(bad):
    with pytest.raises(TypeError, match=r"waves\[1\]: expected a BenchmarkWave, mapping or dataclass"):
        render_multi_wave_benchmarks_csv([sample_waves()[0], bad])


def test_dataclass_wave_is_validated_like_mapping():
    with pytest.raises(ValueError, match=r"waves\[0\]: spend"):
        render_multi_wave_benchmarks_csv([WaveRecord("w1", "c", 1, -1, 1, 1)])
    with pytest.raises(ValueError, match=r"waves\[0\]: accepted_count"):
        render_multi_wave_benchmarks_csv([WaveRecord("w1", "c", "x", 1, 1, 1)])
    assert render_multi_wave_benchmarks_csv([WaveRecord("w1", "c", "2", "0.5", "10", "1")]) == (
        render_multi_wave_benchmarks_csv([BenchmarkWave("w1", "c", 2, 0.5, 10, 1)])
    )


# -- format_cell / neutralize_spreadsheet_cell ------------------------------


@pytest.mark.parametrize("value", ["=SUM(A1)", "+1", "-1+2", "@cmd", "\tx", "\rx"])
def test_neutralize_spreadsheet_cell_prefixes_dangerous_text(value):
    assert neutralize_spreadsheet_cell(value) == "'" + value


@pytest.mark.parametrize("value", ["", "quote", "1=1", "'already", " =x", "1e3"])
def test_neutralize_spreadsheet_cell_leaves_safe_text(value):
    assert neutralize_spreadsheet_cell(value) == value


def test_format_cell_renders_scalars():
    assert format_cell(None) == ""
    assert format_cell(True) == "true"
    assert format_cell(False) == "false"
    assert format_cell(42) == "42"
    assert format_cell(0.5) == "0.5"
    assert format_cell("plain") == "plain"
    assert format_cell("=cmd") == "'=cmd"


def test_format_cell_computed_numbers_keep_negative_deltas_readable():
    assert format_cell(-20.0, protect_strings=False) == "-20.0"
    assert format_cell(0.5, protect_strings=False) == "0.5"
    assert format_cell(None, protect_strings=False) == ""
    assert format_cell("=cmd", protect_strings=True) == "'=cmd"


def test_format_cell_non_string_objects_use_str():
    assert format_cell(["a"], protect_strings=False) == "['a']"


# -- export_multi_wave_benchmarks ------------------------------------------


def test_export_returns_pair_of_texts_without_output_dir():
    csv_text, json_text = export_multi_wave_benchmarks(sample_waves())
    assert csv_text == render_multi_wave_benchmarks_csv(sample_waves())
    assert json_text == render_multi_wave_benchmarks_json(sample_waves())
    assert isinstance(csv_text, str) and isinstance(json_text, str)


def test_export_is_deterministic_and_accepts_generators():
    first = export_multi_wave_benchmarks(iter(sample_waves()))
    second = export_multi_wave_benchmarks(sample_waves())
    assert first == second
    rows = parse(first[0])
    document = json.loads(first[1])
    assert rows[0] == list(document["columns"])
    assert len(rows) - 1 == len(document["waves"]) == 3


def test_export_empty_waves():
    csv_text, json_text = export_multi_wave_benchmarks([])
    assert csv_text == ",".join(CSV_COLUMNS) + "\n"
    assert json.loads(json_text)["waves"] == []


def test_export_rejects_invalid_wave_before_writing(tmp_path):
    target = tmp_path / "out" / "nested"
    with pytest.raises(ValueError, match="duplicate wave_id"):
        export_multi_wave_benchmarks([wave_dict("w1"), wave_dict("w1")], target)
    assert not target.exists()


def test_export_writes_utf8_pair_when_output_dir_given(tmp_path):
    target = tmp_path / "artifacts"
    csv_text, json_text = export_multi_wave_benchmarks(sample_waves(), str(target))
    csv_path = target / "multi_wave_benchmarks.csv"
    json_path = target / "multi_wave_benchmarks.json"
    assert csv_path.read_bytes() == csv_text.encode("utf-8")
    assert json_path.read_bytes() == json_text.encode("utf-8")
    assert csv_path.read_text(encoding="utf-8") == csv_text
    assert json.loads(json_path.read_text(encoding="utf-8"))["waves"][1]["accepted_count_delta"] == 2


def test_export_overwrites_existing_files_and_accepts_path_objects(tmp_path):
    target = tmp_path / "again"
    export_multi_wave_benchmarks(sample_waves(), target)
    (target / "multi_wave_benchmarks.csv").write_text("stale", encoding="utf-8")
    csv_text, json_text = export_multi_wave_benchmarks(sample_waves()[:1], target)
    assert (target / "multi_wave_benchmarks.csv").read_text(encoding="utf-8") == csv_text
    assert (target / "multi_wave_benchmarks.json").read_text(encoding="utf-8") == json_text
    assert len(parse(csv_text)) == 2


def test_export_validates_output_dir_type():
    with pytest.raises(TypeError, match="output_dir"):
        export_multi_wave_benchmarks(sample_waves(), 123)
    with pytest.raises(TypeError, match="output_dir"):
        export_multi_wave_benchmarks(sample_waves(), b"bytes-not-a-path")
    consumed = []

    def slow_waves():
        consumed.append("started")
        yield from sample_waves()

    with pytest.raises(TypeError, match="output_dir"):
        export_multi_wave_benchmarks(slow_waves(), 123)
    assert consumed == []


def test_export_output_dir_as_current_directory_writes_pair(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv_text, json_text = export_multi_wave_benchmarks(sample_waves()[:2], ".")
    assert (tmp_path / "multi_wave_benchmarks.csv").read_text(encoding="utf-8") == csv_text
    assert (tmp_path / "multi_wave_benchmarks.json").read_text(encoding="utf-8") == json_text


def test_export_round_trips_csv_to_json_metadata(tmp_path):
    csv_text, json_text = export_multi_wave_benchmarks([BenchmarkWave("w,1", 'c"1', 3, 0.125, 12.5, 0.25)])
    rows = parse(csv_text)
    document = json.loads(json_text)
    assert rows[0] == document["columns"]
    assert rows[1][0] == document["waves"][0]["wave_id"] == "w,1"
    assert rows[1][1] == document["waves"][0]["cohort"] == 'c"1'
    assert float(rows[1][3]) == document["waves"][0]["spend"]
    assert math.isclose(float(rows[1][5]), document["waves"][0]["pass_rate"])
