import csv
import io
import json
from dataclasses import dataclass

import pytest

from subnet_replay.csv_json_benchmark_exporter import (
    BENCHMARK_COLUMNS,
    BenchmarkExporter,
    exportBenchmarkResults,
    export_benchmark_results,
    flatten_record,
    neutralize_formula,
    render_benchmark_csv,
    render_benchmark_json,
)


def parse(text):
    return list(csv.reader(io.StringIO(text)))


def sample_records():
    return [
        {"benchmark": "latency", "run_id": "r1", "model": "m-a", "p95_latency_ms": 12.5, "pass_rate": 0.9},
        {"benchmark": "latency", "run_id": "r2", "model": "m-b", "p95_latency_ms": 9.0, "pass_rate": 1.0},
        {"benchmark": "latency", "run_id": "r3", "model": "m-c", "p95_latency_ms": 15, "pass_rate": 0.75},
    ]


@dataclass
class BenchmarkRecord:
    benchmark: str
    run_id: str
    score: object


class ObjectRecord:
    def __init__(self, run_id, score):
        self.run_id = run_id
        self.score = score


# -- constants and helpers --------------------------------------------------


def test_column_constant_is_stable():
    assert BENCHMARK_COLUMNS[:5] == ("benchmark", "run_id", "wave_id", "cohort", "model")
    assert "p95_latency_ms" in BENCHMARK_COLUMNS
    assert "pass_rate" in BENCHMARK_COLUMNS


@pytest.mark.parametrize("value", ["=SUM(A1)", "+1", "-1+2", "@cmd", "\tx", "\rx"])
def test_neutralize_formula_prefixes_dangerous_cells(value):
    assert neutralize_formula(value) == "'" + value


@pytest.mark.parametrize("value", ["", "quote", "1=1", "'already", " =x"])
def test_neutralize_formula_leaves_safe_cells(value):
    assert neutralize_formula(value) == value


def test_flatten_dataclass_and_nested_mapping():
    assert flatten_record(BenchmarkRecord("latency", "r1", 0.5)) == {
        "benchmark": "latency",
        "run_id": "r1",
        "score": 0.5,
    }
    assert flatten_record({"a": {"b": {"c": 1}, "d": [1, 2]}, "e": (3,), "f": {}}) == {
        "a.b.c": 1,
        "a.d": [1, 2],
        "e": [3],
        "f": {},
    }


def test_flatten_rejects_unsupported_records_and_duplicate_columns():
    with pytest.raises(TypeError):
        flatten_record("not-a-record")
    with pytest.raises(TypeError):
        flatten_record({1: "x"})
    with pytest.raises(ValueError):
        flatten_record({"a": {"b": 2}, "a.b": 1})


# -- CSV rendering ----------------------------------------------------------


def test_csv_happy_path_has_stable_header_and_values():
    text = render_benchmark_csv(sample_records())
    rows = parse(text)
    assert rows[0] == [
        "benchmark",
        "run_id",
        "model",
        "p95_latency_ms",
        "pass_rate",
    ]
    assert rows[1] == ["latency", "r1", "m-a", "12.5", "0.9"]
    assert rows[2] == ["latency", "r2", "m-b", "9.0", "1.0"]
    assert rows[3] == ["latency", "r3", "m-c", "15", "0.75"]
    assert text.endswith("\n")
    assert "\r" not in text


def test_csv_extra_columns_sorted_after_preferred_columns():
    records = [
        {"zeta": 1, "benchmark": "b", "alpha": 2, "model": "m"},
        {"omega": 3, "run_id": "r1", "alpha": 4},
    ]
    rows = parse(render_benchmark_csv(records))
    assert rows[0] == ["benchmark", "run_id", "model", "alpha", "omega", "zeta"]
    assert rows[1] == ["b", "", "m", "2", "", "1"]
    assert rows[2] == ["", "r1", "", "4", "3", ""]


def test_csv_renders_types_and_escapes_formulas_but_not_numbers():
    records = [
        {
            "benchmark": "=SUM(A1)",
            "count": 3,
            "negative": -1.5,
            "flag": True,
            "off": False,
            "missing": None,
            "tags": ["a", "b"],
            "meta": {"hotkey": "hk"},
        },
        {"benchmark": "+cmd", "note": "\tleading"},
    ]
    rows = parse(render_benchmark_csv(records))
    header = rows[0]
    first = dict(zip(header, rows[1]))
    second = dict(zip(header, rows[2]))
    assert first["benchmark"] == "'=SUM(A1)"
    assert first["negative"] == "-1.5"
    assert first["flag"] == "true"
    assert first["off"] == "false"
    assert first["missing"] == ""
    assert first["tags"] == '["a","b"]'
    assert first["meta.hotkey"] == "hk"
    assert first["note"] == ""
    assert second["benchmark"] == "'+cmd"
    assert second["note"] == "'\tleading"


def test_csv_escapes_commas_quotes_and_newlines():
    rows = parse(render_benchmark_csv([{"run_id": 'a,b', "note": 'say "hi"\nnext'}]))
    assert rows[1] == ['a,b', 'say "hi"\nnext']


def test_empty_input_csv_and_json_are_deterministic():
    assert parse(render_benchmark_csv([])) == [[]]
    assert json.loads(render_benchmark_json([])) == {"columns": [], "records": []}
    assert parse(exportBenchmarkResults([], "csv")) == [[]]
    assert exportBenchmarkResults([], "json") == '{\n  "columns": [],\n  "records": []\n}\n'


# -- JSON rendering ---------------------------------------------------------


def test_json_happy_path_is_canonical_and_has_stable_columns():
    text = render_benchmark_json(sample_records())
    assert text.endswith("\n")
    document = json.loads(text)
    assert document["columns"] == ["benchmark", "run_id", "model", "p95_latency_ms", "pass_rate"]
    assert document["records"] == sample_records()
    assert text == json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def test_json_does_not_apply_csv_formula_escaping():
    records = [{"benchmark": "=SUM(A1)", "negative": -1.5}]
    document = json.loads(render_benchmark_json(records))
    assert document["records"] == [{"benchmark": "=SUM(A1)", "negative": -1.5}]
    rows = parse(render_benchmark_csv(records))
    assert rows[0][0] == "benchmark"
    assert rows[1][0] == "'=SUM(A1)"
    assert rows[1][1] == "-1.5"


def test_json_rejects_non_finite_numbers():
    with pytest.raises(ValueError):
        render_benchmark_json([{"latency_ms": float("nan")}])
    with pytest.raises(ValueError):
        render_benchmark_json([{"latency_ms": float("inf")}])


# -- format selection and BenchmarkExporter ---------------------------------


def test_export_benchmark_results_selects_format_and_is_deterministic():
    records = sample_records()
    csv_text = exportBenchmarkResults(records, "csv")
    json_text = exportBenchmarkResults(records, "json")
    assert csv_text == export_benchmark_results(records, "CSV")
    assert csv_text == render_benchmark_csv(records)
    assert json_text == render_benchmark_json(records)
    assert csv_text == exportBenchmarkResults(sample_records(), "csv")
    assert json_text == exportBenchmarkResults(sample_records(), "json")


def test_generator_input_is_consumed_once_and_supported():
    records = (record for record in sample_records())
    assert exportBenchmarkResults(records, "csv") == render_benchmark_csv(sample_records())


def test_unsupported_format_raises():
    with pytest.raises(ValueError):
        exportBenchmarkResults(sample_records(), "xml")
    with pytest.raises(TypeError):
        exportBenchmarkResults(sample_records(), None)
    with pytest.raises(ValueError):
        BenchmarkExporter("yaml")


def test_exporter_class_defaults_overrides_and_callable():
    exporter = BenchmarkExporter("csv")
    records = sample_records()
    assert exporter.export(records) == render_benchmark_csv(records)
    assert exporter.export_csv(records) == render_benchmark_csv(records)
    assert exporter.export_json(records) == render_benchmark_json(records)
    assert exporter.export(records, "json") == render_benchmark_json(records)
    assert exporter(records) == render_benchmark_csv(records)
    assert exporter.exportMany(records, "JSON") == render_benchmark_json(records)
    json_exporter = BenchmarkExporter(" json ")
    assert json_exporter.format == "json"
    assert json_exporter(records) == render_benchmark_json(records)


def test_records_may_be_dataclass_or_object_instances():
    records = [BenchmarkRecord("latency", "r1", 0.5), ObjectRecord("r2", 0.75)]
    rows = parse(render_benchmark_csv(records))
    assert rows[0] == ["benchmark", "run_id", "score"]
    assert rows[1] == ["latency", "r1", "0.5"]
    assert rows[2] == ["", "r2", "0.75"]


def test_invalid_record_errors_are_indexed_and_reject_strings():
    with pytest.raises(TypeError, match="records"):
        exportBenchmarkResults("not-iterable-of-records", "csv")
    with pytest.raises(TypeError, match="records"):
        exportBenchmarkResults({"benchmark": "x"}, "json")
    with pytest.raises(TypeError, match="record 1"):
        exportBenchmarkResults([{"benchmark": "ok"}, 42], "csv")
    with pytest.raises(TypeError, match="record 0"):
        exportBenchmarkResults([{1: "bad"}], "json")
