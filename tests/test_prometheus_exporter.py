import json
import math

import pytest

from subnet_replay import TraceRecord
from subnet_replay.prometheus_exporter import (
    DEFAULT_QUANTILES,
    escape_label_value,
    export_prometheus,
    export_prometheus_jsonl,
)


def sample_records():
    return [
        TraceRecord(76, "quote", "d1", 200, 40.0, 0.25),
        {"subnet_uid": 76, "operation": "quote", "status_code": 503, "latency_ms": 10, "cost_usd": 0.5},
        TraceRecord(76, "quote", "d2", 200, 20.0, 0.25),
        {"subnet_uid": 3, "operation": "infer", "status_code": 200, "latency_ms": 5.5},
    ]


def samples(text):
    """Return {series: value} for every non-comment line."""
    result = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            series, value = line.rsplit(" ", 1)
            result[series] = value
    return result


# -- happy path --------------------------------------------------------------


def test_full_exposition_is_exact():
    assert export_prometheus(sample_records()) == (
        "# HELP subnet_replay_requests_total Trace records by subnet, operation and status code.\n"
        "# TYPE subnet_replay_requests_total counter\n"
        'subnet_replay_requests_total{subnet_uid="3",operation="infer",status_code="200"} 1\n'
        'subnet_replay_requests_total{subnet_uid="76",operation="quote",status_code="200"} 2\n'
        'subnet_replay_requests_total{subnet_uid="76",operation="quote",status_code="503"} 1\n'
        "# HELP subnet_replay_errors_total Trace records with status_code >= 400.\n"
        "# TYPE subnet_replay_errors_total counter\n"
        'subnet_replay_errors_total{subnet_uid="3",operation="infer"} 0\n'
        'subnet_replay_errors_total{subnet_uid="76",operation="quote"} 1\n'
        "# HELP subnet_replay_latency_ms Request latency in milliseconds.\n"
        "# TYPE subnet_replay_latency_ms summary\n"
        'subnet_replay_latency_ms{subnet_uid="3",operation="infer",quantile="0.5"} 5.5\n'
        'subnet_replay_latency_ms{subnet_uid="3",operation="infer",quantile="0.9"} 5.5\n'
        'subnet_replay_latency_ms{subnet_uid="3",operation="infer",quantile="0.99"} 5.5\n'
        'subnet_replay_latency_ms_sum{subnet_uid="3",operation="infer"} 5.5\n'
        'subnet_replay_latency_ms_count{subnet_uid="3",operation="infer"} 1\n'
        'subnet_replay_latency_ms{subnet_uid="76",operation="quote",quantile="0.5"} 20.0\n'
        'subnet_replay_latency_ms{subnet_uid="76",operation="quote",quantile="0.9"} 40.0\n'
        'subnet_replay_latency_ms{subnet_uid="76",operation="quote",quantile="0.99"} 40.0\n'
        'subnet_replay_latency_ms_sum{subnet_uid="76",operation="quote"} 70.0\n'
        'subnet_replay_latency_ms_count{subnet_uid="76",operation="quote"} 3\n'
        "# HELP subnet_replay_cost_usd_total Total request cost in USD.\n"
        "# TYPE subnet_replay_cost_usd_total counter\n"
        'subnet_replay_cost_usd_total{subnet_uid="76",operation="quote"} 1.0\n'
    )


def test_output_is_independent_of_record_order():
    records = sample_records()
    assert export_prometheus(records) == export_prometheus(list(reversed(records)))


def test_subnets_sort_numerically():
    records = [{"subnet_uid": uid, "operation": "op", "status_code": 200} for uid in (10, 9, 100)]
    lines = [line for line in export_prometheus(records).splitlines() if line.startswith("subnet_replay_requests")]
    assert [line.split('"')[1] for line in lines] == ["9", "10", "100"]


def test_cost_total_uses_exact_summation():
    records = [{"subnet_uid": 1, "operation": "op", "status_code": 200, "cost_usd": 0.1} for _ in range(10)]
    out = samples(export_prometheus(records))
    assert out['subnet_replay_cost_usd_total{subnet_uid="1",operation="op"}'] == repr(math.fsum([0.1] * 10))


def test_nearest_rank_quantiles():
    records = [
        {"subnet_uid": 1, "operation": "op", "status_code": 200, "latency_ms": float(v)} for v in range(1, 101)
    ]
    out = samples(export_prometheus(records, quantiles=(0, 0.25, 0.5, 1)))
    base = 'subnet_replay_latency_ms{subnet_uid="1",operation="op",quantile="%s"}'
    assert out[base % "0.0"] == "1.0"
    assert out[base % "0.25"] == "25.0"
    assert out[base % "0.5"] == "50.0"
    assert out[base % "1.0"] == "100.0"


def test_quantiles_are_sorted_and_deduplicated():
    records = [{"subnet_uid": 1, "operation": "op", "status_code": 200, "latency_ms": 1.0}]
    text = export_prometheus(records, quantiles=(0.9, 0.5, 0.9))
    assert [line.split('quantile="')[1].split('"')[0] for line in text.splitlines() if "quantile=" in line] == [
        "0.5",
        "0.9",
    ]


def test_custom_prefix():
    text = export_prometheus(sample_records(), prefix="sn:replay")
    assert "# TYPE sn:replay_requests_total counter" in text
    assert all(line.startswith(("#", "sn:replay_")) for line in text.splitlines())


def test_openmetrics_mode():
    text = export_prometheus(sample_records(), openmetrics=True)
    assert text.endswith("# EOF\n")
    assert "# TYPE subnet_replay_requests counter\n" in text
    assert "# TYPE subnet_replay_cost_usd counter\n" in text
    assert "# TYPE subnet_replay_latency_ms summary\n" in text
    assert samples(text) == samples(export_prometheus(sample_records()))


def test_default_quantiles():
    assert DEFAULT_QUANTILES == (0.5, 0.9, 0.99)


# -- JSONL input -------------------------------------------------------------


def jsonl_lines(records):
    return [json.dumps(r) for r in records]


def test_jsonl_lines_match_record_export():
    records = [r for r in sample_records() if isinstance(r, dict)]
    assert export_prometheus_jsonl(jsonl_lines(records) + [""]) == export_prometheus(records)


def test_jsonl_path(tmp_path):
    records = [r for r in sample_records() if isinstance(r, dict)]
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(jsonl_lines(records)) + "\n", encoding="utf-8")
    assert export_prometheus_jsonl(path, openmetrics=True) == export_prometheus(records, openmetrics=True)


def test_jsonl_strict_and_lenient():
    lines = jsonl_lines([{"subnet_uid": 1, "operation": "op", "status_code": 200}]) + ["{bad"]
    with pytest.raises(ValueError, match="line 2"):
        export_prometheus_jsonl(lines)
    assert 'status_code="200"} 1' in export_prometheus_jsonl(lines, strict=False)


# -- edge cases --------------------------------------------------------------


def test_empty_input_declares_families_without_samples():
    text = export_prometheus([])
    assert samples(text) == {}
    assert text.count("# TYPE") == 4
    assert export_prometheus([], openmetrics=True).endswith("# EOF\n")


def test_missing_latency_and_cost_are_skipped():
    text = export_prometheus([{"subnet_uid": 1, "operation": "op", "status_code": 200, "latency_ms": None}])
    assert "subnet_replay_latency_ms{" not in text
    assert "subnet_replay_cost_usd_total{" not in text
    assert 'subnet_replay_errors_total{subnet_uid="1",operation="op"} 0' in text


def test_label_values_are_escaped():
    assert escape_label_value('a\\b"c\nd') == 'a\\\\b\\"c\\nd'
    text = export_prometheus([{"subnet_uid": 1, "operation": 'q"x\n', "status_code": 200}])
    assert 'operation="q\\"x\\n"' in text
    assert len([line for line in text.splitlines() if line.startswith("subnet_replay_requests")]) == 1


def test_input_is_not_mutated():
    records = sample_records()
    snapshot = [dict(r) if isinstance(r, dict) else r for r in records]
    export_prometheus(records)
    assert records == snapshot


def test_accepts_generator():
    assert export_prometheus(r for r in sample_records()) == export_prometheus(sample_records())


@pytest.mark.parametrize(
    "record, field",
    [
        ({"operation": "op", "status_code": 200}, "subnet_uid"),
        ({"subnet_uid": True, "operation": "op", "status_code": 200}, "subnet_uid"),
        ({"subnet_uid": 1, "operation": 5, "status_code": 200}, "operation"),
        ({"subnet_uid": 1, "operation": "op", "status_code": "200"}, "status_code"),
        ({"subnet_uid": 1, "operation": "op", "status_code": 200, "latency_ms": float("nan")}, "latency_ms"),
        ({"subnet_uid": 1, "operation": "op", "status_code": 200, "latency_ms": -1}, "latency_ms"),
        ({"subnet_uid": 1, "operation": "op", "status_code": 200, "cost_usd": float("inf")}, "cost_usd"),
        ({"subnet_uid": 1, "operation": "op", "status_code": 200, "cost_usd": "0.1"}, "cost_usd"),
    ],
)
def test_invalid_fields_raise_with_index(record, field):
    with pytest.raises(ValueError, match=rf"record 1: {field}"):
        export_prometheus([sample_records()[0], record])


@pytest.mark.parametrize("records", [None, "abc", b"abc", {"subnet_uid": 1}])
def test_rejects_non_iterable_records(records):
    with pytest.raises(TypeError):
        export_prometheus(records)


def test_rejects_unsupported_record_type():
    with pytest.raises(TypeError, match="record 0"):
        export_prometheus([42])


@pytest.mark.parametrize("prefix", ["", "1abc", "has-dash", "sp ace", None])
def test_rejects_invalid_prefix(prefix):
    with pytest.raises(ValueError, match="prefix"):
        export_prometheus([], prefix=prefix)


@pytest.mark.parametrize("quantiles", [(1.5,), (-0.1,), (True,), ("0.5",)])
def test_rejects_invalid_quantiles(quantiles):
    with pytest.raises(ValueError, match="quantiles"):
        export_prometheus([], quantiles=quantiles)
