import pytest

from subnet_replay.json_precision_differential_suite import (
    INT64_MAX,
    INT64_MIN,
    STATUSES,
    DifferentialReport,
    EngineVerdict,
    PrecisionCase,
    compare_engines,
    render_summary,
    ulp_distance,
)

CASES = (
    PrecisionCase("int-max", "int64", str(INT64_MAX)),
    PrecisionCase("int-min", "int64", str(INT64_MIN)),
    PrecisionCase("int-2p53-plus-1", "int64", "9007199254740993"),
    PrecisionCase("real-avogadro", "real", "6.02214076e23"),
    PrecisionCase("real-tiny", "real", "4.9e-324"),
    PrecisionCase("bool-true", "boolean", "true"),
    PrecisionCase("null", "null", "null"),
)


def _status(report, case_id, engine):
    outcome = next(o for o in report.outcomes if o.case.case_id == case_id)
    return next(v.status for v in outcome.verdicts if v.engine == engine)


def _single(kind, literal, reported, **kwargs):
    case = PrecisionCase("c", kind, literal)
    report = compare_engines([case], {"engine-a": {"c": reported}}, **kwargs)
    return report.outcomes[0].verdicts[0].status


def test_exact_engine_matches_every_case():
    exact = {case.case_id: case.literal for case in CASES}
    report = compare_engines(CASES, {"exact": exact, "also-exact": dict(exact)})
    assert report.passed
    assert report.divergent_case_ids == ()
    assert report.engines == ("also-exact", "exact")
    assert report.status_counts()["exact"]["match"] == len(CASES)


def test_double_based_engine_loses_int64_precision():
    lossy = {
        "int-max": "9223372036854775808",
        "int-min": "-9.223372036854775808e18",
        "int-2p53-plus-1": "9007199254740992",
        "real-avogadro": "6.02214076E+23",
        "real-tiny": "5e-324",
        "bool-true": "true",
        "null": "null",
    }
    exact = {case.case_id: case.literal for case in CASES}
    report = compare_engines(CASES, {"double": lossy, "exact": exact})
    assert _status(report, "int-max", "double") == "precision_loss"
    assert _status(report, "int-min", "double") == "match"
    assert _status(report, "int-2p53-plus-1", "double") == "precision_loss"
    assert _status(report, "real-avogadro", "double") == "match"
    assert _status(report, "real-tiny", "double") == "match"
    assert report.divergent_case_ids == ("int-max", "int-2p53-plus-1")
    assert not report.passed


@pytest.mark.parametrize(
    "literal, reported, expected",
    [
        ("42", "42", "match"),
        ("42", "4.2e1", "match"),
        ("42", "43", "value_mismatch"),
        ("42", '"42"', "kind_mismatch"),
        ("42", "true", "kind_mismatch"),
        ("42", "null", "kind_mismatch"),
        ("42", "[42]", "kind_mismatch"),
        ("9007199254740993", "9007199254740992.0", "precision_loss"),
        ("-9007199254740993", "-9007199254740994", "value_mismatch"),
    ],
)
def test_int64_classification(literal, reported, expected):
    assert _single("int64", literal, reported) == expected


@pytest.mark.parametrize(
    "literal, reported, expected",
    [
        ("1e2", "100", "match"),
        ("1e2", "1.0E+2", "match"),
        ("0.1", "0.1000000000000000055511151231257827", "match"),
        ("0.1", "0.10000000000000002", "value_mismatch"),
        ("1.7976931348623157e308", "1e309", "value_mismatch"),
        ("1.5e0", '"1.5"', "kind_mismatch"),
        ("-0.0", "0", "match"),
    ],
)
def test_real_classification(literal, reported, expected):
    assert _single("real", literal, reported) == expected


def test_real_ulp_tolerance_reports_precision_loss():
    assert _single("real", "0.1", "0.10000000000000002", max_ulps=1) == "precision_loss"
    assert _single("real", "0.1", "0.10000000000000003", max_ulps=1) == "value_mismatch"
    assert _single("real", "1.7976931348623157e308", "1e309", max_ulps=5) == "value_mismatch"


@pytest.mark.parametrize(
    "kind, literal, reported, expected",
    [
        ("boolean", "true", "true", "match"),
        ("boolean", "true", "false", "value_mismatch"),
        ("boolean", "false", "0", "kind_mismatch"),
        ("boolean", "true", '"true"', "kind_mismatch"),
        ("null", "null", "null", "match"),
        ("null", "null", '"null"', "kind_mismatch"),
        ("null", "null", "0", "kind_mismatch"),
        ("null", "null", "", "invalid"),
        ("real", "1e0", "NaN", "invalid"),
        ("real", "1e0", "Infinity", "invalid"),
        ("int64", "1", "1 2", "invalid"),
    ],
)
def test_boolean_null_and_invalid_classification(kind, literal, reported, expected):
    assert _single(kind, literal, reported) == expected


def test_missing_output_and_verdict_details():
    report = compare_engines(CASES[:2], {"partial": {"int-max": str(INT64_MAX)}})
    assert report.outcomes[1].verdicts == (EngineVerdict("partial", "missing", None),)
    counts = report.status_counts()["partial"]
    assert list(counts) == list(STATUSES)
    assert counts["match"] == 1 and counts["missing"] == 1


def test_results_are_deterministic_and_inputs_untouched():
    outputs = {"b": {"null": "0"}, "a": {"null": "null"}}
    first = compare_engines(CASES, outputs)
    second = compare_engines(list(CASES), {"a": {"null": "null"}, "b": {"null": "0"}})
    assert first == second
    assert outputs == {"b": {"null": "0"}, "a": {"null": "null"}}
    assert render_summary(first) == render_summary(second)


@pytest.mark.parametrize(
    "kind, literal",
    [
        ("int64", str(INT64_MAX + 1)),
        ("int64", str(INT64_MIN - 1)),
        ("int64", "1.0"),
        ("real", "1"),
        ("real", "1e400"),
        ("real", "NaN"),
        ("boolean", "1"),
        ("boolean", "True"),
        ("null", "None"),
        ("null", ""),
    ],
)
def test_invalid_case_literals_raise_value_error(kind, literal):
    with pytest.raises(ValueError):
        PrecisionCase("bad", kind, literal)


def test_case_field_validation():
    with pytest.raises(TypeError):
        PrecisionCase("", "int64", "1")
    with pytest.raises(TypeError):
        PrecisionCase("x", "int64", 1)
    with pytest.raises(TypeError):
        PrecisionCase("x", None, "1")
    with pytest.raises(ValueError):
        PrecisionCase("x", "float", "1.0")


def test_compare_engines_argument_validation():
    case = PrecisionCase("c", "null", "null")
    with pytest.raises(TypeError):
        compare_engines("c", {"e": {}})
    with pytest.raises(TypeError):
        compare_engines([object()], {"e": {}})
    with pytest.raises(ValueError):
        compare_engines([case, case], {"e": {}})
    with pytest.raises(TypeError):
        compare_engines([case], [("e", {})])
    with pytest.raises(ValueError):
        compare_engines([case], {})
    with pytest.raises(TypeError):
        compare_engines([case], {"": {}})
    with pytest.raises(TypeError):
        compare_engines([case], {"e": ["null"]})
    with pytest.raises(ValueError):
        compare_engines([case], {"e": {"other": "null"}})
    with pytest.raises(TypeError):
        compare_engines([case], {"e": {"c": None}})
    with pytest.raises(TypeError):
        compare_engines([case], {"e": {}}, max_ulps=True)
    with pytest.raises(TypeError):
        compare_engines([case], {"e": {}}, max_ulps=1.0)
    with pytest.raises(ValueError):
        compare_engines([case], {"e": {}}, max_ulps=-1)


def test_ulp_distance():
    assert ulp_distance(1.0, 1.0) == 0
    assert ulp_distance(0.0, -0.0) == 0
    assert ulp_distance(0.0, 5e-324) == 1
    assert ulp_distance(-5e-324, 5e-324) == 2
    assert ulp_distance(1.0, 1.0000000000000002) == 1
    with pytest.raises(TypeError):
        ulp_distance(1, 1.0)
    with pytest.raises(TypeError):
        ulp_distance(True, 1.0)
    with pytest.raises(ValueError):
        ulp_distance(float("inf"), 1.0)
    with pytest.raises(ValueError):
        ulp_distance(float("nan"), 1.0)


def test_render_summary_lists_divergences_and_signs():
    outputs = {
        "exact": {case.case_id: case.literal for case in CASES},
        "lossy": {"int-2p53-plus-1": "9007199254740992", "bool-true": "1"},
    }
    text = render_summary(compare_engines(CASES, outputs), origin="private repo")
    assert text.startswith("Graded JSON scalar-precision differential\n")
    assert "Engine outputs captured in the private repo." in text
    assert "Verdict: FAIL" in text
    assert "    lossy: precision_loss (reported '9007199254740992')" in text
    assert "    lossy: kind_mismatch (reported '1')" in text
    assert "    lossy: missing (reported None)" in text
    assert "exact: match=7" in text
    assert text.endswith("-- The Ormas team\n")


def test_render_summary_pass_and_validation():
    report = compare_engines(CASES[-1:], {"e": {"null": "null"}})
    text = render_summary(report)
    assert "Engine outputs captured in the public repo." in text
    assert "Verdict: PASS" in text
    assert "*" not in text
    with pytest.raises(ValueError):
        render_summary(report, origin="elsewhere")
    with pytest.raises(TypeError):
        render_summary("report")
    assert isinstance(report, DifferentialReport)
