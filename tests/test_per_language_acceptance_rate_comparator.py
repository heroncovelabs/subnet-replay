import copy
import dataclasses
import json
from decimal import Decimal

import pytest

from subnet_replay.per_language_acceptance_rate_comparator import (
    DEFAULT_SAMPLES_PER_LANGUAGE,
    DELTA_PLACES,
    LANGUAGE_SOURCE_KEYS,
    ROUNDING,
    TREND_IMPROVED,
    TREND_REGRESSED,
    TREND_UNCHANGED,
    LanguageAcceptanceComparison,
    LanguageRunAcceptance,
    compareLanguageAcceptanceRates,
    compare_language_acceptance_rates,
)


def rec(language, accepted, total, **extra):
    return {"language": language, "accepted": accepted, "total": total, **extra}


def run(run_id, *records, **extra):
    return {"run_id": run_id, "languages": list(records), **extra}


def by_language(comparisons):
    return {comparison.language: comparison for comparison in comparisons}


BASE_RUNS = [
    run(
        "baseline",
        rec("python", 8, 10),
        rec("rust", 3, 4),
        rec("go", 1, 4),
    ),
    run(
        "candidate",
        rec("python", 9, 10),
        rec("rust", 1, 4),
        rec("go", 2, 4),
    ),
]


# ------------------------------------------------------------------ happy path


def test_happy_path_reports_pooled_counts_and_rates():
    comparisons = compareLanguageAcceptanceRates(BASE_RUNS)
    assert [type(item) for item in comparisons] == [LanguageAcceptanceComparison] * 3
    assert [item.language for item in comparisons] == ["python", "rust", "go"]
    result = by_language(comparisons)

    python = result["python"]
    assert (python.total_accepted, python.total_samples, python.run_count) == (17, 20, 2)
    assert python.acceptance_rate == Decimal("0.85")
    assert python.rate == python.acceptance_rate
    assert (python.baseline_run, python.baseline_rate) == ("baseline", Decimal("0.8"))
    assert (python.latest_run, python.latest_rate) == ("candidate", Decimal("0.9"))
    assert (python.source_run, python.source_rate) == ("candidate", Decimal("0.9"))
    assert python.previous_rate == Decimal("0.8")
    assert python.delta == Decimal("0.1")
    assert python.delta_pct == Decimal("10.0")
    assert python.latest_delta == Decimal("0.1")
    assert python.latest_delta_pct == Decimal("10.0")
    assert python.trend == TREND_IMPROVED and python.latest_trend == TREND_IMPROVED
    assert python.improved and not python.regressed and not python.unchanged
    assert python.rank == 1


def test_happy_path_ranks_by_highest_rate():
    comparisons = compareLanguageAcceptanceRates(BASE_RUNS)
    assert [(item.language, item.rank, item.source_rate) for item in comparisons] == [
        ("python", 1, Decimal("0.9")),
        ("rust", 2, Decimal("0.75")),
        ("go", 3, Decimal("0.5")),
    ]
    assert [item.rank for item in comparisons] == [1, 2, 3]


def test_ranks_tie_break_on_language_name():
    comparisons = compareLanguageAcceptanceRates(
        [
            run("r1", rec("rust", 1, 2), rec("go", 1, 2), rec("python", 1, 2)),
            run("r2", rec("rust", 1, 2), rec("go", 1, 2), rec("python", 1, 2)),
        ]
    )
    assert [(c.language, c.rank) for c in comparisons] == [("go", 1), ("python", 2), ("rust", 3)]
    assert [(c.source_rate, c.language) for c in comparisons] == [
        (Decimal("0.5"), "go"),
        (Decimal("0.5"), "python"),
        (Decimal("0.5"), "rust"),
    ]


def test_ranks_by_descending_rate_then_language_name():
    comparisons = compareLanguageAcceptanceRates(
        [
            run("r1", rec("rust", 1, 2), rec("go", 2, 4), rec("python", 1, 2), rec("ada", 3, 4)),
        ]
    )
    assert [(c.language, c.rank, c.source_rate) for c in comparisons] == [
        ("ada", 1, Decimal("0.75")),
        ("go", 2, Decimal("0.5")),
        ("python", 3, Decimal("0.5")),
        ("rust", 4, Decimal("0.5")),
    ]


def test_per_run_rows_follow_input_order():
    python = by_language(compareLanguageAcceptanceRates(BASE_RUNS))["python"]
    assert [row.run_id for row in python.runs] == ["baseline", "candidate"]
    assert [row.accepted for row in python.runs] == [8, 9]
    assert [row.total for row in python.runs] == [10, 10]
    assert [row.rate for row in python.runs] == [Decimal("0.8"), Decimal("0.9")]
    assert all(isinstance(row, LanguageRunAcceptance) for row in python.runs)
    assert [row.acceptance_rate for row in python.runs] == [row.rate for row in python.runs]
    assert list(python.by_run()) == ["baseline", "candidate"]
    assert python.by_run()["candidate"].accepted == 9


# ------------------------------------------------------------ trends and signs


def test_improved_trend_when_latest_rate_rises_above_baseline():
    comparison = by_language(compareLanguageAcceptanceRates(BASE_RUNS))["python"]
    assert comparison.trend == "improved"
    assert comparison.delta > 0 and comparison.delta_pct > 0


def test_regressed_trend_when_latest_rate_falls_below_baseline():
    comparison = by_language(compareLanguageAcceptanceRates(BASE_RUNS))["rust"]
    assert comparison.baseline_rate == Decimal("0.75")
    assert comparison.latest_rate == Decimal("0.25")
    assert comparison.source_run == "baseline"
    assert comparison.previous_rate is None
    assert comparison.delta == Decimal("-0.5")
    assert comparison.delta_pct == Decimal("-50.0")
    assert comparison.latest_delta == Decimal("-0.5")
    assert comparison.latest_delta_pct == Decimal("-50.0")
    assert comparison.trend == "regressed" and comparison.latest_trend == TREND_REGRESSED
    assert comparison.regressed and not comparison.improved and not comparison.unchanged


def test_unchanged_trend_when_rates_are_equal():
    comparison = by_language(
        compareLanguageAcceptanceRates(
            [run("r1", rec("py", 1, 2)), run("r2", rec("py", 2, 4)), run("r3", rec("py", 1, 2))]
        )
    )["py"]
    assert comparison.delta == Decimal("0") and comparison.delta_pct == Decimal("0")
    assert comparison.latest_delta == Decimal("0") and comparison.latest_delta_pct == Decimal("0")
    assert comparison.trend == "unchanged" and comparison.latest_trend == "unchanged"
    assert comparison.unchanged and not comparison.improved and not comparison.regressed
    # The latest run wins the tie for the highest rate.
    assert comparison.source_run == "r3" and comparison.source_rate == Decimal("0.5")
    assert comparison.previous_rate == Decimal("0.5")


def test_source_run_is_the_highest_rate_not_the_last_run():
    comparison = by_language(
        compareLanguageAcceptanceRates(
            [
                run("r1", rec("py", 2, 4)),
                run("r2", rec("py", 3, 4)),
                run("r3", rec("py", 1, 4)),
            ]
        )
    )["py"]
    assert comparison.source_run == "r2"
    assert comparison.source_rate == Decimal("0.75")
    assert comparison.previous_rate == Decimal("0.5")
    assert comparison.baseline_run == "r1" and comparison.latest_run == "r3"
    assert comparison.latest_rate == Decimal("0.25")
    assert comparison.delta == Decimal("-0.25") and comparison.delta_pct == Decimal("-25.0")
    assert comparison.latest_delta == Decimal("-0.5") and comparison.latest_delta_pct == Decimal("-50.0")
    assert comparison.latest_trend == TREND_REGRESSED
    assert comparison.rank == 1


def test_tie_for_highest_rate_goes_to_the_latest_run():
    comparison = by_language(
        compareLanguageAcceptanceRates(
            [
                run("r1", rec("py", 2, 4)),
                run("r2", rec("py", 1, 2)),
                run("r3", rec("py", 2, 4)),
            ]
        )
    )["py"]
    assert comparison.source_run == "r3"
    assert comparison.previous_rate == Decimal("0.5")


def test_latest_delta_uses_the_run_before_the_latest_one():
    comparison = by_language(
        compareLanguageAcceptanceRates(
            [run("r1", rec("py", 1, 4)), run("r2", rec("py", 2, 4)), run("r3", rec("py", 3, 4))]
        )
    )["py"]
    assert comparison.delta == Decimal("0.5")
    assert comparison.latest_delta == Decimal("0.25")
    assert comparison.latest_delta_pct == Decimal("25.0")
    assert comparison.previous_rate == Decimal("0.5")
    assert comparison.trend == comparison.latest_trend == TREND_IMPROVED


def test_repeated_high_rate_keeps_gain_over_baseline_and_zero_sequential_delta():
    # 1/3 -> 2/3 -> 2/3: the net delta stays positive (0.333334) while the
    # sequential delta from the previous run is zero and therefore unchanged.
    comparisons = compareLanguageAcceptanceRates(
        [
            run("r1", rec("py", 1, 3)),
            run("r2", rec("py", 2, 3)),
            run("r3", rec("py", 2, 3)),
        ]
    )
    comparison = comparisons[0]
    assert comparison.delta == Decimal("0.333334")
    assert comparison.latest_rate == Decimal("0.666667")
    assert comparison.previous_rate == Decimal("0.666667")
    assert comparison.latest_delta == Decimal("0")
    assert comparison.trend == TREND_IMPROVED
    assert comparison.latest_trend == TREND_UNCHANGED


def test_reversion_to_the_baseline_rate_keeps_the_first_run_as_baseline():
    # 1/3 -> 2/3 -> 1/3: the latest rate is back at the baseline, so the net
    # delta is zero and the trend is unchanged, while the peak of the series
    # is the middle run.
    comparison = by_language(
        compareLanguageAcceptanceRates(
            [run("r1", rec("py", 1, 3)), run("r2", rec("py", 2, 3)), run("r3", rec("py", 1, 3))]
        )
    )["py"]
    assert comparison.baseline_rate == Decimal("0.333333")
    assert comparison.latest_rate == Decimal("0.333333")
    assert comparison.source_run == "r2" and comparison.source_rate == Decimal("0.666667")
    assert comparison.previous_rate == Decimal("0.333333")
    assert comparison.delta == Decimal("0")
    assert comparison.trend == TREND_UNCHANGED


def test_latest_delta_compares_with_the_previous_run_even_after_a_peak():
    # 0.5 -> 0.75 -> 0.25: the peak is the middle run and the latest run is
    # below it, so the sequential delta is negative.
    comparison = by_language(
        compareLanguageAcceptanceRates(
            [run("r1", rec("py", 2, 4)), run("r2", rec("py", 3, 4)), run("r3", rec("py", 1, 4))]
        )
    )["py"]
    assert comparison.source_run == "r2" and comparison.source_rate == Decimal("0.75")
    assert comparison.previous_rate == Decimal("0.5")
    assert comparison.delta == Decimal("-0.25")
    assert comparison.latest_delta == Decimal("-0.5")
    assert comparison.latest_delta_pct == Decimal("-50.0")
    assert comparison.latest_trend == TREND_REGRESSED
    assert comparison.trend == TREND_REGRESSED


# ------------------------------------------------------------- zero / missing


def test_language_with_only_zero_samples_has_none_rates_and_ranks_last():
    comparisons = compareLanguageAcceptanceRates(
        [
            run("r1", rec("empty", 0, 0), rec("py", 1, 2)),
            run("r2", rec("py", 4, 4), rec("empty", 0, 0)),
        ]
    )
    assert [c.language for c in comparisons] == ["py", "empty"]
    assert [(c.language, c.rank) for c in comparisons] == [("py", 1), ("empty", 2)]
    empty = comparisons[1]
    assert empty.trend is None and empty.latest_trend is None
    for name in (
        "baseline_run",
        "baseline_rate",
        "latest_run",
        "latest_rate",
        "source_run",
        "source_rate",
        "previous_rate",
        "delta",
        "delta_pct",
        "latest_delta",
        "latest_delta_pct",
        "acceptance_rate",
    ):
        assert getattr(empty, name) is None, name
    assert empty.total_accepted == 0 and empty.total_samples == 0 and empty.run_count == 2
    assert [row.rate for row in empty.runs] == [None, None]
    assert [row.to_dict()["rate"] for row in empty.runs] == [None, None]


def test_zero_sample_run_is_skipped_when_picking_run_rates():
    comparison = by_language(
        compareLanguageAcceptanceRates(
            [run("r1", rec("py", 0, 0)), run("r2", rec("py", 1, 4)), run("r3", rec("py", 2, 4))]
        )
    )["py"]
    assert comparison.run_count == 3
    assert comparison.baseline_run == "r2" and comparison.baseline_rate == Decimal("0.25")
    assert comparison.latest_run == "r3" and comparison.latest_rate == Decimal("0.5")
    assert comparison.delta == Decimal("0.25")
    assert str(comparison.source_run) == "r3"
    assert comparison.source_rate == Decimal("0.5")


def test_single_run_has_no_sequential_delta():
    comparison = by_language(compareLanguageAcceptanceRates([run("only", rec("py", 1, 2))]))["py"]
    assert comparison.run_count == 1
    assert comparison.source_run == "only"
    assert comparison.previous_rate is None
    assert comparison.latest_delta is None and comparison.latest_delta_pct is None
    assert comparison.latest_trend is None
    assert comparison.delta == Decimal("0") and comparison.delta_pct == Decimal("0")
    assert comparison.trend == TREND_UNCHANGED
    assert comparison.rank == 1


def test_language_missing_from_a_run_counts_only_runs_that_name_it():
    comparison = by_language(
        compareLanguageAcceptanceRates(
            [
                run("r1", rec("go", 1, 2)),
                run("r2", rec("go", 3, 4), rec("py", 1, 1)),
                run("r3", rec("go", 1, 2)),
            ]
        )
    )["py"]
    assert comparison.run_count == 1
    assert comparison.total_accepted == 1 and comparison.total_samples == 1
    assert comparison.acceptance_rate == Decimal("1")
    assert comparison.baseline_run == comparison.latest_run == comparison.source_run == "r2"
    assert comparison.delta == 0 and comparison.trend == TREND_UNCHANGED


def test_empty_collections_yield_an_empty_list():
    assert compareLanguageAcceptanceRates([]) == []
    assert compareLanguageAcceptanceRates({}) == []
    assert compareLanguageAcceptanceRates([run("r1")]) == []
    assert compareLanguageAcceptanceRates([{"run_id": "r1", "languages": {}}]) == []
    assert compareLanguageAcceptanceRates((run("r", rec("x", 0, 0)) for _ in range(0))) == []


# ----------------------------------------------------------- values and types


def test_counts_and_rates_are_reported_as_rounded_decimals():
    comparison = by_language(
        compareLanguageAcceptanceRates([run("r1", rec("py", 1, 3)), run("r2", rec("py", 2, 3))])
    )["py"]
    assert comparison.baseline_rate == Decimal("0.333333")
    assert comparison.latest_rate == Decimal("0.666667")
    assert comparison.delta == Decimal("0.333334")
    assert comparison.delta_pct == Decimal("33.3334")
    assert comparison.latest_delta == Decimal("0.333334")
    assert comparison.latest_delta_pct == Decimal("33.3334")
    assert comparison.acceptance_rate == Decimal("0.5")
    assert DELTA_PLACES == 6
    assert ROUNDING == "ROUND_HALF_EVEN"
    assert isinstance(comparison.delta, Decimal) and isinstance(comparison.latest_rate, Decimal)
    assert isinstance(comparison.runs[0].rate, Decimal)


def test_rounding_is_half_even():
    # 1/2_000_000 = 5e-7 is exactly half of one unit in the 6th place.
    comparison = by_language(
        compareLanguageAcceptanceRates([run("r1", rec("x", 1, 2_000_000)), run("r2", rec("x", 3, 2_000_000))])
    )["x"]
    assert comparison.baseline_rate == Decimal("0")  # half-even: 0.5 ulp rounds down
    assert comparison.latest_rate == Decimal("0.000002")  # 1.5 ulp rounds to even 2
    assert comparison.delta == Decimal("0.000002")


def test_percentage_deltas_are_percentage_points():
    comparison = by_language(
        compareLanguageAcceptanceRates([run("r1", rec("py", 1, 4)), run("r2", rec("py", 3, 4))])
    )["py"]
    assert comparison.delta == Decimal("0.5")
    assert comparison.delta_pct == Decimal("50.0")
    assert comparison.latest_delta_pct == Decimal("50.0")


def test_rates_just_above_one_third_rank_above_one_third():
    comparison = by_language(
        compareLanguageAcceptanceRates(
            [
                run("r1", rec("x", 1, 3), rec("y", 333_334, 1_000_000)),
                run("r2", rec("x", 1, 3)),
                run("r3", rec("x", 1, 3)),
            ]
        )
    )
    assert comparison["y"].source_run == "r1"  # 0.333334 > 0.333333
    assert comparison["y"].source_rate == Decimal("0.333334")
    assert comparison["x"].source_rate == Decimal("0.333333")


def test_to_dict_is_json_serialisable_and_keeps_key_order():
    comparison = by_language(compareLanguageAcceptanceRates(BASE_RUNS))["python"]
    mapping = comparison.to_dict()
    assert json.loads(json.dumps(mapping)) == mapping
    assert mapping["language"] == "python"
    assert mapping["baseline_rate"] == 0.8 and mapping["latest_rate"] == 0.9
    assert mapping["delta"] == pytest.approx(0.1) and mapping["delta_pct"] == 10.0
    assert list(mapping) == [
        "language",
        "acceptance_rate",
        "total_accepted",
        "total_samples",
        "run_count",
        "baseline_run",
        "baseline_rate",
        "latest_run",
        "latest_rate",
        "source_run",
        "source_rate",
        "previous_rate",
        "delta",
        "delta_pct",
        "latest_delta",
        "latest_delta_pct",
        "trend",
        "latest_trend",
        "rank",
        "runs",
    ]
    assert [row["run_id"] for row in mapping["runs"]] == ["baseline", "candidate"]
    assert mapping["runs"][0] == {
        "run_id": "baseline",
        "language": "python",
        "accepted": 8,
        "total": 10,
        "rate": 0.8,
    }


def test_records_are_frozen():
    comparison = by_language(compareLanguageAcceptanceRates([run("r1", rec("py", 1, 2))]))["py"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        comparison.delta = Decimal("0")
    with pytest.raises(dataclasses.FrozenInstanceError):
        comparison.runs[0].accepted = 2


# --------------------------------------------------------- input normalisation


def test_accepts_generator_of_runs():
    runs = (item for item in BASE_RUNS)
    comparisons = compareLanguageAcceptanceRates(runs)
    assert [c.language for c in comparisons] == ["python", "rust", "go"]


def test_accepts_mapping_of_language_to_records():
    comparisons = compareLanguageAcceptanceRates(
        [
            {"run_id": "r1", "languages": {"py": {"accepted": 1, "total": 2}, "go": {"accepted": 2, "total": 4}}},
            {"run_id": "r2", "languages": {"py": {"accepted": 2, "total": 2}}},
        ]
    )
    result = by_language(comparisons)
    assert result["py"].baseline_rate == Decimal("0.5")
    assert result["py"].latest_rate == Decimal("1")
    assert result["go"].run_count == 1
    assert result["go"].acceptance_rate == Decimal("0.5")


def test_accepts_runs_mapping_with_implicit_run_ids():
    comparisons = compareLanguageAcceptanceRates(
        {
            "r1": [rec("py", 1, 2)],
            "r2": {"py": {"accepted": 2, "total": 2}},
        }
    )
    python = comparisons[0]
    assert [row.run_id for row in python.runs] == ["r1", "r2"]
    assert python.delta == Decimal("0.5")
    assert python.latest_run == "r2"


def test_runs_mapping_accepts_record_and_single_record_values():
    comparisons = compareLanguageAcceptanceRates(
        {
            "r1": {"language": "py", "accepted": 1, "total": 2},
            "r2": {"language": "py", "accepted": 3, "total": 4},
        }
    )
    python = comparisons[0]
    assert [row.run_id for row in python.runs] == ["r1", "r2"]
    assert python.baseline_rate == Decimal("0.5")
    assert python.latest_rate == Decimal("0.75")


def test_runs_mapping_rejects_conflicting_embedded_run_id():
    with pytest.raises(ValueError, match="differs from its key"):
        compareLanguageAcceptanceRates({"a": {"run_id": "b", "languages": []}})


def test_accepts_object_runs_and_object_records():
    class FakeRun:
        def __init__(self, run_id, languages):
            self.run_id = run_id
            self.languages = languages
            self.secret = "private"

    class FakeRecord:
        def __init__(self, language, accepted, total):
            self.language = language
            self.accepted = accepted
            self.total = total
            self.private_note = "hidden"

    comparisons = compareLanguageAcceptanceRates(
        [
            FakeRun("x", [FakeRecord("c", 3, 5)]),
            FakeRun("y", [FakeRecord("c", 4, 5)]),
        ]
    )
    assert comparisons[0].delta == Decimal("0.2")
    assert comparisons[0].latest_rate == Decimal("0.8")
    assert "private" not in repr(comparisons[0].to_dict())


def test_whitespace_is_stripped_from_run_ids_and_languages():
    comparisons = compareLanguageAcceptanceRates(
        [{"run_id": "  r1 ", "languages": [rec(" py ", 2, 4)]}, run("r2", rec("py", 3, 4))]
    )
    assert [row.run_id for row in comparisons[0].runs] == ["r1", "r2"]
    assert comparisons[0].language == "py"
    assert comparisons[0].source_rate == Decimal("0.75")


def test_languages_are_case_sensitive():
    comparisons = compareLanguageAcceptanceRates([run("r1", rec("Go", 2, 2), rec("go", 0, 2))])
    assert [c.language for c in comparisons] == ["Go", "go"]
    assert [c.rank for c in comparisons] == [1, 2]
    assert [c.acceptance_rate for c in comparisons] == [Decimal("1"), Decimal("0")]
    assert [c.source_rate for c in comparisons] == [Decimal("1"), Decimal("0")]


def test_duplicate_language_records_within_a_run_are_summed():
    comparison = by_language(
        compareLanguageAcceptanceRates([run("r1", rec("py", 1, 2), rec("py", 1, 3))])
    )["py"]
    assert comparison.run_count == 1
    assert comparison.runs[0].accepted == 2 and comparison.runs[0].total == 5
    assert comparison.acceptance_rate == Decimal("0.4")


def test_language_source_aliases_are_accepted_in_order():
    for key in LANGUAGE_SOURCE_KEYS:
        comparisons = compareLanguageAcceptanceRates(
            [{"run_id": "r1", key: [rec("py", 1, 2)]}, {"run_id": "r2", key: [rec("py", 1, 1)]}]
        )
        assert comparisons[0].delta == Decimal("0.5"), key
    # ``languages`` wins over the aliases when both are present.
    comparisons = compareLanguageAcceptanceRates(
        [{"run_id": "r1", "languages": [rec("py", 1, 2)], "entries": [rec("go", 1, 1)]}]
    )
    assert [c.language for c in comparisons] == ["py"]


def test_record_says_only_accepted_or_only_total():
    comparisons = compareLanguageAcceptanceRates(
        [
            run("r1", {"language": "js", "accepted": 50}),
            run("r2", {"language": "js", "total": 50}),
        ]
    )
    js = comparisons[0]
    assert [row.total for row in js.runs] == [DEFAULT_SAMPLES_PER_LANGUAGE, 50]
    assert [row.accepted for row in js.runs] == [50, 50]
    assert js.delta == Decimal("0.5")
    assert js.trend == TREND_IMPROVED


def test_samples_is_an_alias_of_total():
    comparisons = compareLanguageAcceptanceRates(
        [run("r1", {"language": "c", "accepted": 3, "samples": 5})]
    )
    assert comparisons[0].runs[0].total == 5
    assert comparisons[0].acceptance_rate == Decimal("0.6")


def test_constant_default_samples_is_used_for_accepted_only_records():
    comparisons = compareLanguageAcceptanceRates([run("r1", {"language": "x", "accepted": 1})])
    assert comparisons[0].runs[0].total == DEFAULT_SAMPLES_PER_LANGUAGE == 100
    assert comparisons[0].acceptance_rate == Decimal("0.01")


def test_extra_record_fields_are_ignored_and_inputs_not_mutated():
    runs = [
        run("r1", rec("py", 3, 4, secret="sk-test", notes=[1, 2]), private=True),
        run("r2", rec("py", 2, 4)),
    ]
    before = copy.deepcopy(runs)
    comparisons = compareLanguageAcceptanceRates(runs)
    assert runs == before
    assert "sk-test" not in repr([c.to_dict() for c in comparisons])
    assert "private" not in repr([c.to_dict() for c in comparisons])


def test_deterministic_for_identical_inputs():
    first = compareLanguageAcceptanceRates(BASE_RUNS)
    second = compareLanguageAcceptanceRates(copy.deepcopy(BASE_RUNS))
    assert first == second
    assert [c.to_dict() for c in first] == [c.to_dict() for c in second]


def test_snake_case_alias_returns_the_same_result():
    assert compare_language_acceptance_rates(BASE_RUNS) == compareLanguageAcceptanceRates(BASE_RUNS)


def test_rank_is_consistent_with_list_position():
    comparisons = compareLanguageAcceptanceRates(
        [
            run("r1", rec("a", 1, 4), rec("b", 3, 4), rec("c", 2, 4)),
            run("r2", rec("a", 4, 4), rec("b", 1, 4)),
        ]
    )
    assert [c.rank for c in comparisons] == list(range(1, len(comparisons) + 1))
    rates = [c.source_rate for c in comparisons]
    assert rates == sorted(rates, reverse=True)


def test_acceptance_rate_with_zero_pooled_samples_is_none():
    # One run with zero samples only: pooled rate is None; ranks last.
    comparisons = compareLanguageAcceptanceRates(
        [run("r1", rec("zero", 0, 0)), run("r2", rec("one", 1, 1))]
    )
    result = by_language(comparisons)
    assert result["zero"].acceptance_rate is None
    assert result["zero"].rank == 2
    assert result["zero"].trend is None


# -------------------------------------------------------------------- errors


@pytest.mark.parametrize("runs", [None, 5, 4.2, True, "abc", b"bytes", {"a", "b"}, frozenset({"a"})])
def test_rejects_non_iterable_or_unordered_runs(runs):
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates(runs)


@pytest.mark.parametrize("item", [None, 1, 2.5, "text", True, [1, 2], ("a", "b"), {"a", "b"}])
def test_rejects_non_run_items(item):
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates([item])


def test_rejects_mapping_run_values_that_are_not_runs():
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates({"a": None})
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates({"a": 42})
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates({"a": "not a run"})
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates({"a": {1, 2}})


@pytest.mark.parametrize("run_id", [None, 5, 1.0, True, "", "   ", "\t\n"])
def test_rejects_missing_blank_or_non_string_run_ids(run_id):
    with pytest.raises(ValueError):
        compareLanguageAcceptanceRates([{"run_id": run_id, "languages": []}])


def test_rejects_missing_run_id_field():
    with pytest.raises(ValueError, match="run_id"):
        compareLanguageAcceptanceRates([{"languages": []}])


def test_rejects_non_string_runs_mapping_key():
    with pytest.raises(ValueError, match="run_id"):
        compareLanguageAcceptanceRates({5: {"languages": []}})
    with pytest.raises(ValueError, match="run_id"):
        compareLanguageAcceptanceRates({" ": {"languages": []}})


def test_rejects_duplicate_run_ids_after_stripping():
    with pytest.raises(ValueError, match="duplicate run_id"):
        compareLanguageAcceptanceRates(
            [run("r1", rec("py", 1, 2)), {"run_id": " r1 ", "languages": [rec("py", 1, 2)]}]
        )


def test_rejects_missing_or_malformed_languages_container():
    with pytest.raises(ValueError, match="languages"):
        compareLanguageAcceptanceRates([{"run_id": "r1"}])
    for bad in (None, "abc", b"x", 5, 1.5, True, {"go", "rust"}):
        with pytest.raises(TypeError):
            compareLanguageAcceptanceRates([{"run_id": "r1", "languages": bad}])


@pytest.mark.parametrize("record", [None, 5, 1.5, "py", True, [1, 2], ("py", 1, 2)])
def test_rejects_non_mapping_language_records(record):
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates([run("r1", record)])


@pytest.mark.parametrize("language", [None, 5, 1.0, True, "", "   "])
def test_rejects_missing_blank_or_non_string_language(language):
    with pytest.raises(ValueError):
        compareLanguageAcceptanceRates([run("r1", {"language": language, "accepted": 1, "total": 2})])


def test_rejects_missing_language_field_in_sequence_record():
    with pytest.raises(ValueError, match="language"):
        compareLanguageAcceptanceRates([run("r1", {"accepted": 1, "total": 2})])


@pytest.mark.parametrize("bad_key", [5, None, True, "  "])
def test_rejects_bad_language_keys_in_a_mapping_container(bad_key):
    with pytest.raises(ValueError):
        compareLanguageAcceptanceRates(
            [{"run_id": "r1", "languages": {bad_key: {"accepted": 1, "total": 2}}}]
        )


def test_rejects_mapping_container_value_that_is_not_a_record():
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates([{"run_id": "r1", "languages": {"py": 1}}])
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates([{"run_id": "r1", "languages": {"py": None}}])
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates([{"run_id": "r1", "languages": {"py": "1/2"}}])


def test_rejects_record_stating_no_counts():
    with pytest.raises(ValueError, match="accepted"):
        compareLanguageAcceptanceRates([run("r1", {"language": "py"})])


@pytest.mark.parametrize("field", ["accepted", "total", "samples"])
@pytest.mark.parametrize("value", [-1, -100])
def test_rejects_negative_counts(field, value):
    record = {"language": "py", "accepted": 0, "total": 4, field: value}
    with pytest.raises(ValueError):
        compareLanguageAcceptanceRates([run("r1", record)])


@pytest.mark.parametrize("field", ["accepted", "total", "samples"])
@pytest.mark.parametrize("value", [True, False, 1.0, "1", None, [1]])
def test_rejects_wrongly_typed_counts(field, value):
    record = {"language": "py", "accepted": 0, "total": 4, field: value}
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates([run("r1", record)])


def test_rejects_accepted_greater_than_total():
    with pytest.raises(ValueError, match="exceeds total"):
        compareLanguageAcceptanceRates([run("r1", rec("py", 5, 4))])
    with pytest.raises(ValueError, match="exceeds total"):
        compareLanguageAcceptanceRates([{"run_id": "r1", "languages": {"py": {"accepted": 2, "total": 1}}}])


def test_rejects_disagreeing_total_and_samples():
    with pytest.raises(ValueError, match="disagree"):
        compareLanguageAcceptanceRates(
            [run("r1", {"language": "py", "accepted": 1, "total": 3, "samples": 4})]
        )


def test_matching_total_and_samples_are_accepted():
    comparison = compareLanguageAcceptanceRates(
        [run("r1", {"language": "py", "accepted": 1, "total": 4, "samples": 4})]
    )[0]
    assert comparison.total_samples == 4
    assert comparison.acceptance_rate == Decimal("0.25")


def test_rejects_bool_counts_despite_bool_being_an_int_subclass():
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates([run("r1", {"language": "py", "accepted": True, "total": 2})])
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates([run("r1", {"language": "py", "accepted": 1, "total": True})])


def test_accepts_total_and_samples_aliases_together_when_consistent():
    comparison = compareLanguageAcceptanceRates(
        [run("r1", {"language": "py", "accepted": 1, "total": 4, "samples": 4})]
    )[0]
    assert comparison.total_samples == 4


def test_rejects_non_run_values_in_a_runs_mapping():
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates({"r1": "nope"})
    with pytest.raises(TypeError):
        compareLanguageAcceptanceRates({"r1": 7})


def test_invalid_input_raises_before_any_result_is_returned():
    runs = [run("r1", rec("py", 2, 4)), run("r2", rec("py", 1, 2), rec("bad", 3, 1))]
    with pytest.raises(ValueError):
        compareLanguageAcceptanceRates(runs)
    # The valid run is still usable and unchanged after the error.
    assert compareLanguageAcceptanceRates(runs[:1])[0].acceptance_rate == Decimal("0.5")
    assert runs == [run("r1", rec("py", 2, 4)), run("r2", rec("py", 1, 2), rec("bad", 3, 1))]
