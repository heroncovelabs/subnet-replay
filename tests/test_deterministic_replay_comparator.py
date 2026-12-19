import dataclasses
import hashlib
import json
import math

import pytest

from subnet_replay.deterministic_replay_comparator import (
    BASE_DURATION_BUCKET_MS,
    DEFAULT_VOLATILE_KEYS,
    ReplayComparison,
    compare_deterministic_replays,
    duration_bucket_for_ms,
    normalize_output_digest,
)


def run(*steps):
    return {"steps": list(steps)}


def step(key, exit_code=0, output=None, duration_ms=5.0, **extra):
    data = {"step_key": key, "exit_code": exit_code, "duration_ms": duration_ms}
    if output is not None:
        data["output"] = output
    data.update(extra)
    return data


def baseline_run():
    return run(
        step("a", 0, {"status": "ok", "value": 1}, 5.0),
        step("b", 0, {"items": [1, 2, 3]}, 25.0),
        step("c", 1, "boom", 300.0),
        step("d", 0, "done", 7.5),
    )


def digest_of(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


# --- happy paths ------------------------------------------------------------


def test_identical_runs_report_no_divergence():
    base = baseline_run()
    comparison = compare_deterministic_replays(base, baseline_run())
    assert isinstance(comparison, ReplayComparison)
    assert comparison.identical is True
    assert comparison.identical_steps == ("a", "b", "c", "d")
    assert comparison.divergent_steps == ()
    assert comparison.first_divergence_index is None
    assert comparison.similarity_pct == 100.0
    assert comparison.identical_step_count == 4
    assert comparison.divergent_step_count == 0
    assert comparison.divergent_details == ()


def test_accepts_bare_step_sequences_as_well_as_mappings():
    base = [step("a", 0, "x", 1.0), step("b", 0, "y", 2.0)]
    cand = [step("a", 0, "x", 1.0), step("b", 0, "y", 2.0)]
    assert compare_deterministic_replays(base, cand).identical is True
    assert compare_deterministic_replays({"steps": base}, {"steps": cand}).identical is True
    assert compare_deterministic_replays(base, {"steps": cand}).identical is True


def test_output_key_order_does_not_matter():
    base = run(step("a", 0, {"x": 1, "y": {"p": True, "q": None}}))
    cand = run(step("a", 0, {"y": {"q": None, "p": True}, "x": 1}))
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.identical is True
    assert comparison.similarity_pct == 100.0


def test_output_sequence_order_is_significant():
    base = run(step("a", 0, [1, 2]))
    cand = run(step("a", 0, [2, 1]))
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.identical is False
    assert comparison.divergent_steps == ("a",)
    assert comparison.divergent_details[0]["mismatched_fields"] == ["output_digest"]


def test_trailing_whitespace_is_normalized_before_digesting():
    base = run(step("a", 0, "line one   \nline two\t\n"))
    cand = run(step("a", 0, "line one\nline two"))
    assert compare_deterministic_replays(base, cand).identical is True


def test_json_text_output_is_canonicalized():
    base = run(step("a", 0, '{"b": 2, "a": 1}'))
    cand = run(step("a", 0, {"a": 1, "b": 2}))
    assert compare_deterministic_replays(base, cand).identical is True
    assert normalize_output_digest('{"b": 2, "a": 1}') == normalize_output_digest({"a": 1, "b": 2})


def test_volatile_top_level_keys_are_ignored():
    base = run(step("a", 0, {"kind": "quote", "timestamp_utc": "2026-01-01T00:00:00Z", "duration_ms": 4.2}))
    cand = run(step("a", 0, {"kind": "quote", "timestamp_utc": "2026-02-02T00:00:00Z", "duration_ms": 9.9}))
    assert compare_deterministic_replays(base, cand).identical is True
    assert "timestamp_utc" in DEFAULT_VOLATILE_KEYS and "duration_ms" in DEFAULT_VOLATILE_KEYS


def test_volatile_keys_are_only_dropped_at_the_top_level():
    base = run(step("a", 0, {"nested": {"timestamp": "t1"}}))
    cand = run(step("a", 0, {"nested": {"timestamp": "t2"}}))
    assert compare_deterministic_replays(base, cand).identical is False


def test_custom_volatile_keys():
    base = {"x": 1, "noise": "a"}
    cand = {"x": 1, "noise": "b"}
    assert normalize_output_digest(base) != normalize_output_digest(cand)
    assert normalize_output_digest(base, volatile_keys=frozenset({"noise"})) == normalize_output_digest(
        cand, volatile_keys=frozenset({"noise"})
    )


def test_exit_code_change_is_reported():
    base = run(step("a", 0, "x"), step("b", 0, "y"))
    cand = run(step("a", 0, "x"), step("b", 2, "y"))
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.identical_steps == ("a",)
    assert comparison.divergent_steps == ("b",)
    assert comparison.first_divergence_index == 1
    assert comparison.similarity_pct == 50.0
    assert comparison.divergent_details[0]["reason"] == "mismatch"
    assert comparison.divergent_details[0]["mismatched_fields"] == ["exit_code"]


def test_output_digest_change_is_reported():
    base = run(step("a", 0, "x"), step("b", 0, "y"))
    cand = run(step("a", 0, "x"), step("b", 0, "z"))
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.divergent_steps == ("b",)
    assert comparison.divergent_details[0]["mismatched_fields"] == ["output_digest"]


def test_duration_bucket_change_is_reported():
    base = run(step("a", 0, "x", 4.0), step("b", 0, "y", 12.0))
    cand = run(step("a", 0, "x", 9.99), step("b", 0, "y", 18.0))
    # 4 ms and 9.99 ms are both bucket 0; 12 ms and 18 ms are both bucket 1.
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.identical is True


def test_duration_change_across_bucket_edge_diverges():
    base = run(step("a", 0, "x", 12.0))
    cand = run(step("a", 0, "x", 25.0))
    # 12 ms is bucket 1 while 25 ms is bucket 2.
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.divergent_steps == ("a",)
    assert comparison.divergent_details[0]["mismatched_fields"] == ["duration_bucket"]


def test_duration_crossing_bucket_boundary_diverges():
    base = run(step("a", 0, "x", 9.999), step("b", 0, "y", 20.0))
    cand = run(step("a", 0, "x", 10.001), step("b", 0, "y", 21.0))
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.divergent_steps == ("a",)
    assert comparison.first_divergence_index == 0
    assert comparison.divergent_details[0]["mismatched_fields"] == ["duration_bucket"]
    assert comparison.similarity_pct == 50.0


def test_multiple_field_mismatches_are_all_reported_in_order():
    base = run(step("a", 0, {"k": 1}, 1.0))
    cand = run(step("a", 3, {"k": 2}, 500.0))
    detail = compare_deterministic_replays(base, cand).divergent_details[0]
    assert detail["mismatched_fields"] == ["exit_code", "output_digest", "duration_bucket"]
    assert detail["baseline_step_key"] == "a" and detail["candidate_step_key"] == "a"


def test_first_divergence_is_the_lowest_divergent_index():
    base = run(step("a"), step("b"), step("c"), step("d"))
    cand = run(step("a"), step("b", exit_code=1), step("c"), step("d", exit_code=1))
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.first_divergence_index == 1
    assert comparison.divergent_steps == ("b", "d")
    assert [d["index"] for d in comparison.divergent_details] == [1, 3]


def test_similarity_percent_is_rounded_to_two_places():
    base = run(step("a"), step("b"), step("c"))
    cand = run(step("a"), step("b", exit_code=1), step("c"))
    # 2 identical of 3 compared -> 66.666... -> 66.67
    assert compare_deterministic_replays(base, cand).similarity_pct == 66.67
    base = run(*(step(f"s{i}") for i in range(7)))
    cand = run(*(step(f"s{i}", exit_code=int(i == 0)) for i in range(7)))
    # 6 identical of 7 -> 85.714... -> 85.71
    assert compare_deterministic_replays(base, cand).similarity_pct == 85.71


def test_similarity_is_symmetric_for_equal_length_runs():
    base = run(step("a"), step("b"), step("c"))
    cand = run(step("a"), step("b", exit_code=1), step("c"))
    assert compare_deterministic_replays(base, cand).similarity_pct == compare_deterministic_replays(cand, base).similarity_pct


# --- precomputed digests and buckets ---------------------------------------


def test_output_digest_may_be_supplied_directly():
    raw = {"status": "ok", "value": 1}
    expected = normalize_output_digest(raw)
    base = {"steps": [{"step_key": "a", "exit_code": 0, "output_digest": expected, "duration_ms": 5.0}]}
    cand = run(step("a", 0, raw, 6.0))
    assert compare_deterministic_replays(base, cand).identical is True
    other = {"steps": [{"step_key": "a", "exit_code": 0, "output_digest": "0" * 64, "duration_ms": 5.0}]}
    comparison = compare_deterministic_replays(other, run(step("a", 0, raw, 5.0)))
    assert comparison.divergent_details[0]["mismatched_fields"] == ["output_digest"]


def test_precomputed_duration_bucket_may_be_supplied():
    base = {"steps": [{"step_key": "a", "exit_code": 0, "output": "x", "duration_bucket": 2}]}
    cand = run(step("a", 0, "x", 35.0))
    assert compare_deterministic_replays(base, cand).identical is True
    cand_bad = run(step("a", 0, "x", 60.0))
    comparison = compare_deterministic_replays(base, cand_bad)
    assert comparison.divergent_details[0]["mismatched_fields"] == ["duration_bucket"]


def test_duration_bucket_compared_against_missing_facet_is_mismatch():
    base = run({"step_key": "a", "exit_code": 0})
    cand = run(step("a", 0, None, None) | {"duration_ms": 50.0})
    cand["steps"][0].pop("duration_ms")
    cand["steps"][0]["duration_bucket"] = 3
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.divergent_steps == ("a",)
    assert comparison.divergent_details[0]["mismatched_fields"] == ["duration_bucket"]


def test_inconsistent_output_digest_is_rejected():
    bad = run(step("a", 0, {"x": 1}, output_digest=digest_of({"x": 2})))
    with pytest.raises(ValueError, match="output_digest"):
        compare_deterministic_replays(bad, run(step("a", 0, {"x": 1})))


def test_consistent_output_digest_is_accepted():
    raw = {"x": 1}
    good = run(step("a", 0, raw, output_digest=digest_of(raw)))
    assert compare_deterministic_replays(good, run(step("a", 0, raw))).identical is True


def test_inconsistent_duration_bucket_is_rejected():
    bad = run(step("a", 0, "x", 25.0, duration_bucket=0))
    with pytest.raises(ValueError, match="duration_bucket"):
        compare_deterministic_replays(bad, run(step("a", 0, "x", 25.0)))
    good = run(step("a", 0, "x", 25.0, duration_bucket=2))
    assert compare_deterministic_replays(good, run(step("a", 0, "x", 25.0))).identical is True


# --- duration bucket scale --------------------------------------------------


@pytest.mark.parametrize(
    "duration_ms, bucket",
    [
        (0, 0),
        (0.0, 0),
        (9.999999, 0),
        (10.0, 1),
        (10.000001, 1),
        (19.999, 1),
        (20.0, 2),
        (39.9, 2),
        (40.0, 3),
        (80.0, 4),
        (160.0, 5),
        (1000.0, 7),
    ],
)
def test_duration_bucket_boundaries(duration_ms, bucket):
    assert duration_bucket_for_ms(duration_ms) == bucket
    assert duration_bucket_for_ms(duration_ms, base_ms=BASE_DURATION_BUCKET_MS) == bucket


def test_duration_bucket_large_values_and_custom_base():
    assert duration_bucket_for_ms(10.0 * 2 ** 52) == 53
    assert duration_bucket_for_ms(5.0, base_ms=5.0) == 1
    assert duration_bucket_for_ms(4.999, base_ms=5.0) == 0
    assert duration_bucket_for_ms(20.0, base_ms=5.0) == 3


@pytest.mark.parametrize("bad", [-1, -0.001, math.inf, math.nan])
def test_duration_bucket_rejects_invalid_numbers(bad):
    with pytest.raises(ValueError):
        duration_bucket_for_ms(bad)


@pytest.mark.parametrize("bad", [True, "10", None])
def test_duration_bucket_rejects_non_numbers(bad):
    with pytest.raises(TypeError):
        duration_bucket_for_ms(bad)


@pytest.mark.parametrize("bad", [0, -5, math.inf, math.nan])
def test_custom_duration_bucket_width_must_be_positive_finite(bad):
    with pytest.raises(ValueError):
        compare_deterministic_replays(run(), run(), duration_bucket_ms=bad)


@pytest.mark.parametrize("bad", [True, "10", None])
def test_custom_duration_bucket_width_must_be_number(bad):
    with pytest.raises(TypeError):
        compare_deterministic_replays(run(), run(), duration_bucket_ms=bad)


def test_custom_bucket_width_changes_what_counts_as_identical():
    base = run(step("a", 0, "x", 4.0))
    cand = run(step("a", 0, "x", 8.0))
    # Default 10 ms buckets: both in bucket 0. With 5 ms buckets: 4 ms is bucket 0, 8 ms is bucket 1.
    assert compare_deterministic_replays(base, cand).divergent_steps == ()
    comparison = compare_deterministic_replays(base, cand, duration_bucket_ms=5.0)
    assert comparison.divergent_steps == ("a",)
    assert comparison.divergent_details[0]["mismatched_fields"] == ["duration_bucket"]


# --- length differences and missing/extra steps ----------------------------


def test_missing_candidate_step_is_divergent():
    base = run(step("a"), step("b"), step("c"))
    cand = run(step("a"), step("b"))
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.identical_steps == ("a", "b")
    assert comparison.divergent_steps == ("c",)
    assert comparison.first_divergence_index == 2
    assert comparison.divergent_details == (
        {
            "index": 2,
            "reason": "missing_candidate",
            "baseline_step_key": "c",
            "candidate_step_key": None,
            "mismatched_fields": [],
        },
    )
    assert comparison.similarity_pct == 66.67


def test_extra_candidate_step_is_divergent():
    base = run(step("a"), step("b"))
    cand = run(step("a"), step("b"), step("c"))
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.identical_steps == ("a", "b")
    assert comparison.divergent_steps == ("c",)
    assert comparison.first_divergence_index == 2
    assert comparison.divergent_details[0]["reason"] == "unexpected"
    assert comparison.divergent_details[0]["baseline_step_key"] is None
    assert comparison.divergent_details[0]["candidate_step_key"] == "c"
    assert comparison.similarity_pct == 66.67


def test_different_step_keys_at_same_index_diverges_and_lists_both():
    base = run(step("a"), step("b"))
    cand = run(step("a"), step("b-renamed"))
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.identical_steps == ("a",)
    assert comparison.divergent_steps == ("b", "b-renamed")
    detail = comparison.divergent_details[0]
    assert detail["mismatched_fields"][0] == "step_key"
    assert detail["baseline_step_key"] == "b" and detail["candidate_step_key"] == "b-renamed"


def test_reordered_steps_are_positional_divergences():
    base = run(step("a", 0, "aa"), step("b", 0, "bb"))
    cand = run(step("b", 0, "bb"), step("a", 0, "aa"))
    comparison = compare_deterministic_replays(base, cand)
    assert comparison.identical_steps == ()
    assert comparison.divergent_steps == ("a", "b")
    assert comparison.first_divergence_index == 0
    assert comparison.similarity_pct == 0.0


def test_both_runs_empty_are_identical():
    comparison = compare_deterministic_replays({"steps": ()}, {"steps": []})
    assert comparison.identical is True
    assert comparison.identical_steps == ()
    assert comparison.divergent_steps == ()
    assert comparison.first_divergence_index is None
    assert comparison.similarity_pct == 100.0


def test_empty_baseline_against_steps():
    comparison = compare_deterministic_replays([], run(step("a"), step("b")))
    assert comparison.identical is False
    assert comparison.identical_steps == ()
    assert comparison.divergent_steps == ("a", "b")
    assert comparison.first_divergence_index == 0
    assert comparison.similarity_pct == 0.0
    assert [d["reason"] for d in comparison.divergent_details] == ["unexpected", "unexpected"]


def test_steps_against_empty_candidate():
    comparison = compare_deterministic_replays(run(step("a")), [])
    assert comparison.divergent_steps == ("a",)
    assert comparison.first_divergence_index == 0
    assert comparison.divergent_details[0]["reason"] == "missing_candidate"
    assert comparison.similarity_pct == 0.0


# --- determinism, immutability and serialization ----------------------------


def test_result_does_not_depend_on_mapping_key_order_or_input_mutation():
    base = run(step("a", 0, {"z": 1, "a": {"y": 2, "x": 3}}, 5.0))
    cand = run(step("a", 0, {"a": {"x": 3, "y": 2}, "z": 1}, 7.0))
    snapshot = json.dumps([base, cand], sort_keys=True)
    first = compare_deterministic_replays(base, cand)
    second = compare_deterministic_replays(base, cand)
    assert first == second
    assert first.to_json() == second.to_json()
    assert json.dumps([base, cand], sort_keys=True) == snapshot


def test_identical_steps_are_reported_in_sorted_order():
    base = run(step("z"), step("m"), step("a"))
    comparison = compare_deterministic_replays(base, run(step("z"), step("m"), step("a")))
    assert comparison.identical_steps == ("a", "m", "z")


def test_to_dict_and_to_json_round_trip():
    base = run(step("a"), step("b"))
    cand = run(step("a"), step("b", exit_code=1))
    comparison = compare_deterministic_replays(base, cand)
    data = comparison.to_dict()
    assert data == {
        "identical": False,
        "identical_steps": ["a"],
        "divergent_steps": ["b"],
        "first_divergence_index": 1,
        "similarity_pct": 50.0,
        "divergent_details": [
            {
                "index": 1,
                "reason": "mismatch",
                "baseline_step_key": "b",
                "candidate_step_key": "b",
                "mismatched_fields": ["exit_code"],
            }
        ],
    }
    text = comparison.to_json()
    assert text.endswith("\n")
    assert json.loads(text) == data
    assert list(json.loads(text)) == sorted(data)


def test_comparison_is_frozen():
    comparison = compare_deterministic_replays(run(), run())
    assert dataclasses.is_dataclass(comparison)
    with pytest.raises(dataclasses.FrozenInstanceError):
        comparison.similarity_pct = 0.0
    with pytest.raises(AttributeError):
        comparison.divergent_steps = ("x",)


def test_missing_optional_facets_default_to_none():
    base = run({"step_key": "a"})
    cand = run({"step_key": "a", "exit_code": None, "duration_ms": None, "output": None})
    assert compare_deterministic_replays(base, cand).identical is True


# --- output normalization ---------------------------------------------------


def test_normalize_output_digest_is_sha256_of_canonical_json():
    value = {"b": [1, 2], "a": "x"}
    expected = hashlib.sha256(b'{"a":"x","b":[1,2]}').hexdigest()
    assert normalize_output_digest(value) == expected
    assert len(expected) == 64


def test_normalize_output_digest_distinguishes_types():
    assert normalize_output_digest(1) != normalize_output_digest("1")
    assert normalize_output_digest(None) == digest_of(None)
    assert normalize_output_digest('"quoted"') == digest_of("quoted")
    assert normalize_output_digest({"a": 1}) != normalize_output_digest([["a", 1]])
    assert normalize_output_digest(True) != normalize_output_digest(1)
    assert normalize_output_digest(0) != normalize_output_digest(False)


def test_normalize_output_digest_handles_scalars_and_empty_containers():
    assert normalize_output_digest(3.5) == digest_of(3.5)
    assert normalize_output_digest("plain text") == digest_of("plain text")
    assert normalize_output_digest({}) == digest_of({})
    assert normalize_output_digest([]) == digest_of([])
    assert normalize_output_digest({"k": None}) == digest_of({"k": None})


def test_normalize_output_digest_ignores_only_trailing_whitespace():
    assert normalize_output_digest("a  b") != normalize_output_digest("a b")
    assert normalize_output_digest("a\r\n") == normalize_output_digest("a")
    assert normalize_output_digest("  a") != normalize_output_digest("a")


def test_normalize_output_digest_rejects_non_json_values():
    with pytest.raises(TypeError):
        normalize_output_digest({1: "int key"})
    with pytest.raises(TypeError):
        normalize_output_digest(math.nan)
    with pytest.raises(TypeError):
        normalize_output_digest(math.inf)
    with pytest.raises(TypeError):
        normalize_output_digest(object())
    with pytest.raises(TypeError):
        normalize_output_digest({b"bytes": 1})


def test_normalize_output_digest_rejects_bad_volatile_key_set():
    with pytest.raises(TypeError):
        normalize_output_digest({"a": 1}, volatile_keys=["a"])
    with pytest.raises(TypeError):
        normalize_output_digest({"a": 1}, volatile_keys="a")
    with pytest.raises(TypeError):
        normalize_output_digest({"a": 1}, volatile_keys={1})


# --- malformed inputs -------------------------------------------------------


@pytest.mark.parametrize(
    "bad, error",
    [
        (None, TypeError),
        ("steps", TypeError),
        (12, TypeError),
        ({"missing_steps": []}, ValueError),
        ({"steps": "abc"}, TypeError),
        ({"steps": {"a": 1}}, TypeError),
        ({"steps": [1]}, TypeError),
        ({"steps": [step("")]}, ValueError),
        ({"steps": [{"exit_code": 0}]}, ValueError),
        ({"steps": [{"step_key": 5}]}, ValueError),
        ({"steps": [step("a"), step("a")]}, ValueError),
        ({"steps": [step("a", exit_code="0")]}, ValueError),
        ({"steps": [step("a", exit_code=True)]}, ValueError),
        ({"steps": [step("a", exit_code=0.0)]}, ValueError),
        ({"steps": [step("a", exit_code=1, output_digest="")]}, ValueError),
        ({"steps": [step("a", exit_code=1, output_digest=123)]}, ValueError),
        ({"steps": [step("a", duration_ms=-1)]}, ValueError),
        ({"steps": [step("a", duration_ms=math.nan)]}, ValueError),
        ({"steps": [step("a", duration_ms=math.inf)]}, ValueError),
        ({"steps": [step("a", duration_ms="5")]}, ValueError),
        ({"steps": [step("a", duration_ms=True)]}, ValueError),
        ({"steps": [step("a", duration_bucket=-1)]}, ValueError),
        ({"steps": [step("a", duration_bucket=True)]}, ValueError),
        ({"steps": [step("a", duration_bucket=1.5)]}, ValueError),
        ({"steps": [step("a", output={1: "bad"})]}, ValueError),
    ],
)
def test_malformed_runs_are_rejected_on_either_side(bad, error):
    good = run(step("a"))
    with pytest.raises(error):
        compare_deterministic_replays(bad, good)
    with pytest.raises(error):
        compare_deterministic_replays(good, bad)


def test_duplicate_step_keys_in_different_runs_are_symmetric():
    dupe = run(step("a"), step("a"))
    with pytest.raises(ValueError, match="duplicate"):
        compare_deterministic_replays(dupe, run())
    with pytest.raises(ValueError, match="duplicate"):
        compare_deterministic_replays(run(), dupe)


def test_non_finite_output_float_is_rejected():
    with pytest.raises(ValueError):
        compare_deterministic_replays(run(step("a", 0, math.inf)), run(step("a", 0, 1.0)))
    with pytest.raises(ValueError):
        compare_deterministic_replays(run(step("a", 0, [math.nan])), run(step("a", 0, [1.0])))
