"""Unit tests for the golden replay output hash verifier (pytest, stdlib only)."""
import copy
import dataclasses
import hashlib
import json
import math
from types import MappingProxyType

import pytest

from subnet_replay.replay_golden_hash_verifier import (
    DEFAULT_IGNORE_FIELDS,
    DIFF_TEXT_LIMIT,
    GOLDEN_ALGORITHM,
    GOLDEN_VERSION,
    CanonicalJsonError,
    FieldDiff,
    GoldenHashVerification,
    build_golden_snapshot,
    canonical_hash,
    canonical_json,
    format_path,
    is_valid_digest,
    normalize_canonical_json,
    verify_replay_output,
)

CONTRACT_DIGEST = hashlib.sha256(b'{"a":1,"b":[2,3]}').hexdigest()


def sha_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_only(digest=CONTRACT_DIGEST):
    return {"digest": digest}


# --- canonical JSON normalization (pure functions) --------------------------


def test_canonical_json_is_compact_sorted_and_byte_stable():
    text = canonical_json({"b": [2, 3], "a": 1})
    assert text == '{"a":1,"b":[2,3]}'
    assert text == canonical_json({"a": 1, "b": [2, 3]})
    assert sha_of(text) == CONTRACT_DIGEST


def test_canonical_hash_matches_sha256_of_canonical_json():
    value = {"z": "last", "a": {"nested": [True, None, 1.5]}}
    assert canonical_hash(value) == sha_of(canonical_json(value))
    assert len(canonical_hash(value)) == 64


def test_canonical_hash_keeps_utf8_without_ascii_escaping():
    text = '{"name":"café"}'
    assert canonical_json({"name": "café"}) == text
    assert canonical_hash({"name": "café"}) == sha_of(text)


def test_normalization_sorts_keys_at_every_depth():
    value = {"b": {"y": 1, "x": 2}, "a": {"w": 3}}
    normalized = normalize_canonical_json(value)
    assert normalized == {"a": {"w": 3}, "b": {"x": 2, "y": 1}}
    assert list(normalized) == ["a", "b"]
    assert list(normalized["b"]) == ["x", "y"]


def test_sequence_order_is_preserved_and_tuples_become_lists():
    assert normalize_canonical_json([3, 1, 2]) == [3, 1, 2]
    assert normalize_canonical_json((1, {"b": 2, "a": 1})) == [1, {"a": 1, "b": 2}]
    assert isinstance(normalize_canonical_json((1, 2)), list)
    assert canonical_json((3, 1, 2)) == "[3,1,2]"


def test_strings_are_text_not_sequences():
    assert normalize_canonical_json("ab") == "ab"
    assert canonical_json("ab") == '"ab"'
    assert canonical_json("a") != canonical_json(["a"])


def test_scalars_normalize_to_themselves():
    for value in (None, True, False, 0, 7, -3, 1.5, "text", "", 10**30):
        assert normalize_canonical_json(value) == value
        assert canonical_json(value) == json.dumps(value)


def test_negative_zero_normalizes_to_zero():
    assert normalize_canonical_json(-0.0) == 0
    assert canonical_json(-0.0) == "0"
    assert canonical_json(0.0) == "0"
    assert canonical_hash(-0.0) == canonical_hash(0)


def test_int_and_float_spellings_have_distinct_digests():
    assert canonical_json(1) == "1"
    assert canonical_json(1.0) == "1.0"
    assert canonical_hash(1) != canonical_hash(1.0)


def test_distinct_types_hash_differently():
    assert canonical_hash(1) != canonical_hash("1")
    assert canonical_hash(True) != canonical_hash(1)
    assert canonical_hash(0) != canonical_hash(False)
    assert canonical_hash(None) != canonical_hash("null")
    assert canonical_hash({"a": 1}) != canonical_hash([["a", 1]])


def test_text_lines_lose_trailing_whitespace_only():
    assert normalize_canonical_json("a\r\nb  \n") == "a\nb"
    assert normalize_canonical_json("  lead") == "  lead"
    assert canonical_hash("a  b") != canonical_hash("a b")
    assert canonical_hash("a  ") == canonical_hash("a")


def test_json_text_is_canonicalized_as_text_not_expanded():
    assert normalize_canonical_json('{"b": 2, "a": 1}') == '{"a":1,"b":2}'
    assert canonical_hash('{"b": 2, "a": 1}') == canonical_hash('{"a":1,"b":2}')
    assert canonical_hash('{"a":1}') != canonical_hash({"a": 1})
    assert canonical_hash('[1, {"b": 2, "a": 1}]') == canonical_hash('[1, {"a": 1, "b": 2}]')
    # A JSON string literal stays text: it is not unwrapped into its content.
    assert normalize_canonical_json('"quoted"') == '"quoted"'
    assert canonical_hash('"quoted"') != canonical_hash("quoted")
    assert canonical_hash('"a\\nb  "') == canonical_hash('"a\\nb"')


def test_embedded_json_text_canonicalizes_nested_strings_one_level_per_parse():
    assert normalize_canonical_json('{"a": "x  "}') == '{"a":"x"}'
    assert normalize_canonical_json('[1, "y  "]') == '[1,"y"]'
    assert normalize_canonical_json('{"a": "{\\"b\\": 1}"}') == '{"a":"{\\"b\\":1}"}'
    assert normalize_canonical_json('{"a": -0.0}') == '{"a":0}'
    assert normalize_canonical_json('"a\\nb  "') == '"a\\nb"'


def test_text_that_only_resembles_json_is_kept_stripped():
    assert normalize_canonical_json("1") == "1"
    assert canonical_hash("1") != canonical_hash(1)
    assert normalize_canonical_json("{not json") == "{not json"
    assert normalize_canonical_json("NaN") == "NaN"
    assert normalize_canonical_json("Infinity") == "Infinity"
    assert normalize_canonical_json("[1, 2") == "[1, 2"


def test_whitespace_only_text_keeps_its_newlines():
    assert normalize_canonical_json("  \n  ") == "\n"
    assert normalize_canonical_json("a\n   \nb") == "a\n\nb"


def test_normalization_is_idempotent():
    value = {"b": {"z": [1, (2, 3)]}, "a": '{"y": 2, "x": 1}', "c": "line  \n"}
    once = normalize_canonical_json(value)
    assert normalize_canonical_json(once) == once
    assert canonical_json(once) == canonical_json(value)


def test_normalization_does_not_mutate_input():
    value = {"b": [3, 2, 1], "a": {"nested": "text  "}}
    before = copy.deepcopy(value)
    normalize_canonical_json(value)
    canonical_hash(value)
    assert value == before
    assert isinstance(value["b"], list)


def test_volatile_keys_are_dropped_at_top_level_only():
    value = {"b": 1, "keep": {"b": 1}, "a": 2}
    assert normalize_canonical_json(value, volatile_keys=("b",)) == {"keep": {"b": 1}, "a": 2}
    assert list(normalize_canonical_json(value, volatile_keys=["b"])) == ["a", "keep"]
    assert canonical_hash({"a": 1, "b": 2}, volatile_keys=("b",)) == canonical_hash({"a": 1})


def test_volatile_keys_accept_iterables_and_none():
    value = {"ts": 1, "req": 2, "keep": 3}
    expected = normalize_canonical_json(value, volatile_keys=("ts", "req"))
    assert normalize_canonical_json(value, volatile_keys=iter(["ts", "req"])) == expected
    assert normalize_canonical_json(value, volatile_keys={"ts", "req"}) == expected
    assert normalize_canonical_json(value, volatile_keys=None) == normalize_canonical_json(value)


def test_volatile_keys_do_not_protect_non_volatile_children():
    with pytest.raises(CanonicalJsonError):
        normalize_canonical_json({"outer": {"volatile": object()}}, volatile_keys=("volatile",))
    assert normalize_canonical_json({"volatile": object()}, volatile_keys=("volatile",)) == {}


def test_mapping_proxies_are_accepted():
    value = MappingProxyType({"b": MappingProxyType({"y": 1, "x": 2}), "a": 1})
    assert normalize_canonical_json(value) == {"a": 1, "b": {"x": 2, "y": 1}}


@pytest.mark.parametrize(
    "bad",
    [
        {1: "int key"},
        {None: "none key"},
        {("tuple",): 1},
        {b"bytes": 1},
        [object()],
        {object()},
        b"bytes",
        bytearray(b"bytes"),
        object(),
        {1, 2},
        math.nan,
        math.inf,
        -math.inf,
        [1, [math.nan]],
        {"x": {"y": math.inf}},
    ],
)
def test_values_that_cannot_be_canonical_json_are_rejected(bad):
    with pytest.raises(CanonicalJsonError):
        normalize_canonical_json(bad)
    with pytest.raises(CanonicalJsonError):
        canonical_json(bad)
    with pytest.raises(CanonicalJsonError):
        canonical_hash(bad)


def test_canonical_json_error_is_a_type_error():
    assert issubclass(CanonicalJsonError, TypeError)
    with pytest.raises(TypeError):
        canonical_hash({1: "key"})


def test_error_messages_name_the_offending_path():
    with pytest.raises(CanonicalJsonError, match=r"/\.x\[1\]"):
        canonical_hash({"x": [1, math.nan]})
    with pytest.raises(CanonicalJsonError, match=r"type object"):
        canonical_hash({"x": [object()]})
    with pytest.raises(CanonicalJsonError, match=r"int"):
        canonical_hash({"x": {1: 2}})


def test_cyclic_structures_are_rejected():
    looping_list = [1]
    looping_list.append(looping_list)
    with pytest.raises(CanonicalJsonError, match="cyclic"):
        canonical_hash(looping_list)
    looping_map = {"a": 1}
    looping_map["self"] = looping_map
    with pytest.raises(CanonicalJsonError, match="cyclic"):
        canonical_hash(looping_map)


def test_repeated_but_acyclic_references_are_accepted():
    shared = {"b": 2, "a": 1}
    assert canonical_hash([shared, shared]) == canonical_hash([{"a": 1, "b": 2}, {"a": 1, "b": 2}])


@pytest.mark.parametrize("bad", ["x", 1, 12.0, {1}, {"a": 1}, True])
def test_volatile_keys_must_be_string_names(bad):
    with pytest.raises(TypeError, match="volatile_keys"):
        canonical_hash({"a": 1}, volatile_keys=bad)


@pytest.mark.parametrize("bad", ["ts", b"ts", {"ts": 1}, 1, 1.5])
def test_volatile_keys_must_be_iterables_not_scalars(bad):
    with pytest.raises(TypeError, match="volatile_keys"):
        normalize_canonical_json({"a": 1}, volatile_keys=bad)


# --- digest validation ------------------------------------------------------


def test_is_valid_digest_accepts_only_lowercase_sha256_hex():
    assert is_valid_digest(CONTRACT_DIGEST) is True
    assert is_valid_digest("0" * 64) is True
    assert is_valid_digest("0" * 63) is False
    assert is_valid_digest("0" * 65) is False
    assert is_valid_digest(CONTRACT_DIGEST.upper()) is False
    assert is_valid_digest("g" * 64) is False
    assert is_valid_digest(" " + CONTRACT_DIGEST) is False
    assert is_valid_digest("") is False
    assert is_valid_digest(None) is False
    assert is_valid_digest(123) is False


# --- golden snapshots -------------------------------------------------------


def test_build_golden_snapshot_layout():
    golden = build_golden_snapshot({"status": "ok", "steps": [{"k": 1}]})
    assert golden == {
        "version": GOLDEN_VERSION,
        "algorithm": GOLDEN_ALGORITHM,
        "ignore_fields": ["duration_ms", "timestamp_utc"],
        "digest": canonical_hash({"steps": [{"k": 1}], "status": "ok"}),
        "output": {"steps": [{"k": 1}], "status": "ok"},
    }
    assert golden["version"] == 1
    assert golden["algorithm"] == "sha256"
    assert golden["ignore_fields"] == list(DEFAULT_IGNORE_FIELDS)
    assert golden["ignore_fields"] == ["duration_ms", "timestamp_utc"]


def test_build_golden_snapshot_is_deterministic_and_key_order_independent():
    first = build_golden_snapshot({"b": 2, "a": {"y": 1, "x": 0}})
    second = build_golden_snapshot({"a": {"x": 0, "y": 1}, "b": 2})
    assert first == second
    assert list(first["output"]) == ["a", "b"]
    assert list(first["output"]["a"]) == ["x", "y"]


def test_build_golden_snapshot_drops_ignored_and_volatile_top_level_fields():
    golden = build_golden_snapshot(
        {"status": "ok", "duration_ms": 12, "timestamp_utc": "2026-01-01", "trace_id": "abc"},
        volatile_keys=("trace_id",),
    )
    assert golden["output"] == {"status": "ok"}
    assert golden["digest"] == canonical_hash({"status": "ok"})


def test_build_golden_snapshot_custom_ignore_fields_are_sorted_and_deduplicated():
    golden = build_golden_snapshot(
        {"a": 1, "noise": 2, "also": 3}, ignore_fields=["noise", "also", "noise"]
    )
    assert golden["ignore_fields"] == ["also", "noise"]
    assert golden["output"] == {"a": 1}


def test_build_golden_snapshot_with_empty_ignore_fields_keeps_volatile_fields():
    golden = build_golden_snapshot({"a": 1, "duration_ms": 12}, ignore_fields=())
    assert golden["ignore_fields"] == []
    assert golden["output"] == {"a": 1, "duration_ms": 12}


def test_build_golden_snapshot_accepts_a_matching_digest():
    payload = {"a": 1}
    expected = canonical_hash(payload)
    assert build_golden_snapshot(payload, ignore_fields=(), digest=expected)["digest"] == expected
    assert build_golden_snapshot(payload, ignore_fields=(), digest=lambda _: expected)["digest"] == expected


def test_build_golden_snapshot_rejects_a_contradictory_digest():
    with pytest.raises(ValueError, match="does not match"):
        build_golden_snapshot({"a": 1}, digest="1" * 64)
    with pytest.raises(ValueError, match="does not match"):
        build_golden_snapshot({"a": 1}, digest=lambda _: "1" * 64)


@pytest.mark.parametrize("bad", ["not-a-digest", "1" * 63, "A" * 64, 42])
def test_build_golden_snapshot_rejects_malformed_digest_values(bad):
    with pytest.raises((TypeError, ValueError)):
        build_golden_snapshot({"a": 1}, digest=bad)


def test_build_golden_snapshot_rejects_a_digest_callable_returning_a_non_string():
    with pytest.raises(TypeError, match="digest callable"):
        build_golden_snapshot({"a": 1}, digest=lambda _: None)


def test_build_golden_snapshot_records_a_source_label():
    for label in ("public repo", "private repo", "Graded"):
        assert build_golden_snapshot({"a": 1}, source=label)["source"] == label
    assert "source" not in build_golden_snapshot({"a": 1})
    with pytest.raises(TypeError, match="source"):
        build_golden_snapshot({"a": 1}, source=7)


@pytest.mark.parametrize("bad", ["noise", b"noise", {"noise": 1}, 5])
def test_build_golden_snapshot_rejects_non_sequence_ignore_fields(bad):
    with pytest.raises(TypeError, match="ignore_fields"):
        build_golden_snapshot({"a": 1}, ignore_fields=bad)


def test_build_golden_snapshot_rejects_non_string_ignore_names():
    with pytest.raises(TypeError, match="ignore_fields"):
        build_golden_snapshot({"a": 1}, ignore_fields=["ok", 3])


def test_build_golden_snapshot_rejects_non_json_payloads():
    with pytest.raises(CanonicalJsonError):
        build_golden_snapshot({"a": math.nan})
    with pytest.raises(CanonicalJsonError):
        build_golden_snapshot([object()])


# --- verification: matching digests -----------------------------------------


def test_identical_output_verifies():
    payload = {"status": "ok", "steps": [{"k": 1}], "count": 2}
    result = verify_replay_output(payload, build_golden_snapshot(payload))
    assert result.ok is True
    assert result.digest_matches is True
    assert result.expected_digest == result.actual_digest == canonical_hash(payload)
    assert result.algorithm == "sha256"
    assert result.ignore_fields == DEFAULT_IGNORE_FIELDS
    assert result.missing == result.unexpected == result.changed == ()
    assert result.mismatches == ()
    assert result.mismatch_count == 0


def test_reordered_keys_and_tuple_spelling_still_verify():
    golden = build_golden_snapshot({"b": [1, 2], "a": {"y": 1, "x": 2}})
    result = verify_replay_output({"a": {"x": 2, "y": 1}, "b": (1, 2)}, golden)
    assert result.ok is True
    assert result.changed == ()


def test_whitespace_and_embedded_json_text_verify_as_normalized():
    golden = build_golden_snapshot({"note": "line one\nline two", "body": "{\"a\": 1}"})
    result = verify_replay_output({"note": "line one  \nline two\n", "body": '{"a":1}'}, golden)
    assert result.ok is True


def test_ignored_fields_are_removed_before_hashing():
    golden = build_golden_snapshot({"status": "ok", "timestamp_utc": "2026-01-01", "duration_ms": 1})
    result = verify_replay_output({"status": "ok", "timestamp_utc": "2030-12-31", "duration_ms": 999}, golden)
    assert result.ok is True
    assert result.mismatches == ()


def test_ignored_fields_are_dropped_at_top_level_only():
    golden = build_golden_snapshot({"inner": {"duration_ms": 1, "ok": True}})
    result = verify_replay_output({"inner": {"duration_ms": 2, "ok": True}}, golden)
    assert result.ok is False
    assert result.changed == ("inner",)
    assert [m.path_text for m in result.mismatches] == ["inner.duration_ms"]


def test_custom_ignore_fields_round_trip():
    golden = build_golden_snapshot({"a": 1, "noise": "x"}, ignore_fields=("noise",))
    result = verify_replay_output({"a": 1, "noise": "y"}, golden)
    assert result.ok is True
    assert result.ignore_fields == ("noise",)


def test_empty_and_scalar_outputs_verify():
    assert verify_replay_output({}, build_golden_snapshot({}, ignore_fields=())).ok is True
    assert verify_replay_output(None, build_golden_snapshot(None, ignore_fields=())).ok is True
    assert verify_replay_output([], build_golden_snapshot([], ignore_fields=())).ok is True


def test_volatile_keys_passed_to_verify_are_removed_from_the_candidate():
    golden = build_golden_snapshot({"status": "ok", "trace_id": "t0"}, volatile_keys=("trace_id",))
    result = verify_replay_output(
        {"status": "ok", "trace_id": "t1"}, golden, volatile_keys=("trace_id",)
    )
    assert result.ok is True
    assert result.changed == ()


def test_verify_does_not_mutate_the_snapshot_or_candidate():
    payload = {"status": "ok", "list": [1, 2]}
    golden = build_golden_snapshot(payload)
    candidate = {"list": [1, 2], "status": "ok"}
    golden_before = copy.deepcopy(golden)
    candidate_before = copy.deepcopy(candidate)
    verify_replay_output(candidate, golden)
    assert golden == golden_before
    assert candidate == candidate_before


# --- verification: digest mismatch ------------------------------------------


def test_digest_mismatch_without_golden_output_has_no_field_names():
    result = verify_replay_output({"a": 1}, digest_only())
    assert result.ok is False
    assert result.digest_matches is False
    assert result.expected_digest == CONTRACT_DIGEST
    assert result.actual_digest == canonical_hash({"a": 1})
    assert result.missing == result.unexpected == result.changed == ()
    assert result.mismatches == ()
    assert result.mismatch_count == 0


def test_digest_only_snapshot_is_accepted_and_applies_default_ignore_fields():
    digest = canonical_hash({"a": 1}, volatile_keys=DEFAULT_IGNORE_FIELDS)
    result = verify_replay_output({"a": 1, "duration_ms": 99}, digest_only(digest))
    assert result.ok is True
    assert result.ignore_fields == DEFAULT_IGNORE_FIELDS
    other = verify_replay_output({"a": 2, "duration_ms": 99}, digest_only(digest))
    assert other.ok is False
    assert other.missing == other.unexpected == other.changed == ()


def test_digest_mismatch_reports_changed_missing_and_unexpected_fields():
    golden = build_golden_snapshot(
        {"kept": 1, "status": "ok", "removed": 1, "nested": {"a": 1, "b": 2}}, ignore_fields=()
    )
    candidate = {"kept": 1, "status": "failed", "added": True, "nested": {"a": 1, "b": 3}}
    result = verify_replay_output(candidate, golden)
    assert result.ok is False
    assert result.missing == ("removed",)
    assert result.unexpected == ("added",)
    assert result.changed == ("nested", "status")
    assert result.mismatch_count == 4
    assert [m.path_text for m in result.mismatches] == ["added", "nested.b", "removed", "status"]
    assert [m.kind for m in result.mismatches] == ["unexpected", "changed", "missing", "changed"]


def test_mismatch_entries_carry_expected_actual_and_text():
    golden = build_golden_snapshot({"status": "ok", "count": 1}, ignore_fields=())
    result = verify_replay_output({"status": "failed", "count": 2}, golden)
    [count_diff, status_diff] = result.mismatches
    assert status_diff == FieldDiff(
        path=("status",),
        kind="changed",
        expected="ok",
        actual="failed",
        expected_text='"ok"',
        actual_text='"failed"',
    )
    assert count_diff.to_dict() == {
        "path": "count",
        "kind": "changed",
        "expected": 1,
        "actual": 2,
        "expected_text": "1",
        "actual_text": "2",
    }


def test_missing_and_unexpected_leaves_have_one_text_side():
    golden = build_golden_snapshot({"gone": {"deep": [1]}}, ignore_fields=())
    result = verify_replay_output({"new": "value"}, golden)
    by_kind = {m.kind: m for m in result.mismatches}
    assert by_kind["missing"].path == ("gone",)
    assert by_kind["missing"].expected == {"deep": [1]}
    assert by_kind["missing"].actual is None
    assert by_kind["missing"].expected_text == '{"deep":[1]}'
    assert by_kind["missing"].actual_text is None
    assert by_kind["unexpected"].path == ("new",)
    assert by_kind["unexpected"].expected is None
    assert by_kind["unexpected"].actual == "value"
    assert by_kind["unexpected"].expected_text is None
    assert by_kind["unexpected"].actual_text == '"value"'


def test_nested_diffs_use_mixed_key_and_index_paths():
    golden = build_golden_snapshot(
        {"steps": [{"status": 200, "tags": ["a", "b"]}, {"status": 200}]}, ignore_fields=()
    )
    candidate = {"steps": [{"status": 500, "tags": ["a", "c"]}]}
    result = verify_replay_output(candidate, golden)
    assert result.changed == ("steps",)
    assert [(m.path_text, m.kind) for m in result.mismatches] == [
        ("steps[0].status", "changed"),
        ("steps[0].tags[1]", "changed"),
        ("steps[1]", "missing"),
    ]
    assert [m.path_text for m in result.mismatches] == [
        format_path(m.path) for m in result.mismatches
    ]


def test_extra_sequence_items_are_unexpected_and_short_ones_are_missing():
    golden = build_golden_snapshot({"items": [1]}, ignore_fields=())
    result = verify_replay_output({"items": [1, 2, 3]}, golden)
    assert [(m.path_text, m.kind, m.actual) for m in result.mismatches] == [
        ("items[1]", "unexpected", 2),
        ("items[2]", "unexpected", 3),
    ]
    result = verify_replay_output({"items": []}, golden)
    assert [(m.path_text, m.kind, m.actual) for m in result.mismatches] == [
        ("items[0]", "missing", None)
    ]


def test_scalar_type_changes_are_reported_as_changed_leaves():
    golden = build_golden_snapshot({"value": True, "other": 1}, ignore_fields=())
    result = verify_replay_output({"value": 1, "other": True}, golden)
    assert result.changed == ("other", "value")
    assert [(m.expected, m.actual) for m in result.mismatches] == [(1, True), (True, 1)]


def test_integer_valued_numbers_are_not_reported_as_changed_but_digest_differs():
    golden = build_golden_snapshot({"count": 1, "price": 2.5}, ignore_fields=())
    result = verify_replay_output({"count": 1.0, "price": 2.5}, golden)
    assert result.ok is False
    assert result.changed == ()
    assert result.mismatches == ()
    result = verify_replay_output({"count": 1, "price": 2}, golden)
    assert result.ok is False
    assert result.changed == ("price",)


def test_non_mapping_golden_output_reports_root_level_mismatch():
    golden = build_golden_snapshot([1, 2], ignore_fields=())
    assert verify_replay_output([1, 2], golden).ok is True
    result = verify_replay_output([1, 3], golden)
    assert result.ok is False
    assert result.missing == result.unexpected == result.changed == ()
    assert result.mismatch_count == 0
    [mismatch] = result.mismatches
    assert mismatch.path == (1,)
    assert mismatch.path_text == "[1]"
    assert mismatch.kind == "changed"

    golden = build_golden_snapshot("root", ignore_fields=())
    result = verify_replay_output("other", golden)
    assert [(m.path_text, m.kind) for m in result.mismatches] == [(".", "changed")]
    assert format_path(()) == "."


def test_format_path_renders_keys_and_indexes():
    assert format_path(()) == "."
    assert format_path(("a",)) == "a"
    assert format_path(("a", 0)) == "a[0]"
    assert format_path(("a", 0, "b")) == "a[0].b"
    assert format_path((0,)) == "[0]"
    with pytest.raises(TypeError):
        format_path(("a", True))
    with pytest.raises(TypeError):
        format_path(("a", 1.5))


def test_mismatch_order_is_sorted_and_independent_of_input_order():
    golden = build_golden_snapshot({"b": 1, "a": 1}, ignore_fields=())
    first = verify_replay_output({"b": 2, "a": 2}, golden)
    second = verify_replay_output({"a": 2, "b": 2}, golden)
    assert first == second
    assert [m.path for m in first.mismatches] == [("a",), ("b",)]


def test_identical_outputs_agree_even_when_written_in_different_order():
    first = verify_replay_output(
        {"b": 2, "a": 1}, build_golden_snapshot({"a": 1, "b": 2}, ignore_fields=())
    )
    second = verify_replay_output(
        {"a": 1, "b": 2}, build_golden_snapshot({"b": 2, "a": 1}, ignore_fields=())
    )
    assert first == second


def test_long_values_are_truncated_in_previews_but_kept_in_fields():
    long_text = "x" * (DIFF_TEXT_LIMIT + 50)
    golden = build_golden_snapshot({"note": long_text}, ignore_fields=())
    result = verify_replay_output({"note": "short"}, golden)
    [mismatch] = result.mismatches
    assert mismatch.expected == long_text
    assert mismatch.expected_text is not None
    assert len(mismatch.expected_text) == DIFF_TEXT_LIMIT
    assert mismatch.expected_text.endswith("...")


def test_empty_snapshot_output_reports_unexpected_fields():
    golden = build_golden_snapshot({}, ignore_fields=())
    result = verify_replay_output({"a": 1}, golden)
    assert result.ok is False
    assert result.unexpected == ("a",)
    assert result.missing == ()
    assert result.changed == ()


def test_golden_built_with_ignored_fields_diffs_against_the_filtered_output():
    golden = build_golden_snapshot({"status": "ok", "duration_ms": 5})
    assert golden["output"] == {"status": "ok"}
    result = verify_replay_output({"status": "ok", "duration_ms": 9}, golden)
    assert result.ok is True
    assert result.mismatches == ()


# --- verification: invalid input --------------------------------------------


@pytest.mark.parametrize("bad_golden", [None, "digest", 12, ["digest"], ()])
def test_golden_must_be_a_mapping(bad_golden):
    with pytest.raises(TypeError, match="golden snapshot"):
        verify_replay_output({}, bad_golden)


def test_golden_without_digest_is_rejected():
    with pytest.raises(ValueError, match="digest"):
        verify_replay_output({}, {"version": GOLDEN_VERSION})


@pytest.mark.parametrize(
    "digest", [CONTRACT_DIGEST.upper(), CONTRACT_DIGEST[:-1], "z" * 64, "", None, 7]
)
def test_golden_with_invalid_digest_is_rejected(digest):
    with pytest.raises((TypeError, ValueError)):
        verify_replay_output({}, {"digest": digest})


@pytest.mark.parametrize("version", [0, 2, -1, GOLDEN_VERSION + 1])
def test_golden_with_unsupported_version_is_rejected(version):
    with pytest.raises(ValueError, match="version"):
        verify_replay_output({}, {"digest": CONTRACT_DIGEST, "version": version})


@pytest.mark.parametrize("version", ["1", None, True, 1.0])
def test_golden_with_non_integer_version_is_rejected(version):
    with pytest.raises(ValueError, match="version"):
        verify_replay_output({}, {"digest": CONTRACT_DIGEST, "version": version})


@pytest.mark.parametrize("algorithm", ["md5", "sha1", "SHA256", ""])
def test_golden_with_unsupported_algorithm_is_rejected(algorithm):
    with pytest.raises(ValueError, match="algorithm"):
        verify_replay_output({}, {"digest": CONTRACT_DIGEST, "algorithm": algorithm})


def test_golden_with_non_string_algorithm_is_rejected():
    with pytest.raises(TypeError, match="algorithm"):
        verify_replay_output({}, {"digest": CONTRACT_DIGEST, "algorithm": 5})


def test_golden_with_non_string_source_is_rejected():
    with pytest.raises(TypeError, match="source"):
        verify_replay_output({}, {"digest": CONTRACT_DIGEST, "source": 5})


@pytest.mark.parametrize("bad", ["duration_ms", b"duration_ms", {"duration_ms": 1}, 3])
def test_golden_with_malformed_ignore_fields_is_rejected(bad):
    with pytest.raises(TypeError, match="ignore_fields"):
        verify_replay_output({}, {"digest": CONTRACT_DIGEST, "ignore_fields": bad})


def test_golden_with_non_string_ignore_field_name_is_rejected():
    with pytest.raises(TypeError, match="ignore_fields"):
        verify_replay_output({}, {"digest": CONTRACT_DIGEST, "ignore_fields": ["a", 1]})


def test_golden_output_that_contradicts_its_digest_is_rejected():
    with pytest.raises(ValueError, match="does not match"):
        verify_replay_output({"a": 1}, {"digest": CONTRACT_DIGEST, "output": {"a": 2}})
    with pytest.raises(ValueError, match="does not match"):
        verify_replay_output({"a": 1}, {"digest": CONTRACT_DIGEST, "output": {"b": 1}})


def test_golden_output_that_cannot_be_normalized_is_rejected():
    with pytest.raises(CanonicalJsonError):
        verify_replay_output({}, {"digest": CONTRACT_DIGEST, "output": {"a": math.nan}})


def test_candidate_output_that_cannot_be_normalized_is_rejected():
    golden = build_golden_snapshot({"a": 1}, ignore_fields=())
    with pytest.raises(CanonicalJsonError):
        verify_replay_output({"a": object()}, golden)
    with pytest.raises(CanonicalJsonError):
        verify_replay_output({1: "bad"}, golden)
    with pytest.raises(CanonicalJsonError):
        verify_replay_output({"a": math.inf}, golden)


def test_mapping_proxy_golden_is_accepted():
    golden = MappingProxyType({"digest": canonical_hash({"a": 1})})
    assert verify_replay_output({"a": 1}, golden).ok is True


# --- result object ----------------------------------------------------------


def test_verification_to_dict_and_to_json_round_trip():
    golden = build_golden_snapshot({"status": "ok", "count": 1}, ignore_fields=())
    result = verify_replay_output({"status": "failed", "count": 2}, golden)
    data = result.to_dict()
    assert data == {
        "ok": False,
        "algorithm": "sha256",
        "expected_digest": canonical_hash({"count": 1, "status": "ok"}),
        "actual_digest": canonical_hash({"count": 2, "status": "failed"}),
        "digest_matches": False,
        "ignore_fields": [],
        "missing": [],
        "unexpected": [],
        "changed": ["count", "status"],
        "mismatch_count": 2,
        "mismatches": [
            {
                "path": "count",
                "kind": "changed",
                "expected": 1,
                "actual": 2,
                "expected_text": "1",
                "actual_text": "2",
            },
            {
                "path": "status",
                "kind": "changed",
                "expected": "ok",
                "actual": "failed",
                "expected_text": '"ok"',
                "actual_text": '"failed"',
            },
        ],
    }
    text = result.to_json()
    assert text.endswith("\n")
    assert json.loads(text) == data
    assert list(json.loads(text)) == sorted(data)
    assert result.to_json() == verify_replay_output({"count": 2, "status": "failed"}, golden).to_json()


def test_ignored_field_may_hold_a_non_json_value_in_the_candidate():
    golden = build_golden_snapshot({"status": "ok"})
    result = verify_replay_output({"status": "ok", "duration_ms": object()}, golden)
    assert result.ok is True
    assert result.mismatches == ()


def test_verification_is_deterministic_across_repeated_calls():
    golden = build_golden_snapshot({"a": [1, 2], "b": "text"})
    candidate = {"b": "changed", "a": [1, 3]}
    first = verify_replay_output(candidate, golden)
    second = verify_replay_output(candidate, golden)
    assert first == second
    assert first.to_json() == second.to_json()
    assert first.ignore_fields == DEFAULT_IGNORE_FIELDS


def test_verification_and_diff_objects_are_frozen():
    golden = build_golden_snapshot({"status": "ok"}, ignore_fields=())
    result = verify_replay_output({"status": "no"}, golden)
    assert dataclasses.is_dataclass(result)
    assert isinstance(result, GoldenHashVerification)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.ok = True
    assert isinstance(result.mismatches[0], FieldDiff)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.mismatches[0].kind = "x"
