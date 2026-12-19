from dataclasses import FrozenInstanceError, dataclass

import pytest

from subnet_replay.reject_reason_taxonomy_counter import (
    CONFLICT,
    DEFAULT_BUCKET_KEYWORDS,
    DEFAULT_KEYWORDS,
    DEFAULT_TAXONOMY,
    GRADING_MISMATCH,
    INVALID_DELIVERY,
    OTHER,
    PERCENT_PLACES,
    TAXONOMY,
    TAXONOMY_BUCKETS,
    TEST_FAILURE,
    TIMEOUT,
    TIMEOUT_KEYWORDS,
    RejectBucket,
    count_reject_reasons,
    normalize_reject_reason,
    render_reject_reason_markdown,
    render_reject_reason_percentages,
)


def item(reason, **extra):
    return {"reason": reason, **extra}


def reasons(*texts):
    return [item(text) for text in texts]


@dataclass
class ReasonRecord:
    reason: str
    taxonomy: object = None


# -- constants and taxonomies ----------------------------------------------


def test_taxonomy_buckets_are_the_canonical_six():
    assert TAXONOMY_BUCKETS == (
        "test failure",
        "conflict",
        "timeout",
        "grading mismatch",
        "invalid delivery",
        "other",
    )
    assert (TEST_FAILURE, CONFLICT, TIMEOUT, GRADING_MISMATCH, INVALID_DELIVERY, OTHER) == TAXONOMY_BUCKETS


def test_default_taxonomy_maps_keywords_to_known_buckets():
    assert DEFAULT_TAXONOMY is TAXONOMY
    assert set(DEFAULT_TAXONOMY.values()) <= set(TAXONOMY_BUCKETS)
    assert set(DEFAULT_BUCKET_KEYWORDS) <= set(TAXONOMY_BUCKETS)
    for bucket in TAXONOMY_BUCKETS:
        if bucket == OTHER:
            assert bucket not in DEFAULT_BUCKET_KEYWORDS
            continue
        assert DEFAULT_BUCKET_KEYWORDS[bucket]
        for keyword in DEFAULT_BUCKET_KEYWORDS[bucket]:
            assert DEFAULT_TAXONOMY[keyword] == bucket
    for keyword in TIMEOUT_KEYWORDS:
        assert keyword in DEFAULT_TAXONOMY
        assert DEFAULT_TAXONOMY[keyword] == TIMEOUT


def test_default_taxonomy_is_mapping_of_strings():
    assert all(isinstance(key, str) for key in DEFAULT_TAXONOMY)
    assert all(isinstance(value, str) for value in DEFAULT_TAXONOMY.values())
    assert all(isinstance(key, str) for key in DEFAULT_BUCKET_KEYWORDS)


def test_percent_places_is_one_decimal():
    assert PERCENT_PLACES == 1


# -- RejectBucket -----------------------------------------------------------


def test_bucket_constructs_with_exact_fields():
    bucket = RejectBucket("timeout", 3, 30.0)
    assert (bucket.bucket, bucket.count, bucket.percentage) == ("timeout", 3, 30.0)
    assert bucket.name == "timeout"
    assert bucket.percent == bucket.share == bucket.percentage == 30.0
    assert bucket.to_dict() == {"bucket": "timeout", "count": 3, "percentage": 30.0}


def test_bucket_accepts_int_percentage_and_is_hashable():
    bucket = RejectBucket("conflict", 1, 50)
    assert bucket.percentage == 50.0 and isinstance(bucket.percentage, float)
    assert bucket == RejectBucket("conflict", 1, 50.0)
    assert len({bucket, RejectBucket("conflict", 1, 50.0)}) == 1


def test_bucket_unpacks_and_indexes_as_a_triple():
    bucket = RejectBucket("other", 2, 100.0)
    assert list(bucket) == ["other", 2, 100.0]
    assert bucket[0] == "other" and bucket[1] == 2 and bucket[2] == 100.0
    assert len(bucket) == 3
    name, count, percentage = bucket
    assert (name, count, percentage) == ("other", 2, 100.0)


def test_bucket_is_frozen():
    bucket = RejectBucket("other", 1, 100.0)
    with pytest.raises(FrozenInstanceError):
        bucket.count = 2  # type: ignore[misc]


@pytest.mark.parametrize("bad", ["bogus", "", "   ", "Timeout", None, 3])
def test_bucket_rejects_invalid_names(bad):
    with pytest.raises(ValueError, match="bucket"):
        RejectBucket(bad, 1, 100.0)


@pytest.mark.parametrize("bad", [-1, True, False, 1.5, "2", None])
def test_bucket_rejects_invalid_counts(bad):
    with pytest.raises((TypeError, ValueError)):
        RejectBucket("other", bad, 100.0)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), -float("inf"), True, "1"])
def test_bucket_rejects_invalid_percentages(bad):
    with pytest.raises((TypeError, ValueError)):
        RejectBucket("other", 1, bad)


def test_bucket_accepts_boundary_values():
    assert RejectBucket("other", 0, 0).count == 0
    assert RejectBucket("other", 0, 0.0).percentage == 0.0


# -- normalize_reject_reason ------------------------------------------------


@pytest.mark.parametrize(
    "reason, bucket",
    [
        ("test failed: AssertionError in test_x", TEST_FAILURE),
        ("pytest exited with exit code 1", TEST_FAILURE),
        ("TESTS FAILED during the run", TEST_FAILURE),
        ("2 failing tests in the suite", TEST_FAILURE),
        ("assertion failed for expected == actual", TEST_FAILURE),
        ("merge conflict while rebasing", CONFLICT),
        ("CONFLICT in src/foo.py", CONFLICT),
        ("branch already merged upstream", CONFLICT),
        ("duplicate delivery received", CONFLICT),
        ("request timed out after 30s", TIMEOUT),
        ("Timeout while waiting for the miner", TIMEOUT),
        ("The request took too long", TIMEOUT),
        ("deadline exceeded while polling", TIMEOUT),
        ("rate limit from the validator", TIMEOUT),
        ("time out waiting for a slot", TIMEOUT),
        ("grading mismatch: expected 1, got 2", GRADING_MISMATCH),
        ("grade mismatch on criterion C2", GRADING_MISMATCH),
        ("grader returned an unexpected score", GRADING_MISMATCH),
        ("rubric mismatch in the judge", GRADING_MISMATCH),
        ("score mismatch against the reference", GRADING_MISMATCH),
        ("judge mismatch with the manifest", GRADING_MISMATCH),
        ("criterion unmet: C1 not satisfied", GRADING_MISMATCH),
        ("criteria unmet by the submission", GRADING_MISMATCH),
        ("invalid delivery: bundle is broken", INVALID_DELIVERY),
        ("invalid submission format", INVALID_DELIVERY),
        ("malformed archive in the delivery", INVALID_DELIVERY),
        ("missing file: manifest.json", INVALID_DELIVERY),
        ("artifact is corrupt after upload", INVALID_DELIVERY),
        ("empty delivery received", INVALID_DELIVERY),
        ("something entirely unexpected", OTHER),
        ("weather was nice", OTHER),
    ],
)
def test_normalize_reject_reason_happy_paths(reason, bucket):
    assert normalize_reject_reason(reason) == bucket


@pytest.mark.parametrize("reason", ["", "   ", "\t\n", "\u00a0\u2003"])
def test_normalize_reject_reason_rejects_blank_text(reason):
    with pytest.raises(ValueError, match="non-empty"):
        normalize_reject_reason(reason)


@pytest.mark.parametrize("bad", [None, 7, b"timeout", ["timeout"]])
def test_normalize_reject_reason_rejects_non_strings(bad):
    with pytest.raises(TypeError, match="reason"):
        normalize_reject_reason(bad)


def test_normalize_collapses_whitespace_and_case():
    assert normalize_reject_reason("  TEST\t  \n  FAILED  ") == TEST_FAILURE
    assert normalize_reject_reason("Grading   Mismatch") == GRADING_MISMATCH
    assert normalize_reject_reason("  merge\tconflict  ") == CONFLICT


def test_timeout_keywords_win_over_other_markers():
    assert normalize_reject_reason("test failed because the request timed out") == TIMEOUT
    assert normalize_reject_reason("merge conflict after a timeout") == TIMEOUT
    assert normalize_reject_reason("grading mismatch and rate limit") == TIMEOUT


def test_marker_priority_follows_bucket_order_and_keyword_order():
    # ``test failure`` comes before ``conflict`` in DEFAULT_KEYWORDS.
    assert normalize_reject_reason("test failed then saw a merge conflict") == TEST_FAILURE
    # ``conflict`` comes before ``grading mismatch``.
    assert normalize_reject_reason("grading mismatch after a conflict") == CONFLICT
    # ``grading mismatch`` comes before ``invalid delivery``.
    assert normalize_reject_reason("invalid delivery with grading mismatch") == GRADING_MISMATCH
    # Within a bucket, the earlier keyword wins but both map to the same bucket.
    assert normalize_reject_reason("assertionerror: pytest failed") == TEST_FAILURE


@pytest.mark.parametrize(
    "taxonomy, reason, expected",
    [
        ({"conflict": ["merge conflict"]}, "merge conflict", CONFLICT),
        ({"conflict": ["merge conflict"]}, "test failed", OTHER),
        ({"conflict": "renamed branch"}, "renamed branch rejected", CONFLICT),
        ({"timeout": ["slow node"]}, "slow node reply", TIMEOUT),
        ({"test failure": ["regression"]}, "regression in main", TEST_FAILURE),
        (["timeout"], "test failed", OTHER),
        (["timeout"], "request timed out", TIMEOUT),
        ([("conflict", "renamed branch")], "renamed branch rejected", CONFLICT),
        ([("rainbow", "conflict")], "a rainbow appeared", CONFLICT),
        ("conflict", "merge conflict", CONFLICT),
        ("conflict", "test failed", OTHER),
        (DEFAULT_TAXONOMY, "merge conflict", CONFLICT),
        (DEFAULT_BUCKET_KEYWORDS, "merge conflict", CONFLICT),
    ],
)
def test_normalize_reject_reason_respects_custom_taxonomies(taxonomy, reason, expected):
    assert normalize_reject_reason(reason, taxonomy=taxonomy) == expected


def test_custom_taxonomy_restricts_default_markers():
    assert normalize_reject_reason("test failed", taxonomy={"conflict": ["conflict"]}) == OTHER
    # timeout keywords are always-on, even with a custom taxonomy.
    assert normalize_reject_reason("request timed out", taxonomy={"conflict": ["conflict"]}) == TIMEOUT


@pytest.mark.parametrize(
    "bad_taxonomy",
    [
        {"bogus": ["x"]},
        {"conflict": []},
        {"conflict": [""]},
        {"conflict": ["   "]},
        {"conflict": 5},
        {"conflict": [1]},
        [("not-a-bucket", "x")],
        [("x", "not-a-bucket")],
        [("conflict",)],
        [("conflict", "x", "y")],
        [("conflict", "x"), ("bad", "y")],
        [("x", "conflict"), ("conflict", "y")],
        ["not-a-bucket"],
        [],
        {},
        b"conflict",
    ],
)
def test_malformed_taxonomies_raise(bad_taxonomy):
    with pytest.raises((TypeError, ValueError)):
        normalize_reject_reason("anything", taxonomy=bad_taxonomy)


def test_taxonomy_mapping_with_tuple_keywords_is_accepted():
    assert normalize_reject_reason("slow reply", taxonomy={"timeout": ("slow reply",)}) == TIMEOUT


# -- count_reject_reasons ---------------------------------------------------


def test_count_empty_input_returns_empty_list():
    assert count_reject_reasons([]) == []
    assert count_reject_reasons(iter(())) == []


def test_count_happy_path_returns_sorted_buckets():
    buckets = count_reject_reasons(
        reasons(
            "test failed: AssertionError",
            "pytest exited with exit code 1",
            "merge conflict on main",
            "request timed out",
            "rate limit from the validator",
            "TIMEOUT",
            "grading mismatch on C1",
            "invalid delivery: missing file",
            "something completely different",
        )
    )
    assert buckets == [
        RejectBucket(TIMEOUT, 3, 33.4),
        RejectBucket(TEST_FAILURE, 2, 22.2),
        RejectBucket(CONFLICT, 1, 11.1),
        RejectBucket(GRADING_MISMATCH, 1, 11.1),
        RejectBucket(INVALID_DELIVERY, 1, 11.1),
        RejectBucket(OTHER, 1, 11.1),
    ]
    assert [bucket.count for bucket in buckets] == [3, 2, 1, 1, 1, 1]
    assert sum(bucket.count for bucket in buckets) == 9
    assert sum(bucket.percentage for bucket in buckets) == pytest.approx(100.0)


def test_count_omits_empty_buckets():
    buckets = count_reject_reasons(reasons("timeout", "timed out"))
    assert buckets == [RejectBucket(TIMEOUT, 2, 100.0)]


def test_count_ties_break_by_bucket_name():
    buckets = count_reject_reasons(
        reasons("merge conflict", "invalid delivery", "grading mismatch", "timed out")
    )
    assert [bucket.bucket for bucket in buckets] == [
        CONFLICT,
        GRADING_MISMATCH,
        INVALID_DELIVERY,
        TIMEOUT,
    ]
    assert all(bucket.count == 1 for bucket in buckets)
    assert all(bucket.percentage == 25.0 for bucket in buckets)


def test_count_all_ties_are_alphabetical():
    buckets = count_reject_reasons(
        reasons("timeout", "merge conflict", "grading mismatch", "invalid delivery", "test failed", "mystery")
    )
    assert [bucket.bucket for bucket in buckets] == sorted(TAXONOMY_BUCKETS)


def test_count_percentages_sum_to_exactly_100_with_rounding():
    buckets = count_reject_reasons(
        reasons("test failed", "timeout", "merge conflict", "grading mismatch",
                "invalid delivery", "mystery")
    )
    assert sum(bucket.percentage for bucket in buckets) == pytest.approx(100.0, abs=1e-9)
    assert all(round(bucket.percentage, 1) == bucket.percentage for bucket in buckets)


def test_count_three_way_split_rounds_to_one_decimal():
    buckets = count_reject_reasons(
        reasons("test failed", "merge conflict", "grading mismatch", "mystery")
    )
    assert [bucket.count for bucket in buckets] == [1, 1, 1, 1]
    assert sum(bucket.percentage for bucket in buckets) == pytest.approx(100.0)
    assert [bucket.percentage for bucket in buckets] == [25.0, 25.0, 25.0, 25.0]

    buckets = count_reject_reasons(
        reasons("test failed", "merge conflict", "mystery")
    )
    assert [bucket.bucket for bucket in buckets] == sorted([TEST_FAILURE, CONFLICT, OTHER])
    assert sum(bucket.percentage for bucket in buckets) == pytest.approx(100.0)
    assert sorted(bucket.percentage for bucket in buckets) == [33.3, 33.3, 33.4]


def test_count_large_majority_share():
    buckets = count_reject_reasons(reasons("test failed") * 7 + reasons("merge conflict"))
    assert [bucket.count for bucket in buckets] == [7, 1]
    assert [bucket.percentage for bucket in buckets] == [87.5, 12.5]
    assert sum(bucket.percentage for bucket in buckets) == pytest.approx(100.0)


def test_count_consumes_generator_once():
    seen = []

    def gen():
        for text in ("timeout", "merge conflict", "mystery"):
            seen.append(text)
            yield {"reason": text}

    first = count_reject_reasons(gen())
    assert seen == ["timeout", "merge conflict", "mystery"]
    assert [bucket.bucket for bucket in first] == [CONFLICT, OTHER, TIMEOUT]


def test_count_is_order_independent():
    data = reasons("timeout", "test failed", "merge conflict", "mystery", "grading mismatch")
    first = count_reject_reasons(data)
    second = count_reject_reasons(list(reversed(data)))
    assert first == second
    assert count_reject_reasons(data) == first


def test_count_accepts_attribute_objects():
    data = [ReasonRecord("timed out"), ReasonRecord("test failed", taxonomy=["conflict"])]
    buckets = count_reject_reasons(data)
    assert buckets == [
        RejectBucket(OTHER, 1, 50.0),
        RejectBucket(TIMEOUT, 1, 50.0),
    ]


def test_count_attribute_object_taxonomy_is_used():
    data = [ReasonRecord("renamed branch", taxonomy={"conflict": ["renamed branch"]})]
    assert count_reject_reasons(data) == [RejectBucket(CONFLICT, 1, 100.0)]


def test_count_attribute_object_with_bad_reason_raises():
    with pytest.raises(ValueError, match="reason"):
        count_reject_reasons([ReasonRecord("   ")])
    with pytest.raises(TypeError, match="reason"):
        count_reject_reasons([ReasonRecord(7)])  # type: ignore[arg-type]


def test_count_uses_taxonomy_argument_and_per_reason_override():
    data = [
        item("renamed branch"),
        item("test failed"),
        item("renamed branch", taxonomy={"conflict": ["renamed branch"]}),
    ]
    buckets = count_reject_reasons(data, taxonomy={"conflict": ["renamed branch"]})
    assert buckets == [
        RejectBucket(CONFLICT, 2, 66.7),
        RejectBucket(OTHER, 1, 33.3),
    ]


def test_count_taxonomy_argument_forms_are_equivalent():
    data = reasons("test failed", "merge conflict", "timed out", "mystery")
    default = count_reject_reasons(data)
    assert count_reject_reasons(data, taxonomy=DEFAULT_TAXONOMY) == default
    assert count_reject_reasons(data, taxonomy=DEFAULT_BUCKET_KEYWORDS) == default
    assert count_reject_reasons(data, taxonomy=dict(DEFAULT_BUCKET_KEYWORDS)) == default
    assert count_reject_reasons(data, taxonomy=TAXONOMY_BUCKETS) == default
    assert count_reject_reasons(data, taxonomy=list(TAXONOMY_BUCKETS)) == default


def test_count_rejects_none():
    with pytest.raises(TypeError, match="reasons"):
        count_reject_reasons(None)


@pytest.mark.parametrize("bad", ["", "timeout", b"conflict"])
def test_count_rejects_strings_and_bytes(bad):
    with pytest.raises(TypeError, match="reasons"):
        count_reject_reasons(bad)


def test_count_non_iterable_raises_type_error():
    with pytest.raises(TypeError):
        count_reject_reasons(42)


@pytest.mark.parametrize("bad", ["timeout", b"timeout", {"reason": "timeout"}])
def test_count_rejects_strings_bytes_and_mappings_as_reason_iterables(bad):
    with pytest.raises(TypeError, match="reasons"):
        count_reject_reasons(bad)


@pytest.mark.parametrize("record", [{"reason": None}, {"reason": ""}, {"reason": "   "}, {}, {"other": "x"}])
def test_count_rejects_blank_or_missing_reasons(record):
    with pytest.raises(ValueError, match="reason"):
        count_reject_reasons([record])


@pytest.mark.parametrize("record", [{"reason": 7}, {"reason": b"timeout"}, {"reason": ["timeout"]}])
def test_count_rejects_non_string_reasons(record):
    with pytest.raises(TypeError, match="reason"):
        count_reject_reasons([record])


def test_count_rejects_none_record():
    with pytest.raises(ValueError, match="reason"):
        count_reject_reasons([None])


def test_count_reports_index_of_bad_record():
    with pytest.raises(ValueError, match="reason 1"):
        count_reject_reasons([item("timeout"), item("   ")])


def test_count_validates_the_taxonomy_before_consuming_reasons():
    def gen():
        raise AssertionError("reasons should not be consumed for an invalid taxonomy")
        yield item("timeout")

    with pytest.raises(ValueError, match="bucket"):
        count_reject_reasons(gen(), taxonomy={"bogus": ["x"]})


def test_count_validates_per_reason_taxonomy():
    with pytest.raises(ValueError, match="reason 0"):
        count_reject_reasons([item("timeout", taxonomy={"bogus": ["x"]})])
    with pytest.raises(TypeError, match="reason 0"):
        count_reject_reasons([item("timeout", taxonomy=5)])


def test_count_does_not_mutate_records():
    data = [item("timed out"), {"reason": "merge conflict", "taxonomy": {"conflict": ["merge conflict"]}}]
    before = [dict(record) for record in data]
    count_reject_reasons(data)
    assert data == before


# -- rendering -------------------------------------------------------------


def sample_buckets():
    return count_reject_reasons(
        reasons(
            "timed out",
            "timed out",
            "merge conflict",
            "test failed",
            "mystery",
        )
    )


def test_render_percentages_happy_path():
    buckets = sample_buckets()
    assert render_reject_reason_percentages(buckets) == (
        "timeout: 40.0%\n"
        "conflict: 20.0%\n"
        "other: 20.0%\n"
        "test failure: 20.0%\n"
    )


def test_render_percentages_sorts_input_and_normalizes_order():
    shuffled = list(reversed(sample_buckets()))
    assert render_reject_reason_percentages(shuffled) == render_reject_reason_percentages(sample_buckets())


def test_render_percentages_empty_input_is_empty_string():
    assert render_reject_reason_percentages([]) == ""
    assert render_reject_reason_percentages(iter(())) == ""


def test_render_percentages_uses_percent_places():
    buckets = [RejectBucket("timeout", 1, 33.333333)]
    assert render_reject_reason_percentages(buckets) == "timeout: 33.3%\n"
    assert render_reject_reason_percentages([RejectBucket("timeout", 1, 100)]) == "timeout: 100.0%\n"


def test_render_percentages_rejects_non_bucket_items():
    with pytest.raises(TypeError, match="RejectBucket"):
        list(render_reject_reason_percentages(["timeout: 100.0%"]))
    with pytest.raises(TypeError, match="RejectBucket"):
        list(render_reject_reason_percentages([("timeout", 1, 100.0)]))


@pytest.mark.parametrize("bad", [None, "timeout", b"timeout", RejectBucket("timeout", 1, 100.0)])
def test_render_percentages_rejects_non_iterable_buckets(bad):
    with pytest.raises(TypeError, match="buckets"):
        render_reject_reason_percentages(bad)


def test_render_markdown_happy_path():
    assert render_reject_reason_markdown(sample_buckets()) == (
        "## Reject reasons by taxonomy\n"
        "\n"
        "| Bucket | Count | Share |\n"
        "| --- | ---: | ---: |\n"
        "| timeout | 2 | 40.0% |\n"
        "| conflict | 1 | 20.0% |\n"
        "| other | 1 | 20.0% |\n"
        "| test failure | 1 | 20.0% |\n"
    )


def test_render_markdown_empty_input():
    assert render_reject_reason_markdown([]) == (
        "## Reject reasons by taxonomy\n"
        "\n"
        "_No reject reasons._\n"
    )


def test_render_markdown_custom_title_and_escaping():
    buckets = [RejectBucket("conflict", 1, 100.0)]
    text = render_reject_reason_markdown(buckets, title="Pool | reject\\s")
    assert text.startswith("## Pool \\| reject\\\\s\n")
    assert "| conflict | 1 | 100.0% |\n" in text
    assert render_reject_reason_markdown(buckets, title="").startswith("## \n")


def test_render_markdown_sorts_rows():
    shuffled = list(reversed(sample_buckets()))
    assert render_reject_reason_markdown(shuffled) == render_reject_reason_markdown(sample_buckets())


@pytest.mark.parametrize("bad", [None, 3, b"title"])
def test_render_markdown_rejects_non_string_titles(bad):
    with pytest.raises(TypeError, match="title"):
        render_reject_reason_markdown([], title=bad)


def test_render_markdown_rejects_non_bucket_items():
    with pytest.raises(TypeError, match="RejectBucket"):
        render_reject_reason_markdown(["conflict"])


def test_renderers_are_deterministic():
    buckets = sample_buckets()
    assert render_reject_reason_markdown(buckets) == render_reject_reason_markdown(buckets)
    assert render_reject_reason_percentages(buckets) == render_reject_reason_percentages(buckets)
