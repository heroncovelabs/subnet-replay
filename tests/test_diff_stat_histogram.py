import dataclasses
import random
from types import SimpleNamespace

import pytest

from subnet_replay.diff_stat_histogram import (
    BAR_WIDTH,
    METRICS,
    HistogramBucket,
    build_diff_histogram,
    render_histogram_md,
)


def patch(files_changed=1, lines_added=0, lines_deleted=0, bytes=0):
    return {
        "files_changed": files_changed,
        "lines_added": lines_added,
        "lines_deleted": lines_deleted,
        "bytes": bytes,
    }


def for_metric(buckets, metric):
    return [(b.lower, b.upper, b.count) for b in buckets if b.metric == metric]


def test_empty_patches_yield_no_buckets():
    assert build_diff_histogram([]) == []
    assert build_diff_histogram(iter(())) == []


def test_power_of_two_bins_are_contiguous_and_inclusive():
    values = [0, 1, 2, 3, 4, 7, 8, 15, 16]
    buckets = build_diff_histogram([patch(lines_added=v) for v in values])
    assert for_metric(buckets, "lines_added") == [
        (0, 0, 1),
        (1, 1, 1),
        (2, 3, 2),
        (4, 7, 2),
        (8, 15, 2),
        (16, 31, 1),
    ]


def test_empty_intermediate_bins_are_kept():
    buckets = build_diff_histogram([patch(bytes=0), patch(bytes=100)])
    assert for_metric(buckets, "bytes") == [
        (0, 0, 1),
        (1, 1, 0),
        (2, 3, 0),
        (4, 7, 0),
        (8, 15, 0),
        (16, 31, 0),
        (32, 63, 0),
        (64, 127, 1),
    ]


def test_buckets_grouped_in_metric_order():
    buckets = build_diff_histogram([patch(files_changed=2, lines_added=1, lines_deleted=3, bytes=5)])
    metrics = [b.metric for b in buckets]
    assert metrics == sorted(metrics, key=METRICS.index)
    assert {b.metric for b in buckets} == set(METRICS)
    for metric in METRICS:
        assert sum(b.count for b in buckets if b.metric == metric) == 1


def test_all_zero_patches_produce_single_zero_bin_per_metric():
    buckets = build_diff_histogram([patch(files_changed=0)] * 3)
    assert buckets == [HistogramBucket(metric, 0, 0, 3) for metric in METRICS]


def test_accepts_objects_and_generators():
    objs = (SimpleNamespace(**patch(files_changed=n, bytes=n * 10)) for n in (1, 2, 3))
    buckets = build_diff_histogram(objs)
    assert for_metric(buckets, "files_changed") == [(0, 0, 0), (1, 1, 1), (2, 3, 2)]
    assert for_metric(buckets, "bytes")[-1] == (16, 31, 2)


def test_large_values_are_bucketed():
    big = 10**12
    buckets = build_diff_histogram([patch(bytes=big)])
    last = for_metric(buckets, "bytes")[-1]
    assert last[0] <= big <= last[1] and last[2] == 1
    assert len(for_metric(buckets, "bytes")) == big.bit_length() + 1


def test_result_is_order_independent_and_deterministic():
    rng = random.Random(1234)
    patches = [
        patch(rng.randint(0, 50), rng.randint(0, 5000), rng.randint(0, 5000), rng.randint(0, 10**6))
        for _ in range(200)
    ]
    expected = build_diff_histogram(patches)
    shuffled = patches[:]
    rng.shuffle(shuffled)
    assert build_diff_histogram(shuffled) == expected
    assert render_histogram_md(build_diff_histogram(shuffled)) == render_histogram_md(expected)
    for metric in METRICS:
        assert sum(b.count for b in expected if b.metric == metric) == len(patches)


def test_bucket_is_frozen_and_labelled():
    bucket = HistogramBucket("bytes", 4, 7, 2)
    assert bucket.label == "4-7"
    assert HistogramBucket("bytes", 1, 1, 0).label == "1"
    with pytest.raises(dataclasses.FrozenInstanceError):
        bucket.count = 3


@pytest.mark.parametrize("bad", [None, "abc", b"abc", {"files_changed": 1}, 5])
def test_rejects_non_iterable_patches(bad):
    with pytest.raises(TypeError):
        build_diff_histogram(bad)


def test_missing_field_raises_value_error():
    incomplete = patch()
    del incomplete["bytes"]
    with pytest.raises(ValueError, match=r"patch 1: missing required field 'bytes'"):
        build_diff_histogram([patch(), incomplete])


@pytest.mark.parametrize("value", [1.5, "3", True, None])
def test_non_int_metric_raises_type_error(value):
    with pytest.raises(TypeError, match="lines_added must be an int"):
        build_diff_histogram([patch(lines_added=value)])


def test_negative_metric_raises_value_error():
    with pytest.raises(ValueError, match="lines_deleted must be >= 0"):
        build_diff_histogram([patch(lines_deleted=-1)])


def test_render_empty():
    assert render_histogram_md([]) == "## Diff size histogram\n\n_No patches._\n"


def test_render_exact_output():
    buckets = [
        HistogramBucket("files_changed", 0, 0, 0),
        HistogramBucket("files_changed", 1, 1, 1),
        HistogramBucket("files_changed", 2, 3, 3),
    ]
    assert render_histogram_md(buckets) == (
        "## Diff size histogram\n"
        "\n"
        "### files_changed\n"
        "\n"
        "| Range | Count | Share | Distribution |\n"
        "| --- | ---: | ---: | --- |\n"
        "| 0 | 0 | 0.0% |  |\n"
        "| 1 | 1 | 25.0% | `#######` |\n"
        "| 2-3 | 3 | 75.0% | `" + "#" * BAR_WIDTH + "` |\n"
    )


def test_render_sections_per_metric_from_built_histogram():
    text = render_histogram_md(build_diff_histogram([patch(2, 10, 3, 400), patch(1, 0, 0, 20)]))
    headers = [line for line in text.splitlines() if line.startswith("### ")]
    assert headers == [f"### {metric}" for metric in METRICS]
    assert "| 256-511 | 1 | 50.0% | `" + "#" * BAR_WIDTH + "` |" in text


def test_render_small_nonzero_counts_get_a_visible_bar():
    buckets = [HistogramBucket("bytes", 0, 0, 1000), HistogramBucket("bytes", 1, 1, 1)]
    rows = render_histogram_md(buckets).splitlines()
    assert rows[-1] == "| 1 | 1 | 0.1% | `#` |"


def test_render_all_zero_counts_has_no_bars():
    text = render_histogram_md([HistogramBucket("bytes", 0, 0, 0)])
    assert "| 0 | 0 | 0.0% |  |" in text


def test_render_rejects_non_buckets():
    with pytest.raises(TypeError, match="expected HistogramBucket"):
        render_histogram_md([("bytes", 0, 0, 1)])
