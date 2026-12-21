from dataclasses import dataclass
from fractions import Fraction

import pytest

from subnet_replay.patch_size_vs_acceptance_curve import (
    DEFAULT_BUCKET_EDGES,
    SIGNATURE,
    analyze_patch_size_acceptance,
    render_curve_md,
)


def _delivery(lines, accepted, repo=None):
    record = {"diff_lines": lines, "accepted": accepted}
    if repo is not None:
        record["repo"] = repo
    return record


def _batch(lines, accepted, rejected, repo=None):
    return [_delivery(lines, True, repo)] * accepted + [_delivery(lines, False, repo)] * rejected


@dataclass(frozen=True)
class _Delivery:
    lines_added: int
    lines_deleted: int
    accepted: bool


def test_buckets_cover_edges_inclusively_with_open_tail():
    deliveries = [_delivery(n, True) for n in (0, 10, 11, 20, 21, 500)]
    curve = analyze_patch_size_acceptance(deliveries, bucket_edges=(10, 20), min_samples=1)
    assert [b.label for b in curve.buckets] == ["0-10", "11-20", "21+"]
    assert [b.delivered for b in curve.buckets] == [2, 2, 2]
    assert curve.buckets[-1].upper is None


def test_empty_buckets_are_kept_and_have_no_rate():
    curve = analyze_patch_size_acceptance([_delivery(5, True)], min_samples=1)
    assert len(curve.buckets) == len(DEFAULT_BUCKET_EDGES) + 1
    assert curve.buckets[1].delivered == 0
    assert curve.buckets[1].acceptance_rate is None


def test_rates_are_exact_fractions():
    curve = analyze_patch_size_acceptance(_batch(5, 2, 1), bucket_edges=(10,), min_samples=1)
    assert curve.buckets[0].acceptance_rate == Fraction(2, 3)
    assert curve.acceptance_rate == Fraction(2, 3)
    assert curve.to_dict()["buckets"][0]["acceptance_rate"] == 0.666667


def test_optimal_bound_is_largest_edge_sustaining_target():
    deliveries = (
        _batch(10, 10, 0)  # 0-25: 100%
        + _batch(40, 8, 2)  # 26-50: cumulative 18/20 = 90%
        + _batch(80, 4, 6)  # 51-100: cumulative 22/30 = 73%
        + _batch(900, 0, 5)  # 801+: never a bound
    )
    curve = analyze_patch_size_acceptance(deliveries, target_rate=Fraction(4, 5))
    assert curve.optimal_max_lines == 50
    assert curve.optimal_cumulative_rate == Fraction(9, 10)
    assert curve.best_bucket.label == "0-25"


def test_later_recovery_can_extend_the_bound():
    deliveries = _batch(10, 5, 0) + _batch(40, 1, 4) + _batch(80, 10, 0)
    curve = analyze_patch_size_acceptance(deliveries, target_rate=0.8)
    # Cumulative: 5/5, 6/10, 16/20 -> the 100-line edge reaches 80% again.
    assert curve.optimal_max_lines == 100
    assert curve.target_rate == Fraction(4, 5)


def test_min_samples_gates_bound_and_best_bucket():
    curve = analyze_patch_size_acceptance(_batch(10, 4, 0), min_samples=5)
    assert curve.optimal_max_lines is None
    assert curve.optimal_cumulative_rate is None
    assert curve.best_bucket is None


def test_best_bucket_tie_prefers_smaller_bucket():
    deliveries = _batch(10, 3, 2) + _batch(40, 3, 2)
    curve = analyze_patch_size_acceptance(deliveries, min_samples=5)
    assert curve.best_bucket.label == "0-25"


def test_open_bucket_never_becomes_the_bound():
    curve = analyze_patch_size_acceptance(_batch(5000, 10, 0), bucket_edges=(100,))
    assert curve.optimal_max_lines is None
    assert curve.best_bucket.label == "101+"


def test_order_independent_and_inputs_untouched():
    deliveries = _batch(10, 6, 1) + _batch(300, 2, 5) + _batch(60, 4, 4)
    snapshot = [dict(d) for d in deliveries]
    forward = analyze_patch_size_acceptance(deliveries)
    backward = analyze_patch_size_acceptance(list(reversed(deliveries)))
    assert forward == backward
    assert forward.to_dict() == backward.to_dict()
    assert deliveries == snapshot


def test_repo_filter_restricts_to_public_or_private_repo():
    deliveries = _batch(10, 5, 0, "public repo") + _batch(10, 0, 5, "private repo")
    public = analyze_patch_size_acceptance(deliveries, repo="public repo")
    private = analyze_patch_size_acceptance(deliveries, repo="private repo")
    assert public.accepted == 5 and public.delivered == 5
    assert public.optimal_max_lines == 25
    assert private.accepted == 0 and private.delivered == 5
    assert private.optimal_max_lines is None
    assert analyze_patch_size_acceptance(deliveries).delivered == 10


def test_objects_with_added_and_deleted_lines_are_summed():
    deliveries = [_Delivery(20, 10, True), _Delivery(1, 2, False)]
    curve = analyze_patch_size_acceptance(deliveries, bucket_edges=(10, 30), min_samples=1)
    assert [b.delivered for b in curve.buckets] == [1, 1, 0]
    assert curve.buckets[1].accepted == 1


def test_empty_input_yields_empty_curve():
    curve = analyze_patch_size_acceptance(iter([]))
    assert curve.delivered == 0
    assert curve.acceptance_rate is None
    assert curve.optimal_max_lines is None
    assert curve.best_bucket is None


def test_to_dict_has_fixed_shape():
    curve = analyze_patch_size_acceptance(_batch(10, 5, 0), bucket_edges=(25,))
    assert curve.to_dict() == {
        "repo": None,
        "target_rate": 0.8,
        "min_samples": 5,
        "delivered": 5,
        "accepted": 5,
        "acceptance_rate": 1.0,
        "optimal_max_lines": 25,
        "optimal_cumulative_rate": 1.0,
        "best_bucket": "0-25",
        "buckets": [
            {"label": "0-25", "lower": 0, "upper": 25, "delivered": 5, "accepted": 5,
             "acceptance_rate": 1.0},
            {"label": "26+", "lower": 26, "upper": None, "delivered": 0, "accepted": 0,
             "acceptance_rate": None},
        ],
    }


def test_render_markdown_is_signed_and_reports_bound():
    curve = analyze_patch_size_acceptance(_batch(10, 5, 0, "public repo"), repo="public repo")
    report = render_curve_md(curve)
    assert "Graded acceptance by patch size (public repo)" in report
    assert "| 0-25 | 5 | 5 | 100.0% |" in report
    assert "Optimal bounded task size: at most 25 diff lines" in report
    assert report.rstrip().endswith(f"— {SIGNATURE}")
    assert SIGNATURE == "The Ormas team"
    assert render_curve_md(curve) == report


def test_render_markdown_without_bound():
    report = render_curve_md(analyze_patch_size_acceptance([]))
    assert "No bounded task size sustains" in report
    assert "Best bucket" not in report
    assert "(all repos)" in report


@pytest.mark.parametrize(
    "deliveries",
    [None, "abc", b"abc", {"diff_lines": 1, "accepted": True}, 5],
)
def test_rejects_non_iterable_deliveries(deliveries):
    with pytest.raises(TypeError):
        analyze_patch_size_acceptance(deliveries)


@pytest.mark.parametrize(
    "record, error",
    [
        (None, TypeError),
        ([1, True], TypeError),
        ({"diff_lines": 3}, ValueError),
        ({"diff_lines": 3, "accepted": 1}, TypeError),
        ({"diff_lines": True, "accepted": True}, TypeError),
        ({"diff_lines": 2.5, "accepted": True}, TypeError),
        ({"diff_lines": -1, "accepted": True}, ValueError),
        ({"accepted": True}, ValueError),
        ({"lines_added": 1, "accepted": True}, ValueError),
        ({"diff_lines": 1, "accepted": True, "repo": "public"}, ValueError),
    ],
)
def test_rejects_invalid_deliveries(record, error):
    with pytest.raises(error):
        analyze_patch_size_acceptance([record])


@pytest.mark.parametrize(
    "edges, error",
    [
        ((), ValueError),
        ((0, 10), ValueError),
        ((10, 10), ValueError),
        ((20, 10), ValueError),
        ((10, 2.5), TypeError),
        ((True,), TypeError),
        ({10, 20}, TypeError),
        (None, TypeError),
    ],
)
def test_rejects_invalid_edges(edges, error):
    with pytest.raises(error):
        analyze_patch_size_acceptance([], bucket_edges=edges)


@pytest.mark.parametrize(
    "target, error",
    [
        (0, ValueError),
        (1.5, ValueError),
        (-0.1, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (True, TypeError),
        ("0.8", TypeError),
    ],
)
def test_rejects_invalid_target_rate(target, error):
    with pytest.raises(error):
        analyze_patch_size_acceptance([], target_rate=target)


@pytest.mark.parametrize("min_samples, error", [(0, ValueError), (True, TypeError), (2.0, TypeError)])
def test_rejects_invalid_min_samples(min_samples, error):
    with pytest.raises(error):
        analyze_patch_size_acceptance([], min_samples=min_samples)


def test_rejects_unknown_repo_filter():
    with pytest.raises(ValueError):
        analyze_patch_size_acceptance([], repo="internal")


def test_target_rate_of_one_requires_perfect_record():
    deliveries = _batch(10, 5, 0) + _batch(40, 4, 1)
    curve = analyze_patch_size_acceptance(deliveries, target_rate=1)
    assert curve.optimal_max_lines == 25
