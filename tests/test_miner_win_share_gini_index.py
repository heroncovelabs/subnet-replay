import json
import math
from types import SimpleNamespace

import pytest

from subnet_replay.miner_win_share_gini_index import (
    HIGHLY_CONCENTRATED,
    MODERATELY_CONCENTRATED,
    PRIVATE_REPO,
    PUBLIC_REPO,
    UNCONCENTRATED,
    AcceptanceRecord,
    anonymize_miner,
    compute_concentration,
    gini_coefficient,
    herfindahl_hirschman_index,
)


def _records(counts, repo=PUBLIC_REPO):
    return [AcceptanceRecord(f"hotkey-{index}", count, repo) for index, count in enumerate(counts)]


def test_gini_known_values():
    assert gini_coefficient([1, 1, 1, 1]) == pytest.approx(0.0)
    assert gini_coefficient([1, 2, 3, 4]) == pytest.approx(0.25)
    assert gini_coefficient([0, 0, 0, 4]) == pytest.approx(0.75)
    assert gini_coefficient([7]) == 0.0


def test_gini_is_order_independent():
    assert gini_coefficient([4, 1, 3, 2]) == gini_coefficient([1, 2, 3, 4])


def test_hhi_known_values():
    assert herfindahl_hirschman_index([1, 1, 1, 1]) == pytest.approx(0.25)
    assert herfindahl_hirschman_index([1, 2, 3, 4]) == pytest.approx(0.3)
    assert herfindahl_hirschman_index([0, 5]) == pytest.approx(1.0)


@pytest.mark.parametrize("values", [[], [0, 0]])
def test_index_helpers_reject_empty_or_zero_sum(values):
    with pytest.raises(ValueError):
        gini_coefficient(values)
    with pytest.raises(ValueError):
        herfindahl_hirschman_index(values)


@pytest.mark.parametrize("values", [None, "123", {"a": 1}, [1, True], [1, "2"]])
def test_index_helpers_reject_wrong_types(values):
    with pytest.raises(TypeError):
        gini_coefficient(values)
    with pytest.raises(TypeError):
        herfindahl_hirschman_index(values)


@pytest.mark.parametrize("values", [[1, -1], [1, math.nan], [1, math.inf]])
def test_index_helpers_reject_invalid_numbers(values):
    with pytest.raises(ValueError):
        gini_coefficient(values)
    with pytest.raises(ValueError):
        herfindahl_hirschman_index(values)


def test_equal_shares_are_fully_decentralized():
    report = compute_concentration(_records([5] * 10))
    assert report.miner_count == 10
    assert report.total_accepted == 50
    assert report.gini == pytest.approx(0.0)
    assert report.hhi == pytest.approx(0.1)
    assert report.hhi_points == pytest.approx(1000.0)
    assert report.normalized_hhi == pytest.approx(0.0)
    assert report.effective_miners == pytest.approx(10.0)
    assert report.top_share == pytest.approx(0.1)
    assert report.concentration == UNCONCENTRATED


def test_single_winner_is_highly_concentrated():
    report = compute_concentration(_records([0, 0, 0, 4]))
    assert report.miner_count == 4
    assert report.gini == pytest.approx(0.75)
    assert report.hhi == pytest.approx(1.0)
    assert report.normalized_hhi == pytest.approx(1.0)
    assert report.effective_miners == pytest.approx(1.0)
    assert report.top_share == 1.0
    assert report.concentration == HIGHLY_CONCENTRATED


def test_single_miner_monopoly():
    report = compute_concentration([AcceptanceRecord("solo", 3)])
    assert report.gini == 0.0
    assert report.hhi == 1.0
    assert report.normalized_hhi == 1.0
    assert report.concentration == HIGHLY_CONCENTRATED


def test_band_boundaries():
    assert compute_concentration(_records([1, 1, 1, 1])).concentration == MODERATELY_CONCENTRATED
    assert compute_concentration(_records([1, 2, 3, 4])).concentration == HIGHLY_CONCENTRATED
    assert compute_concentration(_records([1] * 6)).concentration == MODERATELY_CONCENTRATED
    assert compute_concentration(_records([1] * 7)).concentration == UNCONCENTRATED


def test_private_repo_records_are_excluded():
    records = _records([2, 2]) + [AcceptanceRecord("hotkey-0", 100, PRIVATE_REPO)]
    report = compute_concentration(records)
    assert report.total_accepted == 4
    assert report.excluded_private_records == 1
    assert report.gini == pytest.approx(0.0)


def test_records_for_same_miner_are_summed():
    records = [
        AcceptanceRecord("hotkey-a", 1),
        AcceptanceRecord("hotkey-a", 2),
        AcceptanceRecord("hotkey-b", 3),
    ]
    report = compute_concentration(records)
    assert report.miner_count == 2
    assert [item.accepted for item in report.shares] == [3, 3]
    assert report.gini == pytest.approx(0.0)


def test_accepts_mappings_objects_and_repo_spellings():
    records = [
        {"miner": "hotkey-a", "accepted": 3, "repo": "Public Repo"},
        SimpleNamespace(miner="hotkey-b", accepted=1, repo=" public "),
        {"miner": "hotkey-c", "accepted": 9, "repo": "private repo"},
    ]
    report = compute_concentration(records)
    assert report.total_accepted == 4
    assert report.excluded_private_records == 1
    assert report.hhi == pytest.approx((0.75 ** 2) + (0.25 ** 2))


def test_output_is_deterministic_and_anonymized():
    records = _records([3, 1, 4, 1, 5])
    forward = compute_concentration(records)
    backward = compute_concentration(list(reversed(records)))
    assert forward == backward
    payload = json.dumps(forward.to_dict(), sort_keys=True)
    assert "hotkey" not in payload
    assert payload == json.dumps(backward.to_dict(), sort_keys=True)
    ids = [item.miner_id for item in forward.shares]
    assert ids == sorted(ids)
    assert math.fsum(item.share for item in forward.shares) == pytest.approx(1.0)


def test_anonymize_miner_is_stable():
    label = anonymize_miner("hotkey-0")
    assert label == anonymize_miner("hotkey-0")
    assert label != anonymize_miner("hotkey-1")
    assert label.startswith("miner-") and len(label) == len("miner-") + 12
    with pytest.raises(ValueError):
        anonymize_miner("  ")


def test_secret_like_fields_never_leak():
    secret = "hunter2"
    report = compute_concentration([{"miner": "hotkey-a", "accepted": 1, "repo": "public", "token": secret}])
    assert secret not in json.dumps(report.to_dict())


@pytest.mark.parametrize("records", [None, "public repo", {"miner": "a"}, b"x"])
def test_rejects_non_record_iterables(records):
    with pytest.raises(TypeError):
        compute_concentration(records)


@pytest.mark.parametrize(
    "record",
    [
        {"accepted": 1, "repo": "public"},
        {"miner": "", "accepted": 1, "repo": "public"},
        {"miner": "a", "accepted": -1, "repo": "public"},
        {"miner": "a", "accepted": 1.5, "repo": "public"},
        {"miner": "a", "accepted": True, "repo": "public"},
        {"miner": "a", "accepted": 1, "repo": "internal"},
        {"miner": "a", "accepted": 1},
    ],
)
def test_rejects_malformed_records(record):
    with pytest.raises(ValueError):
        compute_concentration([record])


def test_rejects_malformed_dataclass_record():
    with pytest.raises(ValueError):
        AcceptanceRecord("a", -2)
    with pytest.raises(ValueError):
        AcceptanceRecord("a", 1, "secret")


@pytest.mark.parametrize(
    "records",
    [
        [],
        _records([0, 0]),
        _records([5], repo=PRIVATE_REPO),
    ],
)
def test_requires_accepted_public_repo_deliveries(records):
    with pytest.raises(ValueError, match="public repo"):
        compute_concentration(records)
