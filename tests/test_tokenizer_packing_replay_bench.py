import pytest

from subnet_replay.tokenizer_packing_replay_bench import (
    PackingResult,
    PackingSample,
    replay_packing,
)


def test_exact_fit_fills_blocks_completely():
    [result] = replay_packing([PackingSample([4, 4, 8], 8)])
    assert result == PackingResult(16, 2, 1.0, None)


def test_padding_lowers_utilization_to_four_decimals():
    # Blocks: [5] + 2 pad, [3, 3] + 1 pad, [4] + 3 pad -> 15 / 21.
    [result] = replay_packing([PackingSample([5, 3, 3, 4], 7)])
    assert result.total_tokens == 15
    assert result.packed_blocks == 3
    assert result.utilization == 0.7143


def test_sequences_are_kept_whole_within_blocks():
    # 6 + 6 would fit 12 tokens in 10 slots by splitting; whole sequences need 2 blocks.
    [result] = replay_packing([PackingSample([6, 6], 10)])
    assert result.packed_blocks == 2
    assert result.utilization == 0.6


def test_sequence_equal_to_block_size_is_allowed():
    [result] = replay_packing([PackingSample([10], 10)])
    assert result == PackingResult(10, 1, 1.0, None)


def test_empty_sample_uses_no_blocks():
    [result] = replay_packing([PackingSample([], 8)])
    assert result == PackingResult(0, 0, 0.0, None)


def test_samples_replay_in_input_order():
    samples = [PackingSample([3], 4), PackingSample([2, 2], 4), PackingSample([1], 2)]
    results = replay_packing(samples)
    assert [r.total_tokens for r in results] == [3, 4, 1]
    assert [r.utilization for r in results] == [0.75, 1.0, 0.5]


def test_throughput_with_timing_rounds_to_two_decimals():
    [result] = replay_packing([PackingSample([5, 5], 10)], elapsed_seconds=3)
    assert result.tokens_per_second == 3.33


def test_throughput_without_timing_is_none():
    samples = [PackingSample([5, 5], 10)]
    assert replay_packing(samples)[0].tokens_per_second is None
    assert replay_packing(samples, elapsed_seconds=None)[0].tokens_per_second is None
    assert replay_packing(samples, elapsed_seconds=0)[0].tokens_per_second is None


@pytest.mark.parametrize("block_size", [0, -4])
def test_non_positive_block_size_raises(block_size):
    with pytest.raises(ValueError, match="block_size"):
        replay_packing([PackingSample([1], block_size)])


def test_oversized_sequence_raises():
    with pytest.raises(ValueError, match="exceeds block_size"):
        replay_packing([PackingSample([3, 9], 8)])


def test_negative_sequence_length_raises():
    with pytest.raises(ValueError, match="non-negative"):
        replay_packing([PackingSample([-1], 8)])


def test_negative_elapsed_seconds_raises():
    with pytest.raises(ValueError, match="elapsed_seconds"):
        replay_packing([PackingSample([1], 8)], elapsed_seconds=-1)
