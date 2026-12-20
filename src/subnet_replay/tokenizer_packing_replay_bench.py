"""Offline tokenizer packing throughput and sequence-utilization replay (pure stdlib).

Each :class:`PackingSample` lists tokenized sequence lengths and the block
size they are packed into. Sequences are packed greedily in input order: a
sequence joins the current block when it fits in the remaining space,
otherwise the current block is closed (its free slots are zero padding) and a
new block is opened. Sequences are never split across blocks, so a sequence
longer than ``block_size`` is rejected.

For every sample, :func:`replay_packing` reports

``total_tokens``
    Sum of the sequence lengths (useful tokens).
``packed_blocks``
    Number of blocks used.
``utilization``
    ``total_tokens / (packed_blocks * block_size)`` rounded to 4 decimals;
    ``0.0`` when no blocks are used.
``tokens_per_second``
    ``total_tokens / elapsed_seconds`` rounded to 2 decimals, or ``None`` when
    ``elapsed_seconds`` is ``None`` or zero.

Results are returned in sample input order.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = ["PackingResult", "PackingSample", "replay_packing"]


@dataclass(frozen=True)
class PackingSample:
    sequence_lengths: Sequence[int]
    block_size: int


@dataclass(frozen=True)
class PackingResult:
    total_tokens: int
    packed_blocks: int
    utilization: float
    tokens_per_second: float | None


def _pack_blocks(sequence_lengths: Sequence[int], block_size: int) -> int:
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    blocks = 0
    remaining = 0
    for length in sequence_lengths:
        if length < 0:
            raise ValueError(f"sequence length must be non-negative, got {length}")
        if length > block_size:
            raise ValueError(
                f"sequence length {length} exceeds block_size {block_size}"
            )
        if length > remaining:
            blocks += 1
            remaining = block_size
        remaining -= length
    return blocks


def replay_packing(
    samples: Iterable[PackingSample], elapsed_seconds: float | None = None
) -> list[PackingResult]:
    """Replay ``samples`` in input order and return one result per sample."""
    if elapsed_seconds is not None and elapsed_seconds < 0:
        raise ValueError(f"elapsed_seconds must be non-negative, got {elapsed_seconds}")
    results = []
    for sample in samples:
        packed_blocks = _pack_blocks(sample.sequence_lengths, sample.block_size)
        total_tokens = sum(sample.sequence_lengths)
        padded_tokens = packed_blocks * sample.block_size
        utilization = round(total_tokens / padded_tokens, 4) if padded_tokens else 0.0
        tokens_per_second = (
            round(total_tokens / elapsed_seconds, 2) if elapsed_seconds else None
        )
        results.append(
            PackingResult(total_tokens, packed_blocks, utilization, tokens_per_second)
        )
    return results
