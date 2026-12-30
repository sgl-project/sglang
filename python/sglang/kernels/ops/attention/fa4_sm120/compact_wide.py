# Copyright (c) 2026, SGLang Team.
"""Length-aware Triton Split-KV task planner for SM120 verify CUDA graphs."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fa4_sm120.compact_wide_config import (
    CompactWideConfig,
)


@triton.jit
def _build(
    cu,
    lengths,
    live,
    valid_tokens,
    tasks,
    total,
    splits,
    token_splits,
    SLOTS: tl.constexpr,
    ROWS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_LANES: tl.constexpr,
    SPLIT_CAPACITY: tl.constexpr,
    MIN_BLOCKS: tl.constexpr,
    TILE_N: tl.constexpr,
    MAX_Q_LEN: tl.constexpr,
    Q_LANES: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    FLAT_LANES: tl.constexpr,
):
    row = tl.arange(0, ROWS)
    limit = tl.load(live)
    start = tl.load(cu + row, row < SLOTS, 0)
    end = tl.load(cu + row + 1, row < SLOTS, 0)
    active = (row < limit) & (end > start)
    length = tl.load(lengths + row, active, 0)
    blocks = tl.cdiv(length, TILE_N)
    grain = tl.maximum(tl.cdiv(tl.sum(blocks, 0), SPLIT_CAPACITY), MIN_BLOCKS)
    count = (blocks + grain - 1) // grain
    base = NUM_KV_HEADS * (tl.cumsum(count, 0) - count)
    tl.store(total, NUM_KV_HEADS * tl.sum(count, 0))
    tl.store(splits + row, count, row < SLOTS)

    # The combine grid owns packed tokens. Prefer an explicit live-token count
    # when provided so padding absorbed onto the last live row is unambiguously
    # zeroed; otherwise fall back to cu[limit] capped by MAX_Q_LEN on the tail row.
    explicit_valid = tl.load(valid_tokens)
    last = tl.maximum(limit - 1, 0)
    inferred_valid = tl.minimum(tl.load(cu + limit), tl.load(cu + last) + MAX_Q_LEN)
    valid_end = tl.minimum(
        tl.where(explicit_valid >= 0, explicit_valid, inferred_valid),
        MAX_TOKENS,
    )

    q = tl.arange(0, Q_LANES)
    off = start[:, None] + q[None, :]
    tl.store(
        token_splits + off,
        count[:, None],
        active[:, None]
        & (q[None, :] < MAX_Q_LEN)
        & (off < end[:, None])
        & (off < valid_end),
    )
    flat = tl.arange(0, FLAT_LANES)
    tl.store(token_splits + flat, 0, (flat >= valid_end) & (flat < MAX_TOKENS))

    width = (blocks + count - 1) // tl.maximum(count, 1)
    head = tl.arange(0, HEAD_LANES)
    for i in range(tl.max(count, 0)):
        idx = base[:, None] + head[None, :] * count[:, None] + i
        out = tasks + 6 * idx
        mask = (i < count[:, None]) & (head[None, :] < NUM_KV_HEADS)
        tl.store(out, row[:, None], mask)
        tl.store(out + 1, head[None, :], mask)
        tl.store(out + 2, i, mask)
        tl.store(out + 3, count[:, None], mask)
        tl.store(out + 4, (i * width)[:, None], mask)
        tl.store(out + 5, tl.minimum((i + 1) * width, blocks)[:, None], mask)


class CompactWide:
    """Graph-stable owner of length-aware Split-KV task tables per metadata bucket."""

    def __init__(
        self,
        cu: torch.Tensor,
        lengths: torch.Tensor,
        config: CompactWideConfig,
    ) -> None:
        if not config.supported:
            raise ValueError(
                f"Unsupported single-tile CompactWide configuration: {config}"
            )
        self.config = config
        slots = lengths.numel()
        assert 1 <= slots <= config.max_slots and cu.numel() == slots + 1
        for x in (cu, lengths):
            assert x.is_cuda and x.device == cu.device and x.dtype == torch.int32
            assert x.ndim == 1 and x.is_contiguous()
        self.cu = cu
        self.lengths = lengths
        opts = {"device": cu.device, "dtype": torch.int32}
        self.live = torch.full((1,), slots, **opts)
        # Sentinel -1 means derive valid_end from cu[live] inside _build.
        self.valid_tokens = torch.full((1,), -1, **opts)
        grid = config.grid_size(slots)
        tokens = config.max_q_len * slots
        self.buffers = (
            torch.empty((grid, 6), **opts),
            torch.empty(1, **opts),
            torch.empty(slots, **opts),
            torch.empty(tokens, **opts),
            torch.arange(tokens + 1, **opts),
        )

    def set_live(
        self,
        rows: int,
        valid_tokens: Optional[int | torch.Tensor] = None,
    ) -> None:
        """Update active request and token counts before graph replay (no D2H sync)."""
        slots = self.lengths.numel()
        assert 0 <= rows <= slots
        self.live.fill_(rows)
        if valid_tokens is None:
            self.valid_tokens.fill_(-1)
        elif isinstance(valid_tokens, torch.Tensor):
            assert (
                valid_tokens.numel() == 1
                and valid_tokens.is_cuda
                and valid_tokens.device == self.live.device
                and valid_tokens.dtype == torch.int32
            )
            self.valid_tokens.copy_(valid_tokens.view(1))
        else:
            assert 0 <= valid_tokens <= self.config.max_q_len * slots
            self.valid_tokens.fill_(valid_tokens)

    def __call__(self) -> None:
        slots = self.lengths.numel()
        max_tokens = self.config.max_q_len * slots
        _build[(1,)](
            self.cu,
            self.lengths,
            self.live,
            self.valid_tokens,
            *self.buffers[:4],
            SLOTS=slots,
            ROWS=max(16, triton.next_power_of_2(slots)),
            NUM_KV_HEADS=self.config.num_kv_heads,
            HEAD_LANES=triton.next_power_of_2(self.config.num_kv_heads),
            SPLIT_CAPACITY=self.config.split_capacity,
            MIN_BLOCKS=self.config.min_blocks,
            TILE_N=self.config.tile_n,
            MAX_Q_LEN=self.config.max_q_len,
            Q_LANES=triton.next_power_of_2(self.config.max_q_len),
            MAX_TOKENS=max_tokens,
            FLAT_LANES=max(16, triton.next_power_of_2(max_tokens)),
            num_warps=4,
        )
