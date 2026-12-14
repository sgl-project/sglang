# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""SGLANG_OPT_DSPARK_FUSED_MARKOV_STEP: one launch per vocab-parallel Markov draft
step instead of five (w1 gather, the w2 GEMV, the candidate kernel, the finish and
the index select of the next step).

Step ``s`` resolves the previous step's token from the candidates the ranks
exchanged (the finish of ``MarkovSampleStep``; step 0 reads the anchor), reads
that token's w1 row, computes this block's bias rows of ``w1[prev] @ w2_shard.T``
in the kernel, adds them to the base logits, keeps the rounded step logits on the
shard and writes the block's candidate (``_select_block``, the same Gumbel noise
per global token id). The caller exchanges the candidates between steps;
``fused_markov_finish`` resolves the last step's token.

Not bit-identical to the unfused path: the bias GEMV sums in another order than
cuBLAS's, so a bias can differ in its last bf16 bit, which can move a near-tie
draft token. The noise and the selection rule are the same.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.dspark.markov_sample import (
    _NO_INDEX,
    _PHILOX_ROUNDS,
    _ROUND_CODE,
    _round_to_step_dtype,
    _select_block,
)

# Shard rows per program and its warps. GB300, TP8 shard 32768 x rank 256: 256 / 8
# (a 128 KB w2 tile, 128 programs) measured fastest of 64-256 rows x 4-16 warps;
# 256 rows on 4 warps spills.
BLOCK = 256
NUM_WARPS = 8


@triton.jit
def _resolve_prev(
    G,
    row,
    BS,
    G_PARTS,
    G_WORLD: tl.constexpr,
    G_BLOCK: tl.constexpr,
):
    # _markov_sample_finish_kernel's reduction of the exchanged candidates.
    i = tl.arange(0, G_BLOCK)
    valid = i < G_PARTS * G_WORLD
    rank, part = i // G_PARTS, i % G_PARTS
    offset = ((rank * BS + row) * G_PARTS + part) * 2
    value = tl.load(G + offset, valid, -float("inf"))
    idx = tl.load(G + offset + 1, valid, 0).to(tl.int32, bitcast=True)
    idx &= _NO_INDEX
    valid &= idx != _NO_INDEX
    nan = valid & (value != value)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, value, -float("inf")), 0)
    wins = tl.where(has_nan, nan, valid & (value == maximum))
    return tl.min(tl.where(wins, idx, _NO_INDEX), 0)


@triton.jit
def _markov_fused_step_kernel(
    X,  # [rows, x_stride] base logits of this step (shard)
    XS,
    W1,  # [vocab, RANK] full markov_w1
    W2,  # [width, RANK] this rank's markov_w2 rows
    ANCHOR,  # [rows] int64 (step 0), row stride ANCHOR_STRIDE
    ANCHOR_STRIDE,
    G,  # [world * rows, g_parts * 2] float32 candidates of the previous step
    TOK,  # [rows, tok_stride] int64 tokens out (column step - 1 written)
    TOKS,
    T,
    OFFSET,
    L,  # [rows, l_stride] kept step logits (shard)
    LS,
    P,  # [rows, PARTS * 2] float32 candidates out
    BS,
    WIDTH,
    VOCAB_START,
    PARTS,
    G_PARTS,
    VOCAB,
    KEY,
    STEP,
    BLOCK: tl.constexpr,
    RANK: tl.constexpr,
    ROUND: tl.constexpr,
    FIRST: tl.constexpr,
    G_WORLD: tl.constexpr,
    G_BLOCK: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    i = part * BLOCK + tl.arange(0, BLOCK)
    valid = i < WIDTH
    # The base logits and the w2 rows do not depend on the previous token: load
    # them before resolving it, so their latency overlaps the candidate reduction.
    value = tl.load(X + row * XS + i, valid, 0).to(tl.float32)
    k = tl.arange(0, RANK)
    w = tl.load(W2 + i[:, None] * RANK + k[None, :], valid[:, None], 0)
    if FIRST:
        # The draft sampler's anchor is column 0 of the [bs, query_token_num]
        # draft input ids, a strided view.
        prev = tl.load(ANCHOR + row * ANCHOR_STRIDE)
    else:
        prev = _resolve_prev(G, row, BS, G_PARTS, G_WORLD, G_BLOCK).to(tl.int64)
        if part == 0:
            tl.store(TOK + row * TOKS + STEP - 1, prev)
    # An unresolved token (no finite candidate) reads row 0 rather than past w1.
    w1_row = tl.where((prev >= 0) & (prev < VOCAB), prev, 0)
    latent = tl.load(W1 + w1_row * RANK + k).to(tl.float32)
    acc = tl.sum(w.to(tl.float32) * latent[None, :], 1)
    # The bias in w2's dtype, as F.linear returns it.
    value += acc.to(W2.dtype.element_ty).to(tl.float32)
    value = _round_to_step_dtype(value, ROUND)
    tl.store(L + row * LS + i, value.to(L.dtype.element_ty), valid)
    _select_block(
        value,
        T,
        OFFSET,
        P,
        row,
        part,
        i,
        valid,
        PARTS,
        KEY,
        STEP,
        VOCAB_START,
        BLOCK,
        True,
        PHILOX_ROUNDS,
    )


@triton.jit
def _markov_fused_finish_kernel(
    G,
    TOK,
    TOKS,
    BS,
    G_PARTS,
    COL,
    G_WORLD: tl.constexpr,
    G_BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    prev = _resolve_prev(G, row, BS, G_PARTS, G_WORLD, G_BLOCK)
    tl.store(TOK + row * TOKS + COL, prev.to(tl.int64))


def fused_markov_step(
    *,
    base_logits: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    anchor: torch.Tensor,
    prev_candidates,
    tokens_out: torch.Tensor,
    temperatures: torch.Tensor,
    key: int,
    offset: torch.Tensor,
    step: int,
    logits_out: torch.Tensor,
    vocab_start: int,
    block: Optional[int] = None,
    num_warps: Optional[int] = None,
) -> torch.Tensor:
    """One fused draft step on a rank's vocab shard; returns this step's
    [rows, parts * 2] candidates for the caller to exchange. ``prev_candidates``
    is the previous step's exchanged [world * rows, g_parts * 2] candidates
    (None at step 0, which reads ``anchor``, [rows] int64 of any stride)."""
    block = BLOCK if block is None else block
    num_warps = NUM_WARPS if num_warps is None else num_warps
    rows, width = base_logits.shape
    rank = w1.shape[1]
    assert w2.shape == (width, rank) and w2.is_contiguous() and w1.is_contiguous()
    assert w1.dtype == w2.dtype
    assert base_logits.stride(1) == 1 and logits_out.stride(1) == 1
    assert logits_out.shape == base_logits.shape
    assert tokens_out.dtype == torch.int64 and tokens_out.stride(1) == 1
    assert anchor.shape == (rows,) and anchor.dtype == torch.int64
    assert temperatures.shape == (rows,) and temperatures.dtype == torch.float32
    assert temperatures.stride(0) == 1
    assert vocab_start % 4 == 0 and block % 4 == 0
    assert triton.next_power_of_2(rank) == rank
    step_dtype = logits_out.dtype
    parts = triton.cdiv(width, block)
    # The push gather moves 16-byte rows: an even count of (value, index) pairs.
    parts += parts % 2
    partial = torch.empty(
        (rows, parts, 2), device=base_logits.device, dtype=torch.float32
    )
    first = prev_candidates is None
    if first:
        g, g_parts = partial, 1
    else:
        g = prev_candidates
        g_parts = g.shape[1] // 2
        assert g.shape[0] % rows == 0 and g.dtype == torch.float32
    world = g.shape[0] // rows
    _markov_fused_step_kernel[(rows, parts)](
        base_logits,
        base_logits.stride(0),
        w1,
        w2,
        anchor,
        anchor.stride(0),
        g,
        tokens_out,
        tokens_out.stride(0),
        temperatures,
        offset,
        logits_out,
        logits_out.stride(0),
        partial,
        rows,
        width,
        vocab_start,
        parts,
        g_parts,
        w1.shape[0],
        key,
        step,
        BLOCK=block,
        RANK=rank,
        ROUND=_ROUND_CODE[step_dtype],
        FIRST=first,
        G_WORLD=world,
        G_BLOCK=triton.next_power_of_2(g_parts * world),
        PHILOX_ROUNDS=_PHILOX_ROUNDS,
        num_warps=num_warps,
    )
    return partial.view(rows, parts * 2)


def fused_markov_finish(
    *, candidates: torch.Tensor, tokens_out: torch.Tensor, col: int
) -> None:
    """Resolve the token of the step whose exchanged candidates are given into
    ``tokens_out[:, col]``."""
    rows = tokens_out.shape[0]
    g_parts = candidates.shape[1] // 2
    assert candidates.shape[0] % rows == 0
    world = candidates.shape[0] // rows
    _markov_fused_finish_kernel[(rows,)](
        candidates,
        tokens_out,
        tokens_out.stride(0),
        rows,
        g_parts,
        col,
        G_WORLD=world,
        G_BLOCK=triton.next_power_of_2(g_parts * world),
        num_warps=4,
    )
