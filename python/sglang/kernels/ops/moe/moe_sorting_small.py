# SPDX-License-Identifier: Apache-2.0
"""Single-launch MoE sorting (+ stage1 mxfp8/mxfp4 activation quant) for decode-sized
batches on the aiter MoE runner, installed as runtime patches on ``aiter.fused_moe``.

A sort these kernels do not cover goes to moe_sort_quant (one launch, + stage1 MXFP4
activation quant) when that supports it, to moe_sort_quant_large when it is larger and
carries the MXFP4 quant, and otherwise to aiter.

Output layouts match the aiter kernels bit-for-bit:
  sorted_ids[i]        = (topk_slot << 24) | token   (padding: (topk << 24) | M)
  sorted_weights       = pair weight                 (padding: 0)
  sorted_expert_ids[b] = expert of block b
  num_valid_ids        = [num_blocks * block_size, M]
  quant a1             = per-token fp8 rows; e8m0 RoundUp scale byte per
                         (sorted_row, group) at aiter's mx_scale_shuffle_idx address
"""

from __future__ import annotations

import functools
import inspect
import logging
from contextvars import ContextVar

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.aiter_moe_addend import take_moe_output_addend
from sglang.kernels.ops.moe.moe_sort_quant import (
    MAX_QUANT_TOKENS,
    MAX_TOKENS,
    moe_sort_quant,
    moe_sort_quant_supported,
)
from sglang.kernels.ops.moe.moe_sort_quant_large import (
    moe_sort_quant_large,
    moe_sort_quant_large_supported,
)
from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)

# Kimi-K3's (E=896, top-16) shape beats aiter's sort + quant up to 1024 pairs on MI355X
_KIMI_K3_MOE_SHAPE = (896, 16)
_KIMI_K3_SMALL_SORT_MAX_PAIRS = 1024


@triton.jit
def _f32_to_e2m1(qx):
    # round-to-nearest-even onto the e2m1 grid, saturating at 6.0
    q = qx.to(tl.uint32, bitcast=True)
    s = q & 0x80000000
    q = q ^ s
    qf = q.to(tl.float32, bitcast=True)
    saturate = qf >= 6.0
    denormal = (~saturate) & (qf < 1.0)
    normal = ~(saturate | denormal)
    DENORM_INT: tl.constexpr = ((127 - 1) + (23 - 1) + 1) << 23
    denorm_f: tl.constexpr = tl.cast(DENORM_INT, tl.float32, bitcast=True)
    dx = (qf + denorm_f).to(tl.uint32, bitcast=True)
    dx = (dx - DENORM_INT).to(tl.uint8)
    mant_odd = (q >> 22) & 1
    nx = q - (126 << 23) + ((1 << 21) - 1)
    nx = ((nx + mant_odd) >> 22).to(tl.uint8)
    code = tl.full(q.shape, 0x7, tl.uint8)
    code = tl.where(normal, nx, code)
    code = tl.where(denormal, dx, code)
    return code | (s >> 28).to(tl.uint8)


@triton.jit
def _mx_quant_row(
    qx_ptr,
    qx_stride,
    qout_ptr,
    token_p,
    write_row,
    c0,
    N_COLS: tl.constexpr,
    QCHUNK: tl.constexpr,
    MX_FP4: tl.constexpr,
):
    # mirrors fused_dynamic_mx_quant_moe_sort: e8m0 RoundUp scale; returns the exponents
    offs_q = tl.arange(0, QCHUNK)
    x = tl.load(qx_ptr + token_p * qx_stride + c0 + offs_q).to(tl.float32)
    x2 = tl.reshape(x, (QCHUNK // 32, 32))
    amax = tl.maximum(tl.max(tl.abs(x2), axis=1), 1e-10)
    if MX_FP4:
        sf = amax * (1.0 / 6.0)
    else:
        sf = amax * (1.0 / 448.0)
    bits = sf.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    exp = tl.where((bits & 0x7FFFFF) != 0, exp + 1, exp)
    if write_row:
        if MX_FP4:
            inv = ((254 - exp) << 23).to(tl.float32, bitcast=True)
            code = _f32_to_e2m1(x2 * inv[:, None])
            lo, hi = tl.split(tl.reshape(code, (QCHUNK // 2, 2)))
            tl.store(
                qout_ptr
                + token_p * (N_COLS // 2)
                + c0 // 2
                + tl.arange(0, QCHUNK // 2),
                lo | (hi << 4),
            )
        else:
            scale = (exp << 23).to(tl.float32, bitcast=True)
            q = tl.clamp(x2 / scale[:, None], -448.0, 448.0)
            tl.store(
                qout_ptr + token_p * N_COLS + c0 + offs_q,
                tl.reshape(q, (QCHUNK,)).to(qout_ptr.dtype.element_ty),
            )
    return exp


@triton.jit
def _mx_quant_chunk(
    qx_ptr,
    qx_stride,
    qout_ptr,
    qscale_ptr,
    token_p,
    dest_p,
    write_row,
    c0,
    N_COLS: tl.constexpr,
    QCHUNK: tl.constexpr,
    SCALEN_PAD: tl.constexpr,
    MX_FP4: tl.constexpr,
):
    # one pair's chunk: its token's row (when write_row) plus the scales at its swizzled address
    exp = _mx_quant_row(
        qx_ptr, qx_stride, qout_ptr, token_p, write_row, c0, N_COLS, QCHUNK, MX_FP4
    )
    base_sw = (
        (dest_p // 32) * (SCALEN_PAD * 32) + (dest_p % 16) * 4 + (dest_p % 32) // 16
    )
    y = c0 // 32 + tl.arange(0, QCHUNK // 32)
    sw = base_sw + (y // 8) * 256 + (y % 4) * 64 + ((y % 8) // 4) * 2
    tl.store(qscale_ptr + sw, exp.to(tl.uint8))


# P <= 64: one sort CTA does the whole P x P rank compare
# per-M ints stay unspecialized so prefill sizes reuse the graph-capture compiles
@triton.jit(do_not_specialize=["M", "moe_buf_numel", "num_buf"])
def _moe_sorting_small_kernel(
    topk_ids_ptr,  # [M, topk] i32
    topk_weights_ptr,  # [M, topk] fp32
    sorted_ids_ptr,  # [max_padded] i32
    sorted_weights_ptr,  # [max_padded] fp32
    sorted_expert_ids_ptr,  # [max_blocks] i32
    num_valid_ids_ptr,  # [2] i32
    moe_buf_ptr,
    moe_buf_numel,
    qx_ptr,  # [M, N_COLS] activations to mx-quantize (EMIT_MX only)
    qx_stride,  # row stride of qx (a column slice of a wider GEMM output)
    qout_ptr,  # [M, N_COLS] fp8 or [M, N_COLS // 2] packed fp4 out
    qscale_ptr,  # swizzled e8m0 bytes, one per (sorted_row, group)
    M,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    P_POW2: tl.constexpr,  # >= M * topk
    PAD_POW2: tl.constexpr,  # >= (M * topk) * BLOCK_SIZE (worst-case padded len)
    BUF_BLOCK: tl.constexpr,
    num_buf,  # buf-zero CTAs occupy pids [1, num_buf]
    EMIT_MX: tl.constexpr,  # also emit the mx quant of qx (group_size 32)
    MX_FP4: tl.constexpr,  # packed fp4 instead of fp8 elements
    N_COLS: tl.constexpr,
    QCHUNK: tl.constexpr,  # columns per quant iteration (multiple of 32)
    SCALEN_PAD: tl.constexpr,  # ceil(N_COLS/32 / 8) * 8
):
    pid = tl.program_id(0)
    if pid > 0 and pid <= num_buf:
        offs = (pid - 1) * BUF_BLOCK + tl.arange(0, BUF_BLOCK)
        tl.store(
            moe_buf_ptr + offs,
            tl.zeros((BUF_BLOCK,), moe_buf_ptr.dtype.element_ty),
            mask=offs < moe_buf_numel,
        )
        return

    P = M * TOPK
    offs_p = tl.arange(0, P_POW2)
    # the quant CTAs recompute the P x P sort math instead of waiting on pid 0
    mask_p = offs_p < P
    # sentinel expert keeps inactive lanes out of every "smaller expert" count
    e = tl.load(topk_ids_ptr + offs_p, mask=mask_p, other=0x7FFFFFFF)
    w = tl.load(topk_weights_ptr + offs_p, mask=mask_p, other=0.0)
    token = offs_p // TOPK
    slot = offs_p % TOPK

    # Stable rank within the pair's expert, and per-expert pair count.
    same = e[:, None] == e[None, :]
    rank = tl.sum(tl.where(same & (offs_p[None, :] < offs_p[:, None]), 1, 0), axis=1)
    cnt = tl.sum(tl.where(same & mask_p[None, :], 1, 0), axis=1)
    blocks_of_e = (cnt + BLOCK_SIZE - 1) // BLOCK_SIZE
    is_leader = (rank == 0) & mask_p

    # leaders carry their expert's block count
    smaller = e[None, :] < e[:, None]
    blocks_before = tl.sum(
        tl.where(smaller & is_leader[None, :], blocks_of_e[None, :], 0), axis=1
    )
    dest = blocks_before * BLOCK_SIZE + rank

    if EMIT_MX and pid > num_buf:
        # quant CTA: one (pair, column-chunk) slice, mirroring fused_dynamic_mxfp8_quant_moe_sort
        q_id = pid - num_buf - 1
        CHUNKS: tl.constexpr = N_COLS // QCHUNK
        p = q_id // CHUNKS
        c0 = (q_id % CHUNKS) * QCHUNK

        if p < P:
            token_p = tl.sum(tl.where(offs_p == p, token, 0), axis=0)
            dest_p = tl.sum(tl.where(offs_p == p, dest, 0), axis=0)
            # one out row per token (pairs are token-major)
            _mx_quant_chunk(
                qx_ptr,
                qx_stride,
                qout_ptr,
                qscale_ptr,
                token_p,
                dest_p,
                p % TOPK == 0,
                c0,
                N_COLS,
                QCHUNK,
                SCALEN_PAD,
                MX_FP4,
            )
        return

    total_blocks = tl.sum(tl.where(is_leader, blocks_of_e, 0), axis=0)
    num_valid = total_blocks * BLOCK_SIZE

    # pid 0: pad the whole used region first, then scatter the real pairs over it
    offs_pad = tl.arange(0, PAD_POW2)
    pad_mask = offs_pad < num_valid
    pad_val = (TOPK << 24) | M
    tl.store(
        sorted_ids_ptr + offs_pad,
        tl.full((PAD_POW2,), 0, tl.int32) + pad_val,
        mask=pad_mask,
    )
    tl.store(
        sorted_weights_ptr + offs_pad, tl.zeros((PAD_POW2,), tl.float32), mask=pad_mask
    )
    tl.debug_barrier()
    tl.store(sorted_ids_ptr + dest, (slot << 24) | token, mask=mask_p)
    tl.store(sorted_weights_ptr + dest, w, mask=mask_p)

    # leaders write their expert into each of their blocks: at most 2 with P <= 2 * BLOCK_SIZE
    for j in tl.static_range(2):
        bm = is_leader & (j < blocks_of_e)
        tl.store(sorted_expert_ids_ptr + blocks_before + j, e, mask=bm)

    tl.store(
        num_valid_ids_ptr + tl.arange(0, 2),
        tl.where(tl.arange(0, 2) == 0, num_valid, M),
    )


@triton.jit
def _expert_chunk_blocks(e, offs_chunk, BLOCK_SIZE: tl.constexpr):
    cnt = tl.sum((e[:, None] == offs_chunk[None, :]).to(tl.int32), axis=0)
    return cnt, (cnt + BLOCK_SIZE - 1) // BLOCK_SIZE


# per-M ints stay unspecialized so prefill sizes reuse the graph-capture compiles
@triton.jit(do_not_specialize=["M", "moe_buf_numel", "num_buf"])
def _moe_sorting_small_kernel_distributed(
    topk_ids_ptr,  # [M, topk] i32
    topk_weights_ptr,  # [M, topk] fp32
    sorted_ids_ptr,  # [max_padded] i32
    sorted_weights_ptr,  # [max_padded] fp32
    sorted_expert_ids_ptr,  # [max_blocks] i32
    num_valid_ids_ptr,  # [2] i32
    moe_buf_ptr,
    moe_buf_numel,
    qx_ptr,  # [M, N_COLS] activations to mx-quantize (EMIT_MX only)
    qx_stride,  # row stride of qx (a column slice of a wider GEMM output)
    qout_ptr,  # [M, N_COLS] fp8 or [M, N_COLS // 2] packed fp4 out
    qscale_ptr,  # swizzled e8m0 bytes, one per (sorted_row, group)
    M,
    num_experts,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    P_POW2: tl.constexpr,  # >= M * topk
    P_CHUNK: tl.constexpr,  # tile width for pairwise/expert-space loops
    E_CEIL: tl.constexpr,  # num_experts rounded up to P_CHUNK
    PAD_POW2: tl.constexpr,  # >= (M * topk) * BLOCK_SIZE (worst-case padded len)
    BUF_BLOCK: tl.constexpr,
    num_buf,  # buf-zero CTAs occupy pids [1, num_buf]
    EMIT_MX: tl.constexpr,  # also emit the mx quant of qx (group_size 32)
    MX_FP4: tl.constexpr,  # packed fp4 instead of fp8 elements
    N_COLS: tl.constexpr,
    QCHUNK: tl.constexpr,  # columns per quant iteration (multiple of 32)
    SCALEN_PAD: tl.constexpr,  # ceil(N_COLS/32 / 8) * 8
):
    pid = tl.program_id(0)
    P = M * TOPK
    offs_p = tl.arange(0, P_POW2)
    mask_p = offs_p < P
    # sentinel expert keeps inactive lanes out of every "smaller expert" count
    e = tl.load(topk_ids_ptr + offs_p, mask=mask_p, other=0x7FFFFFFF)

    # one writer per byte: expert-chunk CTAs, then num_buf zero-fill CTAs, then one CTA per pair
    NUM_ECHUNK: tl.constexpr = E_CEIL // P_CHUNK

    if pid < NUM_ECHUNK:
        # expert-chunk CTA: expert-id table, block-tail padding and (last chunk) num_valid
        x0 = pid * P_CHUNK
        offs_x = x0 + tl.arange(0, P_CHUNK)
        cnt_x, blocks_x = _expert_chunk_blocks(e, offs_x, BLOCK_SIZE)
        # a runtime `if` inside static_range mis-lowers, so accumulate under a uniform mask
        blocks_before_chunk = tl.zeros((), tl.int32)
        for y0 in tl.static_range(0, E_CEIL, P_CHUNK):
            offs_y = y0 + tl.arange(0, P_CHUNK)
            cnt_y, blocks_y = _expert_chunk_blocks(e, offs_y, BLOCK_SIZE)
            blocks_before_chunk += tl.sum(tl.where(offs_y < x0, blocks_y, 0), axis=0)
        # exclusive prefix within the chunk
        prefix_x = tl.sum(
            tl.where(offs_x[None, :] < offs_x[:, None], blocks_x[None, :], 0), axis=1
        )
        bb_x = blocks_before_chunk + prefix_x

        MAX_BLOCKS_PER_EXPERT: tl.constexpr = (P_POW2 + BLOCK_SIZE - 1) // BLOCK_SIZE
        for j in tl.static_range(MAX_BLOCKS_PER_EXPERT):
            bm = (offs_x < num_experts) & (j < blocks_x)
            tl.store(sorted_expert_ids_ptr + bb_x + j, offs_x, mask=bm)

        pad_val = (TOPK << 24) | M
        for j in tl.static_range(MAX_BLOCKS_PER_EXPERT * BLOCK_SIZE):
            pm = (j >= cnt_x) & (j < blocks_x * BLOCK_SIZE)
            tl.store(sorted_ids_ptr + bb_x * BLOCK_SIZE + j, pad_val, mask=pm)
            tl.store(sorted_weights_ptr + bb_x * BLOCK_SIZE + j, 0.0, mask=pm)

        if pid == NUM_ECHUNK - 1:
            num_valid = (blocks_before_chunk + tl.sum(blocks_x, axis=0)) * BLOCK_SIZE
            tl.store(
                num_valid_ids_ptr + tl.arange(0, 2),
                tl.where(tl.arange(0, 2) == 0, num_valid, M),
            )
        return

    if pid < NUM_ECHUNK + num_buf:
        offs = (pid - NUM_ECHUNK) * BUF_BLOCK + tl.arange(0, BUF_BLOCK)
        tl.store(
            moe_buf_ptr + offs,
            tl.zeros((BUF_BLOCK,), moe_buf_ptr.dtype.element_ty),
            mask=offs < moe_buf_numel,
        )
        return

    # per-pair CTA: dest = blocks of smaller experts * BLOCK_SIZE + stable rank in its expert
    p = pid - NUM_ECHUNK - num_buf
    if p >= P:
        return

    e_p = tl.sum(tl.where(offs_p == p, e, 0), axis=0)
    rank_p = tl.sum(tl.where((offs_p < p) & (e == e_p), 1, 0), axis=0)
    bb_p = tl.zeros((), tl.int32)
    for x0 in tl.static_range(0, E_CEIL, P_CHUNK):
        offs_x = x0 + tl.arange(0, P_CHUNK)
        cnt_x, blocks_x = _expert_chunk_blocks(e, offs_x, BLOCK_SIZE)
        bb_p += tl.sum(tl.where(offs_x < e_p, blocks_x, 0), axis=0)
    dest_p = bb_p * BLOCK_SIZE + rank_p

    token_p2 = p // TOPK
    slot_p = p % TOPK
    w_p = tl.load(topk_weights_ptr + p)
    tl.store(sorted_ids_ptr + dest_p, (slot_p << 24) | token_p2)
    tl.store(sorted_weights_ptr + dest_p, w_p)

    if EMIT_MX:
        for cc in tl.static_range(N_COLS // QCHUNK):
            _mx_quant_chunk(
                qx_ptr,
                qx_stride,
                qout_ptr,
                qscale_ptr,
                p // TOPK,
                dest_p,
                p % TOPK == 0,
                cc * QCHUNK,
                N_COLS,
                QCHUNK,
                SCALEN_PAD,
                MX_FP4,
            )


@triton.jit
def _sorted_mx_quant(
    q_id,
    topk_ids_ptr,
    qx_ptr,
    qx_stride,
    qout_ptr,
    qscale_ptr,
    M,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    P_POW2: tl.constexpr,
    E_POW2: tl.constexpr,
    N_COLS: tl.constexpr,
    QCHUNK: tl.constexpr,
    SCALEN_PAD: tl.constexpr,
    TOPK_POW2: tl.constexpr,
    MX_FP4: tl.constexpr,
):
    # One (token, column chunk): quantize it once, mirroring
    # fused_dynamic_mx_quant_moe_sort, and place its e8m0 scales at the sorted
    # row of each of the token's TOPK pairs (dest = blocks before the expert *
    # BLOCK_SIZE + rank within the expert), as the sort CTA lays them out.
    CHUNKS: tl.constexpr = N_COLS // QCHUNK
    t = q_id // CHUNKS
    c0 = (q_id % CHUNKS) * QCHUNK
    if t < M:
        P = M * TOPK
        offs_p = tl.arange(0, P_POW2)
        e_all = tl.load(topk_ids_ptr + offs_p, mask=offs_p < P, other=E_POW2 - 1)
        offs_e = tl.arange(0, E_POW2)
        cnt = tl.where(offs_e < E_POW2 - 1, tl.histogram(e_all, E_POW2), 0)
        blocks = (cnt + BLOCK_SIZE - 1) // BLOCK_SIZE
        blocks_before = tl.cumsum(blocks, 0) - blocks

        offs_j = tl.arange(0, TOPK_POW2)
        mask_j = offs_j < TOPK
        p_j = t * TOPK + offs_j
        e_j = tl.load(topk_ids_ptr + p_j, mask=mask_j, other=0)
        earlier_same = (e_all[None, :] == e_j[:, None]) & (
            offs_p[None, :] < p_j[:, None]
        )
        rank_j = tl.sum(tl.where(earlier_same, 1, 0), axis=1)
        dest_j = tl.gather(blocks_before, e_j, 0) * BLOCK_SIZE + rank_j

        exp = _mx_quant_row(
            qx_ptr, qx_stride, qout_ptr, t, True, c0, N_COLS, QCHUNK, MX_FP4
        )
        base_sw = (
            (dest_j // 32) * (SCALEN_PAD * 32) + (dest_j % 16) * 4 + (dest_j % 32) // 16
        )
        y = c0 // 32 + tl.arange(0, QCHUNK // 32)
        sw = (
            base_sw[:, None]
            + ((y // 8) * 256 + (y % 4) * 64 + ((y % 8) // 4) * 2)[None, :]
        )
        tl.store(
            qscale_ptr + sw,
            tl.broadcast_to(exp[None, :], (TOPK_POW2, QCHUNK // 32)).to(tl.uint8),
            mask=mask_j[:, None],
        )


# histogram + bitonic sort keep every pair in registers of one CTA
@triton.jit(do_not_specialize=["M", "moe_buf_numel", "num_buf"])
def _moe_sorting_small_kernel_sorted(
    topk_ids_ptr,  # [M, topk] i32
    topk_weights_ptr,  # [M, topk] fp32
    sorted_ids_ptr,  # [max_padded] i32
    sorted_weights_ptr,  # [max_padded] fp32
    sorted_expert_ids_ptr,  # [max_blocks] i32
    num_valid_ids_ptr,  # [2] i32
    moe_buf_ptr,
    moe_buf_numel,
    M,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    P_POW2: tl.constexpr,  # >= M * topk
    E_POW2: tl.constexpr,  # > num_experts; bin E_POW2 - 1 holds the inactive lanes
    PAD_POW2: tl.constexpr,  # >= (M * topk) * BLOCK_SIZE (worst-case padded len)
    BUF_BLOCK: tl.constexpr,
    num_buf,  # buf-zero CTAs occupy pids [1, num_buf]
    qx_ptr=None,  # [M, N_COLS] activations to mx-quantize (EMIT_MX only)
    qx_stride=0,  # row stride of qx (a column slice of a wider GEMM output)
    qout_ptr=None,  # [M, N_COLS] fp8 or [M, N_COLS // 2] packed fp4 out
    qscale_ptr=None,  # swizzled e8m0 bytes, one per (sorted_row, group)
    EMIT_MX: tl.constexpr = False,  # quant CTAs (token, chunk) follow the buf CTAs
    MX_FP4: tl.constexpr = False,  # packed fp4 instead of fp8 elements
    N_COLS: tl.constexpr = 32,
    QCHUNK: tl.constexpr = 32,
    SCALEN_PAD: tl.constexpr = 8,
    TOPK_POW2: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    if EMIT_MX and pid > num_buf:
        _sorted_mx_quant(
            pid - num_buf - 1,
            topk_ids_ptr,
            qx_ptr,
            qx_stride,
            qout_ptr,
            qscale_ptr,
            M,
            TOPK,
            BLOCK_SIZE,
            P_POW2,
            E_POW2,
            N_COLS,
            QCHUNK,
            SCALEN_PAD,
            TOPK_POW2,
            MX_FP4,
        )
        return
    if pid > 0:
        offs = (pid - 1) * BUF_BLOCK + tl.arange(0, BUF_BLOCK)
        tl.store(
            moe_buf_ptr + offs,
            tl.zeros((BUF_BLOCK,), moe_buf_ptr.dtype.element_ty),
            mask=offs < moe_buf_numel,
        )
        return

    P = M * TOPK
    offs_p = tl.arange(0, P_POW2)
    e = tl.load(topk_ids_ptr + offs_p, mask=offs_p < P, other=E_POW2 - 1)
    offs_e = tl.arange(0, E_POW2)
    cnt = tl.where(offs_e < E_POW2 - 1, tl.histogram(e, E_POW2), 0)
    blocks = (cnt + BLOCK_SIZE - 1) // BLOCK_SIZE
    # sorted position of a pair -> padded dest: add the block-tail padding of smaller experts
    shift = (tl.cumsum(blocks, 0) - blocks) * BLOCK_SIZE - (tl.cumsum(cnt, 0) - cnt)
    num_valid = tl.sum(blocks, 0) * BLOCK_SIZE

    # pad the whole used region first, then scatter the real pairs over it
    offs_pad = tl.arange(0, PAD_POW2)
    pad_mask = offs_pad < num_valid
    tl.store(
        sorted_ids_ptr + offs_pad,
        tl.full((PAD_POW2,), (TOPK << 24) | M, tl.int32),
        mask=pad_mask,
    )
    tl.store(
        sorted_weights_ptr + offs_pad, tl.zeros((PAD_POW2,), tl.float32), mask=pad_mask
    )
    tl.debug_barrier()

    # stable (expert, pair) order; inactive lanes sort last
    key = tl.sort(e * P_POW2 + offs_p)
    es = key // P_POW2
    ps = key % P_POW2
    valid = offs_p < P
    dest = offs_p + tl.gather(shift, tl.where(valid, es, 0), 0)
    tl.store(sorted_ids_ptr + dest, ((ps % TOPK) << 24) | (ps // TOPK), mask=valid)
    tl.store(
        sorted_weights_ptr + dest,
        tl.load(topk_weights_ptr + ps, mask=valid, other=0.0),
        mask=valid,
    )
    # every block holds a real pair; its pairs all write the same expert id
    tl.store(sorted_expert_ids_ptr + dest // BLOCK_SIZE, es, mask=valid)
    tl.store(
        num_valid_ids_ptr + tl.arange(0, 2),
        tl.where(tl.arange(0, 2) == 0, num_valid, M),
    )


def _ep_sort_supported(topk_ids, topk_weights, expert_mask, block_size):
    """gfx950 one-launch EP sort (ep_moe_sort_gfx950)."""
    from sglang.kernels.ops.moe.ep_moe_sort_gfx950 import ep_moe_sort_supported

    return ep_moe_sort_supported(topk_ids, topk_weights, expert_mask, block_size)


def _small_sort_supported(
    topk_ids, block_size, expert_mask, num_local_tokens, num_experts, emit_mx=True
):
    m, topk = topk_ids.shape
    p = m * topk
    max_pairs = (
        _KIMI_K3_SMALL_SORT_MAX_PAIRS
        if (num_experts, topk) == _KIMI_K3_MOE_SHAPE
        else 256
    )
    return (
        expert_mask is None
        and num_local_tokens is None
        and p <= max_pairs
        # ponytail: the distributed variant scans every 64-expert chunk per pair, so it beats
        # aiter at E=129 but loses at E=513; cutoff untuned in between. The no-quant
        # path past 32 pairs takes the histogram + bitonic sort kernel instead, which
        # does not scan per expert chunk (measured up to E=896, i.e. E_POW2 <= 1024).
        and (
            (p <= 64 and p <= 2 * block_size)
            or num_experts <= 256
            or (not emit_mx and p > 32 and num_experts < 1024)
            or (emit_mx and p > 64 and 256 < num_experts < 1024)
        )
        and topk < 128
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
    )


def _run_small_sort(
    topk_ids,
    topk_weights,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    moe_buf,
    block_size,
    mx_quant_input,
    num_experts,
    mx_fp4=False,
):
    m, topk = topk_ids.shape
    p = m * topk
    buf_block = 4096
    emit_mx = mx_quant_input is not None
    if emit_mx:
        n_cols = mx_quant_input.shape[-1]
        # columns per quant program: 2048 where it divides the row, else 512
        # (Kimi-K3.1's 3584-wide latent rows)
        qchunk = 2048 if n_cols % 2048 == 0 else 512
        scalen_pad = ((n_cols // 32 + 7) // 8) * 8
        max_padded = sorted_ids.shape[0]
        if mx_fp4:
            qout = torch.empty(
                m, n_cols // 2, dtype=torch.uint8, device=topk_ids.device
            )
        else:
            qout = torch.empty(
                m, n_cols, dtype=torch.float8_e4m3fn, device=topk_ids.device
            )
        qscale = torch.empty(
            ((max_padded + 31) // 32) * 32,
            scalen_pad,
            dtype=torch.uint8,
            device=topk_ids.device,
        )
    else:
        n_cols, scalen_pad = 32, 8
        qchunk = n_cols
        qout = qscale = moe_buf  # unused placeholder pointers
    num_buf = triton.cdiv(max(moe_buf.numel(), 1), buf_block)
    sorted_emit = emit_mx and p > 64 and num_experts > 256
    if (not emit_mx and p > 32) or sorted_emit:
        # beyond one 32-lane tile the sort variant beats both P x P compare kernels;
        # with the quant at E > 256 it also beats them past 64 pairs
        num_quant = m * (n_cols // qchunk) if sorted_emit else 0
        quant = (
            dict(
                qx_ptr=mx_quant_input,
                qx_stride=mx_quant_input.stride(0),
                qout_ptr=qout,
                qscale_ptr=qscale,
                EMIT_MX=True,
                MX_FP4=mx_fp4,
                N_COLS=n_cols,
                QCHUNK=qchunk,
                SCALEN_PAD=scalen_pad,
                TOPK_POW2=triton.next_power_of_2(topk),
            )
            if sorted_emit
            else {}
        )
        _moe_sorting_small_kernel_sorted[(1 + num_buf + num_quant,)](
            topk_ids,
            topk_weights,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            moe_buf.numel(),
            m,
            TOPK=topk,
            BLOCK_SIZE=block_size,
            P_POW2=triton.next_power_of_2(p),
            E_POW2=triton.next_power_of_2(num_experts + 1),
            PAD_POW2=triton.next_power_of_2(p * block_size),
            BUF_BLOCK=buf_block,
            num_buf=num_buf,
            num_warps=4,
            **quant,
        )
        if sorted_emit:
            return qout, qscale.view(torch.float8_e8m0fnu)
        return None
    if p <= 64 and p <= 2 * block_size:
        # compact variant: one sort CTA does the P x P rank compare
        num_quant = (p * (n_cols // qchunk)) if emit_mx else 0
        grid = (1 + num_buf + num_quant,)
        _moe_sorting_small_kernel[grid](
            topk_ids,
            topk_weights,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            moe_buf,
            moe_buf.numel(),
            mx_quant_input if emit_mx else moe_buf,
            mx_quant_input.stride(0) if emit_mx else 0,
            qout,
            qscale,
            m,
            TOPK=topk,
            BLOCK_SIZE=block_size,
            P_POW2=triton.next_power_of_2(p),
            PAD_POW2=triton.next_power_of_2(p * block_size),
            BUF_BLOCK=buf_block,
            num_buf=num_buf,
            EMIT_MX=emit_mx,
            MX_FP4=mx_fp4,
            N_COLS=n_cols,
            QCHUNK=qchunk,
            SCALEN_PAD=scalen_pad,
            num_warps=4,
        )
        if emit_mx:
            return qout, qscale.view(torch.float8_e8m0fnu)
        return None
    # distributed variant: 64-wide expert/pair tiles, one writer per byte
    p_chunk = 64
    num_echunk = (num_experts + p_chunk - 1) // p_chunk
    num_pair = p
    grid = (num_echunk + num_buf + num_pair,)
    _moe_sorting_small_kernel_distributed[grid](
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        moe_buf.numel(),
        mx_quant_input if emit_mx else moe_buf,
        mx_quant_input.stride(0) if emit_mx else 0,
        qout,
        qscale,
        m,
        num_experts,
        TOPK=topk,
        BLOCK_SIZE=block_size,
        P_POW2=triton.next_power_of_2(p),
        P_CHUNK=p_chunk,
        E_CEIL=(num_experts + p_chunk - 1) // p_chunk * p_chunk,
        PAD_POW2=triton.next_power_of_2(p * block_size),
        BUF_BLOCK=buf_block,
        num_buf=num_buf,
        EMIT_MX=emit_mx,
        MX_FP4=mx_fp4,
        N_COLS=n_cols,
        QCHUNK=qchunk,
        SCALEN_PAD=scalen_pad,
        num_warps=8,
    )
    if emit_mx:
        return qout, qscale.view(torch.float8_e8m0fnu)
    return None


# aiter calls _moe_sorting_impl from inside fused_moe without passing hidden_states through
_pending_quant_input: ContextVar[torch.Tensor | None] = ContextVar(
    "aiter_pending_quant_input", default=None
)
# stage1 will ask for mxfp4 rather than mxfp8 activations
_pending_quant_fp4: ContextVar[bool] = ContextVar(
    "aiter_pending_quant_fp4", default=False
)
# the sort-time mxfp8 quant, handed on to the patched fused_dynamic_mxfp8_quant_moe_sort
_emitted_quant: ContextVar[tuple[torch.Tensor, torch.Tensor] | None] = ContextVar(
    "aiter_emitted_quant", default=None
)
# stage1 activations aiter will quantize to MXFP4 after sorting, and that quant once the
# one-launch sort emitted it: (a1, a1_scale, sorted_ids, input)
_pending_fp4_input: ContextVar[torch.Tensor | None] = ContextVar(
    "aiter_pending_fp4_input", default=None
)
_emitted_fp4_quant: ContextVar[tuple | None] = ContextVar(
    "aiter_emitted_fp4_quant", default=None
)
# EP block-FP8: activations aiter will quantize per 1x128 (transposed scale) for its 1-stage kernel, and that quant
# once the one-launch EP sort emitted it: (input, a1, a1_scale)
_pending_fp8_input: ContextVar[torch.Tensor | None] = ContextVar(
    "aiter_pending_fp8_input", default=None
)
_emitted_fp8_quant: ContextVar[tuple | None] = ContextVar(
    "aiter_emitted_fp8_quant", default=None
)
# dp-attention MAX_LEN pad rows to drop, deferred by the MoE dispatcher: (topk_ids, (counts, max_len), apply) where
# apply() is the in-place mask launch the dispatcher would have made. The one-launch EP sort drops the rows itself;
# any other sort gets apply() first.
_deferred_dp_pad: ContextVar[tuple | None] = ContextVar(
    "aiter_deferred_dp_pad", default=None
)
# the deferral taken over by the current fused_moe call: [record, done]
_call_dp_pad: ContextVar[list | None] = ContextVar("aiter_call_dp_pad", default=None)
_patched = False


def defer_dp_pad_mask(topk_ids, layout, apply) -> bool:
    """Hand the dp pad-row mask of `topk_ids` to the next aiter fused_moe on them (False: not deferrable, the caller
    launches the mask itself). Dropping pad rows only saves work: their outputs are discarded downstream."""
    if not _patched:
        return False
    _deferred_dp_pad.set((topk_ids, layout, apply))
    return True


def _apply_call_dp_pad():
    """Run the deferred in-place mask unless this call already dropped the pad rows."""
    call = _call_dp_pad.get()
    if call is not None and not call[1]:
        call[1] = True
        call[0][2]()


# aiter's leading parameters of _moe_sorting_impl and the stage1 quant-sort ops, which the
# wrappers bind by position
_SORT_PARAMS = (
    "topk_ids",
    "topk_weights",
    "num_experts",
    "model_dim",
    "moebuf_dtype",
    "block_size",
    "expert_mask",
    "num_local_tokens",
    "dispatch_policy",
    "use_opus",
    "return_local_topk_ids",
    "accumulate",
    "output_aux",
)
_QUANT_PARAMS = ("input", "sorted_ids")


def _leads_with(fn, names: tuple) -> bool:
    return tuple(inspect.signature(fn).parameters)[: len(names)] == names


@functools.cache
def apply_aiter_small_moe_sort_patch() -> bool:
    """Patch a stock aiter so decode-sized MoE sorting (+ stage1 mx quant) is one launch.

    True once aiter is patched; False where it keeps its own sort."""
    if not is_gfx95_supported():
        return False

    try:
        import aiter.fused_moe as fm
        from aiter import dtypes

        orig_fused_moe = fm.fused_moe
        orig_sorting_impl = fm._moe_sorting_impl
        orig_mx_quant = fm.fused_dynamic_mxfp8_quant_moe_sort
        orig_get_quant = fm.get_quant
    except (ImportError, AttributeError) as exc:
        logger.info("aiter small-batch MoE sorting patch not applied: %s", exc)
        return False

    # Newer aiter defines the sort in aiter.moev2.segments.sort and calls it
    # through THAT module's globals; aiter/fused_moe.py only re-exports the
    # name, so rebinding the re-export alone is a silent no-op.
    sort_owners = [fm]
    try:
        import aiter.moev2.segments.sort as aiter_sort
    except ImportError:
        aiter_sort = None  # older aiter: fused_moe owns the definition
    if aiter_sort is not None and aiter_sort is not fm:
        sort_owners.append(aiter_sort)
    # the wrappers below name aiter's leading parameters; a reordered aiter stays unpatched
    if not (
        _leads_with(orig_sorting_impl, _SORT_PARAMS)
        and _leads_with(orig_mx_quant, _QUANT_PARAMS)
    ):
        logger.info(
            "aiter small-batch MoE sorting patch not applied: signature changed"
        )
        return False
    try:
        orig_fp4_quant = fm.fused_dynamic_mxfp4_quant_moe_sort
        fp4_act_min_tokens = fm._SWIGLU_MXFP4_BF16_BOUND
    except AttributeError:
        # an aiter without MXFP4 stage1 activations: the one-launch sort emits no quant
        orig_fp4_quant = None
    if orig_fp4_quant is not None and not _leads_with(orig_fp4_quant, _QUANT_PARAMS):
        orig_fp4_quant = None
    resolve_activation_dtype = getattr(fm, "resolve_activation_dtype", None)
    from sglang.kernels.ops.moe.rocm_dsv4_tp_router import take_sorted_routes

    def stage1_quant_dtype(hidden_states, w1, topk_ids, args, kwargs):
        # must agree with fused_moe's own q_dtype_a, or the emitted quant goes unused
        if kwargs.get("quant_dtype_a") is not None:
            return kwargs["quant_dtype_a"]
        activation = kwargs.get("activation", fm.ActivationType.Silu)
        gate_mode = kwargs.get("gate_mode", fm.GateMode.SEPARATED.value)
        if resolve_activation_dtype is not None and not args:
            return resolve_activation_dtype(
                kwargs.get("quant_type", fm.QuantType.No),
                w1.dtype,
                activation=activation,
                gate_mode=gate_mode,
                M=topk_ids.shape[0],
                hidden_dtype=hidden_states.dtype,
                has_a1_scale=kwargs.get("a1_scale") is not None,
            )
        # aiter without resolve_activation_dtype: fp4x2 for fp4 weights with
        # plain silu/gelu and separated gate/up
        if (
            not args
            and w1.dtype == dtypes.fp4x2
            and activation in (fm.ActivationType.Silu, fm.ActivationType.Gelu)
            and gate_mode == fm.GateMode.SEPARATED.value
        ):
            return dtypes.fp4x2
        return dtypes.fp8

    @functools.wraps(orig_fused_moe)
    def fused_moe_wrapper(
        hidden_states, w1, w2, topk_weight, topk_ids, *args, **kwargs
    ):
        quant_type = kwargs.get("quant_type", fm.QuantType.No)
        # aiter runs SwiGLU on separated MXFP4 weights with bf16 or fp4 activations,
        # never fp8, so nothing would read an mxfp8 quant emitted for it
        separated_swiglu_fp4 = (
            w1.dtype == dtypes.fp4x2
            and kwargs.get("activation") == fm.ActivationType.Swiglu
            and kwargs.get("gate_mode", fm.GateMode.SEPARATED.value)
            == fm.GateMode.SEPARATED.value
        )
        emit = (
            quant_type == fm.QuantType.per_1x32
            and w1.dtype in (dtypes.fp4x2, dtypes.fp8)
            and not separated_swiglu_fp4
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and hidden_states.dim() == 2
            and hidden_states.stride(-1) == 1
            and hidden_states.shape[-1] % 512 == 0
            # _small_sort_supported applies the per-shape limit
            and topk_ids.numel() <= _KIMI_K3_SMALL_SORT_MAX_PAIRS
        )
        q_dtype_a = (
            stage1_quant_dtype(hidden_states, w1, topk_ids, args, kwargs)
            if emit
            else None
        )
        # the small sort emits the mxfp4 quant itself; that needs the fp4 quant-sort to hand it on
        sort_fp4 = (
            orig_fp4_quant is not None
            and q_dtype_a == dtypes.fp4x2
            and hidden_states.shape[0] > 0
        )
        emit = sort_fp4 or q_dtype_a == dtypes.fp8
        # aiter quantizes separated-SwiGLU stage1 activations to MXFP4 from fp4_act_min_tokens
        emit_fp4 = (
            orig_fp4_quant is not None
            and quant_type == fm.QuantType.per_1x32
            and separated_swiglu_fp4
            and kwargs.get("a1_scale") is None
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and hidden_states.is_contiguous()
            and hidden_states.shape[0] >= fp4_act_min_tokens
        )
        # EP block-FP8 decode: aiter's 1-stage path (> 32 tokens by default) quantizes the input per 1x128
        emit_fp8 = (
            quant_type in (fm.QuantType.per_128x128, fm.QuantType.per_1x128)
            and w1.dtype == dtypes.fp8
            and kwargs.get("expert_mask") is not None
            and kwargs.get("a1_scale") is None
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.dim() == 2
            and hidden_states.is_contiguous()
            and hidden_states.shape[1] % 128 == 0
            and hidden_states.shape[0] > 32
        )
        deferred = _deferred_dp_pad.get()
        call_dp_pad = None
        if deferred is not None and deferred[0] is topk_ids:
            _deferred_dp_pad.set(None)
            call_dp_pad = [deferred, False]
            if not _ep_sort_supported(
                topk_ids, topk_weight, kwargs.get("expert_mask"), 32
            ):
                # Mask before AITER reads the IDs when EP sort cannot do it.
                deferred[2]()
                call_dp_pad[1] = True
        dp_pad_token = _call_dp_pad.set(call_dp_pad)
        fp8_input_token = _pending_fp8_input.set(hidden_states if emit_fp8 else None)
        fp8_emitted_token = _emitted_fp8_quant.set(None)
        input_token = _pending_quant_input.set(hidden_states if emit else None)
        fp4_token = _pending_quant_fp4.set(sort_fp4)
        emitted_token = _emitted_quant.set(None)
        fp4_input_token = _pending_fp4_input.set(hidden_states if emit_fp4 else None)
        fp4_emitted_token = _emitted_fp4_quant.set(None)
        try:
            return orig_fused_moe(
                hidden_states, w1, w2, topk_weight, topk_ids, *args, **kwargs
            )
        finally:
            _call_dp_pad.reset(dp_pad_token)
            _emitted_fp8_quant.reset(fp8_emitted_token)
            _pending_fp8_input.reset(fp8_input_token)
            _emitted_fp4_quant.reset(fp4_emitted_token)
            _pending_fp4_input.reset(fp4_input_token)
            _emitted_quant.reset(emitted_token)
            _pending_quant_fp4.reset(fp4_token)
            _pending_quant_input.reset(input_token)

    @functools.wraps(orig_sorting_impl)
    def sorting_impl_wrapper(
        topk_ids,
        topk_weights,
        num_experts,
        model_dim,
        moebuf_dtype,
        block_size,
        expert_mask,
        num_local_tokens,
        dispatch_policy,
        use_opus,
        return_local_topk_ids=False,
        accumulate=True,
        output_aux=False,
        **orig_kwargs,
    ):
        # newer aiter passes a caller-owned moe_buf as output=; only the small
        # sort below takes it, the other sorts leave it to aiter
        output = orig_kwargs.get("output")
        # routes the DeepSeek-V4 TP router gate wrote with their stage1 quant
        if not output_aux and not return_local_topk_ids and expert_mask is None:
            routed = (
                take_sorted_routes(
                    topk_ids,
                    topk_weights,
                    num_experts=int(num_experts),
                    model_dim=int(model_dim),
                    moebuf_dtype=moebuf_dtype,
                    block_size=int(block_size),
                    accumulate=accumulate,
                    output=output,
                )
                if num_local_tokens is None and set(orig_kwargs) <= {"output"}
                else None
            )
            if routed is not None:
                _emitted_quant.set(routed[1])
                return routed[0]
        small_sort = not output_aux and not return_local_topk_ids
        plain_sort = small_sort and output is None
        # an accumulating stage2 sums into a pending addend instead of a zeroed moe_buf
        addend = (
            take_moe_output_addend(
                torch.Size((topk_ids.shape[0], model_dim)),
                moebuf_dtype,
                topk_ids.device,
            )
            if plain_sort and accumulate and expert_mask is None
            else None
        )
        zero_moe_buf = accumulate and addend is None
        unmasked_sort = plain_sort and expert_mask is None and num_local_tokens is None
        ep_sort = (
            small_sort
            and expert_mask is not None
            and num_local_tokens is None
            and zero_moe_buf
            and _ep_sort_supported(topk_ids, topk_weights, expert_mask, block_size)
        )
        if not ep_sort:
            _apply_call_dp_pad()
        if small_sort and _small_sort_supported(
            topk_ids,
            int(block_size),
            expert_mask,
            num_local_tokens,
            int(num_experts),
            emit_mx=_pending_quant_input.get() is not None,
        ):
            device = topk_ids.device
            M, topk = topk_ids.shape
            max_num_tokens_padded = int(
                topk_ids.numel() + num_experts * block_size - topk
            )
            max_num_m_blocks = int(
                (max_num_tokens_padded + block_size - 1) // block_size
            )
            sorted_ids = torch.empty(
                max_num_tokens_padded, dtype=dtypes.i32, device=device
            )
            sorted_weights = torch.empty(
                max_num_tokens_padded, dtype=dtypes.fp32, device=device
            )
            sorted_expert_ids = torch.empty(
                max_num_m_blocks, dtype=dtypes.i32, device=device
            )
            num_valid_ids = torch.empty(2, dtype=dtypes.i32, device=device)
            if zero_moe_buf:
                # A caller-owned output= stands in for moe_buf, as in aiter: the
                # sort kernel zeroes the buffer it is handed.
                moe_buf = (
                    output
                    if output is not None
                    else torch.empty((M, model_dim), dtype=moebuf_dtype, device=device)
                )
            else:
                moe_buf = torch.empty((0, 0), dtype=moebuf_dtype, device=device)
            quant_ret = _run_small_sort(
                topk_ids,
                topk_weights,
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                moe_buf,
                int(block_size),
                _pending_quant_input.get(),
                int(num_experts),
                mx_fp4=_pending_quant_fp4.get(),
            )
            if quant_ret is not None and _pending_quant_fp4.get():
                _emitted_fp4_quant.set(
                    (
                        quant_ret[0].view(dtypes.fp4x2),
                        quant_ret[1],
                        sorted_ids,
                        _pending_quant_input.get(),
                    )
                )
            elif quant_ret is not None:
                _emitted_quant.set(quant_ret)
            return (
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                moe_buf if addend is None else addend,
            )
        if ep_sort:
            # EP (expert_mask): one launch instead of aiter's two-phase sort (+ its fp8 input quant)
            from sglang.kernels.ops.moe.ep_moe_sort_gfx950 import ep_moe_sort

            device = topk_ids.device
            M, topk = topk_ids.shape
            max_num_tokens_padded = int(
                topk_ids.numel() + num_experts * block_size - topk
            )
            max_num_m_blocks = int(
                (max_num_tokens_padded + block_size - 1) // block_size
            )
            sorted_ids = torch.empty(
                max_num_tokens_padded, dtype=dtypes.i32, device=device
            )
            sorted_weights = torch.empty(
                max_num_tokens_padded, dtype=dtypes.fp32, device=device
            )
            sorted_expert_ids = torch.empty(
                max_num_m_blocks, dtype=dtypes.i32, device=device
            )
            num_valid_ids = torch.empty(2, dtype=dtypes.i32, device=device)
            moe_buf = (
                output
                if output is not None
                else torch.empty((M, model_dim), dtype=moebuf_dtype, device=device)
            )
            fp8_input = _pending_fp8_input.get()
            call = _call_dp_pad.get()
            dp_pad = None
            if call is not None and not call[1]:
                dp_pad = call[0][1]
                call[1] = True
            quant = ep_moe_sort(
                topk_ids,
                topk_weights,
                expert_mask,
                int(block_size),
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                moe_buf,
                x=fp8_input,
                dp_pad=dp_pad,
            )
            if quant is not None:
                _emitted_fp8_quant.set((fp8_input, *quant))
            return (
                sorted_ids,
                sorted_weights,
                sorted_expert_ids,
                num_valid_ids,
                moe_buf if addend is None else addend,
            )
        fp4_input = _pending_fp4_input.get()
        if (
            unmasked_sort
            and model_dim == 6144
            and moe_sort_quant_supported(topk_ids, topk_weights, int(num_experts))
        ):
            M = topk_ids.shape[0]
            moe_buf = torch.empty(
                (M, model_dim) if zero_moe_buf else (0, 0),
                dtype=moebuf_dtype,
                device=topk_ids.device,
            )
            quant_input = fp4_input if M <= MAX_QUANT_TOKENS else None
            sorted_ret = moe_sort_quant(
                topk_ids,
                topk_weights,
                int(num_experts),
                int(block_size),
                moe_buf,
                x=quant_input,
            )
            if quant_input is not None:
                _emitted_fp4_quant.set((*sorted_ret[4:], sorted_ret[0], quant_input))
            return (*sorted_ret[:4], moe_buf if addend is None else addend)
        if (
            unmasked_sort
            and fp4_input is not None
            and topk_ids.shape[0] > MAX_TOKENS
            and moe_sort_quant_large_supported(
                topk_ids, topk_weights, int(num_experts), fp4_input
            )
        ):
            M = topk_ids.shape[0]
            moe_buf = torch.empty(
                (M, model_dim) if zero_moe_buf else (0, 0),
                dtype=moebuf_dtype,
                device=topk_ids.device,
            )
            sorted_ret = moe_sort_quant_large(
                topk_ids,
                topk_weights,
                int(num_experts),
                int(block_size),
                moe_buf,
                fp4_input,
            )
            _emitted_fp4_quant.set((*sorted_ret[4:], sorted_ret[0], fp4_input))
            return (*sorted_ret[:4], moe_buf if addend is None else addend)
        sorted_ret = orig_sorting_impl(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            dispatch_policy,
            use_opus,
            return_local_topk_ids=return_local_topk_ids,
            accumulate=zero_moe_buf,
            output_aux=output_aux,
            **orig_kwargs,
        )
        if addend is None:
            return sorted_ret
        return (*sorted_ret[:4], addend, *sorted_ret[5:])

    @functools.wraps(orig_mx_quant)
    def mx_quant_wrapper(input, sorted_ids, *args, **kwargs):
        pre = _emitted_quant.get()
        if pre is not None and pre[0].shape == input.shape:
            _emitted_quant.set(None)
            return pre
        return orig_mx_quant(input, sorted_ids, *args, **kwargs)

    @functools.wraps(orig_get_quant)
    def get_quant_wrapper(quant_type):
        quant_func = orig_get_quant(quant_type)
        if quant_type != fm.QuantType.per_1x128:
            return quant_func

        def per_1x128_quant(x, *args, **kwargs):
            pre = _emitted_fp8_quant.get()
            if (
                pre is not None
                and pre[0] is x
                and not args
                and kwargs.get("transpose_scale")
                and kwargs.get("scale") is None
                and kwargs.get("num_rows") is None
                and kwargs.get("quant_dtype") == dtypes.fp8
                and set(kwargs)
                <= {"transpose_scale", "scale", "num_rows", "quant_dtype"}
            ):
                _emitted_fp8_quant.set(None)
                return pre[1], pre[2]
            return quant_func(x, *args, **kwargs)

        return per_1x128_quant

    # Patch the sort FIRST and confirm it reached a live binding. Only then
    # rewrite the remaining entry points, so a failed sort patch never leaves
    # fused_moe/quant half-rewritten while reporting "not applied".
    for _owner in sort_owners:
        if getattr(_owner, "_moe_sorting_impl", None) is orig_sorting_impl:
            _owner._moe_sorting_impl = sorting_impl_wrapper

    # The module aiter actually calls. When the moev2 layout is present it is
    # aiter.moev2.segments.sort; patching only the fused_moe alias is the
    # silent no-op this check exists to catch.
    _live_owner = aiter_sort if aiter_sort is not None else fm
    if getattr(_live_owner, "_moe_sorting_impl", None) is not sorting_impl_wrapper:
        for _owner in sort_owners:  # roll back: leave aiter untouched
            if getattr(_owner, "_moe_sorting_impl", None) is sorting_impl_wrapper:
                _owner._moe_sorting_impl = orig_sorting_impl
        logger.warning(
            "aiter small-batch MoE sorting patch did NOT take effect: %s still "
            "calls aiter's own _moe_sorting_impl. Sorting is left unpatched; a "
            "pending MoE output addend will be added by the caller instead.",
            _live_owner.__name__,
        )
        return False

    fm.fused_moe = fused_moe_wrapper
    fm.get_quant = get_quant_wrapper
    global _patched
    _patched = True
    fm.fused_dynamic_mxfp8_quant_moe_sort = mx_quant_wrapper
    if orig_fp4_quant is not None:

        @functools.wraps(orig_fp4_quant)
        def fp4_quant_wrapper(input, sorted_ids, *args, **kwargs):
            pre = _emitted_fp4_quant.get()
            if pre is not None and pre[2] is sorted_ids and pre[3] is input:
                _emitted_fp4_quant.set(None)
                return pre[0], pre[1]
            return orig_fp4_quant(input, sorted_ids, *args, **kwargs)

        fm.fused_dynamic_mxfp4_quant_moe_sort = fp4_quant_wrapper
    logger.info(
        "aiter small-batch MoE sorting patch applied on %s",
        [_o.__name__ for _o in sort_owners],
    )
    return True
