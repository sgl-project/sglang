# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for MAGI-2-Base Ulysses head-unmerge + perm + FP32 head gate.

Provides:
  - ``magi2_unmerge_perm_head_gate_from_sdma``: reads directly from per-group
    SDMA receive buffers ``tuple[Tensor[W, S, gh_g, D]]`` (and optionally reads
    this rank's own shard directly from ``own_groups`` without a local copy into
    ``out_recv[local_rank]``), completely eliminating the ``merged`` staging
    tensor and every ``copy_head_groups`` unpack launch.
  - ``magi2_unmerge_perm_head_gate_fast``: grid-swapped ROCm-tuned single-tensor
    unmerge + perm + FP32 head gate (5.68 TB/s on MI355X with ``BH=16, NW=4``
    for ``W=1`` and ``BH=8, NW=2`` for ``W>1``).
  - ``magi2_sink_perm_head_gate``: single-pass zero-copy strided LSE attention
    sink + trailing zero-pad + row ``perm`` gather + FP32 per-head gating for
    single-rank (``W=1``) MAGI-2 attention, eliminating the padded
    ``[1, S, H, D]`` intermediate allocation and HBM roundtrip.

Bit-for-bit identical (``torch.equal``) to the eager PyTorch reference.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate

import torch
import triton
import triton.language as tl

if torch.version.cuda is not None:
    from triton.language.extra.cuda import libdevice


@triton.jit
def _unmerge_gate_group_body(
    recv_ptr,
    own_ptr,
    gate_ptr,
    out_ptr,
    w,
    t,
    src_t,
    recv_stride_w,
    recv_stride_s,
    recv_stride_h,
    own_stride_s,
    own_stride_h,
    H_LOCAL: tl.constexpr,
    H_TOTAL: tl.constexpr,
    H0: tl.constexpr,
    GH: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_OWN: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
):
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    gate_row = gate_ptr + t * H_TOTAL
    out_row = out_ptr + t * (H_TOTAL * D)
    w_h_base = (w * H_LOCAL + H0).to(tl.int32)
    h_step = tl.arange(0, BLOCK_H)

    for h_cur in tl.static_range(0, GH, BLOCK_H):
        hl = h_cur + h_step
        hl_mask = hl < GH
        g_head = w_h_base + hl
        mask = hl_mask[:, None] & d_mask[None, :]
        # Keep loads inside the branch so scf.if yields a value tensor, never a
        # pointer: on ROCm, TritonAMDGPUCanonicalizePointers fails when one
        # pointer has tt.pointer_range=32 (<4 GiB own_out) and the other does
        # not (>4 GiB SDMA receive ring buffer at 10s).
        if HAS_OWN:
            if w == LOCAL_RANK:
                x = tl.load(
                    own_ptr
                    + src_t * own_stride_s
                    + hl[:, None] * own_stride_h
                    + d_offs[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
            else:
                x = tl.load(
                    recv_ptr
                    + w * recv_stride_w
                    + src_t * recv_stride_s
                    + hl[:, None] * recv_stride_h
                    + d_offs[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
        else:
            x = tl.load(
                recv_ptr
                + w * recv_stride_w
                + src_t * recv_stride_s
                + hl[:, None] * recv_stride_h
                + d_offs[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        g = tl.load(gate_row + g_head, mask=hl_mask, other=0.0).to(tl.float32)
        y = (x * g[:, None]).to(out_ptr.dtype.element_ty)
        tl.store(out_row + g_head[:, None] * D + d_offs[None, :], y, mask=mask)


@triton.jit(do_not_specialize=["S"])
def _unmerge_perm_head_gate_single_kernel(
    in_ptr,
    perm_ptr,
    gate_ptr,
    out_ptr,
    S,
    stride_w,
    stride_s,
    stride_h,
    WORLD_SIZE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_PERM: tl.constexpr,
    SWAP_GRID: tl.constexpr,
    APPLY_SIGMOID: tl.constexpr = False,
    CUDA_SIGMOID: tl.constexpr = False,
):
    chunks_per_rank: tl.constexpr = (H_LOCAL + BLOCK_H - 1) // BLOCK_H
    if SWAP_GRID:
        # 1D grid keeps chunk-fastest L2 locality without hitting HIP maxGridSize[1] == 65,535.
        total_chunks: tl.constexpr = WORLD_SIZE * chunks_per_rank
        pid = tl.program_id(0).to(tl.int64)
        chunk = pid % total_chunks
        t = pid // total_chunks
    else:
        t = tl.program_id(0).to(tl.int64)
        chunk = tl.program_id(1).to(tl.int64)

    w = chunk // chunks_per_rank
    hl_start = ((chunk % chunks_per_rank) * BLOCK_H).to(tl.int32)

    hl_offs = hl_start + tl.arange(0, BLOCK_H)
    hl_mask = hl_offs < H_LOCAL
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    mask = hl_mask[:, None] & d_mask[None, :]

    src_t = tl.load(perm_ptr + t).to(tl.int64) if HAS_PERM else t
    g_head = (w * H_LOCAL).to(tl.int32) + hl_offs
    H_TOTAL: tl.constexpr = WORLD_SIZE * H_LOCAL

    in_base = in_ptr + w * stride_w + src_t * stride_s
    x = tl.load(
        in_base + hl_offs[:, None] * stride_h + d_offs[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    g = tl.load(gate_ptr + t * H_TOTAL + g_head, mask=hl_mask, other=0.0).to(tl.float32)
    if APPLY_SIGMOID:
        if CUDA_SIGMOID:
            one = tl.full((BLOCK_H,), 1.0, tl.float32)
            g = tl.div_rn(one, one + libdevice.exp(-g))
        else:
            g = tl.sigmoid(g)
    y = (x * g[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + t * (H_TOTAL * D) + g_head[:, None] * D + d_offs[None, :],
        y,
        mask=mask,
    )


@triton.jit(do_not_specialize=["strides"])
def _unmerge_grouped_kernel(
    buffers,
    strides,
    perm_ptr,
    gate_ptr,
    out_ptr,
    WORLD_SIZE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    GROUP_HEADS: tl.constexpr,
    HEAD_OFFSETS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_PERM: tl.constexpr,
    HAS_OWN: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
    SWAP_GRID: tl.constexpr,
):
    if SWAP_GRID:
        pid = tl.program_id(0).to(tl.int64)
        w = pid % WORLD_SIZE
        t = pid // WORLD_SIZE
    else:
        t = tl.program_id(0).to(tl.int64)
        w = tl.program_id(1).to(tl.int64)
    src_t = tl.load(perm_ptr + t).to(tl.int64) if HAS_PERM else t

    # Unroll once per group. Keep pointers distinct, including the local
    # shard, as their address ranges may straddle the 4 GiB boundary.
    for g in tl.static_range(len(GROUP_HEADS)):
        r_sw, r_ss, r_sh, o_ss, o_sh = strides[g]
        _unmerge_gate_group_body(
            buffers[g][0],
            buffers[g][1],
            gate_ptr,
            out_ptr,
            w,
            t,
            src_t,
            r_sw.to(tl.int64),
            r_ss.to(tl.int64),
            r_sh.to(tl.int64),
            o_ss.to(tl.int64),
            o_sh.to(tl.int64),
            H_LOCAL,
            WORLD_SIZE * H_LOCAL,
            HEAD_OFFSETS[g],
            GROUP_HEADS[g],
            D,
            BLOCK_HEADS[g],
            BLOCK_D,
            HAS_OWN,
            LOCAL_RANK,
        )


@triton.jit(do_not_specialize=["S"])
def _unmerge_perm_head_gate_sdma_2g_vec_kernel(
    r0_ptr,
    o0_ptr,
    r1_ptr,
    o1_ptr,
    perm_ptr,
    gate_ptr,
    out_ptr,
    S,
    WORLD_SIZE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    GH: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_PERM: tl.constexpr,
    HAS_OWN: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
):
    """MI355X fast path for 2 equal power-of-two groups: one CTA per token
    vectorizes all ``WORLD_SIZE * GH`` heads (4.86 TB/s at 10s, 4.46 TB/s at 2s)
    with masked loads (zero ``scf.if`` pointer yields)."""
    t = tl.program_id(0).to(tl.int64)
    S_i64 = S.to(tl.int64)
    src_t = tl.load(perm_ptr + t).to(tl.int64) if HAS_PERM else t
    H_TOTAL: tl.constexpr = WORLD_SIZE * H_LOCAL
    N_H: tl.constexpr = WORLD_SIZE * GH
    idx = tl.arange(0, N_H)
    w_idx = (idx // GH).to(tl.int64)
    h_idx = (idx % GH).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    r_sw = S_i64 * (GH * D)
    r_ss = GH * D
    gate_row = gate_ptr + t * H_TOTAL
    out_row = out_ptr + t * (H_TOTAL * D)
    recv_off = (
        w_idx[:, None] * r_sw + src_t * r_ss + h_idx[:, None] * D + d_offs[None, :]
    )
    own_off = src_t * r_ss + h_idx[:, None] * D + d_offs[None, :]
    mask = d_mask[None, :]
    if HAS_OWN:
        peer_mask = (w_idx != LOCAL_RANK)[:, None] & mask
        own_mask = (w_idx == LOCAL_RANK)[:, None] & mask

    for gi in tl.static_range(0, 2):
        rp = r0_ptr if gi == 0 else r1_ptr
        op = o0_ptr if gi == 0 else o1_ptr
        if HAS_OWN:
            x_p = tl.load(rp + recv_off, mask=peer_mask, other=0.0).to(tl.float32)
            x_o = tl.load(op + own_off, mask=own_mask, other=0.0).to(tl.float32)
            x = tl.where(own_mask, x_o, x_p)
        else:
            x = tl.load(rp + recv_off, mask=mask, other=0.0).to(tl.float32)
        g_head = w_idx * H_LOCAL + gi * GH + h_idx
        g = tl.load(gate_row + g_head).to(tl.float32)
        tl.store(
            out_row + g_head[:, None] * D + d_offs[None, :],
            (x * g[:, None]).to(out_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit(do_not_specialize=["S"])
def _unmerge_perm_head_gate_sdma_4g_vec_kernel(
    r0_ptr,
    o0_ptr,
    r1_ptr,
    o1_ptr,
    r2_ptr,
    o2_ptr,
    r3_ptr,
    o3_ptr,
    perm_ptr,
    gate_ptr,
    out_ptr,
    S,
    WORLD_SIZE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    GH: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_PERM: tl.constexpr,
    HAS_OWN: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
):
    """MI355X fast path for 4 equal power-of-two groups: one CTA per token
    vectorizes all ``WORLD_SIZE * GH`` heads (4.72 TB/s at 10s, 1.44x faster
    than per-rank CTAs) with masked loads (zero ``scf.if`` pointer yields)."""
    t = tl.program_id(0).to(tl.int64)
    S_i64 = S.to(tl.int64)
    src_t = tl.load(perm_ptr + t).to(tl.int64) if HAS_PERM else t
    H_TOTAL: tl.constexpr = WORLD_SIZE * H_LOCAL
    N_H: tl.constexpr = WORLD_SIZE * GH
    idx = tl.arange(0, N_H)
    w_idx = (idx // GH).to(tl.int64)
    h_idx = (idx % GH).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    r_sw = S_i64 * (GH * D)
    r_ss = GH * D
    gate_row = gate_ptr + t * H_TOTAL
    out_row = out_ptr + t * (H_TOTAL * D)
    recv_off = (
        w_idx[:, None] * r_sw + src_t * r_ss + h_idx[:, None] * D + d_offs[None, :]
    )
    own_off = src_t * r_ss + h_idx[:, None] * D + d_offs[None, :]
    mask = d_mask[None, :]
    if HAS_OWN:
        peer_mask = (w_idx != LOCAL_RANK)[:, None] & mask
        own_mask = (w_idx == LOCAL_RANK)[:, None] & mask

    for gi in tl.static_range(0, 4):
        rp = (
            r0_ptr
            if gi == 0
            else (r1_ptr if gi == 1 else (r2_ptr if gi == 2 else r3_ptr))
        )
        op = (
            o0_ptr
            if gi == 0
            else (o1_ptr if gi == 1 else (o2_ptr if gi == 2 else o3_ptr))
        )
        if HAS_OWN:
            x_p = tl.load(rp + recv_off, mask=peer_mask, other=0.0).to(tl.float32)
            x_o = tl.load(op + own_off, mask=own_mask, other=0.0).to(tl.float32)
            x = tl.where(own_mask, x_o, x_p)
        else:
            x = tl.load(rp + recv_off, mask=mask, other=0.0).to(tl.float32)
        g_head = w_idx * H_LOCAL + gi * GH + h_idx
        g = tl.load(gate_row + g_head).to(tl.float32)
        tl.store(
            out_row + g_head[:, None] * D + d_offs[None, :],
            (x * g[:, None]).to(out_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit(do_not_specialize=["S"])
def _unmerge_perm_head_gate_sdma_2g_vec_fp8_kernel(
    r0_ptr,
    o0_ptr,
    r1_ptr,
    o1_ptr,
    perm_ptr,
    gate_ptr,
    out_q_ptr,
    out_s_ptr,
    S,
    FP8_MAX: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    GH: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_PERM: tl.constexpr,
    HAS_OWN: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
):
    """Single-pass fused 2-group SDMA unmerge + perm + FP32 gate + rowwise FP8 quant."""
    t = tl.program_id(0).to(tl.int64)
    S_i64 = S.to(tl.int64)
    src_t = tl.load(perm_ptr + t).to(tl.int64) if HAS_PERM else t
    H_TOTAL: tl.constexpr = WORLD_SIZE * H_LOCAL
    N_H: tl.constexpr = WORLD_SIZE * GH
    idx = tl.arange(0, N_H)
    w_idx = (idx // GH).to(tl.int64)
    h_idx = (idx % GH).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    r_sw = S_i64 * (GH * D)
    r_ss = GH * D
    gate_row = gate_ptr + t * H_TOTAL
    out_row = out_q_ptr + t * (H_TOTAL * D)
    recv_off = (
        w_idx[:, None] * r_sw + src_t * r_ss + h_idx[:, None] * D + d_offs[None, :]
    )
    own_off = src_t * r_ss + h_idx[:, None] * D + d_offs[None, :]
    mask = d_mask[None, :]
    if HAS_OWN:
        peer_mask = (w_idx != LOCAL_RANK)[:, None] & mask
        own_mask = (w_idx == LOCAL_RANK)[:, None] & mask

    if HAS_OWN:
        x0_p = tl.load(r0_ptr + recv_off, mask=peer_mask, other=0.0).to(tl.float32)
        x0_o = tl.load(o0_ptr + own_off, mask=own_mask, other=0.0).to(tl.float32)
        x0 = tl.where(own_mask, x0_o, x0_p)
        x1_p = tl.load(r1_ptr + recv_off, mask=peer_mask, other=0.0).to(tl.float32)
        x1_o = tl.load(o1_ptr + own_off, mask=own_mask, other=0.0).to(tl.float32)
        x1 = tl.where(own_mask, x1_o, x1_p)
    else:
        x0 = tl.load(r0_ptr + recv_off, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(r1_ptr + recv_off, mask=mask, other=0.0).to(tl.float32)

    gh0 = w_idx * H_LOCAL + h_idx
    gh1 = gh0 + GH
    g0 = tl.load(gate_row + gh0).to(tl.float32)
    g1 = tl.load(gate_row + gh1).to(tl.float32)
    # Round through r0's BF16 dtype before FP8 quant so cold (BF16+quant) and
    # warm (fused FP8) SDMA calls match bit-for-bit.
    y0 = tl.where(
        mask, (x0 * g0[:, None]).to(r0_ptr.dtype.element_ty).to(tl.float32), 0.0
    )
    y1 = tl.where(
        mask, (x1 * g1[:, None]).to(r0_ptr.dtype.element_ty).to(tl.float32), 0.0
    )

    amax = tl.maximum(tl.max(tl.abs(y0)), tl.max(tl.abs(y1)))
    scale = tl.maximum(amax, 1e-12) / FP8_MAX
    inv_scale = 1.0 / scale
    q0 = tl.minimum(tl.maximum(y0 * inv_scale, -FP8_MAX), FP8_MAX).to(
        out_q_ptr.dtype.element_ty
    )
    q1 = tl.minimum(tl.maximum(y1 * inv_scale, -FP8_MAX), FP8_MAX).to(
        out_q_ptr.dtype.element_ty
    )
    tl.store(out_row + gh0[:, None] * D + d_offs[None, :], q0, mask=mask)
    tl.store(out_row + gh1[:, None] * D + d_offs[None, :], q1, mask=mask)
    tl.store(out_s_ptr + t, scale)


@triton.jit(do_not_specialize=["S"])
def _unmerge_perm_head_gate_sdma_4g_vec_fp8_kernel(
    r0_ptr,
    o0_ptr,
    r1_ptr,
    o1_ptr,
    r2_ptr,
    o2_ptr,
    r3_ptr,
    o3_ptr,
    perm_ptr,
    gate_ptr,
    out_q_ptr,
    out_s_ptr,
    S,
    FP8_MAX: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    H_LOCAL: tl.constexpr,
    GH: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_PERM: tl.constexpr,
    HAS_OWN: tl.constexpr,
    LOCAL_RANK: tl.constexpr,
):
    """Single-pass fused 4-group SDMA unmerge + perm + FP32 gate + rowwise FP8 quant."""
    t = tl.program_id(0).to(tl.int64)
    S_i64 = S.to(tl.int64)
    src_t = tl.load(perm_ptr + t).to(tl.int64) if HAS_PERM else t
    H_TOTAL: tl.constexpr = WORLD_SIZE * H_LOCAL
    N_H: tl.constexpr = WORLD_SIZE * GH
    idx = tl.arange(0, N_H)
    w_idx = (idx // GH).to(tl.int64)
    h_idx = (idx % GH).to(tl.int64)
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    r_sw = S_i64 * (GH * D)
    r_ss = GH * D
    gate_row = gate_ptr + t * H_TOTAL
    out_row = out_q_ptr + t * (H_TOTAL * D)
    recv_off = (
        w_idx[:, None] * r_sw + src_t * r_ss + h_idx[:, None] * D + d_offs[None, :]
    )
    own_off = src_t * r_ss + h_idx[:, None] * D + d_offs[None, :]
    mask = d_mask[None, :]
    if HAS_OWN:
        peer_mask = (w_idx != LOCAL_RANK)[:, None] & mask
        own_mask = (w_idx == LOCAL_RANK)[:, None] & mask

    if HAS_OWN:
        x0 = tl.where(
            own_mask,
            tl.load(o0_ptr + own_off, mask=own_mask, other=0.0).to(tl.float32),
            tl.load(r0_ptr + recv_off, mask=peer_mask, other=0.0).to(tl.float32),
        )
        x1 = tl.where(
            own_mask,
            tl.load(o1_ptr + own_off, mask=own_mask, other=0.0).to(tl.float32),
            tl.load(r1_ptr + recv_off, mask=peer_mask, other=0.0).to(tl.float32),
        )
        x2 = tl.where(
            own_mask,
            tl.load(o2_ptr + own_off, mask=own_mask, other=0.0).to(tl.float32),
            tl.load(r2_ptr + recv_off, mask=peer_mask, other=0.0).to(tl.float32),
        )
        x3 = tl.where(
            own_mask,
            tl.load(o3_ptr + own_off, mask=own_mask, other=0.0).to(tl.float32),
            tl.load(r3_ptr + recv_off, mask=peer_mask, other=0.0).to(tl.float32),
        )
    else:
        x0 = tl.load(r0_ptr + recv_off, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(r1_ptr + recv_off, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(r2_ptr + recv_off, mask=mask, other=0.0).to(tl.float32)
        x3 = tl.load(r3_ptr + recv_off, mask=mask, other=0.0).to(tl.float32)

    gh0 = w_idx * H_LOCAL + h_idx
    gh1 = gh0 + GH
    gh2 = gh0 + 2 * GH
    gh3 = gh0 + 3 * GH
    g0 = tl.load(gate_row + gh0).to(tl.float32)
    g1 = tl.load(gate_row + gh1).to(tl.float32)
    g2 = tl.load(gate_row + gh2).to(tl.float32)
    g3 = tl.load(gate_row + gh3).to(tl.float32)
    # Round through r0's BF16 dtype before FP8 quant so cold (BF16+quant) and
    # warm (fused FP8) SDMA calls match bit-for-bit.
    y0 = tl.where(
        mask, (x0 * g0[:, None]).to(r0_ptr.dtype.element_ty).to(tl.float32), 0.0
    )
    y1 = tl.where(
        mask, (x1 * g1[:, None]).to(r0_ptr.dtype.element_ty).to(tl.float32), 0.0
    )
    y2 = tl.where(
        mask, (x2 * g2[:, None]).to(r0_ptr.dtype.element_ty).to(tl.float32), 0.0
    )
    y3 = tl.where(
        mask, (x3 * g3[:, None]).to(r0_ptr.dtype.element_ty).to(tl.float32), 0.0
    )

    amax = tl.maximum(
        tl.maximum(tl.max(tl.abs(y0)), tl.max(tl.abs(y1))),
        tl.maximum(tl.max(tl.abs(y2)), tl.max(tl.abs(y3))),
    )
    scale = tl.maximum(amax, 1e-12) / FP8_MAX
    inv_scale = 1.0 / scale
    q0 = tl.minimum(tl.maximum(y0 * inv_scale, -FP8_MAX), FP8_MAX).to(
        out_q_ptr.dtype.element_ty
    )
    q1 = tl.minimum(tl.maximum(y1 * inv_scale, -FP8_MAX), FP8_MAX).to(
        out_q_ptr.dtype.element_ty
    )
    q2 = tl.minimum(tl.maximum(y2 * inv_scale, -FP8_MAX), FP8_MAX).to(
        out_q_ptr.dtype.element_ty
    )
    q3 = tl.minimum(tl.maximum(y3 * inv_scale, -FP8_MAX), FP8_MAX).to(
        out_q_ptr.dtype.element_ty
    )
    tl.store(out_row + gh0[:, None] * D + d_offs[None, :], q0, mask=mask)
    tl.store(out_row + gh1[:, None] * D + d_offs[None, :], q1, mask=mask)
    tl.store(out_row + gh2[:, None] * D + d_offs[None, :], q2, mask=mask)
    tl.store(out_row + gh3[:, None] * D + d_offs[None, :], q3, mask=mask)
    tl.store(out_s_ptr + t, scale)


def _unmerge_perm_head_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    perm: torch.Tensor | None,
    *,
    apply_sigmoid: bool,
    swap_grid: bool,
) -> torch.Tensor:
    world_size, seq_len, h_local, head_dim = x.shape
    h_total = world_size * h_local
    if not gate.is_contiguous():
        gate = gate.contiguous()
    if perm is not None and not perm.is_contiguous():
        perm = perm.contiguous()

    out = torch.empty((seq_len, h_total * head_dim), dtype=x.dtype, device=x.device)
    if seq_len == 0:
        return out

    block_d = triton.next_power_of_2(head_dim)
    if swap_grid and world_size == 1 and h_local >= 16:
        block_h = 16
        num_warps = 4
    else:
        block_h = min(8, triton.next_power_of_2(h_local))
        num_warps = 2 if swap_grid else (4 if block_h * block_d >= 512 else 2)

    chunks_per_rank = triton.cdiv(h_local, block_h)
    grid = (
        (world_size * chunks_per_rank * seq_len,)
        if swap_grid
        else (seq_len, world_size * chunks_per_rank)
    )
    cuda_sigmoid = apply_sigmoid and torch.version.cuda is not None
    _unmerge_perm_head_gate_single_kernel[grid](
        x,
        perm if perm is not None else x,
        gate,
        out,
        seq_len,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        WORLD_SIZE=world_size,
        H_LOCAL=h_local,
        D=head_dim,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        HAS_PERM=perm is not None,
        SWAP_GRID=swap_grid,
        APPLY_SIGMOID=apply_sigmoid,
        CUDA_SIGMOID=cuda_sigmoid,
        num_warps=num_warps,
        enable_fp_fusion=not cuda_sigmoid,
    )
    return out


def magi2_unmerge_perm_head_gate_fast(
    x: torch.Tensor,
    gate: torch.Tensor,
    perm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unmerge post-sigmoid gates with the grid-swapped layout on ROCm."""
    return _unmerge_perm_head_gate(
        x, gate, perm, apply_sigmoid=False, swap_grid=torch.version.hip is not None
    )


def magi2_unmerge_perm_head_gate_from_sdma(
    recv_groups: Sequence[torch.Tensor],
    gate: torch.Tensor,
    perm: torch.Tensor | None = None,
    *,
    own_groups: Sequence[torch.Tensor] | None = None,
    local_rank: int = -1,
) -> torch.Tensor:
    """Zero-copy fused unmerge + row ``perm`` + FP32 head gate directly from SDMA buffers.

    Args:
        recv_groups: sequence of ``G`` tensors each of shape ``[W, S, gh_g, D]``
            pointing directly at the SDMA receive slots for groups ``0..G-1``.
        gate: ``[S, W * sum(gh_g)]`` FP32 post-sigmoid gate values.
        perm: optional ``[S]`` int32/int64 row gather permutation.
        own_groups: optional sequence of ``G`` tensors each of shape
            ``[S, gh_g, D]`` holding ``local_rank``'s own attention outputs
            (avoids copying ``local_rank``'s rows into ``recv_groups[g][local_rank]``).
        local_rank: local Ulysses rank index (required when ``own_groups`` is given).

    Returns:
        Contiguous ``[S, W * H_local * D]`` tensor in ``recv_groups[0].dtype``.
    """
    n_groups = len(recv_groups)
    if n_groups == 0:
        raise ValueError("recv_groups must be non-empty")
    r0 = recv_groups[0]
    world_size, seq_len, _, head_dim = r0.shape
    group_heads = tuple(t.shape[2] for t in recv_groups)
    h_local = sum(group_heads)
    h_total = world_size * h_local
    has_own = own_groups is not None and local_rank >= 0
    if has_own and len(own_groups) != n_groups:
        raise ValueError("own_groups length must match recv_groups")

    if not gate.is_contiguous():
        gate = gate.contiguous()
    if perm is not None and not perm.is_contiguous():
        perm = perm.contiguous()

    if n_groups == 1 and not has_own:
        return magi2_unmerge_perm_head_gate_fast(r0, gate, perm)

    out = torch.empty((seq_len, h_total * head_dim), dtype=r0.dtype, device=r0.device)
    if seq_len == 0:
        return out

    block_d = triton.next_power_of_2(head_dim)
    is_hip = torch.version.hip is not None
    grid = (world_size * seq_len,) if is_hip else (seq_len, world_size)
    num_warps = 2 if is_hip else 4
    perm_arg = perm if perm is not None else r0

    def _own(g: int) -> torch.Tensor:
        return own_groups[g] if has_own else recv_groups[g][0]

    buffers = tuple((rg, _own(g)) for g, rg in enumerate(recv_groups))
    gh = group_heads[0]
    if (
        is_hip
        and n_groups in (2, 4)
        and world_size in (2, 4, 8)
        and all(h == gh for h in group_heads)
        and gh in (1, 2, 4, 8)
        and (n_groups == 2 or gh <= 4)
        and world_size * gh <= 32
        and all(r.is_contiguous() for r in recv_groups)
        and (not has_own or all(o.is_contiguous() for o in own_groups))
    ):
        kernel = (
            _unmerge_perm_head_gate_sdma_2g_vec_kernel
            if n_groups == 2
            else _unmerge_perm_head_gate_sdma_4g_vec_kernel
        )
        kernel[(seq_len,)](
            *(ptr for pair in buffers for ptr in pair),
            perm_arg,
            gate,
            out,
            seq_len,
            WORLD_SIZE=world_size,
            H_LOCAL=h_local,
            GH=gh,
            D=head_dim,
            BLOCK_D=block_d,
            HAS_PERM=perm is not None,
            HAS_OWN=has_own,
            LOCAL_RANK=local_rank if has_own else -1,
            num_warps=2,
        )
        return out

    strides = tuple(r.stride()[:3] + o.stride()[:2] for r, o in buffers)
    # Keep the original per-group launch for large tuples to bound kernel arguments.
    width = n_groups if n_groups <= 4 else 1
    offsets = tuple(accumulate(group_heads, initial=0))
    for start in range(0, n_groups, width):
        sl = slice(start, start + width)
        _unmerge_grouped_kernel[grid](
            buffers[sl],
            strides[sl],
            perm_arg,
            gate,
            out,
            WORLD_SIZE=world_size,
            H_LOCAL=h_local,
            GROUP_HEADS=group_heads[sl],
            HEAD_OFFSETS=offsets[sl],
            BLOCK_HEADS=tuple(
                min(8, triton.next_power_of_2(h)) for h in group_heads[sl]
            ),
            D=head_dim,
            BLOCK_D=block_d,
            HAS_PERM=perm is not None,
            HAS_OWN=has_own,
            LOCAL_RANK=local_rank if has_own else -1,
            SWAP_GRID=is_hip,
            num_warps=num_warps,
        )
    return out


def magi2_unmerge_perm_head_gate_from_sdma_fp8(
    recv_groups: Sequence[torch.Tensor],
    gate: torch.Tensor,
    perm: torch.Tensor | None = None,
    *,
    own_groups: Sequence[torch.Tensor] | None = None,
    local_rank: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused SDMA unmerge + perm + FP32 head gate + per-token FP8 quant.

    Returns ``(out_q, out_s)`` with ``out_q [S, W * H_local * D]`` in
    ``float8_e4m3fn`` and ``out_s [S, 1]`` in ``float32``, avoiding the BF16
    gated intermediate write + read before FP8 ``linear_proj``.
    """
    n_groups = len(recv_groups)
    if n_groups == 0:
        raise ValueError("recv_groups must be non-empty")
    r0 = recv_groups[0]
    world_size, seq_len, _, head_dim = r0.shape
    group_heads = tuple(t.shape[2] for t in recv_groups)
    h_local = sum(group_heads)
    h_total = world_size * h_local
    has_own = own_groups is not None and local_rank >= 0
    if has_own and len(own_groups) != n_groups:
        raise ValueError("own_groups length must match recv_groups")

    fp8_dtype = torch.float8_e4m3fn
    fp8_max = float(torch.finfo(fp8_dtype).max)
    if seq_len == 0:
        return (
            torch.empty((0, h_total * head_dim), dtype=fp8_dtype, device=r0.device),
            torch.empty((0, 1), dtype=torch.float32, device=r0.device),
        )

    if not gate.is_contiguous():
        gate = gate.contiguous()
    if perm is not None and not perm.is_contiguous():
        perm = perm.contiguous()

    block_d = triton.next_power_of_2(head_dim)
    gh0 = group_heads[0]
    can_vec = (
        n_groups in (2, 4)
        and world_size in (2, 4, 8)
        and all(gh == gh0 for gh in group_heads)
        and gh0 in (1, 2, 4, 8)
        and world_size * gh0 <= 32
        and h_total * block_d <= 16384
        and all(rg.is_contiguous() for rg in recv_groups)
        and (not has_own or all(og.is_contiguous() for og in own_groups))
    )
    if can_vec:
        out_q = torch.empty(
            (seq_len, h_total * head_dim), dtype=fp8_dtype, device=r0.device
        )
        out_s = torch.empty((seq_len, 1), dtype=torch.float32, device=r0.device)
        perm_arg = perm if perm is not None else r0
        nw = 8 if h_total * block_d >= 4096 else 4

        def _own(g: int) -> torch.Tensor:
            return own_groups[g] if has_own else recv_groups[g][0]

        if n_groups == 2:
            _unmerge_perm_head_gate_sdma_2g_vec_fp8_kernel[(seq_len,)](
                recv_groups[0],
                _own(0),
                recv_groups[1],
                _own(1),
                perm_arg,
                gate,
                out_q,
                out_s,
                seq_len,
                FP8_MAX=fp8_max,
                WORLD_SIZE=world_size,
                H_LOCAL=h_local,
                GH=gh0,
                D=head_dim,
                BLOCK_D=block_d,
                HAS_PERM=perm is not None,
                HAS_OWN=has_own,
                LOCAL_RANK=local_rank if has_own else -1,
                num_warps=nw,
            )
            return out_q, out_s

        _unmerge_perm_head_gate_sdma_4g_vec_fp8_kernel[(seq_len,)](
            recv_groups[0],
            _own(0),
            recv_groups[1],
            _own(1),
            recv_groups[2],
            _own(2),
            recv_groups[3],
            _own(3),
            perm_arg,
            gate,
            out_q,
            out_s,
            seq_len,
            FP8_MAX=fp8_max,
            WORLD_SIZE=world_size,
            H_LOCAL=h_local,
            GH=gh0,
            D=head_dim,
            BLOCK_D=block_d,
            HAS_PERM=perm is not None,
            HAS_OWN=has_own,
            LOCAL_RANK=local_rank if has_own else -1,
            num_warps=nw,
        )
        return out_q, out_s

    bf16 = magi2_unmerge_perm_head_gate_from_sdma(
        recv_groups,
        gate,
        perm,
        own_groups=own_groups,
        local_rank=local_rank,
    )
    x_f = bf16.float()
    out_s = (
        x_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / fp8_max
    ).contiguous()
    out_q = (x_f / out_s).clamp(-fp8_max, fp8_max).to(fp8_dtype).contiguous()
    return out_q, out_s


@triton.jit(do_not_specialize=["valid_seqlen"])
def _sink_perm_head_gate_kernel(
    out_ptr,
    lse_ptr,
    sink_ptr,
    gate_ptr,
    perm_ptr,
    y_ptr,
    valid_seqlen,
    out_stride_s,
    out_stride_h,
    lse_stride_h,
    lse_stride_s,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_PERM: tl.constexpr,
    APPLY_SIGMOID: tl.constexpr,
    CUDA: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    src = tl.load(perm_ptr + row).to(tl.int64) if HAS_PERM else row
    h = group * BLOCK_H + tl.arange(0, BLOCK_H)[:, None]
    hm = h < H
    d = tl.arange(0, BLOCK_D)[None, :]
    dm = d < D
    in_valid = src < valid_seqlen
    val = tl.load(
        out_ptr + src * out_stride_s + h * out_stride_h + d,
        mask=hm & dm & in_valid,
        other=0.0,
    ).to(tl.float32)
    lse = tl.load(
        lse_ptr + h * lse_stride_h + src * lse_stride_s,
        mask=hm & in_valid,
        other=float("-inf"),
    ).to(tl.float32)
    sink = tl.load(sink_ptr + h, mask=hm, other=0.0).to(tl.float32)
    diff = tl.where(lse == float("-inf"), float("-inf"), lse - sink)
    if CUDA:
        one = tl.full((BLOCK_H, 1), 1.0, tl.float32)
        w = tl.div_rn(one, one + libdevice.exp(-diff))
    else:
        w = tl.fdiv(1.0, 1.0 + tl.exp(-diff), ieee_rounding=True)
    g = tl.load(gate_ptr + row * H + h, mask=hm, other=0.0).to(tl.float32)
    if APPLY_SIGMOID:
        if CUDA:
            one = tl.full((BLOCK_H, 1), 1.0, tl.float32)
            g = tl.div_rn(one, one + libdevice.exp(-g))
        else:
            g = tl.fdiv(1.0, 1.0 + tl.exp(-g), ieee_rounding=True)
    # Round through out.dtype between sink rescaling and head gating so the
    # single-pass output matches apply_attention_sink_and_pad + unmerge bit-for-bit.
    v_sink = tl.where(
        in_valid, (val * w).to(out_ptr.dtype.element_ty).to(tl.float32), 0.0
    )
    y = (v_sink * g).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + (row * H + h) * D + d, y, mask=hm & dm)


def magi2_sink_perm_head_gate(
    out: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    gate: torch.Tensor,
    perm: torch.Tensor | None = None,
    *,
    total_seqlen: int | None = None,
    apply_sigmoid: bool = True,
) -> torch.Tensor:
    """Zero-copy fused sink + pad + row ``perm`` gather + FP32 per-head gating (``W=1``).

    Reads strided ``out`` ``[1, valid, H, D]`` and strided ``lse`` ``[1, H, valid]``
    directly without materializing the padded ``[1, total_seqlen, H, D]`` sink
    intermediate. Preserves bit-for-bit (``torch.equal``) parity with
    ``apply_attention_sink_and_pad`` followed by ``magi2_unmerge_perm_head_gate``.
    """
    if out.ndim != 4 or out.shape[0] != 1:
        raise ValueError(
            f"Expected [1, valid, H, D] attention output, got {tuple(out.shape)}"
        )
    _, valid, num_heads, head_dim = out.shape
    total = valid if total_seqlen is None else int(total_seqlen)
    if total < valid:
        raise ValueError(f"total_seqlen ({total}) < valid ({valid})")
    if lse.shape != (1, num_heads, valid):
        raise ValueError(
            f"Expected lse shape {(1, num_heads, valid)}, got {tuple(lse.shape)}"
        )
    sinks_1d = sinks.reshape(-1)
    if sinks_1d.numel() != num_heads:
        raise ValueError(
            f"sinks length ({sinks_1d.numel()}) must match num_heads ({num_heads})"
        )
    if gate.shape != (total, num_heads):
        raise ValueError(
            f"Expected gate shape {(total, num_heads)}, got {tuple(gate.shape)}"
        )
    if isinstance(perm, slice):
        if perm != slice(None):
            raise ValueError(f"Unsupported slice perm: {perm}")
        perm = None
    if perm is not None and perm.shape != (total,):
        raise ValueError(f"Expected perm shape {(total,)}, got {tuple(perm.shape)}")

    y = torch.empty((total, num_heads * head_dim), dtype=out.dtype, device=out.device)
    if total == 0:
        return y
    if valid == 0:
        return y.zero_()

    if out.stride(3) != 1:
        out = out.contiguous()
    if (
        sinks_1d.dtype != torch.float32
        or not sinks_1d.is_contiguous()
        or sinks_1d.device != out.device
    ):
        sinks_1d = sinks_1d.to(device=out.device, dtype=torch.float32).contiguous()
    if not gate.is_contiguous():
        gate = gate.contiguous()
    if perm is not None and not perm.is_contiguous():
        perm = perm.contiguous()

    block_d = triton.next_power_of_2(head_dim)
    block_h = min(16, triton.next_power_of_2(num_heads))
    num_warps = 4 if block_h >= 16 else 2
    use_cuda = torch.version.cuda is not None
    _sink_perm_head_gate_kernel[(total, triton.cdiv(num_heads, block_h))](
        out,
        lse,
        sinks_1d,
        gate,
        perm if perm is not None else out,
        y,
        valid,
        out.stride(1),
        out.stride(2),
        lse.stride(1),
        lse.stride(2),
        H=num_heads,
        D=head_dim,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        HAS_PERM=perm is not None,
        APPLY_SIGMOID=apply_sigmoid,
        CUDA=use_cuda,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return y


__all__ = [
    "magi2_sink_perm_head_gate",
    "magi2_unmerge_perm_head_gate_fast",
    "magi2_unmerge_perm_head_gate_from_sdma",
    "magi2_unmerge_perm_head_gate_from_sdma_fp8",
]
