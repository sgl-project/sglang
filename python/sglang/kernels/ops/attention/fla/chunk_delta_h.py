# Adapted from https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/common/chunk_delta_h.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

import functools
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from torch.fx.experimental.symbolic_shapes import guard_or_false

from sglang.kernels.ops.attention.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from sglang.kernels.ops.attention.fla.op import exp, exp2, safe_exp
from sglang.kernels.ops.attention.fla.utils import (
    autotune_cache_kwargs,
    is_nvidia_hopper,
)
from sglang.srt.utils import is_hip

NUM_WARPS = [2, 4] if is_nvidia_hopper else [2, 4, 8, 16]
CHUNK_SIZE = 64
_GDN_CHUNK_H_BV_ENV = os.getenv("SGLANG_GDN_CHUNK_H_BV")
GDN_CHUNK_H_BV = int(_GDN_CHUNK_H_BV_ENV) if _GDN_CHUNK_H_BV_ENV is not None else 32
GDN_CHUNK_H_READONLY_BV = (
    int(_GDN_CHUNK_H_BV_ENV) if _GDN_CHUNK_H_BV_ENV is not None else 64
)
GDN_CHUNK_H_NUM_WARPS = int(os.getenv("SGLANG_GDN_CHUNK_H_NUM_WARPS", "4"))
GDN_CHUNK_H_NUM_STAGES = int(os.getenv("SGLANG_GDN_CHUNK_H_NUM_STAGES", "2"))

_CHUNK_H_BV_CANDIDATES = (64, 32, 16)


@functools.lru_cache(maxsize=None)
def _num_compute_units(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=None)
def _is_gfx950(device_index: int) -> bool:
    props = torch.cuda.get_device_properties(device_index)
    arch = getattr(props, "gcnArchName", "") or getattr(props, "name", "")
    return "gfx950" in arch


def _select_chunk_h_config(
    N: int, H: int, V: int, NT: int, is_varlen: bool, device_index: int
) -> tuple[int, int, int]:
    """Select the ROCm GDN `chunk_h` launch geometry as (BV, num_warps, num_stages).

    Other targets keep the configured default (BV 32, 4 warps, 2 stages); MI300
    also needs it to fit three stages in 64 KiB LDS. On gfx950 the grid is
    (N * H, cdiv(V, BV)) and every program re-reads k and w for its V slice, so
    BV is the widest tile that still fills three quarters of the CUs. Narrower
    tiles only add redundant loads, wider ones leave CUs idle. A long recurrence
    on a grid that does not already fill the device takes three stages, and the
    BV=32 tile runs best on two warps.
    """
    BV, num_warps, num_stages = (
        GDN_CHUNK_H_BV,
        GDN_CHUNK_H_NUM_WARPS,
        GDN_CHUNK_H_NUM_STAGES,
    )
    if _is_gfx950(device_index):
        num_cus = _num_compute_units(device_index)
        candidates = [bv for bv in _CHUNK_H_BV_CANDIDATES if bv <= V] or [16]
        BV = next(
            (bv for bv in candidates if triton.cdiv(V, bv) * N * H >= num_cus * 3 // 4),
            candidates[-1],
        )
        chunks_per_seq = NT // max(N, 1) if is_varlen else NT
        programs = triton.cdiv(V, BV) * N * H
        num_warps = 2 if BV == 32 else 4
        num_stages = 3 if chunks_per_seq >= 32 and programs <= num_cus else 2
    # Explicit overrides win over the tuned choice.
    if (bv_env := os.getenv("SGLANG_GDN_CHUNK_H_BV")) is not None:
        BV = int(bv_env)
    if (warps_env := os.getenv("SGLANG_GDN_CHUNK_H_NUM_WARPS")) is not None:
        num_warps = int(warps_env)
    if (stages_env := os.getenv("SGLANG_GDN_CHUNK_H_NUM_STAGES")) is not None:
        num_stages = int(stages_env)
    return BV, num_warps, num_stages


def _chunk_count_bucket(num_chunks: int) -> int:
    if guard_or_false(num_chunks <= 32):
        return 0
    if guard_or_false(num_chunks <= 128):
        return 1
    return 2


@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_readonly_peeled(
    k,
    v,
    w,
    v_new,
    g,
    h,
    initial_state,
    initial_state_indices,
    stride_init_state,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
):
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    seq_len = eos - bos
    NT = tl.cdiv(seq_len, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)

    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)

    bos64, boh64 = bos.to(tl.int64), boh.to(tl.int64)
    h += (boh64 * H + i_h) * V * K
    v += (bos64 * H + i_h) * V
    k += (bos64 * Hg + i_h // (H // Hg)) * K
    w += (bos64 * H + i_h) * K
    v_new += (bos64 * H + i_h) * V
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K

    index = tl.load(initial_state_indices + i_n).to(tl.int64)
    valid_state = index >= 0
    h0 = initial_state + index * stride_init_state + i_h * V * K

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    m_h1 = m_v[:, None] & m_k1[None, :]
    m_h2 = m_v[:, None] & m_k2[None, :]

    if valid_state:
        b_h1 += tl.load(h0 + o_v[:, None] * K + o_k1[None, :], mask=m_h1, other=0.0).to(
            tl.float32
        )
        if K > 64:
            b_h2 += tl.load(
                h0 + o_v[:, None] * K + o_k2[None, :], mask=m_h2, other=0.0
            ).to(tl.float32)

    # Branchless recurrence for chunks 0 .. NT - 2; chunk 0's state is read
    # directly from initial_state in chunk_fwd_o so h[0] is not stored.
    for i_t in range(NT - 1):
        o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < seq_len
        if i_t > 0:
            tl.store(
                h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k1[None, :],
                b_h1.to(h.dtype.element_ty),
                mask=m_h1,
            )
            if K > 64:
                tl.store(
                    h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k2[None, :],
                    b_h2.to(h.dtype.element_ty),
                    mask=m_h2,
                )

        b_w = tl.load(
            w + o_t[:, None] * stride_w + o_k1[None, :],
            mask=m_t[:, None] & m_k1[None, :],
            other=0.0,
        )
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            b_w = tl.load(
                w + o_t[:, None] * stride_w + o_k2[None, :],
                mask=m_t[:, None] & m_k2[None, :],
                other=0.0,
            )
            b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        m_tv = m_t[:, None] & m_v[None, :]
        b_v = (
            tl.load(v + o_t[:, None] * stride_v + o_v[None, :], mask=m_tv, other=0.0)
            - b_v
        )
        tl.store(
            v_new + o_t[:, None] * stride_v + o_v[None, :],
            b_v.to(v_new.dtype.element_ty),
            mask=m_tv,
        )

        last_idx = (i_t + 1) * BT - 1
        if USE_G:
            b_g_last = tl.load(g + bos64 * H + last_idx * H + i_h)
            b_g = tl.load(g + bos64 * H + i_h + o_t * H, mask=m_t, other=0.0)
            b_v = b_v * safe_exp(b_g_last - b_g)[:, None]
            b_g_last = exp(b_g_last)
            b_h1 = b_h1 * b_g_last
            if K > 64:
                b_h2 = b_h2 * b_g_last
        b_v = b_v.to(k.dtype.element_ty)
        b_k = tl.load(
            k + o_k1[:, None] + o_t[None, :] * stride_k,
            mask=m_k1[:, None] & m_t[None, :],
            other=0.0,
        )
        b_h1 += tl.trans(tl.dot(b_k, b_v))
        if K > 64:
            b_k = tl.load(
                k + o_k2[:, None] + o_t[None, :] * stride_k,
                mask=m_k2[:, None] & m_t[None, :],
                other=0.0,
            )
            b_h2 += tl.trans(tl.dot(b_k, b_v))

    # Peeled final chunk (i_t = NT - 1): compute v_new only and skip the
    # unused final state update when inplace_update is False.
    if NT > 0:
        last_t = NT - 1
        o_t = (last_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < seq_len
        if last_t > 0:
            tl.store(
                h + last_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k1[None, :],
                b_h1.to(h.dtype.element_ty),
                mask=m_h1,
            )
            if K > 64:
                tl.store(
                    h
                    + last_t.to(tl.int64) * stride_h
                    + o_v[:, None] * K
                    + o_k2[None, :],
                    b_h2.to(h.dtype.element_ty),
                    mask=m_h2,
                )
        b_w = tl.load(
            w + o_t[:, None] * stride_w + o_k1[None, :],
            mask=m_t[:, None] & m_k1[None, :],
            other=0.0,
        )
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            b_w = tl.load(
                w + o_t[:, None] * stride_w + o_k2[None, :],
                mask=m_t[:, None] & m_k2[None, :],
                other=0.0,
            )
            b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        m_tv = m_t[:, None] & m_v[None, :]
        b_v = (
            tl.load(v + o_t[:, None] * stride_v + o_v[None, :], mask=m_tv, other=0.0)
            - b_v
        )
        tl.store(
            v_new + o_t[:, None] * stride_v + o_v[None, :],
            b_v.to(v_new.dtype.element_ty),
            mask=m_tv,
        )


@triton.autotune(
    # Single hardcoded config. The kernel writes ht (final state) back into
    # initial_state in-place; with multiple configs, triton's autotune benchmark
    # phase invokes the kernel many times for timing and corrupts the cache pool,
    # producing silently wrong output on the first user request. Restoring via
    # `restore_value=["initial_state"]` works for unit tests but OOMs on
    # production-scale models (e.g. Kimi-Linear-48B at default mem_fraction)
    # because cloning the cache pool for each benchmark exceeds available memory.
    # NT_BUCKET is kept in the autotune key for forward-compatibility (allows
    # future per-bucket configs once the kernel is refactored to write final
    # state to a separate output buffer). The env knobs keep this single-config
    # property while allowing model/hardware-local validation of the selected
    # tile without corrupting the state pool through multi-config autotune.
    configs=[
        triton.Config(
            {"BV": GDN_CHUNK_H_BV},
            num_warps=GDN_CHUNK_H_NUM_WARPS,
            num_stages=GDN_CHUNK_H_NUM_STAGES,
        )
    ],
    key=["H", "K", "V", "BT", "USE_GK", "NT_BUCKET"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=["T"])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    initial_state,
    initial_state_indices,
    stride_init_state,
    cu_seqlens,
    chunk_offsets,
    track_state,
    track_chunk_idx,
    stride_track_state,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_UPDATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    NT_BUCKET: tl.constexpr,
    USE_EXP2: tl.constexpr,
    TRACK_STATE: tl.constexpr,
):
    # Sequence-heads on grid axis 0: axis 1 stops at 65535.
    i_nh, i_v = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // H, i_nh % H
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BV, BK]
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([BV, 64], dtype=tl.float32)

    # calculate offset
    # Widen before the products: casting afterwards only widens a wrapped int32.
    bos, boh = bos.to(tl.int64), boh.to(tl.int64)
    h += (boh * H + i_h) * V * K
    v += (bos * H + i_h) * V
    k += (bos * Hg + i_h // (H // Hg)) * K
    w += (bos * H + i_h) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h) * V
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K

    # Slot stride comes from the caller (initial_state.stride(0)): the state pool
    # may be an envelope-strided view (page-major / unified memory), where the
    # per-slot pitch spans ALL layers' state, not H*V*K. int64: envelope pitches
    # overflow an int32 index product.
    index = tl.load(initial_state_indices + i_n).to(tl.int64)
    # Padded rows carry the -1 sentinel; the decode kernel guards on it
    # (fused_recurrent.py), the chunked extend path did not.
    valid_state = index >= 0
    h0 = initial_state + index * stride_init_state
    ht = initial_state + index * stride_init_state
    if USE_INITIAL_STATE:
        h0 = h0 + i_h * V * K
    if INPLACE_UPDATE:
        ht = ht + i_h * V * K

    if TRACK_STATE:
        i_track = tl.load(track_chunk_idx + i_n).to(tl.int32)
        p_track_base = track_state + i_n.to(tl.int64) * stride_track_state + i_h * V * K
    else:
        i_track = -1
        p_track_base = track_state

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    m_h1 = m_v[:, None] & m_k1[None, :]
    m_h2 = m_v[:, None] & m_k2[None, :]
    m_h3 = m_v[:, None] & m_k3[None, :]
    m_h4 = m_v[:, None] & m_k4[None, :]

    # load initial state
    if USE_INITIAL_STATE and valid_state:
        p_h0_1 = h0 + o_v[:, None] * K + o_k1[None, :]
        b_h1 += tl.load(p_h0_1, mask=m_h1, other=0.0).to(tl.float32)
        if K > 64:
            p_h0_2 = h0 + o_v[:, None] * K + o_k2[None, :]
            b_h2 += tl.load(p_h0_2, mask=m_h2, other=0.0).to(tl.float32)
        if K > 128:
            p_h0_3 = h0 + o_v[:, None] * K + o_k3[None, :]
            b_h3 += tl.load(p_h0_3, mask=m_h3, other=0.0).to(tl.float32)
        if K > 192:
            p_h0_4 = h0 + o_v[:, None] * K + o_k4[None, :]
            b_h4 += tl.load(p_h0_4, mask=m_h4, other=0.0).to(tl.float32)

    # main recurrence
    for i_t in range(NT):
        o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < T
        p_h1 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k1[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h1)
        if K > 64:
            p_h2 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k2[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h2)
        if K > 128:
            p_h3 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k3[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_h3)
        if K > 192:
            p_h4 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k4[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_h4)

        # The constexpr guard must nest: MUSA triton evaluates both operands of
        # `TRACK_STATE and ...` and dereferences the None track_state pointer.
        # TODO(musa-triton): MUSA's Triton pin (srt_musa: triton==3.2.0) does not
        # short-circuit constexpr operands; upstream Triton >= 3.4 does. Merge
        # the two guards back into `if TRACK_STATE and i_t == i_track:` once the
        # MUSA pin moves to >= 3.4.
        if TRACK_STATE:
            if i_t == i_track:
                p_t1 = p_track_base + o_v[:, None] * K + o_k1[None, :]
                tl.store(p_t1, b_h1, mask=m_h1)
                if K > 64:
                    p_t2 = p_track_base + o_v[:, None] * K + o_k2[None, :]
                    tl.store(p_t2, b_h2, mask=m_h2)
                if K > 128:
                    p_t3 = p_track_base + o_v[:, None] * K + o_k3[None, :]
                    tl.store(p_t3, b_h3, mask=m_h3)
                if K > 192:
                    p_t4 = p_track_base + o_v[:, None] * K + o_k4[None, :]
                    tl.store(p_t4, b_h4, mask=m_h4)

        p_w = w + o_t[:, None] * stride_w + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            p_w = w + o_t[:, None] * stride_w + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        if K > 128:
            p_w = w + o_t[:, None] * stride_w + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
        if K > 192:
            p_w = w + o_t[:, None] * stride_w + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
        m_tv = m_t[:, None] & m_v[None, :]
        p_v = v + o_t[:, None] * stride_v + o_v[None, :]
        b_v = tl.load(p_v, mask=m_tv, other=0.0) - b_v

        if SAVE_NEW_VALUE:
            p_v = v_new + o_t[:, None] * stride_v + o_v[None, :]
            tl.store(p_v, b_v.to(p_v.dtype.element_ty), mask=m_tv)

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
            p_g = g + bos * H + i_h + o_t * H
            b_g = tl.load(p_g, mask=m_t, other=0.0)
            b_v = b_v * safe_exp(b_g_last - b_g)[:, None]
            b_g_last = exp(b_g_last)
            b_h1 = b_h1 * b_g_last
            if K > 64:
                b_h2 = b_h2 * b_g_last
            if K > 128:
                b_h3 = b_h3 * b_g_last
            if K > 192:
                b_h4 = b_h4 * b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk + (bos + last_idx) * H * K + i_h * K + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            )
            if USE_EXP2:
                b_h1 *= exp2(b_gk_last1)[None, :]
            else:
                b_h1 *= exp(b_gk_last1)[None, :]
            if K > 64:
                o_k2 = 64 + o_k1
                b_gk_last2 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h2 *= exp2(b_gk_last2)[None, :]
                else:
                    b_h2 *= exp(b_gk_last2)[None, :]
            if K > 128:
                o_k3 = 128 + o_k1
                b_gk_last3 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h3 *= exp2(b_gk_last3)[None, :]
                else:
                    b_h3 *= exp(b_gk_last3)[None, :]
            if K > 192:
                o_k4 = 192 + o_k1
                b_gk_last4 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h4 *= exp2(b_gk_last4)[None, :]
                else:
                    b_h4 *= exp(b_gk_last4)[None, :]
        b_v = b_v.to(k.dtype.element_ty)

        p_k = k + o_k1[:, None] + o_t[None, :] * stride_k
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_h1 += tl.trans(tl.dot(b_k, b_v))
        if K > 64:
            p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_h2 += tl.trans(tl.dot(b_k, b_v))
        if K > 128:
            p_k = k + o_k3[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_h3 += tl.trans(tl.dot(b_k, b_v))
        if K > 192:
            p_k = k + o_k4[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_h4 += tl.trans(tl.dot(b_k, b_v))

    # epilogue
    if INPLACE_UPDATE and valid_state:
        p_ht = ht + o_v[:, None] * K + o_k1[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_h1)
        if K > 64:
            p_ht = ht + o_v[:, None] * K + o_k2[None, :]
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_h2)
        if K > 128:
            p_ht = ht + o_v[:, None] * K + o_k3[None, :]
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=m_h3)
        if K > 192:
            p_ht = ht + o_v[:, None] * K + o_k4[None, :]
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=m_h4)


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    gk: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    save_new_value: bool = True,
    cu_seqlens: Optional[torch.LongTensor] = None,
    chunk_indices: Optional[torch.LongTensor] = None,
    use_exp2: bool = False,
    inplace_update: bool = True,
    track_state: Optional[torch.Tensor] = None,
    track_chunk_idx: Optional[torch.Tensor] = None,
    chunk_offsets: Optional[torch.Tensor] = None,
    inplace_v_new: bool = False,
    store_h0: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert not (use_exp2 and g is not None), (
        "use_exp2 covers only the per-channel gk path; scalar g stays natural-exp"
    )
    assert (track_state is None) == (track_chunk_idx is None), (
        "track_state and track_chunk_idx must be passed together"
    )
    if track_state is not None:
        # The caller rounds once to the pool dtype; a narrower buffer would
        # silently double-round the snapshot.
        assert track_state.dtype == torch.float32, (
            f"track_state must be fp32, got {track_state.dtype}"
        )
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = CHUNK_SIZE

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, CHUNK_SIZE)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        # A caller-built chunk_offsets (CUDA-graph capture) must not go through
        # prepare_chunk_offsets: its tensor_cache would replay capture-time values.
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = k.new_empty(B, NT, H, V, K)

    if save_new_value:
        # Safe in-place reuse relies on disjoint CTA/chunk RAW access and single-config autotune.
        if inplace_v_new and u.is_contiguous() and not u.requires_grad:
            v_new = u
        else:
            v_new = torch.empty_like(u)
    else:
        v_new = None

    if (
        not store_h0
        and not inplace_update
        and save_new_value
        and track_state is None
        and gk is None
        and cu_seqlens is not None
        and initial_state is not None
        and initial_state_indices is not None
        and K <= 128
    ):
        if is_hip() and g is not None:
            BV, num_warps, num_stages = _select_chunk_h_config(
                N, H, V, NT, True, k.device.index
            )
        else:
            BV = GDN_CHUNK_H_READONLY_BV
            num_warps = GDN_CHUNK_H_NUM_WARPS
            num_stages = GDN_CHUNK_H_NUM_STAGES
        chunk_gated_delta_rule_fwd_kernel_h_readonly_peeled[
            (N * H, triton.cdiv(V, BV))
        ](
            k=k,
            v=u,
            w=w,
            v_new=v_new,
            g=g,
            h=h,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            stride_init_state=initial_state.stride(0),
            cu_seqlens=cu_seqlens,
            chunk_offsets=chunk_offsets,
            T=T,
            H=H,
            Hg=Hg,
            K=K,
            V=V,
            BT=BT,
            BV=BV,
            USE_G=g is not None,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return h, v_new

    if is_hip() and g is not None:
        BV, num_warps, num_stages = _select_chunk_h_config(
            N, H, V, NT, cu_seqlens is not None, k.device.index
        )
        kernel = chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn
        launch_kwargs = dict(BV=BV, num_warps=num_warps, num_stages=num_stages)
    else:
        kernel, launch_kwargs = chunk_gated_delta_rule_fwd_kernel_h_blockdim64, {}

    def grid(meta):
        return (N * H, triton.cdiv(V, meta["BV"]))

    kernel[grid](
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        initial_state=initial_state,
        initial_state_indices=initial_state_indices,
        # Envelope-strided state pools (page-major / unified memory) have a
        # per-slot pitch != H*V*K; contiguous pools pass exactly H*V*K.
        stride_init_state=(initial_state.stride(0) if initial_state is not None else 0),
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
        stride_track_state=(track_state.stride(0) if track_state is not None else 0),
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        USE_G=g is not None,
        USE_GK=gk is not None,
        USE_INITIAL_STATE=initial_state is not None,
        INPLACE_UPDATE=inplace_update,
        SAVE_NEW_VALUE=v_new is not None,
        IS_VARLEN=cu_seqlens is not None,
        NT_BUCKET=_chunk_count_bucket(NT),
        USE_EXP2=use_exp2,
        TRACK_STATE=track_state is not None,
        **launch_kwargs,
    )
    return h, v_new
