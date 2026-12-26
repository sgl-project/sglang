# SPDX-License-Identifier: Apache-2.0
"""SM100/SM103 (Blackwell) fused Triton kernels and multi-step graph path for Pi0.5."""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
    torch_default_sdpa_backends,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import prepare_sdpa_mask
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.vla.cuda_graph import (
    VLAGraphCacheInfo,
    _BoundedCaptureCache,
)
from sglang.multimodal_gen.runtime.vla.prefix_cache import (
    PrefixContext,
    VLADensePrefixCache,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_memory_pool,
)

logger = logging.getLogger(__name__)

_pi05_quality_ctx: ContextVar[str | None] = ContextVar(
    "pi05_request_quality", default=None
)


@contextmanager
def pi05_request_quality(quality: str | None):
    """Propagate request quality tier into Pi0.5 prefix and action paths."""
    token = _pi05_quality_ctx.set(quality)
    try:
        yield
    finally:
        _pi05_quality_ctx.reset(token)


def get_pi05_request_quality() -> str:
    """Resolve active quality tier for Pi0.5 execution.

    Priority:
    1. Explicit ``pi05_request_quality`` context set by VLA pipeline stages.
    2. Outer ``ForwardContext.forward_batch.sampling_params.quality`` if present.
    3. Default ``"lossless"`` for direct programmatic policy calls unless the
       ambient ``ForwardContext`` explicitly requested ``"exact"`` via batch.
    """
    q = _pi05_quality_ctx.get()
    if q is not None:
        return q
    ctx = get_forward_context_or_none()
    if ctx is not None and ctx.forward_batch is not None:
        sp = getattr(ctx.forward_batch, "sampling_params", None)
        batch_q = getattr(sp, "quality", None)
        if batch_q is not None:
            return batch_q
    return "lossless"


def is_sm100_or_sm103_device(device: torch.device | str | None) -> bool:
    if device is None:
        return False
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    return major == 10 and minor in (0, 3)


def pi05_sm100_fast_path_allowed(
    device: torch.device | str | None,
    *,
    quality: str | None = None,
) -> bool:
    q = get_pi05_request_quality() if quality is None else quality
    return q in ("lossless", "high") and is_sm100_or_sm103_device(device)


# ---------------------------------------------------------------------------
# Fused Triton Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _pi05_rmsnorm_kernel(
    X_ptr,
    W_ptr,
    OUT_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    eps,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = row * N + offs
    x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / N)
    rstd = tl.rsqrt(var + eps)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0
    out = x * rstd * w
    tl.store(OUT_ptr + base, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _pi05_residual_rmsnorm_kernel(
    R_ptr,
    Y_ptr,
    W_ptr,
    RO_ptr,
    OUT_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    eps,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = row * N + offs
    r = tl.load(R_ptr + base, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Y_ptr + base, mask=mask, other=0.0).to(tl.float32)
    h = r + y
    tl.store(RO_ptr + base, h.to(tl.bfloat16), mask=mask)
    var = tl.sum(h * h, axis=0) * (1.0 / N)
    rstd = tl.rsqrt(var + eps)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32) + 1.0
    out = h * rstd * w
    tl.store(OUT_ptr + base, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _pi05_residual_layernorm_kernel(
    R_ptr,
    Y_ptr,
    W_ptr,
    B_ptr,
    RO_ptr,
    OUT_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    eps,
    STORE_RES: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = row * N + offs
    r = tl.load(R_ptr + base, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Y_ptr + base, mask=mask, other=0.0).to(tl.float32)
    h = r + y
    if STORE_RES:
        tl.store(RO_ptr + base, h.to(tl.bfloat16), mask=mask)
    mean = tl.sum(h, axis=0) * (1.0 / N)
    diff = tl.where(mask, h - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) * (1.0 / N)
    rstd = tl.rsqrt(var + eps)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = diff * rstd * w + b
    tl.store(OUT_ptr + base, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _pi05_adarms_norm_kernel(
    X_ptr,
    S1_ptr,
    SH_ptr,
    OUT_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    eps,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = row * N + offs
    x = tl.load(X_ptr + base, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / N)
    rstd = tl.rsqrt(var + eps)
    s1 = tl.load(S1_ptr + offs, mask=mask, other=0.0)
    sh = tl.load(SH_ptr + offs, mask=mask, other=0.0)
    out = x * rstd * s1 + sh
    tl.store(OUT_ptr + base, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _pi05_action_in_adarms_kernel(
    X_ptr,
    WT_ptr,
    B_ptr,
    S1_ptr,
    SH_ptr,
    RES_ptr,
    OUT_ptr,
    stride_x_r,
    stride_wt_k,
    N: tl.constexpr,
    K: tl.constexpr,
    eps,
):
    """Exact FP32 action_in_proj + BF16 residual store + AdaRMSNorm."""
    row = tl.program_id(0)
    n_offs = tl.arange(0, N)
    acc = tl.load(B_ptr + n_offs)
    for k in tl.static_range(K):
        xk = tl.load(X_ptr + row * stride_x_r + k)
        wk = tl.load(WT_ptr + k * stride_wt_k + n_offs)
        acc += xk * wk
    res_bf16 = acc.to(tl.bfloat16)
    tl.store(RES_ptr + row * N + n_offs, res_bf16)
    h = res_bf16.to(tl.float32)
    var = tl.sum(h * h, axis=0) * (1.0 / N)
    rstd = tl.rsqrt(var + eps)
    s1 = tl.load(S1_ptr + n_offs)
    sh = tl.load(SH_ptr + n_offs)
    tl.store(OUT_ptr + row * N + n_offs, (h * rstd * s1 + sh).to(tl.bfloat16))


@triton.jit
def _pi05_action_out_euler_kernel(
    H_ptr,
    W_ptr,
    B_ptr,
    XT_ptr,
    stride_h_r,
    stride_w_n,
    K: tl.constexpr,
    N: tl.constexpr,
    dt,
):
    """Exact FP32 action_out_proj + in-place Euler step ``x_t += dt * vel``."""
    row = tl.program_id(0)
    col = tl.program_id(1)
    k_offs = tl.arange(0, K)
    h = tl.load(H_ptr + row * stride_h_r + k_offs).to(tl.float32)
    w = tl.load(W_ptr + col * stride_w_n + k_offs)
    b = tl.load(B_ptr + col)
    vel = tl.sum(h * w, axis=0) + b
    xt = tl.load(XT_ptr + row * N + col)
    tl.store(XT_ptr + row * N + col, xt + vel * dt)


@triton.jit
def _pi05_gated_residual_adarms_norm_kernel(
    R_ptr,
    Y_ptr,
    G_ptr,
    S1_ptr,
    SH_ptr,
    RO_ptr,
    OUT_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    eps,
    STORE_RES: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    base = row * N + offs
    r = tl.load(R_ptr + base, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(Y_ptr + base, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    h = r + y * g
    if STORE_RES:
        tl.store(RO_ptr + base, h.to(tl.bfloat16), mask=mask)
    var = tl.sum(h * h, axis=0) * (1.0 / N)
    rstd = tl.rsqrt(var + eps)
    s1 = tl.load(S1_ptr + offs, mask=mask, other=0.0)
    sh = tl.load(SH_ptr + offs, mask=mask, other=0.0)
    out = h * rstd * s1 + sh
    tl.store(OUT_ptr + base, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _pi05_prefix_qkv_rope_store_kernel(
    QKV_ptr,
    COS_ptr,
    SIN_ptr,
    Q_out_ptr,
    K_out_ptr,
    V_out_ptr,
    stride_qkv_b,
    stride_qkv_l,
    stride_cs_b,
    stride_cs_l,
    stride_qo_b,
    stride_qo_l,
    stride_ko_b,
    stride_ko_l,
    stride_vo_b,
    stride_vo_l,
    HQ: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
):
    l_idx = tl.program_id(0)
    b_idx = tl.program_id(1)
    d = tl.arange(0, HALF_D)

    cs_base = b_idx * stride_cs_b + l_idx * stride_cs_l
    c = tl.load(COS_ptr + cs_base + d)
    s = tl.load(SIN_ptr + cs_base + d)

    qkv_base = b_idx * stride_qkv_b + l_idx * stride_qkv_l
    qo_base = b_idx * stride_qo_b + l_idx * stride_qo_l

    for h in tl.static_range(HQ):
        off = h * HEAD_DIM
        q0 = tl.load(QKV_ptr + qkv_base + off + d).to(tl.float32)
        q1 = tl.load(QKV_ptr + qkv_base + off + HALF_D + d).to(tl.float32)
        tl.store(Q_out_ptr + qo_base + off + d, (q0 * c - q1 * s).to(tl.bfloat16))
        tl.store(
            Q_out_ptr + qo_base + off + HALF_D + d, (q1 * c + q0 * s).to(tl.bfloat16)
        )

    k_off = HQ * HEAD_DIM
    k0 = tl.load(QKV_ptr + qkv_base + k_off + d).to(tl.float32)
    k1 = tl.load(QKV_ptr + qkv_base + k_off + HALF_D + d).to(tl.float32)
    ko_base = b_idx * stride_ko_b + l_idx * stride_ko_l
    tl.store(K_out_ptr + ko_base + d, (k0 * c - k1 * s).to(tl.bfloat16))
    tl.store(K_out_ptr + ko_base + HALF_D + d, (k1 * c + k0 * s).to(tl.bfloat16))

    v_off = (HQ + 1) * HEAD_DIM
    vo_base = b_idx * stride_vo_b + l_idx * stride_vo_l
    v0 = tl.load(QKV_ptr + qkv_base + v_off + d)
    v1 = tl.load(QKV_ptr + qkv_base + v_off + HALF_D + d)
    tl.store(V_out_ptr + vo_base + d, v0)
    tl.store(V_out_ptr + vo_base + HALF_D + d, v1)


@triton.jit
def _pi05_prefix_kv_only_rope_store_kernel(
    KV_ptr,
    COS_ptr,
    SIN_ptr,
    K_out_ptr,
    V_out_ptr,
    stride_kv_b,
    stride_kv_l,
    stride_cs_b,
    stride_cs_l,
    stride_ko_b,
    stride_ko_l,
    stride_vo_b,
    stride_vo_l,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
):
    l_idx = tl.program_id(0)
    b_idx = tl.program_id(1)
    d = tl.arange(0, HALF_D)

    cs_base = b_idx * stride_cs_b + l_idx * stride_cs_l
    c = tl.load(COS_ptr + cs_base + d)
    s = tl.load(SIN_ptr + cs_base + d)

    kv_base = b_idx * stride_kv_b + l_idx * stride_kv_l
    k0 = tl.load(KV_ptr + kv_base + d).to(tl.float32)
    k1 = tl.load(KV_ptr + kv_base + HALF_D + d).to(tl.float32)
    ko_base = b_idx * stride_ko_b + l_idx * stride_ko_l
    tl.store(K_out_ptr + ko_base + d, (k0 * c - k1 * s).to(tl.bfloat16))
    tl.store(K_out_ptr + ko_base + HALF_D + d, (k1 * c + k0 * s).to(tl.bfloat16))

    vo_base = b_idx * stride_vo_b + l_idx * stride_vo_l
    v0 = tl.load(KV_ptr + kv_base + HEAD_DIM + d)
    v1 = tl.load(KV_ptr + kv_base + HEAD_DIM + HALF_D + d)
    tl.store(V_out_ptr + vo_base + d, v0)
    tl.store(V_out_ptr + vo_base + HALF_D + d, v1)


@triton.jit
def _pi05_mqa_split_stage1_kernel(
    QKV_ptr,
    PK_ptr,
    PV_ptr,
    COS_ptr,
    SIN_ptr,
    MASK_ptr,
    PART_O_ptr,
    PART_LSE_ptr,
    stride_qkv_b,
    stride_qkv_t,
    stride_pk_b,
    stride_pk_l,
    stride_pv_b,
    stride_pv_l,
    stride_cs_b,
    stride_cs_t,
    stride_mask_b,
    stride_po_b,
    stride_po_m,
    stride_po_s,
    stride_lse_b,
    stride_lse_m,
    Tq,
    Lp,
    sm_scale,
    HAS_MASK: tl.constexpr,
    HQ: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_PREFIX_SPLITS: tl.constexpr,
):
    """Fused Q/K RoPE + Split-KV MQA Attention (dedicated prefix & suffix splits)."""
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_b = tl.program_id(2)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    total_m = Tq * HQ
    m_mask = m_offs < total_m
    t_offs = m_offs // HQ
    h_offs = m_offs % HQ
    d_half = tl.arange(0, HALF_D)

    q_base = (
        pid_b * stride_qkv_b
        + t_offs[:, None] * stride_qkv_t
        + h_offs[:, None] * HEAD_DIM
    )
    q0 = tl.load(
        QKV_ptr + q_base + d_half[None, :], mask=m_mask[:, None], other=0.0
    ).to(tl.float32)
    q1 = tl.load(
        QKV_ptr + q_base + HALF_D + d_half[None, :], mask=m_mask[:, None], other=0.0
    ).to(tl.float32)
    cs_base = pid_b * stride_cs_b + t_offs[:, None] * stride_cs_t
    c = tl.load(COS_ptr + cs_base + d_half[None, :], mask=m_mask[:, None], other=1.0)
    s = tl.load(SIN_ptr + cs_base + d_half[None, :], mask=m_mask[:, None], other=0.0)
    qr0 = (q0 * c - q1 * s).to(tl.bfloat16)
    qr1 = (q1 * c + q0 * s).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_M, HALF_D], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_M, HALF_D], dtype=tl.float32)
    qk_scale = sm_scale * 1.4426950408889634

    if pid_s < NUM_PREFIX_SPLITS:
        total_p_blocks = tl.cdiv(Lp, BLOCK_N)
        bps = tl.cdiv(total_p_blocks, NUM_PREFIX_SPLITS)
        nb_start = pid_s * bps
        nb_end = tl.minimum(nb_start + bps, total_p_blocks)
        for nb in range(nb_start, nb_end):
            n_offs = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            n_valid = n_offs < Lp
            pk_ptr = PK_ptr + pid_b * stride_pk_b + n_offs[:, None] * stride_pk_l
            pv_ptr = PV_ptr + pid_b * stride_pv_b + n_offs[:, None] * stride_pv_l
            k0 = tl.load(pk_ptr + d_half[None, :], mask=n_valid[:, None], other=0.0)
            k1 = tl.load(
                pk_ptr + HALF_D + d_half[None, :], mask=n_valid[:, None], other=0.0
            )
            v0 = tl.load(pv_ptr + d_half[None, :], mask=n_valid[:, None], other=0.0)
            v1 = tl.load(
                pv_ptr + HALF_D + d_half[None, :], mask=n_valid[:, None], other=0.0
            )
            qk = tl.dot(qr0, tl.trans(k0), out_dtype=tl.float32)
            qk = tl.dot(qr1, tl.trans(k1), acc=qk, out_dtype=tl.float32) * qk_scale
            if HAS_MASK:
                pm = tl.load(
                    MASK_ptr + pid_b * stride_mask_b + n_offs, mask=n_valid, other=0
                )
                kv_keep = n_valid & (pm != 0)
            else:
                kv_keep = n_valid
            qk = tl.where(kv_keep[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
            p = tl.where(kv_keep[None, :], tl.math.exp2(qk - m_safe[:, None]), 0.0)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_safe))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_bf16 = p.to(tl.bfloat16)
            acc0 = tl.dot(p_bf16, v0, acc=acc0 * alpha[:, None], out_dtype=tl.float32)
            acc1 = tl.dot(p_bf16, v1, acc=acc1 * alpha[:, None], out_dtype=tl.float32)
            m_i = m_ij
    else:
        total_s_blocks = tl.cdiv(Tq, BLOCK_N)
        for nb in range(0, total_s_blocks):
            st_idx = nb * BLOCK_N + tl.arange(0, BLOCK_N)
            s_valid = st_idx < Tq
            sk_base = (
                pid_b * stride_qkv_b + st_idx[:, None] * stride_qkv_t + HQ * HEAD_DIM
            )
            sv_base = sk_base + HEAD_DIM
            sk0 = tl.load(
                QKV_ptr + sk_base + d_half[None, :], mask=s_valid[:, None], other=0.0
            ).to(tl.float32)
            sk1 = tl.load(
                QKV_ptr + sk_base + HALF_D + d_half[None, :],
                mask=s_valid[:, None],
                other=0.0,
            ).to(tl.float32)
            scs_base = pid_b * stride_cs_b + st_idx[:, None] * stride_cs_t
            sc = tl.load(
                COS_ptr + scs_base + d_half[None, :], mask=s_valid[:, None], other=1.0
            )
            ss = tl.load(
                SIN_ptr + scs_base + d_half[None, :], mask=s_valid[:, None], other=0.0
            )
            k0 = (sk0 * sc - sk1 * ss).to(tl.bfloat16)
            k1 = (sk1 * sc + sk0 * ss).to(tl.bfloat16)
            v0 = tl.load(
                QKV_ptr + sv_base + d_half[None, :], mask=s_valid[:, None], other=0.0
            )
            v1 = tl.load(
                QKV_ptr + sv_base + HALF_D + d_half[None, :],
                mask=s_valid[:, None],
                other=0.0,
            )
            qk = tl.dot(qr0, tl.trans(k0), out_dtype=tl.float32)
            qk = tl.dot(qr1, tl.trans(k1), acc=qk, out_dtype=tl.float32) * qk_scale
            qk = tl.where(s_valid[None, :], qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            m_safe = tl.where(m_ij == -float("inf"), 0.0, m_ij)
            p = tl.where(s_valid[None, :], tl.math.exp2(qk - m_safe[:, None]), 0.0)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - m_safe))
            l_i = l_i * alpha + tl.sum(p, axis=1)
            p_bf16 = p.to(tl.bfloat16)
            acc0 = tl.dot(p_bf16, v0, acc=acc0 * alpha[:, None], out_dtype=tl.float32)
            acc1 = tl.dot(p_bf16, v1, acc=acc1 * alpha[:, None], out_dtype=tl.float32)
            m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    lse = tl.where(l_i > 0.0, m_i + tl.math.log2(l_i), -float("inf"))
    po_base = pid_b * stride_po_b + m_offs[:, None] * stride_po_m + pid_s * stride_po_s
    tl.store(
        PART_O_ptr + po_base + d_half[None, :],
        acc0 * inv_l[:, None],
        mask=m_mask[:, None],
    )
    tl.store(
        PART_O_ptr + po_base + HALF_D + d_half[None, :],
        acc1 * inv_l[:, None],
        mask=m_mask[:, None],
    )
    tl.store(
        PART_LSE_ptr + pid_b * stride_lse_b + m_offs * stride_lse_m + pid_s,
        lse,
        mask=m_mask,
    )


@triton.jit
def _pi05_mqa_split_combine_kernel(
    PART_O_ptr,
    PART_LSE_ptr,
    OUT_ptr,
    stride_po_b,
    stride_po_m,
    stride_po_s,
    stride_lse_b,
    stride_lse_m,
    stride_out_b,
    stride_out_m,
    total_m,
    NUM_SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    b = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < total_m
    s_offs = tl.arange(0, SPLITS_POW2)
    s_mask = s_offs < NUM_SPLITS
    d_offs = tl.arange(0, HEAD_DIM)

    lse = tl.load(
        PART_LSE_ptr
        + b * stride_lse_b
        + m_offs[:, None] * stride_lse_m
        + s_offs[None, :],
        mask=m_mask[:, None] & s_mask[None, :],
        other=-float("inf"),
    )
    m_max = tl.max(lse, axis=1)
    m_max_safe = tl.where(m_max == -float("inf"), 0.0, m_max)
    w = tl.where(
        (m_max[:, None] == -float("inf")) | (~s_mask[None, :]),
        0.0,
        tl.math.exp2(lse - m_max_safe[:, None]),
    )
    w_sum = tl.sum(w, axis=1)
    inv_w = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)

    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    for s in tl.static_range(NUM_SPLITS):
        lse_s = tl.load(
            PART_LSE_ptr + b * stride_lse_b + m_offs * stride_lse_m + s,
            mask=m_mask,
            other=-float("inf"),
        )
        ws = tl.where(
            (m_max == -float("inf")) | (lse_s == -float("inf")),
            0.0,
            tl.math.exp2(lse_s - m_max_safe) * inv_w,
        )
        po = tl.load(
            PART_O_ptr
            + b * stride_po_b
            + m_offs[:, None] * stride_po_m
            + s * stride_po_s
            + d_offs[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        acc += po * ws[:, None]

    tl.store(
        OUT_ptr + b * stride_out_b + m_offs[:, None] * stride_out_m + d_offs[None, :],
        acc.to(tl.bfloat16),
        mask=m_mask[:, None],
    )


# ---------------------------------------------------------------------------
# Python Kernel Wrappers
# ---------------------------------------------------------------------------


def pi05_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.shape[-1]
    rows = x.numel() // n
    block_n = triton.next_power_of_2(n)
    nw = 8 if block_n >= 2048 else 4
    _pi05_rmsnorm_kernel[(rows,)](
        x, weight, out, N=n, BLOCK_N=block_n, eps=eps, num_warps=nw
    )
    return out


def pi05_residual_rmsnorm(
    residual: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    res_out = torch.empty_like(residual)
    norm_out = torch.empty_like(residual)
    n = residual.shape[-1]
    rows = residual.numel() // n
    block_n = triton.next_power_of_2(n)
    nw = 8 if block_n >= 2048 else 4
    _pi05_residual_rmsnorm_kernel[(rows,)](
        residual,
        y,
        weight,
        res_out,
        norm_out,
        N=n,
        BLOCK_N=block_n,
        eps=eps,
        num_warps=nw,
    )
    return res_out, norm_out


def pi05_residual_layernorm(
    residual: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    *,
    return_residual: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    res_out = torch.empty_like(residual) if return_residual else residual
    norm_out = torch.empty_like(residual)
    n = residual.shape[-1]
    rows = residual.numel() // n
    block_n = triton.next_power_of_2(n)
    nw = 8 if block_n >= 2048 else 4
    _pi05_residual_layernorm_kernel[(rows,)](
        residual,
        y,
        weight,
        bias,
        res_out,
        norm_out,
        N=n,
        BLOCK_N=block_n,
        eps=eps,
        STORE_RES=return_residual,
        num_warps=nw,
    )
    return (res_out if return_residual else None), norm_out


def pi05_adarms_norm(
    x: torch.Tensor,
    scale1: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.shape[-1]
    rows = x.numel() // n
    block_n = triton.next_power_of_2(n)
    _pi05_adarms_norm_kernel[(rows,)](
        x, scale1, shift, out, N=n, BLOCK_N=block_n, eps=eps, num_warps=4
    )
    return out


def pi05_gated_residual_adarms_norm(
    residual: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    scale1: torch.Tensor,
    shift: torch.Tensor,
    eps: float,
    *,
    return_residual: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    res_out = torch.empty_like(residual) if return_residual else residual
    norm_out = torch.empty_like(residual)
    n = residual.shape[-1]
    rows = residual.numel() // n
    block_n = triton.next_power_of_2(n)
    _pi05_gated_residual_adarms_norm_kernel[(rows,)](
        residual,
        y,
        gate,
        scale1,
        shift,
        res_out,
        norm_out,
        N=n,
        BLOCK_N=block_n,
        eps=eps,
        STORE_RES=return_residual,
        num_warps=4,
    )
    return (res_out if return_residual else None), norm_out


def pi05_prefix_qkv_rope_store(
    qkv: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    k_cache_layer: torch.Tensor,
    v_cache_layer: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    bsz, seq_len, _ = qkv.shape
    q_out = torch.empty(
        (bsz, seq_len, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device
    )
    _pi05_prefix_qkv_rope_store_kernel[(seq_len, bsz)](
        qkv,
        cos_half,
        sin_half,
        q_out,
        k_cache_layer,
        v_cache_layer,
        qkv.stride(0),
        qkv.stride(1),
        cos_half.stride(0),
        cos_half.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        k_cache_layer.stride(0),
        k_cache_layer.stride(2),
        v_cache_layer.stride(0),
        v_cache_layer.stride(2),
        HQ=num_heads,
        HEAD_DIM=head_dim,
        HALF_D=head_dim // 2,
        num_warps=4,
    )
    return q_out


def pi05_prefix_kv_only_rope_store(
    kv: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    k_cache_layer: torch.Tensor,
    v_cache_layer: torch.Tensor,
    head_dim: int,
) -> None:
    bsz, seq_len, _ = kv.shape
    _pi05_prefix_kv_only_rope_store_kernel[(seq_len, bsz)](
        kv,
        cos_half,
        sin_half,
        k_cache_layer,
        v_cache_layer,
        kv.stride(0),
        kv.stride(1),
        cos_half.stride(0),
        cos_half.stride(1),
        k_cache_layer.stride(0),
        k_cache_layer.stride(2),
        v_cache_layer.stride(0),
        v_cache_layer.stride(2),
        HEAD_DIM=head_dim,
        HALF_D=head_dim // 2,
        num_warps=4,
    )


_DEFAULT_NUM_PREFIX_SPLITS = 4
_DEFAULT_NUM_SPLITS = _DEFAULT_NUM_PREFIX_SPLITS + 1


def pi05_fused_rope_split_kv_mqa_attn(
    qkv: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    prefix_pad_masks: torch.Tensor | None = None,
    part_o: torch.Tensor | None = None,
    part_lse: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_prefix_splits: int = _DEFAULT_NUM_PREFIX_SPLITS,
) -> torch.Tensor:
    bsz, t_q, _ = qkv.shape
    l_p = prefix_k.shape[2]
    total_m = t_q * num_heads
    num_splits = num_prefix_splits + 1
    sm_scale = head_dim**-0.5

    if out is None:
        out = torch.empty(
            (bsz, t_q, num_heads * head_dim), dtype=qkv.dtype, device=qkv.device
        )
    if part_o is None:
        part_o = torch.empty(
            (bsz, total_m, num_splits, head_dim), dtype=torch.float32, device=qkv.device
        )
    if part_lse is None:
        part_lse = torch.empty(
            (bsz, total_m, num_splits), dtype=torch.float32, device=qkv.device
        )

    has_mask = prefix_pad_masks is not None
    mask_tensor = prefix_pad_masks if has_mask else prefix_k
    mask_stride_b = prefix_pad_masks.stride(0) if has_mask else 0

    block_m = 16
    block_n = 64
    grid1 = (triton.cdiv(total_m, block_m), num_splits, bsz)
    _pi05_mqa_split_stage1_kernel[grid1](
        qkv,
        prefix_k,
        prefix_v,
        cos_half,
        sin_half,
        mask_tensor,
        part_o,
        part_lse,
        qkv.stride(0),
        qkv.stride(1),
        prefix_k.stride(0),
        prefix_k.stride(2),
        prefix_v.stride(0),
        prefix_v.stride(2),
        cos_half.stride(0),
        cos_half.stride(1),
        mask_stride_b,
        part_o.stride(0),
        part_o.stride(1),
        part_o.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        t_q,
        l_p,
        sm_scale,
        HAS_MASK=has_mask,
        HQ=num_heads,
        HEAD_DIM=head_dim,
        HALF_D=head_dim // 2,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        NUM_PREFIX_SPLITS=num_prefix_splits,
        num_warps=4,
        num_stages=2,
    )

    comb_bm = 4
    grid2 = (triton.cdiv(total_m, comb_bm), bsz)
    _pi05_mqa_split_combine_kernel[grid2](
        part_o,
        part_lse,
        out,
        part_o.stride(0),
        part_o.stride(1),
        part_o.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        out.stride(0),
        head_dim,
        total_m,
        NUM_SPLITS=num_splits,
        SPLITS_POW2=triton.next_power_of_2(num_splits),
        BLOCK_M=comb_bm,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Fast SigLIP Vision Encoder (SM100 BF16)
# ---------------------------------------------------------------------------


def _can_use_fast_siglip_attn(sa: torch.nn.Module) -> bool:
    return (
        getattr(sa, "use_qkv_parallel", False)
        and not getattr(sa, "qk_normalization", False)
        and not getattr(sa, "qk_normalization_by_head_size", False)
        and getattr(sa, "sinks", None) is None
        and getattr(sa, "tp_size", 1) == 1
        and hasattr(sa, "qkv_proj")
        and hasattr(sa, "proj")
        and sa.qkv_proj.weight.dtype == torch.bfloat16
        and sa.proj.weight.dtype == torch.bfloat16
        and sa.qkv_proj.bias is not None
        and sa.proj.bias is not None
        and getattr(sa, "q_size", 0) == getattr(sa, "kv_size", -1)
    )


def can_use_sm100_siglip(
    vision_tower: torch.nn.Module, pixel_values: torch.Tensor
) -> bool:
    if not pi05_sm100_fast_path_allowed(pixel_values.device):
        return False
    vm = getattr(vision_tower, "vision_model", None)
    if vm is None or getattr(vision_tower, "layerwise_offload_enabled", False):
        return False
    if vm.post_layernorm.weight.dtype != torch.bfloat16:
        return False
    layers = vm.encoder.layers
    if len(layers) == 0:
        return False
    l0 = layers[0]
    if (
        not hasattr(l0, "mlp")
        or not hasattr(l0.mlp, "fc1")
        or not hasattr(l0.mlp, "fc2")
        or l0.mlp.fc1.weight.dtype != torch.bfloat16
        or l0.mlp.fc2.weight.dtype != torch.bfloat16
        or l0.mlp.fc1.bias is None
        or l0.mlp.fc2.bias is None
        or getattr(l0.mlp.fc1, "tp_size", 1) != 1
        or getattr(l0.mlp.fc2, "tp_size", 1) != 1
    ):
        return False
    return getattr(vm.config, "hidden_act", "") == "gelu_pytorch_tanh"


def run_sm100_siglip(
    vision_tower: torch.nn.Module, pixel_values: torch.Tensor
) -> torch.Tensor:
    vm = vision_tower.vision_model
    hidden_states = vm.embeddings(pixel_values.to(vm.device)).to(
        vm.post_layernorm.weight.dtype
    )
    layers = vm.encoder.layers
    num_layers = len(layers)
    use_fast_attn = _can_use_fast_siglip_attn(layers[0].self_attn)
    bsz, seq_len, hidden = hidden_states.shape

    residual = hidden_states
    normed = layers[0].layer_norm1(hidden_states)

    for idx, layer in enumerate(layers):
        sa = layer.self_attn
        if use_fast_attn:
            num_heads = sa.num_attention_heads_per_partition
            head_dim = sa.head_size
            qkv = F.linear(normed, sa.qkv_proj.weight, sa.qkv_proj.bias)
            q, k, v = qkv.view(bsz, seq_len, 3, num_heads, head_dim).unbind(dim=2)
            with torch_default_sdpa_backends():
                attn_ctx = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
                )
            attn_out = F.linear(
                attn_ctx.transpose(1, 2).reshape(bsz, seq_len, hidden),
                sa.proj.weight,
                sa.proj.bias,
            )
        else:
            attn_out = sa(normed, attention_mask=None)

        residual, normed_mlp = pi05_residual_layernorm(
            residual,
            attn_out,
            layer.layer_norm2.weight,
            layer.layer_norm2.bias,
            layer.layer_norm2.eps,
            return_residual=True,
        )
        fc1 = layer.mlp.fc1
        fc2 = layer.mlp.fc2
        x_2d = normed_mlp.reshape(-1, hidden)
        act_2d = torch.ops.aten._addmm_activation(
            fc1.bias, x_2d, fc1.weight.t(), use_gelu=True
        )
        mlp_out = F.linear(act_2d, fc2.weight, fc2.bias).reshape(bsz, seq_len, hidden)

        if idx + 1 < num_layers:
            next_ln = layers[idx + 1].layer_norm1
            residual, normed = pi05_residual_layernorm(
                residual,
                mlp_out,
                next_ln.weight,
                next_ln.bias,
                next_ln.eps,
                return_residual=True,
            )
        else:
            _, out = pi05_residual_layernorm(
                residual,
                mlp_out,
                vm.post_layernorm.weight,
                vm.post_layernorm.bias,
                vm.post_layernorm.eps,
                return_residual=False,
            )
            return out
    return hidden_states


# ---------------------------------------------------------------------------
# Fast PaliGemma LM Prefix Encoder (SM100 BF16 + Packed Contiguous KV)
# ---------------------------------------------------------------------------


def _gather_cos_sin_half(
    rotary_emb: torch.nn.Module,
    position_ids: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    cache = rotary_emb.rope.cos_sin_cache
    if cache.device != device or cache.dtype != torch.float32:
        if cache.dtype != torch.float32:
            cache = rotary_emb.rope._compute_cos_sin_cache()
        rotary_emb.rope.cos_sin_cache = cache.to(device=device, dtype=torch.float32)
        cache = rotary_emb.rope.cos_sin_cache
    flat_pos = position_ids.reshape(-1)
    cos_sin = cache.index_select(0, flat_pos)
    half_d = cos_sin.shape[-1] // 2
    cos_half = cos_sin[:, :half_d].reshape(*position_ids.shape, half_d).contiguous()
    sin_half = cos_sin[:, half_d:].reshape(*position_ids.shape, half_d).contiguous()
    return cos_half, sin_half


def can_use_sm100_prefix_lm(
    lm: torch.nn.Module,
    prefix_embs: torch.Tensor,
) -> bool:
    if not pi05_sm100_fast_path_allowed(prefix_embs.device):
        return False
    if (
        getattr(lm, "tensor_parallel", False)
        or getattr(lm, "layerwise_cpu_offload_enabled", False)
        or len(lm.layers) == 0
    ):
        return False
    l0 = lm.layers[0]
    attn0 = l0.self_attn
    if (
        attn0.num_key_value_heads != 1
        or attn0.head_dim != 256
        or attn0.qkv_proj.weight.dtype != torch.bfloat16
        or attn0.o_proj.weight.dtype != torch.bfloat16
        or l0.mlp.gate_up_proj.weight.dtype != torch.bfloat16
        or l0.mlp.down_proj.weight.dtype != torch.bfloat16
        or attn0.qkv_proj.bias is not None
        or l0.input_layernorm.dense is not None
    ):
        return False
    return True


def run_sm100_prefix_lm(
    lm: torch.nn.Module,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor,
) -> tuple[VLADensePrefixCache, torch.Tensor]:
    """Run PaliGemma prefix LM (kv_cache_only=True) with fused norms, RoPE, and packed KV."""
    layers = lm.layers[: lm.config.num_hidden_layers]
    num_layers = len(layers)
    hidden_states = inputs_embeds.to(torch.bfloat16)
    bsz, seq_len, _ = hidden_states.shape
    head_dim = layers[0].self_attn.head_dim
    num_heads = layers[0].self_attn.num_heads

    cos_half, sin_half = _gather_cos_sin_half(
        lm.rotary_emb, position_ids, hidden_states.device
    )

    packed_kv = torch.empty(
        (num_layers, 2, bsz, 1, seq_len, head_dim),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )

    prepared_mask = attention_mask
    native_masked_gqa = False
    if attention_mask is not None:
        prepared_mask = prepare_sdpa_mask(
            attention_mask, dtype=torch.bfloat16, device=hidden_states.device
        )
        attn0 = layers[0].self_attn
        if getattr(attn0, "_use_native_masked_gqa", False) and num_heads != 1:
            q_probe = torch.empty(
                (bsz, num_heads, seq_len, head_dim),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )
            kv_probe = packed_kv[0, 0]
            params = torch.backends.cuda.SDPAParams(
                q_probe, kv_probe, kv_probe, prepared_mask, 0.0, False, True
            )
            with torch_default_sdpa_backends():
                native_masked_gqa = (
                    torch.backends.cuda.can_use_cudnn_attention(params)
                    or torch.backends.cuda.can_use_efficient_attention(params)
                    or torch.backends.cuda.can_use_flash_attention(params)
                )

    residual = hidden_states
    normed = pi05_rmsnorm(
        residual, layers[0].input_layernorm.weight, layers[0].input_layernorm.eps
    )

    for layer_idx, layer in enumerate(layers):
        attn = layer.self_attn
        k_layer = packed_kv[layer_idx, 0]
        v_layer = packed_kv[layer_idx, 1]

        if layer_idx == num_layers - 1:
            # Last layer: kv_cache_only=True -> only compute K and V rows (5x smaller GEMM).
            kv = F.linear(normed, attn.qkv_proj.weight[attn.q_size :])
            pi05_prefix_kv_only_rope_store(
                kv, cos_half, sin_half, k_layer, v_layer, head_dim
            )
            break

        qkv = F.linear(normed, attn.qkv_proj.weight)
        q_bshd = pi05_prefix_qkv_rope_store(
            qkv, cos_half, sin_half, k_layer, v_layer, num_heads, head_dim
        )
        # H_kv == 1: transpose(1, 2) is a zero-copy contiguous [B, L, 1, D] view.
        k_bshd = k_layer.transpose(1, 2)
        v_bshd = v_layer.transpose(1, 2)
        attn_out = attn.attn(
            q_bshd,
            k_bshd,
            v_bshd,
            attn_mask=prepared_mask,
            native_masked_gqa=native_masked_gqa,
        )
        attn_out = F.linear(
            attn_out.reshape(bsz, seq_len, -1), attn.o_proj.weight, attn.o_proj.bias
        )

        residual, normed_mlp = pi05_residual_rmsnorm(
            residual,
            attn_out,
            layer.post_attention_layernorm.weight,
            layer.post_attention_layernorm.eps,
        )
        gate_up = F.linear(normed_mlp, layer.mlp.gate_up_proj.weight)
        mlp_out = F.linear(layer.mlp.act_fn(gate_up), layer.mlp.down_proj.weight)

        next_ln = layers[layer_idx + 1].input_layernorm
        residual, normed = pi05_residual_rmsnorm(
            residual,
            mlp_out,
            next_ln.weight,
            next_ln.eps,
        )

    cache = VLADensePrefixCache(
        tuple((packed_kv[i, 0], packed_kv[i, 1], None) for i in range(num_layers))
    )
    return cache, packed_kv


# ---------------------------------------------------------------------------
# Precomputed Multi-Step AdaRMS Modulation Table + Fast Action Expert
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _AdaRMSScheduleCache:
    num_steps: int
    device: torch.device
    dtype: torch.dtype
    weight_token: tuple[int, ...]
    scale1: torch.Tensor  # [num_steps, 2*L + 1, hidden] float32
    shift: torch.Tensor  # [num_steps, 2*L + 1, hidden] float32
    gates: torch.Tensor  # [num_steps, 2*L, hidden] bfloat16
    action_in_wt: (
        torch.Tensor | None
    )  # [action_dim, hidden] float32 coalesced transpose


def _action_expert_weight_token(core_model: Any) -> tuple[int, ...]:
    expert = core_model.paligemma_with_expert.gemma_expert.model
    return (
        core_model.time_mlp_in.weight.data_ptr(),
        core_model.time_mlp_out.weight.data_ptr(),
        core_model.action_in_proj.weight.data_ptr(),
        core_model.action_out_proj.weight.data_ptr(),
        expert.layers[0].input_layernorm.dense.weight.data_ptr(),
        expert.norm.dense.weight.data_ptr(),
    )


def get_or_build_adarms_schedule_cache(
    core_model: Any,
    num_steps: int,
    device: torch.device,
) -> _AdaRMSScheduleCache:
    expert = core_model.paligemma_with_expert.gemma_expert.model
    dtype = expert.layers[0].input_layernorm.dense.weight.dtype
    token = _action_expert_weight_token(core_model)
    cache_map: dict[tuple[int, str, torch.dtype], _AdaRMSScheduleCache] = getattr(
        core_model, "_sm100_adarms_cache", None
    )
    if cache_map is None:
        cache_map = {}
        core_model._sm100_adarms_cache = cache_map
    key = (num_steps, str(device), dtype)
    cached = cache_map.get(key)
    if cached is not None and cached.weight_token == token:
        return cached

    layers = expert.layers[: expert.config.num_hidden_layers]
    num_layers = len(layers)
    hidden = expert.config.hidden_size

    half_dim = core_model.action_in_proj.out_features // 2
    if (
        core_model._time_embedding_scaling.numel() != half_dim
        or core_model._time_embedding_scaling.device != device
    ):
        fraction = torch.linspace(
            0.0, 1.0, half_dim, dtype=torch.float64, device=device
        )
        period = (
            core_model.config.time_embedding_min_period
            * (
                core_model.config.time_embedding_max_period
                / core_model.config.time_embedding_min_period
            )
            ** fraction
        )
        core_model._time_embedding_scaling = 1.0 / period * 2.0 * math.pi

    timesteps = torch.linspace(
        1.0, 1.0 / num_steps, num_steps, dtype=torch.float32, device=device
    )

    from sglang.multimodal_gen.runtime.models.vlas.pi05_core import (
        create_sinusoidal_pos_embedding,
    )

    scale1 = torch.empty(
        (num_steps, 2 * num_layers + 1, hidden), dtype=torch.float32, device=device
    )
    shift = torch.empty(
        (num_steps, 2 * num_layers + 1, hidden), dtype=torch.float32, device=device
    )
    gates = torch.empty(
        (num_steps, 2 * num_layers, hidden), dtype=torch.bfloat16, device=device
    )

    norms = []
    for layer in layers:
        norms.append(layer.input_layernorm)
        norms.append(layer.post_attention_layernorm)
    norms.append(expert.norm)

    for step_idx in range(num_steps):
        t_step = timesteps[step_idx : step_idx + 1]
        time_emb = create_sinusoidal_pos_embedding(
            t_step,
            core_model.action_in_proj.out_features,
            min_period=core_model.config.time_embedding_min_period,
            max_period=core_model.config.time_embedding_max_period,
            scaling=core_model._time_embedding_scaling,
        )
        cond = time_emb.to(dtype=core_model.time_mlp_in.weight.dtype)
        cond = F.silu(core_model.time_mlp_in(cond))
        cond = F.silu(core_model.time_mlp_out(cond))
        for norm_idx, norm in enumerate(norms):
            mod = norm.dense(cond.to(dtype=norm.dense.weight.dtype)).squeeze(0)
            s_t, sh_t, g_t = mod.chunk(3, dim=-1)
            scale1[step_idx, norm_idx].copy_(1.0 + s_t.float())
            shift[step_idx, norm_idx].copy_(sh_t.float())
            if norm_idx < 2 * num_layers:
                gates[step_idx, norm_idx].copy_(g_t.to(torch.bfloat16))

    action_in_wt = None
    w_in = core_model.action_in_proj.weight
    if (
        w_in.dtype == torch.float32
        and core_model.action_in_proj.bias is not None
        and w_in.shape == (hidden, 32)
        and (hidden & (hidden - 1)) == 0
    ):
        action_in_wt = w_in.detach().t().contiguous()

    entry = _AdaRMSScheduleCache(
        num_steps=num_steps,
        device=device,
        dtype=dtype,
        weight_token=token,
        scale1=scale1,
        shift=shift,
        gates=gates,
        action_in_wt=action_in_wt,
    )
    cache_map[key] = entry
    return entry


def can_use_sm100_action_expert(
    core_model: Any,
    x_t: torch.Tensor,
    *,
    quality: str | None = None,
) -> bool:
    if not pi05_sm100_fast_path_allowed(x_t.device, quality=quality):
        return False
    pwe = getattr(core_model, "paligemma_with_expert", None)
    if pwe is None or pwe.gemma_expert is None:
        return False
    expert = pwe.gemma_expert.model
    if (
        getattr(expert, "tensor_parallel", False)
        or getattr(expert, "layerwise_cpu_offload_enabled", False)
        or len(expert.layers) == 0
    ):
        return False
    l0 = expert.layers[0]
    attn0 = l0.self_attn
    if (
        attn0.num_key_value_heads != 1
        or attn0.head_dim != 256
        or attn0.qkv_proj.weight.dtype != torch.bfloat16
        or attn0.o_proj.weight.dtype != torch.bfloat16
        or l0.mlp.gate_up_proj.weight.dtype != torch.bfloat16
        or l0.mlp.down_proj.weight.dtype != torch.bfloat16
        or l0.input_layernorm.dense is None
        or expert.norm.dense is None
        or core_model.action_in_proj.weight.dtype not in (torch.bfloat16, torch.float32)
        or core_model.action_out_proj.weight.dtype
        not in (torch.bfloat16, torch.float32)
    ):
        return False
    return True


def _run_action_step_core(
    core_model: Any,
    packed_kv: torch.Tensor,
    x_t: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    scale1_step: torch.Tensor,
    shift_step: torch.Tensor,
    gates_step: torch.Tensor,
    *,
    prefix_pad_masks: torch.Tensor | None,
    part_o: torch.Tensor,
    part_lse: torch.Tensor,
    attn_out_buf: torch.Tensor,
    action_in_wt: torch.Tensor | None = None,
    euler_dt: float | None = None,
) -> torch.Tensor | None:
    expert = core_model.paligemma_with_expert.gemma_expert.model
    layers = expert.layers[: expert.config.num_hidden_layers]
    num_layers = len(layers)
    num_heads = layers[0].self_attn.num_heads
    head_dim = layers[0].self_attn.head_dim
    hidden = expert.config.hidden_size
    eps = layers[0].input_layernorm.eps
    bsz, action_len, action_dim = x_t.shape
    rows = bsz * action_len

    if (
        action_in_wt is not None
        and x_t.dtype == torch.float32
        and x_t.is_contiguous()
        and action_dim == 32
    ):
        residual = torch.empty(
            (bsz, action_len, hidden), dtype=torch.bfloat16, device=x_t.device
        )
        normed = torch.empty(
            (bsz, action_len, hidden), dtype=torch.bfloat16, device=x_t.device
        )
        _pi05_action_in_adarms_kernel[(rows,)](
            x_t,
            action_in_wt,
            core_model.action_in_proj.bias,
            scale1_step[0],
            shift_step[0],
            residual,
            normed,
            action_dim,
            hidden,
            N=hidden,
            K=32,
            eps=eps,
            num_warps=8,
        )
    else:
        in_dtype = core_model.action_in_proj.weight.dtype
        residual = F.linear(
            x_t.to(in_dtype),
            core_model.action_in_proj.weight,
            core_model.action_in_proj.bias,
        ).to(torch.bfloat16)
        normed = pi05_adarms_norm(residual, scale1_step[0], shift_step[0], eps)

    for i, layer in enumerate(layers):
        attn = layer.self_attn
        qkv = F.linear(normed, attn.qkv_proj.weight)
        pi05_fused_rope_split_kv_mqa_attn(
            qkv,
            packed_kv[i, 0],
            packed_kv[i, 1],
            cos_half,
            sin_half,
            num_heads=num_heads,
            head_dim=head_dim,
            prefix_pad_masks=prefix_pad_masks,
            part_o=part_o,
            part_lse=part_lse,
            out=attn_out_buf,
            num_prefix_splits=_DEFAULT_NUM_PREFIX_SPLITS,
        )
        attn_proj = F.linear(attn_out_buf, attn.o_proj.weight, attn.o_proj.bias)
        residual, normed_mlp = pi05_gated_residual_adarms_norm(
            residual,
            attn_proj,
            gates_step[2 * i],
            scale1_step[2 * i + 1],
            shift_step[2 * i + 1],
            eps,
            return_residual=True,
        )

        gate_up = F.linear(normed_mlp, layer.mlp.gate_up_proj.weight)
        mlp_out = F.linear(layer.mlp.act_fn(gate_up), layer.mlp.down_proj.weight)

        residual, normed = pi05_gated_residual_adarms_norm(
            residual,
            mlp_out,
            gates_step[2 * i + 1],
            scale1_step[2 * i + 2],
            shift_step[2 * i + 2],
            eps,
            return_residual=(i + 1 < num_layers),
        )

    w_out = core_model.action_out_proj.weight
    b_out = core_model.action_out_proj.bias
    if (
        euler_dt is not None
        and w_out.dtype == torch.float32
        and b_out is not None
        and x_t.dtype == torch.float32
        and x_t.is_contiguous()
        and (hidden & (hidden - 1)) == 0
        and w_out.shape == (action_dim, hidden)
    ):
        _pi05_action_out_euler_kernel[(rows, action_dim)](
            normed,
            w_out,
            b_out,
            x_t,
            hidden,
            w_out.stride(0),
            K=hidden,
            N=action_dim,
            dt=euler_dt,
            num_warps=4,
        )
        return None

    out_dtype = w_out.dtype
    vel = F.linear(normed.to(out_dtype), w_out, b_out).to(torch.float32)
    if euler_dt is not None:
        x_t.add_(vel, alpha=euler_dt)
        return None
    return vel


def run_sm100_multistep_denoise(
    core_model: Any,
    packed_kv: torch.Tensor,
    prefix_pad_masks: torch.Tensor,
    x_t: torch.Tensor,
    *,
    num_steps: int,
    prefix_full_attention: bool,
    adarms_cache: _AdaRMSScheduleCache,
) -> torch.Tensor:
    """Run all ``num_steps`` Euler action denoising steps (CUDA-graph capturable)."""
    bsz, action_len = x_t.shape[:2]
    expert = core_model.paligemma_with_expert.gemma_expert.model
    num_heads = expert.layers[0].self_attn.num_heads
    head_dim = expert.layers[0].self_attn.head_dim

    if prefix_full_attention:
        prefix_len = packed_kv.shape[4]
        suffix_offsets = (
            torch.arange(action_len, device=x_t.device, dtype=torch.long) + prefix_len
        )
        position_ids = suffix_offsets[None, :].expand(bsz, action_len)
    else:
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1, keepdim=True)
        suffix_offsets = torch.arange(
            action_len, device=x_t.device, dtype=prefix_offsets.dtype
        )
        position_ids = prefix_offsets + suffix_offsets[None, :]
    cos_half, sin_half = _gather_cos_sin_half(
        expert.rotary_emb, position_ids, x_t.device
    )

    total_m = action_len * num_heads
    part_o = torch.empty(
        (bsz, total_m, _DEFAULT_NUM_SPLITS, head_dim),
        dtype=torch.float32,
        device=x_t.device,
    )
    part_lse = torch.empty(
        (bsz, total_m, _DEFAULT_NUM_SPLITS), dtype=torch.float32, device=x_t.device
    )
    attn_out_buf = torch.empty(
        (bsz, action_len, num_heads * head_dim),
        dtype=torch.bfloat16,
        device=x_t.device,
    )
    mask_arg = None if prefix_full_attention else prefix_pad_masks

    dt = -1.0 / num_steps
    for step in range(num_steps):
        _run_action_step_core(
            core_model,
            packed_kv,
            x_t,
            cos_half,
            sin_half,
            adarms_cache.scale1[step],
            adarms_cache.shift[step],
            adarms_cache.gates[step],
            prefix_pad_masks=mask_arg,
            part_o=part_o,
            part_lse=part_lse,
            attn_out_buf=attn_out_buf,
            action_in_wt=adarms_cache.action_in_wt,
            euler_dt=dt,
        )
    return x_t


def run_sm100_single_denoise_step(
    core_model: Any,
    past_key_values: Any,
    prefix_pad_masks: torch.Tensor,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
    *,
    prefix_full_attention: bool,
    action_position_offset: int = 0,
) -> torch.Tensor:
    """Fused single-step Action Expert fast path (e.g. RTC guidance or external denoise_step)."""
    expert = core_model.paligemma_with_expert.gemma_expert.model
    layers = expert.layers[: expert.config.num_hidden_layers]
    num_layers = len(layers)
    bsz, action_len = x_t.shape[:2]
    num_heads = layers[0].self_attn.num_heads
    head_dim = layers[0].self_attn.head_dim

    if isinstance(past_key_values, torch.Tensor):
        packed_kv = past_key_values
    else:
        kv_list = list(past_key_values)
        l_p = kv_list[0][0].shape[2]
        packed_kv = torch.empty(
            (num_layers, 2, bsz, 1, l_p, head_dim),
            dtype=torch.bfloat16,
            device=x_t.device,
        )
        for i, (k_i, v_i, _) in enumerate(kv_list):
            packed_kv[i, 0].copy_(k_i)
            packed_kv[i, 1].copy_(v_i)

    _, adarms_cond = core_model.embed_suffix(x_t, timestep)
    hidden = expert.config.hidden_size
    scale1 = torch.empty(
        (2 * num_layers + 1, hidden), dtype=torch.float32, device=x_t.device
    )
    shift = torch.empty(
        (2 * num_layers + 1, hidden), dtype=torch.float32, device=x_t.device
    )
    gates = torch.empty(
        (2 * num_layers, hidden), dtype=torch.bfloat16, device=x_t.device
    )
    cond0 = adarms_cond[:1]
    norms = []
    for layer in layers:
        norms.append(layer.input_layernorm)
        norms.append(layer.post_attention_layernorm)
    norms.append(expert.norm)
    for idx, norm in enumerate(norms):
        mod = norm.dense(cond0.to(dtype=norm.dense.weight.dtype)).squeeze(0)
        s_t, sh_t, g_t = mod.chunk(3, dim=-1)
        scale1[idx].copy_(1.0 + s_t.float())
        shift[idx].copy_(sh_t.float())
        if idx < 2 * num_layers:
            gates[idx].copy_(g_t.to(torch.bfloat16))

    prefix_offsets = torch.sum(prefix_pad_masks, dim=-1, keepdim=True)
    suffix_offsets = (
        torch.arange(action_len, device=x_t.device, dtype=prefix_offsets.dtype)
        + action_position_offset
    )
    position_ids = prefix_offsets + suffix_offsets[None, :]
    cos_half, sin_half = _gather_cos_sin_half(
        expert.rotary_emb, position_ids, x_t.device
    )

    total_m = action_len * num_heads
    part_o = torch.empty(
        (bsz, total_m, _DEFAULT_NUM_SPLITS, head_dim),
        dtype=torch.float32,
        device=x_t.device,
    )
    part_lse = torch.empty(
        (bsz, total_m, _DEFAULT_NUM_SPLITS), dtype=torch.float32, device=x_t.device
    )
    attn_out_buf = torch.empty(
        (bsz, action_len, num_heads * head_dim),
        dtype=torch.bfloat16,
        device=x_t.device,
    )
    mask_arg = None if prefix_full_attention else prefix_pad_masks
    vel = _run_action_step_core(
        core_model,
        packed_kv,
        x_t,
        cos_half,
        sin_half,
        scale1,
        shift,
        gates,
        prefix_pad_masks=mask_arg,
        part_o=part_o,
        part_lse=part_lse,
        attn_out_buf=attn_out_buf,
        euler_dt=None,
    )
    assert vel is not None
    return vel


# ---------------------------------------------------------------------------
# Monolithic Multi-Step Action CUDA Graph Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MultiStepGraphSignature:
    batch_size: int
    prefix_len: int
    action_len: int
    action_dim: int
    num_steps: int
    full_attention: bool
    num_layers: int
    kv_dtype: str
    weight_token: tuple[int, ...]


class _CapturedMultiStepGraph:
    __slots__ = (
        "graph",
        "static_packed_kv",
        "static_prefix_pad_masks",
        "static_x_t",
    )

    def __init__(
        self,
        graph: torch.cuda.CUDAGraph,
        static_packed_kv: torch.Tensor,
        static_prefix_pad_masks: torch.Tensor,
        static_x_t: torch.Tensor,
    ):
        self.graph = graph
        self.static_packed_kv = static_packed_kv
        self.static_prefix_pad_masks = static_prefix_pad_masks
        self.static_x_t = static_x_t


class Pi05MultiStepActionGraphRunner:
    """Monolithic multi-step CUDA graph runner for the Pi0.5 Action Expert.

    Copies prefix K/V and initial noise ONCE, replays all ``num_steps`` Euler
    denoising steps in a single ``cudaGraphLaunch``, and returns a detached
    copy of the final denoised actions.
    """

    def __init__(self, *, enabled: bool, max_entries: int):
        self.enabled = enabled and max_entries > 0
        self._cache = _BoundedCaptureCache(
            "pi05_multistep_action", max_entries, evict_on_miss=True
        )
        self._disabled_signatures: set[_MultiStepGraphSignature] = set()
        self._capture_stream: torch.cuda.Stream | None = None
        self._graph_pool: Any = None

    def cache_info(self) -> VLAGraphCacheInfo:
        return self._cache.info()

    def clear(self) -> None:
        self._cache.clear()

    @staticmethod
    def _copy_prefix_kv_into(
        dst_packed_kv: torch.Tensor,
        prefix_context: PrefixContext,
    ) -> None:
        src_packed = prefix_context.layout.get("_packed_kv")
        if (
            isinstance(src_packed, torch.Tensor)
            and src_packed.shape == dst_packed_kv.shape
            and src_packed.dtype == dst_packed_kv.dtype
            and src_packed.device == dst_packed_kv.device
        ):
            dst_packed_kv.copy_(src_packed)
            return
        for i, (k_i, v_i, _) in enumerate(prefix_context.past_key_values):
            dst_packed_kv[i, 0].copy_(k_i)
            dst_packed_kv[i, 1].copy_(v_i)

    def run(
        self,
        core_model: Any,
        prefix_context: PrefixContext,
        x_t: torch.Tensor,
        *,
        num_steps: int,
        full_attention: bool,
        use_cuda_graph: bool,
    ) -> torch.Tensor:
        device = x_t.device
        adarms_cache = get_or_build_adarms_schedule_cache(core_model, num_steps, device)
        expert = core_model.paligemma_with_expert.gemma_expert.model
        num_layers = expert.config.num_hidden_layers
        head_dim = expert.layers[0].self_attn.head_dim
        bsz, action_len, action_dim = x_t.shape
        prefix_len = prefix_context.prefix_len

        if not use_cuda_graph or not self.enabled or device.type != "cuda":
            src_packed = prefix_context.layout.get("_packed_kv")
            if (
                isinstance(src_packed, torch.Tensor)
                and src_packed.shape == (num_layers, 2, bsz, 1, prefix_len, head_dim)
                and src_packed.dtype == torch.bfloat16
                and src_packed.device == device
            ):
                packed_kv = src_packed
            else:
                packed_kv = torch.empty(
                    (num_layers, 2, bsz, 1, prefix_len, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                self._copy_prefix_kv_into(packed_kv, prefix_context)
            return run_sm100_multistep_denoise(
                core_model,
                packed_kv,
                prefix_context.prefix_pad_masks,
                x_t,
                num_steps=num_steps,
                prefix_full_attention=full_attention,
                adarms_cache=adarms_cache,
            )

        signature = _MultiStepGraphSignature(
            batch_size=bsz,
            prefix_len=prefix_len,
            action_len=action_len,
            action_dim=action_dim,
            num_steps=num_steps,
            full_attention=full_attention,
            num_layers=num_layers,
            kv_dtype="bfloat16",
            weight_token=adarms_cache.weight_token,
        )
        if signature in self._disabled_signatures:
            packed_kv = torch.empty(
                (num_layers, 2, bsz, 1, prefix_len, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            self._copy_prefix_kv_into(packed_kv, prefix_context)
            return run_sm100_multistep_denoise(
                core_model,
                packed_kv,
                prefix_context.prefix_pad_masks,
                x_t,
                num_steps=num_steps,
                prefix_full_attention=full_attention,
                adarms_cache=adarms_cache,
            )

        captured = self._cache.get(signature)
        if captured is None:
            try:
                self._cache.prepare_admission(signature)
                device_module = torch.get_device_module(device)
                if self._capture_stream is None:
                    self._capture_stream = device_module.Stream(device=device)
                if self._graph_pool is None:
                    self._graph_pool = get_or_create_global_graph_memory_pool(
                        device_module
                    )
                    set_graph_pool_id(self._graph_pool)

                static_packed_kv = torch.empty(
                    (num_layers, 2, bsz, 1, prefix_len, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                self._copy_prefix_kv_into(static_packed_kv, prefix_context)
                static_prefix_pad_masks = (
                    prefix_context.prefix_pad_masks.detach().clone()
                )
                static_x_t = x_t.detach().clone()

                device_module.synchronize()
                with device_module.stream(self._capture_stream):
                    run_sm100_multistep_denoise(
                        core_model,
                        static_packed_kv,
                        static_prefix_pad_masks,
                        static_x_t,
                        num_steps=num_steps,
                        prefix_full_attention=full_attention,
                        adarms_cache=adarms_cache,
                    )
                self._capture_stream.synchronize()

                static_x_t.copy_(x_t)
                graph = torch.cuda.CUDAGraph()
                with device_module.graph(
                    cuda_graph=graph,
                    pool=self._graph_pool,
                    stream=self._capture_stream,
                ):
                    run_sm100_multistep_denoise(
                        core_model,
                        static_packed_kv,
                        static_prefix_pad_masks,
                        static_x_t,
                        num_steps=num_steps,
                        prefix_full_attention=full_attention,
                        adarms_cache=adarms_cache,
                    )
                self._capture_stream.synchronize()

                captured = _CapturedMultiStepGraph(
                    graph=graph,
                    static_packed_kv=static_packed_kv,
                    static_prefix_pad_masks=static_prefix_pad_masks,
                    static_x_t=static_x_t,
                )
                self._cache.put(signature, captured)
                logger.info(
                    "Captured Pi0.5 SM100 monolithic %d-step action CUDA graph: "
                    "batch=%d prefix=%d action=%dx%d full_attn=%s (capacity=%d)",
                    num_steps,
                    bsz,
                    prefix_len,
                    action_len,
                    action_dim,
                    full_attention,
                    self._cache.max_entries,
                )
            except Exception:
                self._disabled_signatures.add(signature)
                self._cache.discard(signature)
                self._cache.mark_failure()
                logger.warning(
                    "Pi0.5 SM100 monolithic action CUDA graph disabled for %s",
                    signature,
                    exc_info=True,
                )
                packed_kv = torch.empty(
                    (num_layers, 2, bsz, 1, prefix_len, head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                )
                self._copy_prefix_kv_into(packed_kv, prefix_context)
                return run_sm100_multistep_denoise(
                    core_model,
                    packed_kv,
                    prefix_context.prefix_pad_masks,
                    x_t,
                    num_steps=num_steps,
                    prefix_full_attention=full_attention,
                    adarms_cache=adarms_cache,
                )

        self._copy_prefix_kv_into(captured.static_packed_kv, prefix_context)
        if not full_attention:
            captured.static_prefix_pad_masks.copy_(prefix_context.prefix_pad_masks)
        captured.static_x_t.copy_(x_t)
        captured.graph.replay()
        return captured.static_x_t.clone()
