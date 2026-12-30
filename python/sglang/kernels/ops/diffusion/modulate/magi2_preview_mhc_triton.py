# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 Triton structural kernels for MAGI-2 Preview DiT.

Pure tensor/scalar APIs with zero persistent GPU caches:
- ``magi2_preview_mhc_prep``: streaming BF16 tensor-core RMSNorm + ``phi_fused``
  + 20-iter register Sinkhorn (avoids materializing ``[T, 4*H]`` FP32).
- ``magi2_preview_mhc_mix_input`` / ``magi2_preview_mhc_mix_input_and_norm``:
  4-stream mix + pre-norm in a single HBM pass.
- ``magi2_preview_mhc_mix_output_inplace`` / ``magi2_preview_mhc_mix_output_and_prep``:
  in-place 4-stream residual update fused with the next mHC projection.
- ``magi2_preview_attn_sigmoid_gate_inplace``: in-place per-head sigmoid gate.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _build_mhc_w_eff_bf16(
    norm_weight: torch.Tensor, num_modality: int, phi_fused: torch.Tensor
) -> torch.Tensor:
    """Build packed ``[M, 4*H, 32]`` BF16 ``norm_weight * phi_fused`` transiently."""
    nw_f = norm_weight.detach().float().view(num_modality, -1)
    phi_f = phi_fused.detach().float()
    M, W = nw_f.shape
    w_eff = torch.zeros((M, W, 32), dtype=torch.bfloat16, device=nw_f.device)
    w_eff[:, :, :24] = (nw_f.unsqueeze(-1) * phi_f.unsqueeze(0)).to(torch.bfloat16)
    return w_eff


@triton.jit
def _mhc_sinkhorn_gates_kernel(
    fused_ptr,
    alpha_pre_ptr,
    alpha_post_ptr,
    alpha_res_ptr,
    bias_pre_ptr,
    bias_post_ptr,
    bias_res_ptr,
    pre_gate_ptr,
    post_gate_ptr,
    res_mat_ptr,
    T,
    MATMUL_SCALE: tl.constexpr,
    SINKHORN_ITERS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Fused pre/post sigmoid gates + 20-iter 4x4 Sinkhorn-Knopp in registers."""
    pid = tl.program_id(0).to(tl.int64)
    offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < T

    a_pre = tl.load(alpha_pre_ptr).to(tl.float32) * MATMUL_SCALE
    a_post = tl.load(alpha_post_ptr).to(tl.float32) * MATMUL_SCALE
    a_res = tl.load(alpha_res_ptr).to(tl.float32) * MATMUL_SCALE

    offs_n = tl.arange(0, 4)
    b_pre = tl.load(bias_pre_ptr + offs_n).to(tl.float32)
    b_post = tl.load(bias_post_ptr + offs_n).to(tl.float32)

    base = offs_t[:, None] * 24
    h_pre = tl.load(fused_ptr + base + offs_n[None, :], mask=mask_t[:, None], other=0.0)
    h_post = tl.load(
        fused_ptr + base + 4 + offs_n[None, :], mask=mask_t[:, None], other=0.0
    )

    pre_g = tl.sigmoid(a_pre * h_pre + b_pre[None, :])
    post_g = 2.0 * tl.sigmoid(a_post * h_post + b_post[None, :])
    tl.store(
        pre_gate_ptr + offs_t[:, None] * 4 + offs_n[None, :],
        pre_g,
        mask=mask_t[:, None],
    )
    tl.store(
        post_gate_ptr + offs_t[:, None] * 4 + offs_n[None, :],
        post_g,
        mask=mask_t[:, None],
    )

    # Load 4x4 h_res as [BLOCK_T, 4, 4] via 16 scalar columns (tiny & register-resident!)
    offs_16 = tl.arange(0, 16)
    b_res = tl.load(bias_res_ptr + offs_16).to(tl.float32)
    h_res_flat = tl.load(
        fused_ptr + base + 8 + offs_16[None, :], mask=mask_t[:, None], other=0.0
    )
    h_res = a_res * h_res_flat + b_res[None, :]
    # Subtract per-row max over 16 elements before exp
    h_max = tl.max(h_res, axis=1)
    m = tl.exp(h_res - h_max[:, None])
    m = tl.reshape(m, [BLOCK_T, 4, 4])

    for _ in tl.static_range(SINKHORN_ITERS):
        # Match sinkhorn_knopp: col-sum (dim=-2) then row-sum (dim=-1)
        col_sum = tl.sum(m, axis=1)  # [BLOCK_T, 4]
        m = m / (col_sum[:, None, :] + EPS)
        row_sum = tl.sum(m, axis=2)  # [BLOCK_T, 4]
        m = m / (row_sum[:, :, None] + EPS)

    m_flat = tl.reshape(m, [BLOCK_T, 16])
    tl.store(
        res_mat_ptr + offs_t[:, None] * 16 + offs_16[None, :],
        m_flat,
        mask=mask_t[:, None],
    )


@triton.jit
def _mhc_mix_input_kernel(
    streams_ptr,
    pre_gate_ptr,
    out_ptr,
    T,
    HIDDEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    offs_c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < HIDDEN

    # Match torch.einsum("tn,tnc->tc", gate.to(streams.dtype), streams)
    g0 = (
        tl.load(pre_gate_ptr + tok * 4 + 0)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g1 = (
        tl.load(pre_gate_ptr + tok * 4 + 1)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g2 = (
        tl.load(pre_gate_ptr + tok * 4 + 2)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g3 = (
        tl.load(pre_gate_ptr + tok * 4 + 3)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )

    base = tok * 4 * HIDDEN + offs_c
    s0 = tl.load(streams_ptr + base + 0 * HIDDEN, mask=mask_c, other=0.0).to(tl.float32)
    s1 = tl.load(streams_ptr + base + 1 * HIDDEN, mask=mask_c, other=0.0).to(tl.float32)
    s2 = tl.load(streams_ptr + base + 2 * HIDDEN, mask=mask_c, other=0.0).to(tl.float32)
    s3 = tl.load(streams_ptr + base + 3 * HIDDEN, mask=mask_c, other=0.0).to(tl.float32)

    acc = g0 * s0 + g1 * s1 + g2 * s2 + g3 * s3
    tl.store(
        out_ptr + tok * HIDDEN + offs_c, acc.to(out_ptr.dtype.element_ty), mask=mask_c
    )


@triton.jit
def _mhc_mix_input_rmsnorm_kernel(
    streams_ptr,
    pre_gate_ptr,
    norm_w_ptr,
    out_ptr,
    T,
    HIDDEN: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused mix_input(streams, pre_gate) + RMSNorm(weight) in 1 pass (for any HIDDEN % 128 == 0)."""
    tok = tl.program_id(0).to(tl.int64)
    g0 = (
        tl.load(pre_gate_ptr + tok * 4 + 0)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g1 = (
        tl.load(pre_gate_ptr + tok * 4 + 1)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g2 = (
        tl.load(pre_gate_ptr + tok * 4 + 2)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )
    g3 = (
        tl.load(pre_gate_ptr + tok * 4 + 3)
        .to(streams_ptr.dtype.element_ty)
        .to(tl.float32)
    )

    # Pass 1: compute sum_sq of BF16-rounded mixed row (matches mix_input -> pre_norm)
    sum_sq = tl.zeros([], dtype=tl.float32)
    base_tok = tok * 4 * HIDDEN
    for c0 in range(0, HIDDEN, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        mask_c = offs_c < HIDDEN
        s0 = tl.load(
            streams_ptr + base_tok + 0 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s1 = tl.load(
            streams_ptr + base_tok + 1 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s2 = tl.load(
            streams_ptr + base_tok + 2 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s3 = tl.load(
            streams_ptr + base_tok + 3 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        x_bf16 = (
            (g0 * s0 + g1 * s1 + g2 * s2 + g3 * s3)
            .to(streams_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        sum_sq += tl.sum(tl.where(mask_c, x_bf16 * x_bf16, 0.0), axis=0)

    rms_inv = tl.rsqrt(sum_sq * (1.0 / HIDDEN) + EPS)

    # Pass 2 (streams hot in L2!): normalize & scale
    out_tok = tok * HIDDEN
    for c0 in range(0, HIDDEN, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        mask_c = offs_c < HIDDEN
        s0 = tl.load(
            streams_ptr + base_tok + 0 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s1 = tl.load(
            streams_ptr + base_tok + 1 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s2 = tl.load(
            streams_ptr + base_tok + 2 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        s3 = tl.load(
            streams_ptr + base_tok + 3 * HIDDEN + offs_c, mask=mask_c, other=0.0
        ).to(tl.float32)
        x_bf16 = (
            (g0 * s0 + g1 * s1 + g2 * s2 + g3 * s3)
            .to(streams_ptr.dtype.element_ty)
            .to(tl.float32)
        )
        w = tl.load(norm_w_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        tl.store(
            out_ptr + out_tok + offs_c,
            (x_bf16 * rms_inv * w).to(out_ptr.dtype.element_ty),
            mask=mask_c,
        )


@triton.jit
def _attn_sigmoid_gate_inplace_kernel(
    out_ptr,
    gate_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tok = pid // H
    head = pid % H
    offs_d = tl.arange(0, D)
    g = tl.sigmoid(tl.load(gate_ptr + tok * H + head).to(tl.float32))
    ptr = out_ptr + (tok * H + head) * D + offs_d
    val = tl.load(ptr).to(tl.float32) * g
    tl.store(ptr, val.to(out_ptr.dtype.element_ty))


@triton.jit
def _mhc_norm_project_bf16tc_kernel(
    x_ptr,
    w_eff_bf16_ptr,
    out_ptr,
    T,
    WIDTH: tl.constexpr,
    OUT_PAD: tl.constexpr,
    OUT_COLS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused BF16 Tensor Core mhc_norm + phi_fused projection."""
    pid_t = tl.program_id(0).to(tl.int64)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    mask_t = offs_t < T
    offs_o = tl.arange(0, OUT_PAD)
    sum_sq = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc = tl.zeros([BLOCK_T, OUT_PAD], dtype=tl.float32)
    for c_start in range(0, WIDTH, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        x_bf16 = tl.load(
            x_ptr + offs_t[:, None] * WIDTH + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        x_f32 = x_bf16.to(tl.float32)
        sum_sq += tl.sum(x_f32 * x_f32, axis=1)
        w_bf16 = tl.load(w_eff_bf16_ptr + offs_c[:, None] * OUT_PAD + offs_o[None, :])
        acc = tl.dot(x_bf16, w_bf16, acc)
    rms_inv = tl.rsqrt(sum_sq * (1.0 / WIDTH) + EPS)
    out = acc * rms_inv[:, None]
    tl.store(
        out_ptr + offs_t[:, None] * OUT_COLS + offs_o[None, :],
        out,
        mask=mask_t[:, None] & (offs_o[None, :] < OUT_COLS),
    )


@triton.jit
def _mhc_mix_output_inplace_kernel(
    streams_ptr,
    block_out_ptr,
    post_ptr,
    res_ptr,
    T,
    HIDDEN: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Zero-allocation in-place 4-stream mhc_mix_output."""
    tok = tl.program_id(0).to(tl.int64)
    offs_c = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(
        tl.int64
    )
    mask_c = offs_c < HIDDEN
    b = tl.load(
        block_out_ptr + tok * HIDDEN + offs_c,
        mask=mask_c,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    base = tok * 4 * HIDDEN + offs_c
    s0 = tl.load(
        streams_ptr + base + 0 * HIDDEN,
        mask=mask_c,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    s1 = tl.load(
        streams_ptr + base + 1 * HIDDEN,
        mask=mask_c,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    s2 = tl.load(
        streams_ptr + base + 2 * HIDDEN,
        mask=mask_c,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    s3 = tl.load(
        streams_ptr + base + 3 * HIDDEN,
        mask=mask_c,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)
    rbase = tok * 16
    pbase = tok * 4
    for i in tl.static_range(4):
        r0 = tl.load(res_ptr + rbase + i * 4 + 0)
        r1 = tl.load(res_ptr + rbase + i * 4 + 1)
        r2 = tl.load(res_ptr + rbase + i * 4 + 2)
        r3 = tl.load(res_ptr + rbase + i * 4 + 3)
        p = tl.load(post_ptr + pbase + i)
        o = r0 * s0 + r1 * s1 + r2 * s2 + r3 * s3 + p * b
        tl.store(
            streams_ptr + base + i * HIDDEN,
            o.to(streams_ptr.dtype.element_ty),
            mask=mask_c,
            cache_modifier=".cs",
        )


@triton.jit
def _mhc_mix_output_and_norm_project_kernel(
    streams_ptr,
    block_out_ptr,
    post_ptr,
    res_ptr,
    w_eff_bf16_ptr,
    fused_out_ptr,
    T,
    HIDDEN: tl.constexpr,
    OUT_PAD: tl.constexpr,
    OUT_COLS: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-pass in-place mhc_mix_output + next mhc_norm_project."""
    pid_t = tl.program_id(0).to(tl.int64)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T).to(tl.int64)
    mask_t = offs_t < T
    offs_o = tl.arange(0, OUT_PAD)

    pbase = offs_t * 4
    rbase = offs_t * 16
    p0 = tl.load(post_ptr + pbase + 0, mask=mask_t, other=0.0)
    p1 = tl.load(post_ptr + pbase + 1, mask=mask_t, other=0.0)
    p2 = tl.load(post_ptr + pbase + 2, mask=mask_t, other=0.0)
    p3 = tl.load(post_ptr + pbase + 3, mask=mask_t, other=0.0)
    r00 = tl.load(res_ptr + rbase + 0, mask=mask_t, other=0.0)
    r01 = tl.load(res_ptr + rbase + 1, mask=mask_t, other=0.0)
    r02 = tl.load(res_ptr + rbase + 2, mask=mask_t, other=0.0)
    r03 = tl.load(res_ptr + rbase + 3, mask=mask_t, other=0.0)
    r10 = tl.load(res_ptr + rbase + 4, mask=mask_t, other=0.0)
    r11 = tl.load(res_ptr + rbase + 5, mask=mask_t, other=0.0)
    r12 = tl.load(res_ptr + rbase + 6, mask=mask_t, other=0.0)
    r13 = tl.load(res_ptr + rbase + 7, mask=mask_t, other=0.0)
    r20 = tl.load(res_ptr + rbase + 8, mask=mask_t, other=0.0)
    r21 = tl.load(res_ptr + rbase + 9, mask=mask_t, other=0.0)
    r22 = tl.load(res_ptr + rbase + 10, mask=mask_t, other=0.0)
    r23 = tl.load(res_ptr + rbase + 11, mask=mask_t, other=0.0)
    r30 = tl.load(res_ptr + rbase + 12, mask=mask_t, other=0.0)
    r31 = tl.load(res_ptr + rbase + 13, mask=mask_t, other=0.0)
    r32 = tl.load(res_ptr + rbase + 14, mask=mask_t, other=0.0)
    r33 = tl.load(res_ptr + rbase + 15, mask=mask_t, other=0.0)

    sum_sq = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc = tl.zeros([BLOCK_T, OUT_PAD], dtype=tl.float32)
    s_tok_base = offs_t[:, None] * (4 * HIDDEN)
    b_tok_base = offs_t[:, None] * HIDDEN

    for c0 in range(0, HIDDEN, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        b = tl.load(
            block_out_ptr + b_tok_base + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s0 = tl.load(
            streams_ptr + s_tok_base + 0 * HIDDEN + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s1 = tl.load(
            streams_ptr + s_tok_base + 1 * HIDDEN + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s2 = tl.load(
            streams_ptr + s_tok_base + 2 * HIDDEN + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        s3 = tl.load(
            streams_ptr + s_tok_base + 3 * HIDDEN + offs_c[None, :],
            mask=mask_t[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        o0 = (
            r00[:, None] * s0
            + r01[:, None] * s1
            + r02[:, None] * s2
            + r03[:, None] * s3
            + p0[:, None] * b
        ).to(tl.bfloat16)
        tl.store(
            streams_ptr + s_tok_base + 0 * HIDDEN + offs_c[None, :],
            o0,
            mask=mask_t[:, None],
            cache_modifier=".cs",
        )
        o0f = o0.to(tl.float32)
        sum_sq += tl.sum(o0f * o0f, axis=1)
        acc = tl.dot(
            o0,
            tl.load(
                w_eff_bf16_ptr
                + (0 * HIDDEN + offs_c)[:, None] * OUT_PAD
                + offs_o[None, :]
            ),
            acc,
        )

        o1 = (
            r10[:, None] * s0
            + r11[:, None] * s1
            + r12[:, None] * s2
            + r13[:, None] * s3
            + p1[:, None] * b
        ).to(tl.bfloat16)
        tl.store(
            streams_ptr + s_tok_base + 1 * HIDDEN + offs_c[None, :],
            o1,
            mask=mask_t[:, None],
            cache_modifier=".cs",
        )
        o1f = o1.to(tl.float32)
        sum_sq += tl.sum(o1f * o1f, axis=1)
        acc = tl.dot(
            o1,
            tl.load(
                w_eff_bf16_ptr
                + (1 * HIDDEN + offs_c)[:, None] * OUT_PAD
                + offs_o[None, :]
            ),
            acc,
        )

        o2 = (
            r20[:, None] * s0
            + r21[:, None] * s1
            + r22[:, None] * s2
            + r23[:, None] * s3
            + p2[:, None] * b
        ).to(tl.bfloat16)
        tl.store(
            streams_ptr + s_tok_base + 2 * HIDDEN + offs_c[None, :],
            o2,
            mask=mask_t[:, None],
            cache_modifier=".cs",
        )
        o2f = o2.to(tl.float32)
        sum_sq += tl.sum(o2f * o2f, axis=1)
        acc = tl.dot(
            o2,
            tl.load(
                w_eff_bf16_ptr
                + (2 * HIDDEN + offs_c)[:, None] * OUT_PAD
                + offs_o[None, :]
            ),
            acc,
        )

        o3 = (
            r30[:, None] * s0
            + r31[:, None] * s1
            + r32[:, None] * s2
            + r33[:, None] * s3
            + p3[:, None] * b
        ).to(tl.bfloat16)
        tl.store(
            streams_ptr + s_tok_base + 3 * HIDDEN + offs_c[None, :],
            o3,
            mask=mask_t[:, None],
            cache_modifier=".cs",
        )
        o3f = o3.to(tl.float32)
        sum_sq += tl.sum(o3f * o3f, axis=1)
        acc = tl.dot(
            o3,
            tl.load(
                w_eff_bf16_ptr
                + (3 * HIDDEN + offs_c)[:, None] * OUT_PAD
                + offs_o[None, :]
            ),
            acc,
        )

    rms_inv = tl.rsqrt(sum_sq * (1.0 / (4 * HIDDEN)) + EPS)
    out = acc * rms_inv[:, None]
    tl.store(
        fused_out_ptr + offs_t[:, None] * OUT_COLS + offs_o[None, :],
        out,
        mask=mask_t[:, None] & (offs_o[None, :] < OUT_COLS),
    )


def _run_mhc_sinkhorn(
    raw_proj: torch.Tensor,
    alpha_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_pre: torch.Tensor,
    bias_post: torch.Tensor,
    bias_res: torch.Tensor,
    *,
    matmul_scale: float,
    sinkhorn_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = raw_proj.shape[0]
    pre_gate = torch.empty((T, 4), dtype=torch.float32, device=raw_proj.device)
    post_gate = torch.empty((T, 4), dtype=torch.float32, device=raw_proj.device)
    res_mat = torch.empty((T, 4, 4), dtype=torch.float32, device=raw_proj.device)
    BLOCK_T = 64
    _mhc_sinkhorn_gates_kernel[(triton.cdiv(T, BLOCK_T),)](
        raw_proj,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias_pre,
        bias_post,
        bias_res,
        pre_gate,
        post_gate,
        res_mat,
        T,
        MATMUL_SCALE=float(matmul_scale),
        SINKHORN_ITERS=int(sinkhorn_iters),
        EPS=float(eps),
        BLOCK_T=BLOCK_T,
        num_warps=4,
    )
    return pre_gate, post_gate, res_mat


def _slices(
    num_modality: int, T: int, modality_runs_list: list[tuple[int, int, int]] | None
) -> list[tuple[int, int, int]]:
    if num_modality == 1:
        return [(0, T, 0)]
    if modality_runs_list is None:
        raise ValueError("modality_runs_list is required when num_modality > 1")
    return modality_runs_list


def magi2_preview_mhc_prep(
    streams: torch.Tensor,
    norm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_pre: torch.Tensor,
    bias_post: torch.Tensor,
    bias_res: torch.Tensor,
    *,
    num_modality: int,
    norm_eps: float,
    matmul_scale: float,
    sinkhorn_iters: int,
    mhc_eps: float,
    modality_runs_list: list[tuple[int, int, int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Streaming BF16 tensor-core mhc_norm + phi_fused + 20-iter Sinkhorn."""
    T, _, hidden = streams.shape
    W = 4 * hidden
    streams_c = streams.contiguous()
    w_eff = _build_mhc_w_eff_bf16(norm_weight, num_modality, phi_fused)
    raw_proj = torch.empty((T, 24), dtype=torch.float32, device=streams.device)
    BLOCK_T = 64
    for start, count, mod_id in _slices(num_modality, T, modality_runs_list):
        _mhc_norm_project_bf16tc_kernel[(triton.cdiv(count, BLOCK_T),)](
            streams_c.narrow(0, start, count),
            w_eff[mod_id],
            raw_proj.narrow(0, start, count),
            count,
            WIDTH=W,
            OUT_PAD=32,
            OUT_COLS=24,
            EPS=float(norm_eps),
            BLOCK_T=BLOCK_T,
            BLOCK_C=128,
            num_warps=4,
            num_stages=2,
        )
    return _run_mhc_sinkhorn(
        raw_proj,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias_pre,
        bias_post,
        bias_res,
        matmul_scale=matmul_scale,
        sinkhorn_iters=sinkhorn_iters,
        eps=mhc_eps,
    )


def magi2_preview_mhc_mix_input(
    streams: torch.Tensor, pre_gate: torch.Tensor
) -> torch.Tensor:
    T, _, hidden = streams.shape
    out = torch.empty((T, hidden), dtype=streams.dtype, device=streams.device)
    BLOCK_C = 1024
    _mhc_mix_input_kernel[(T, triton.cdiv(hidden, BLOCK_C))](
        streams.contiguous(),
        pre_gate.contiguous(),
        out,
        T,
        HIDDEN=hidden,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


def magi2_preview_mhc_mix_input_and_norm(
    streams: torch.Tensor,
    pre_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    num_modality: int,
    norm_eps: float,
    modality_runs_list: list[tuple[int, int, int]] | None = None,
) -> torch.Tensor:
    T, _, hidden = streams.shape
    out = torch.empty((T, hidden), dtype=streams.dtype, device=streams.device)
    streams_c = streams.contiguous()
    pre_gate_c = pre_gate.contiguous()
    norm_w = norm_weight.view(num_modality, hidden)
    for start, count, mod_id in _slices(num_modality, T, modality_runs_list):
        _mhc_mix_input_rmsnorm_kernel[(count,)](
            streams_c.narrow(0, start, count),
            pre_gate_c.narrow(0, start, count),
            norm_w[mod_id],
            out.narrow(0, start, count),
            count,
            HIDDEN=hidden,
            EPS=float(norm_eps),
            BLOCK_C=1024,
            num_warps=8,
        )
    return out


def magi2_preview_mhc_mix_output_inplace(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    post_gate: torch.Tensor,
    res_mat: torch.Tensor,
) -> torch.Tensor:
    """In-place 4-stream residual update with zero ``[T, 4, H]`` temporary allocation."""
    T, _, hidden = streams.shape
    BLOCK_C = 1024
    _mhc_mix_output_inplace_kernel[(T, triton.cdiv(hidden, BLOCK_C))](
        streams,
        block_out.contiguous(),
        post_gate.contiguous(),
        res_mat.contiguous(),
        T,
        HIDDEN=hidden,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return streams


def magi2_preview_mhc_mix_output_and_prep(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    post_gate: torch.Tensor,
    res_mat: torch.Tensor,
    next_norm_weight: torch.Tensor,
    next_phi_fused: torch.Tensor,
    next_alpha_pre: torch.Tensor,
    next_alpha_post: torch.Tensor,
    next_alpha_res: torch.Tensor,
    next_bias_pre: torch.Tensor,
    next_bias_post: torch.Tensor,
    next_bias_res: torch.Tensor,
    *,
    num_modality: int,
    norm_eps: float,
    matmul_scale: float,
    sinkhorn_iters: int,
    mhc_eps: float,
    modality_runs_list: list[tuple[int, int, int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass in-place 4-stream residual update fused with next mHC projection."""
    T, _, hidden = streams.shape
    block_out_c = block_out.contiguous()
    post_c = post_gate.contiguous()
    res_c = res_mat.contiguous()
    w_eff = _build_mhc_w_eff_bf16(next_norm_weight, num_modality, next_phi_fused)
    raw_proj = torch.empty((T, 24), dtype=torch.float32, device=streams.device)
    BLOCK_T = 64
    for start, count, mod_id in _slices(num_modality, T, modality_runs_list):
        _mhc_mix_output_and_norm_project_kernel[(triton.cdiv(count, BLOCK_T),)](
            streams.narrow(0, start, count),
            block_out_c.narrow(0, start, count),
            post_c.narrow(0, start, count),
            res_c.narrow(0, start, count),
            w_eff[mod_id],
            raw_proj.narrow(0, start, count),
            count,
            HIDDEN=hidden,
            OUT_PAD=32,
            OUT_COLS=24,
            EPS=float(norm_eps),
            BLOCK_T=BLOCK_T,
            BLOCK_C=64,
            num_warps=4,
            num_stages=2,
        )
    next_pre, next_post, next_res = _run_mhc_sinkhorn(
        raw_proj,
        next_alpha_pre,
        next_alpha_post,
        next_alpha_res,
        next_bias_pre,
        next_bias_post,
        next_bias_res,
        matmul_scale=matmul_scale,
        sinkhorn_iters=sinkhorn_iters,
        eps=mhc_eps,
    )
    return streams, next_pre, next_post, next_res


def magi2_preview_attn_sigmoid_gate_inplace(
    out: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """In-place ``out *= sigmoid(gate).unsqueeze(-1)``."""
    T, H, D = out.shape
    if not out.is_contiguous():
        return out.mul_(torch.sigmoid(gate.to(out.dtype)).unsqueeze(-1))
    _attn_sigmoid_gate_inplace_kernel[(T * H,)](
        out, gate.contiguous(), T, H=H, D=D, num_warps=4
    )
    return out
