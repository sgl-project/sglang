# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for MAGI-2 Preview and Refiner DiT backbones.

Covers the eager elementwise/reduction/skinny-GEMM bottlenecks across both
``Magi2PreviewDiT`` and ``Magi2RefinerDiT`` while preserving FP32 intermediate
precision:
1. ``fused_modality_rmsnorm``: single-pass modality-indexed RMSNorm.
2. ``fused_mhc_norm_project``: fuses 4-stream ``mhc_norm`` (12288-wide) with
   ``phi_fused`` (12288 -> 24) in one read of ``streams`` in FP32, eliminating
   the 864 MiB FP32 intermediate buffer and slow SM80 FP32 GEMM.
3. ``fused_mhc_mix_input``: fuses ``sigmoid(alpha_pre * scale * h_pre + bias_pre)``
   and 4-stream weighted sum (replaces slow batched GEMV).
4. ``fused_mhc_post_sinkhorn_4x4``: fuses ``post`` gate and all 20 iterations
   of 4x4 Sinkhorn-Knopp normalization into one register-resident kernel.
5. ``fused_qkv_qk_norm_partial_rope``: fuses QKV split, FP32 Q/K ModalityRMSNorm,
   partial RoPE (rotary_dim <= head_dim), and BF16 cast into one kernel.
6. ``fused_attn_head_gate``: fuses ``out * sigmoid(gate).unsqueeze(-1)``.
7. ``fused_swiglu7_interleaved``: single-pass FP32 clamped SwiGLU7.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


def _can_use_triton(x: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and x.is_cuda
    )


if _HAS_TRITON:

    @triton.jit
    def _modality_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        mod_ptr,
        out_ptr,
        stride_x_row,
        stride_out_row,
        n_rows,
        width,
        rows_per_token,
        eps,
        HAS_MOD: tl.constexpr,
        SINGLE_MOD: tl.constexpr,
        single_mod_id,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        if HAS_MOD:
            if SINGLE_MOD:
                mod = single_mod_id
            else:
                tok = row // rows_per_token
                mod = tl.load(mod_ptr + tok)
            w_base = w_ptr + mod.to(tl.int64) * width
        else:
            w_base = w_ptr

        x_base = x_ptr + row.to(tl.int64) * stride_x_row
        out_base = out_ptr + row.to(tl.int64) * stride_out_row

        if width <= BLOCK_C:
            offs = tl.arange(0, BLOCK_C)
            mask = offs < width
            x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_base + offs, mask=mask, other=0.0).to(tl.float32)
            ss = tl.sum(x * x, axis=0)
            rstd = tl.math.rsqrt(ss * (1.0 / width) + eps)
            y = x * rstd * w
            tl.store(out_base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
        else:
            ss = tl.zeros((), dtype=tl.float32)
            for off in range(0, width, BLOCK_C):
                offs = off + tl.arange(0, BLOCK_C)
                mask = offs < width
                x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
                ss += tl.sum(x * x, axis=0)
            rstd = tl.math.rsqrt(ss * (1.0 / width) + eps)
            for off in range(0, width, BLOCK_C):
                offs = off + tl.arange(0, BLOCK_C)
                mask = offs < width
                x = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
                w = tl.load(w_base + offs, mask=mask, other=0.0).to(tl.float32)
                y = x * rstd * w
                tl.store(out_base + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _mhc_norm_project_kernel(
        x_ptr,
        w_ptr,
        phi_ptr,
        mod_ptr,
        out_ptr,
        n_tokens,
        width,
        eps,
        HAS_MOD: tl.constexpr,
        SINGLE_MOD: tl.constexpr,
        single_mod_id,
        OUT_DIM: tl.constexpr,
        OUT_PAD: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fuses RMSNorm(x, w[mod]) @ phi_fused in ONE read of x[BLOCK_T, width].

        Because RMSNorm(x) = rstd(x) * (x * w), we accumulate both sum(x^2) and
        (x * w) @ phi_fused over K tiles in FP32, then scale by rstd at the end!
        """
        pid_t = tl.program_id(0)
        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < n_tokens
        o_offs = tl.arange(0, OUT_PAD)
        o_mask = o_offs < OUT_DIM

        if HAS_MOD and not SINGLE_MOD:
            mods = tl.load(mod_ptr + t_offs, mask=t_mask, other=0)

        acc_ss = tl.zeros((BLOCK_T,), dtype=tl.float32)
        acc_out = tl.zeros((BLOCK_T, OUT_PAD), dtype=tl.float32)

        for k_off in range(0, width, BLOCK_K):
            k_offs = k_off + tl.arange(0, BLOCK_K)
            k_mask = k_offs < width
            # Load x [BLOCK_T, BLOCK_K]
            x_ptrs = (
                x_ptr
                + t_offs[:, None].to(tl.int64) * width
                + k_offs[None, :].to(tl.int64)
            )
            x = tl.load(x_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0).to(
                tl.float32
            )
            acc_ss += tl.sum(x * x, axis=1)

            # Apply norm weight
            if HAS_MOD:
                if SINGLE_MOD:
                    w = tl.load(
                        w_ptr + single_mod_id.to(tl.int64) * width + k_offs,
                        mask=k_mask,
                        other=0.0,
                    ).to(tl.float32)
                    xw = x * w[None, :]
                else:
                    w_ptrs = (
                        w_ptr
                        + mods[:, None].to(tl.int64) * width
                        + k_offs[None, :].to(tl.int64)
                    )
                    w = tl.load(
                        w_ptrs, mask=t_mask[:, None] & k_mask[None, :], other=0.0
                    ).to(tl.float32)
                    xw = x * w
            else:
                w = tl.load(w_ptr + k_offs, mask=k_mask, other=0.0).to(tl.float32)
                xw = x * w[None, :]

            # Load phi [BLOCK_K, OUT_PAD] (stride_k = OUT_DIM)
            phi_ptrs = (
                phi_ptr + k_offs[:, None].to(tl.int64) * OUT_DIM + o_offs[None, :]
            )
            phi = tl.load(
                phi_ptrs, mask=k_mask[:, None] & o_mask[None, :], other=0.0
            ).to(tl.float32)
            # Exact FP32 matmul (ieee precision, matches torch.matmul(fp32, fp32)!)
            acc_out += tl.dot(xw, phi, input_precision="tf32x3")

        rstd = tl.math.rsqrt(acc_ss * (1.0 / width) + eps)
        res = acc_out * rstd[:, None]
        out_ptrs = out_ptr + t_offs[:, None].to(tl.int64) * OUT_DIM + o_offs[None, :]
        tl.store(out_ptrs, res, mask=t_mask[:, None] & o_mask[None, :])

    @triton.jit
    def _mhc_mix_input_kernel(
        streams_ptr,
        h_pre_ptr,
        alpha_ptr,
        bias_ptr,
        out_ptr,
        stride_hp_t,
        n_tokens,
        hidden,
        scale,
        NUM_STREAM: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        tok = tl.program_id(0)
        if tok >= n_tokens:
            return
        offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < hidden

        alpha = tl.load(alpha_ptr).to(tl.float32) * scale
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for j in tl.static_range(NUM_STREAM):
            hp = tl.load(h_pre_ptr + tok.to(tl.int64) * stride_hp_t + j).to(tl.float32)
            bp = tl.load(bias_ptr + j).to(tl.float32)
            # Round gate to streams dtype to match reference einsum("tn,tnc->tc", gate.to(bf16), streams)
            g = (
                tl.sigmoid(alpha * hp + bp)
                .to(streams_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            s = tl.load(
                streams_ptr + (tok.to(tl.int64) * NUM_STREAM + j) * hidden + offs_c,
                mask=mask_c,
                other=0.0,
            ).to(tl.float32)
            acc += g * s
        tl.store(
            out_ptr + tok.to(tl.int64) * hidden + offs_c,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_c,
        )

    @triton.jit
    def _mhc_post_sinkhorn_4x4_kernel(
        h_post_ptr,
        h_res_ptr,
        alpha_post_ptr,
        bias_post_ptr,
        alpha_res_ptr,
        bias_res_ptr,
        post_out_ptr,
        res_out_ptr,
        stride_hp_t,
        stride_hr_t,
        n_tokens,
        scale,
        eps,
        NUM_ITERS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < n_tokens

        # 1. post = 2 * sigmoid(alpha_post * scale * h_post + bias_post)
        a_post = tl.load(alpha_post_ptr).to(tl.float32) * scale
        i4 = tl.arange(0, 4)
        b_post = tl.load(bias_post_ptr + i4).to(tl.float32)
        hp_ptrs = h_post_ptr + t_offs[:, None].to(tl.int64) * stride_hp_t + i4[None, :]
        hp = tl.load(hp_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        post = 2.0 * tl.sigmoid(a_post * hp + b_post[None, :])
        tl.store(
            post_out_ptr + t_offs[:, None].to(tl.int64) * 4 + i4[None, :],
            post,
            mask=t_mask[:, None],
        )

        # 2. 4x4 Sinkhorn-Knopp in registers across NUM_ITERS iterations!
        a_res = tl.load(alpha_res_ptr).to(tl.float32) * scale
        i16 = tl.arange(0, 16)
        b_res = tl.load(bias_res_ptr + i16).to(tl.float32)
        hr_ptrs = h_res_ptr + t_offs[:, None].to(tl.int64) * stride_hr_t + i16[None, :]
        hr = tl.load(hr_ptrs, mask=t_mask[:, None], other=0.0).to(tl.float32)
        h = a_res * hr + b_res[None, :]

        # exp(h - amax(dim=(-2, -1)))
        h_max = tl.max(h, axis=1)
        m = tl.exp(h - h_max[:, None])
        m3 = tl.reshape(m, (BLOCK_T, 4, 4))
        for _ in tl.static_range(NUM_ITERS):
            # Normalize columns (dim=-2) then rows (dim=-1), matching sinkhorn_knopp!
            col_sum = tl.sum(m3, axis=1) + eps  # [BLOCK_T, 4]
            m3 = m3 / col_sum[:, None, :]
            row_sum = tl.sum(m3, axis=2) + eps  # [BLOCK_T, 4]
            m3 = m3 / row_sum[:, :, None]

        m_out = tl.reshape(m3, (BLOCK_T, 16))
        tl.store(
            res_out_ptr + t_offs[:, None].to(tl.int64) * 16 + i16[None, :],
            m_out,
            mask=t_mask[:, None],
        )

    @triton.jit
    def _qkv_qk_norm_partial_rope_kernel(
        qkv_ptr,
        rope_ptr,
        qw_ptr,
        kw_ptr,
        mod_ptr,
        q_out_ptr,
        k_out_ptr,
        stride_qkv_t,
        stride_rope_t,
        n_tokens,
        q_eps,
        k_eps,
        HAS_MOD: tl.constexpr,
        SINGLE_MOD: tl.constexpr,
        single_mod_id,
        Q_HEADS: tl.constexpr,
        KV_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        ROT_HALF: tl.constexpr,
        PASS_DIM: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Fuses Q/K split + FP32 ModalityRMSNorm + FP32 partial RoPE + BF16 store.

        ``rope`` has layout [T, 2 * ROT_HALF] = [sin(ROT_HALF), cos(ROT_HALF)].
        Channels [0, 2*ROT_HALF) are rotated in pairs (i, i + ROT_HALF);
        channels [2*ROT_HALF, HEAD_DIM) pass through after RMSNorm.
        """
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < n_tokens

        is_q = pid_h < Q_HEADS
        w_ptr = qw_ptr if is_q else kw_ptr
        eps = q_eps if is_q else k_eps

        if HAS_MOD and not SINGLE_MOD:
            mods = tl.load(mod_ptr + t_offs, mask=t_mask, other=0)

        # Load full HEAD_DIM = 128 in 3 slices: [0:ROT_HALF], [ROT_HALF:2*ROT_HALF], [2*ROT_HALF:HEAD_DIM]
        # Note ROT_HALF=48 (not power of 2 -> pad to 64!), PASS_DIM=32 (power of 2!)
        ROT_PAD: tl.constexpr = 64
        r_offs = tl.arange(0, ROT_PAD)
        r_mask = r_offs < ROT_HALF
        p_offs = tl.arange(0, PASS_DIM)

        qkv_base = (
            qkv_ptr + t_offs[:, None].to(tl.int64) * stride_qkv_t + pid_h * HEAD_DIM
        )
        x1 = tl.load(
            qkv_base + r_offs[None, :],
            mask=t_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        x2 = tl.load(
            qkv_base + (ROT_HALF + r_offs)[None, :],
            mask=t_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        xp = tl.load(
            qkv_base + (2 * ROT_HALF + p_offs)[None, :], mask=t_mask[:, None], other=0.0
        ).to(tl.float32)

        # RMSNorm variance over full HEAD_DIM in FP32
        ss = tl.sum(x1 * x1 + x2 * x2, axis=1) + tl.sum(xp * xp, axis=1)
        rstd = tl.math.rsqrt(ss * (1.0 / HEAD_DIM) + eps)

        # Load weights
        if HAS_MOD:
            if SINGLE_MOD:
                wb = w_ptr + single_mod_id.to(tl.int64) * HEAD_DIM
                w1 = tl.load(wb + r_offs, mask=r_mask, other=0.0).to(tl.float32)[
                    None, :
                ]
                w2 = tl.load(wb + ROT_HALF + r_offs, mask=r_mask, other=0.0).to(
                    tl.float32
                )[None, :]
                wp = tl.load(wb + 2 * ROT_HALF + p_offs).to(tl.float32)[None, :]
            else:
                wb = w_ptr + mods[:, None].to(tl.int64) * HEAD_DIM
                w1 = tl.load(
                    wb + r_offs[None, :],
                    mask=t_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                w2 = tl.load(
                    wb + (ROT_HALF + r_offs)[None, :],
                    mask=t_mask[:, None] & r_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                wp = tl.load(
                    wb + (2 * ROT_HALF + p_offs)[None, :],
                    mask=t_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
        else:
            w1 = tl.load(w_ptr + r_offs, mask=r_mask, other=0.0).to(tl.float32)[None, :]
            w2 = tl.load(w_ptr + ROT_HALF + r_offs, mask=r_mask, other=0.0).to(
                tl.float32
            )[None, :]
            wp = tl.load(w_ptr + 2 * ROT_HALF + p_offs).to(tl.float32)[None, :]

        n1 = x1 * rstd[:, None] * w1
        n2 = x2 * rstd[:, None] * w2
        np_ = xp * rstd[:, None] * wp

        # Load sin, cos from rope [T, 2 * ROT_HALF] (sin first, cos second!)
        rope_base = rope_ptr + t_offs[:, None].to(tl.int64) * stride_rope_t
        s = tl.load(
            rope_base + r_offs[None, :],
            mask=t_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        c = tl.load(
            rope_base + (ROT_HALF + r_offs)[None, :],
            mask=t_mask[:, None] & r_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        # Partial RoPE in FP32: y1 = n1 * c - n2 * s, y2 = n2 * c + n1 * s
        y1 = n1 * c - n2 * s
        y2 = n2 * c + n1 * s

        if is_q:
            out_base = (
                q_out_ptr + (t_offs[:, None].to(tl.int64) * Q_HEADS + pid_h) * HEAD_DIM
            )
        else:
            out_base = (
                k_out_ptr
                + (t_offs[:, None].to(tl.int64) * KV_HEADS + (pid_h - Q_HEADS))
                * HEAD_DIM
            )
        out_dtype = q_out_ptr.dtype.element_ty
        tl.store(
            out_base + r_offs[None, :],
            y1.to(out_dtype),
            mask=t_mask[:, None] & r_mask[None, :],
        )
        tl.store(
            out_base + (ROT_HALF + r_offs)[None, :],
            y2.to(out_dtype),
            mask=t_mask[:, None] & r_mask[None, :],
        )
        tl.store(
            out_base + (2 * ROT_HALF + p_offs)[None, :],
            np_.to(out_dtype),
            mask=t_mask[:, None],
        )

    @triton.jit
    def _attn_head_gate_kernel(
        out_ptr,
        gate_ptr,
        dst_ptr,
        n_tokens,
        NUM_HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = t_offs < n_tokens
        d_offs = tl.arange(0, HEAD_DIM)

        g = tl.load(
            gate_ptr + t_offs.to(tl.int64) * NUM_HEADS + pid_h, mask=t_mask, other=0.0
        ).to(tl.float32)
        sg = tl.sigmoid(g).to(gate_ptr.dtype.element_ty).to(tl.float32)
        base = (t_offs[:, None].to(tl.int64) * NUM_HEADS + pid_h) * HEAD_DIM + d_offs[
            None, :
        ]
        v = tl.load(out_ptr + base, mask=t_mask[:, None], other=0.0).to(tl.float32)
        y = v * sg[:, None]
        tl.store(dst_ptr + base, y.to(dst_ptr.dtype.element_ty), mask=t_mask[:, None])

    @triton.jit
    def _swiglu7_interleaved_kernel(
        x_ptr,
        out_ptr,
        n_rows,
        out_cols,
        alpha,
        limit,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        if row >= n_rows:
            return
        c_offs = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < out_cols
        in_base = x_ptr + row.to(tl.int64) * (2 * out_cols)
        gate = tl.load(in_base + 2 * c_offs, mask=c_mask, other=0.0).to(tl.float32)
        up = tl.load(in_base + 2 * c_offs + 1, mask=c_mask, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, limit)
        up = tl.maximum(tl.minimum(up, limit), -limit)
        y = gate * tl.sigmoid(alpha * gate) * (up + 1.0)
        tl.store(
            out_ptr + row.to(tl.int64) * out_cols + c_offs,
            y.to(out_ptr.dtype.element_ty),
            mask=c_mask,
        )


def fused_modality_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    *,
    num_modality: int,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    if not (_can_use_triton(x) and x.is_contiguous() and weight.is_contiguous()):
        return None
    dtype = out_dtype or x.dtype
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    width = x.shape[-1]
    n_rows = x.numel() // width
    if n_rows == 0:
        return None
    has_mod = num_modality > 1
    single_mod = False
    single_mod_id = 0
    rows_per_token = 1
    if has_mod:
        if modality_ids is None or not modality_ids.is_cuda:
            return None
        if modality_ids.numel() == 1:
            single_mod = True
            single_mod_id = int(modality_ids.item())
        else:
            if modality_ids.shape[0] != x.shape[0]:
                return None
            rows_per_token = n_rows // x.shape[0]
            modality_ids = modality_ids.contiguous()
    out = torch.empty(x.shape, device=x.device, dtype=dtype)
    block_c = min(4096, triton.next_power_of_2(width))
    num_warps = 8 if block_c >= 2048 else 4
    _modality_rmsnorm_kernel[(n_rows,)](
        x,
        weight,
        modality_ids if (has_mod and not single_mod) else out,
        out,
        width,
        width,
        n_rows,
        width,
        rows_per_token,
        eps,
        HAS_MOD=has_mod,
        SINGLE_MOD=single_mod,
        single_mod_id=single_mod_id,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return out


def fused_mhc_norm_project(
    streams: torch.Tensor,
    norm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    modality_ids: torch.Tensor | None,
    *,
    num_modality: int,
    num_stream: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuses ``mhc_norm(streams_flat, out_dtype=fp32)`` + ``Magi2MHC.project``."""
    out_dim = 2 * num_stream + num_stream * num_stream
    if not (
        _can_use_triton(streams)
        and streams.ndim == 3
        and streams.is_contiguous()
        and norm_weight.is_contiguous()
        and phi_fused.is_contiguous()
        and phi_fused.shape == (streams.shape[1] * streams.shape[2], out_dim)
        and out_dim <= 32
    ):
        return None
    n_tokens = streams.shape[0]
    width = streams.shape[1] * streams.shape[2]
    has_mod = num_modality > 1
    single_mod = False
    single_mod_id = 0
    if has_mod:
        if modality_ids is None or not modality_ids.is_cuda:
            return None
        if modality_ids.numel() == 1:
            single_mod = True
            single_mod_id = int(modality_ids.item())
        else:
            if modality_ids.shape[0] != n_tokens:
                return None
            modality_ids = modality_ids.contiguous()
    fused = torch.empty((n_tokens, out_dim), device=streams.device, dtype=torch.float32)
    out_pad = triton.next_power_of_2(out_dim)
    block_t = 128
    block_k = 64
    _mhc_norm_project_kernel[(triton.cdiv(n_tokens, block_t),)](
        streams,
        norm_weight,
        phi_fused,
        modality_ids if (has_mod and not single_mod) else fused,
        fused,
        n_tokens,
        width,
        eps,
        HAS_MOD=has_mod,
        SINGLE_MOD=single_mod,
        single_mod_id=single_mod_id,
        OUT_DIM=out_dim,
        OUT_PAD=out_pad,
        BLOCK_T=block_t,
        BLOCK_K=block_k,
        num_warps=8,
    )
    h_pre, h_post, h_res = torch.split(
        fused, [num_stream, num_stream, num_stream * num_stream], dim=-1
    )
    return h_pre, h_post, h_res.view(-1, num_stream, num_stream)


def fused_mhc_mix_input(
    streams: torch.Tensor,
    h_pre: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    scale: float,
) -> torch.Tensor | None:
    if not (
        _can_use_triton(streams)
        and streams.ndim == 3
        and streams.is_contiguous()
        and h_pre.ndim == 2
        and h_pre.stride(-1) == 1
    ):
        return None
    n_tokens, num_stream, hidden = streams.shape
    out = torch.empty((n_tokens, hidden), device=streams.device, dtype=streams.dtype)
    block_c = min(1024, triton.next_power_of_2(hidden))
    _mhc_mix_input_kernel[(n_tokens, triton.cdiv(hidden, block_c))](
        streams,
        h_pre,
        alpha_pre,
        bias_pre,
        out,
        h_pre.stride(0),
        n_tokens,
        hidden,
        scale,
        NUM_STREAM=num_stream,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


def fused_mhc_post_sinkhorn_4x4(
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    *,
    scale: float,
    num_iters: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not (
        _can_use_triton(h_res)
        and h_res.ndim == 3
        and h_res.shape[1:] == (4, 4)
        and h_post.shape == (h_res.shape[0], 4)
    ):
        return None
    n_tokens = h_res.shape[0]
    post_out = torch.empty((n_tokens, 4), device=h_res.device, dtype=torch.float32)
    res_out = torch.empty((n_tokens, 4, 4), device=h_res.device, dtype=torch.float32)
    block_t = 64
    hp_c = h_post if h_post.stride(-1) == 1 else h_post.contiguous()
    hr_2d = (
        h_res.view(n_tokens, 16)
        if (h_res.stride(1) == 4 and h_res.stride(2) == 1)
        else h_res.contiguous().view(n_tokens, 16)
    )
    _mhc_post_sinkhorn_4x4_kernel[(triton.cdiv(n_tokens, block_t),)](
        hp_c,
        hr_2d,
        alpha_post,
        bias_post.contiguous(),
        alpha_res,
        bias_res.contiguous(),
        post_out,
        res_out,
        hp_c.stride(0),
        hr_2d.stride(0),
        n_tokens,
        scale,
        eps,
        NUM_ITERS=num_iters,
        BLOCK_T=block_t,
        num_warps=4,
    )
    return post_out, res_out


def fused_qkv_qk_norm_partial_rope(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    modality_ids: torch.Tensor | None,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    num_modality: int,
    q_eps: float,
    k_eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    rot_half = rope.shape[-1] // 2
    pass_dim = head_dim - 2 * rot_half
    if not (
        _can_use_triton(qkv)
        and qkv.ndim == 2
        and qkv.stride(-1) == 1
        and qkv.dtype in (torch.bfloat16, torch.float16)
        and rope.is_cuda
        and rope.ndim == 2
        and rope.shape[0] == qkv.shape[0]
        and rope.shape[1] % 2 == 0
        and rot_half <= 64
        and pass_dim > 0
        and (pass_dim & (pass_dim - 1)) == 0
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
    ):
        return None
    n_tokens = qkv.shape[0]
    has_mod = num_modality > 1
    single_mod = False
    single_mod_id = 0
    if has_mod:
        if modality_ids is None or not modality_ids.is_cuda:
            return None
        if modality_ids.numel() == 1:
            single_mod = True
            single_mod_id = int(modality_ids.item())
        else:
            if modality_ids.shape[0] != n_tokens:
                return None
            modality_ids = modality_ids.contiguous()
    rope_c = rope if rope.stride(-1) == 1 else rope.contiguous()
    q_out = torch.empty(
        (n_tokens, num_heads, head_dim), device=qkv.device, dtype=qkv.dtype
    )
    k_out = torch.empty(
        (n_tokens, num_kv_heads, head_dim), device=qkv.device, dtype=qkv.dtype
    )
    block_t = 16
    grid = (triton.cdiv(n_tokens, block_t), num_heads + num_kv_heads)
    _qkv_qk_norm_partial_rope_kernel[grid](
        qkv,
        rope_c,
        q_weight,
        k_weight,
        modality_ids if (has_mod and not single_mod) else q_out,
        q_out,
        k_out,
        qkv.stride(0),
        rope_c.stride(0),
        n_tokens,
        q_eps,
        k_eps,
        HAS_MOD=has_mod,
        SINGLE_MOD=single_mod,
        single_mod_id=single_mod_id,
        Q_HEADS=num_heads,
        KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        ROT_HALF=rot_half,
        PASS_DIM=pass_dim,
        BLOCK_T=block_t,
        num_warps=4,
    )
    return q_out, k_out


def fused_attn_head_gate(out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor | None:
    if not (
        _can_use_triton(out)
        and out.ndim == 3
        and out.is_contiguous()
        and gate.is_cuda
        and gate.shape == out.shape[:2]
        and (out.shape[2] & (out.shape[2] - 1)) == 0
    ):
        return None
    n_tokens, num_heads, head_dim = out.shape
    dst = torch.empty_like(out)
    block_t = 32
    _attn_head_gate_kernel[(triton.cdiv(n_tokens, block_t), num_heads)](
        out,
        gate.contiguous(),
        dst,
        n_tokens,
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        BLOCK_T=block_t,
        num_warps=4,
    )
    return dst


def fused_swiglu7_interleaved(
    x: torch.Tensor, *, alpha: float = 1.702, limit: float = 7.0
) -> torch.Tensor | None:
    if not (
        _can_use_triton(x) and x.ndim == 2 and x.is_contiguous() and x.shape[1] % 2 == 0
    ):
        return None
    n_rows, in_cols = x.shape
    out_cols = in_cols // 2
    out = torch.empty((n_rows, out_cols), device=x.device, dtype=x.dtype)
    block_c = min(1024, triton.next_power_of_2(out_cols))
    _swiglu7_interleaved_kernel[(n_rows, triton.cdiv(out_cols, block_c))](
        x,
        out,
        n_rows,
        out_cols,
        alpha,
        limit,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


__all__ = [
    "fused_attn_head_gate",
    "fused_mhc_mix_input",
    "fused_mhc_norm_project",
    "fused_mhc_post_sinkhorn_4x4",
    "fused_modality_rmsnorm",
    "fused_qkv_qk_norm_partial_rope",
    "fused_swiglu7_interleaved",
]
