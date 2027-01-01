# SPDX-License-Identifier: Apache-2.0
"""Lossless post-attention learnable sink rescaling from softmax LSE.

For a single per-head sink logit ``sinks[h]`` with zero value vector (matching
FA3/FA4/MAGI-2 learnable attention sinks), standard flash attention without the
sink produces ``out_std = sum_j exp(s_j) v_j / sum_j exp(s_j)`` and natural-log
``lse = log(sum_j exp(s_j))``. Adding the zero-value sink token rescales every
query row losslessly by:

    out_sink = out_std * sigmoid(lse - sinks[h])

Computed in fp32 and applied in-place in one pass so no ``[T, H, D]`` fp32
temporary is materialized.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    try:
        from triton.language.extra.hip import libdevice as hip_libdevice
    except ImportError:
        hip_libdevice = None

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False
    hip_libdevice = None


if _HAS_TRITON:

    @triton.jit
    def _apply_attention_sink_3d_kernel(
        out_ptr,
        lse_ptr,
        sink_ptr,
        out_stride_t,
        out_stride_h,
        out_stride_d,
        lse_stride_h,
        lse_stride_t,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        lse = tl.load(lse_ptr + h * lse_stride_h + t * lse_stride_t).to(tl.float32)
        sink = tl.load(sink_ptr + h).to(tl.float32)
        diff = tl.where(lse == float("-inf"), float("-inf"), lse - sink)
        scale = tl.sigmoid(diff)
        d = tl.arange(0, BLOCK_D)
        dmask = d < D
        ptrs = out_ptr + t * out_stride_t + h * out_stride_h + d * out_stride_d
        val = tl.load(ptrs, mask=dmask, other=0.0).to(tl.float32)
        tl.store(ptrs, (val * scale).to(out_ptr.dtype.element_ty), mask=dmask)

    @triton.jit(do_not_specialize=["valid_seqlen", "total_seqlen"])
    def _apply_attention_sink_4d_kernel(
        in_ptr,
        out_ptr,
        lse_ptr,
        sink_ptr,
        q_ptr,
        k_mean_ptr,
        valid_seqlen,
        total_seqlen,
        in_stride_b,
        in_stride_s,
        in_stride_h,
        in_stride_d,
        out_stride_b,
        out_stride_s,
        out_stride_h,
        out_stride_d,
        lse_stride_b,
        lse_stride_h,
        lse_stride_s,
        q_stride_b,
        q_stride_s,
        q_stride_h,
        q_stride_d,
        km_stride_b,
        km_stride_h,
        softmax_scale,
        D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        CUDA: tl.constexpr,
        BLOCK_D: tl.constexpr,
        SWAP_GRID: tl.constexpr = False,
        USE_HIP_LIBDEV: tl.constexpr = False,
        GQA_RATIO: tl.constexpr = 1,
        HAS_K_MEAN: tl.constexpr = False,
    ):
        if SWAP_GRID:
            h = tl.program_id(0).to(tl.int64)
            s_offs = tl.program_id(1).to(tl.int64) * BLOCK_S + tl.arange(0, BLOCK_S)
        else:
            s_offs = tl.program_id(0).to(tl.int64) * BLOCK_S + tl.arange(0, BLOCK_S)
            h = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        s_total = s_offs < total_seqlen
        s_valid = s_offs < valid_seqlen
        s_i64 = s_offs.to(tl.int64)
        d = tl.arange(0, BLOCK_D)
        dmask = d < D

        lse = tl.load(
            lse_ptr + b * lse_stride_b + h * lse_stride_h + s_i64 * lse_stride_s,
            mask=s_valid,
            other=float("-inf"),
        ).to(tl.float32)
        if HAS_K_MEAN:
            kv_h = h // GQA_RATIO
            km = tl.load(
                k_mean_ptr + b * km_stride_b + kv_h * km_stride_h + d,
                mask=dmask,
                other=0.0,
            ).to(tl.float32)
            # Zero-CPU-sync fast path: mha_v4._k_mean zeros channels below the
            # common-mode gate (~99.9% of real video layers), skipping Q HBM reads.
            if tl.max(tl.abs(km)) != 0.0:
                q_ptrs = (
                    q_ptr
                    + b * q_stride_b
                    + s_i64[:, None] * q_stride_s
                    + h * q_stride_h
                    + d[None, :] * q_stride_d
                )
                q_val = tl.load(
                    q_ptrs, mask=s_valid[:, None] & dmask[None, :], other=0.0
                ).to(tl.float32)
                km_q = km.to(q_ptr.dtype.element_ty).to(tl.float32)
                # Match AITER _restore_k_mean_in_lse: einsum in q.dtype then cast to fp32.
                dot = (
                    tl.sum(q_val * km_q[None, :], axis=1)
                    .to(q_ptr.dtype.element_ty)
                    .to(tl.float32)
                )
                lse = lse + dot * softmax_scale
        sink = tl.load(sink_ptr + h).to(tl.float32)
        diff = tl.where(lse == float("-inf"), float("-inf"), lse - sink)
        if CUDA:
            one = tl.full((BLOCK_S,), 1.0, tl.float32)
            sig = tl.div_rn(one, one + libdevice.exp(-diff))
        elif USE_HIP_LIBDEV:
            sig = tl.fdiv(1.0, 1.0 + hip_libdevice.exp(-diff), ieee_rounding=True)
        else:
            sig = tl.fdiv(1.0, 1.0 + tl.exp(-diff), ieee_rounding=True)
        scale = tl.where(s_valid, sig, 0.0)

        in_ptrs = (
            in_ptr
            + b * in_stride_b
            + s_i64[:, None] * in_stride_s
            + h * in_stride_h
            + d[None, :] * in_stride_d
        )
        out_ptrs = (
            out_ptr
            + b * out_stride_b
            + s_i64[:, None] * out_stride_s
            + h * out_stride_h
            + d[None, :] * out_stride_d
        )
        val = tl.load(in_ptrs, mask=s_valid[:, None] & dmask[None, :], other=0.0).to(
            tl.float32
        )
        res = tl.where(s_valid[:, None], val * scale[:, None], 0.0)
        tl.store(
            out_ptrs,
            res.to(out_ptr.dtype.element_ty),
            mask=s_total[:, None] & dmask[None, :],
        )

    @triton.jit(do_not_specialize=["valid_seqlen", "total_seqlen"])
    def _merge_two_lse_4d_kernel(
        oa_ptr,
        la_ptr,
        ob_ptr,
        lb_ptr,
        out_ptr,
        lse_out_ptr,
        sink_ptr,
        valid_seqlen,
        total_seqlen,
        oa_sb,
        oa_ss,
        oa_sh,
        oa_sd,
        la_sb,
        la_sh,
        la_ss,
        ob_sb,
        ob_ss,
        ob_sh,
        ob_sd,
        lb_sb,
        lb_sh,
        lb_ss,
        out_sb,
        out_ss,
        out_sh,
        out_sd,
        lo_sb,
        lo_sh,
        lo_ss,
        D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_D: tl.constexpr,
        APPLY_SINK: tl.constexpr = False,
        SWAP_GRID: tl.constexpr = False,
        CUDA: tl.constexpr = False,
        USE_HIP_LIBDEV: tl.constexpr = False,
    ):
        """Single-pass FP32 online-softmax merge of two ``[B, S, H, D]`` KV partitions.

        Avoids materializing ``[B, S, H, D]`` FP32 temporaries (critical for
        Ring Attention at 100k+ tokens).
        """
        if SWAP_GRID:
            h = tl.program_id(0).to(tl.int64)
            s_offs = tl.program_id(1).to(tl.int64) * BLOCK_S + tl.arange(0, BLOCK_S)
        else:
            s_offs = tl.program_id(0).to(tl.int64) * BLOCK_S + tl.arange(0, BLOCK_S)
            h = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)
        s_total = s_offs < total_seqlen
        s_valid = s_offs < valid_seqlen
        s_i64 = s_offs.to(tl.int64)
        d = tl.arange(0, BLOCK_D)
        dmask = d < D

        la = tl.load(
            la_ptr + b * la_sb + h * la_sh + s_i64 * la_ss,
            mask=s_valid,
            other=float("-inf"),
        ).to(tl.float32)
        lb = tl.load(
            lb_ptr + b * lb_sb + h * lb_sh + s_i64 * lb_ss,
            mask=s_valid,
            other=float("-inf"),
        ).to(tl.float32)
        m = tl.maximum(la, lb)
        is_neg_inf = m == float("-inf")
        m_safe = tl.where(is_neg_inf, 0.0, m)
        wa = tl.where(is_neg_inf, 0.0, tl.exp(la - m_safe))
        wb = tl.where(is_neg_inf, 0.0, tl.exp(lb - m_safe))
        denom = wa + wb
        lse_tot = tl.where(is_neg_inf, float("-inf"), m + tl.log(denom))

        if APPLY_SINK:
            sink = tl.load(sink_ptr + h).to(tl.float32)
            diff = tl.where(is_neg_inf, float("-inf"), lse_tot - sink)
            if CUDA:
                one = tl.full((BLOCK_S,), 1.0, tl.float32)
                sig = tl.div_rn(one, one + libdevice.exp(-diff))
            elif USE_HIP_LIBDEV:
                sig = tl.fdiv(1.0, 1.0 + hip_libdevice.exp(-diff), ieee_rounding=True)
            else:
                sig = tl.fdiv(1.0, 1.0 + tl.exp(-diff), ieee_rounding=True)
            inv_d = tl.where(s_valid & (denom > 0.0), sig / denom, 0.0)
        else:
            inv_d = tl.where(s_valid & (denom > 0.0), 1.0 / denom, 0.0)
            tl.store(
                lse_out_ptr + b * lo_sb + h * lo_sh + s_i64 * lo_ss,
                lse_tot,
                mask=s_valid,
            )

        va = tl.load(
            oa_ptr
            + b * oa_sb
            + s_i64[:, None] * oa_ss
            + h * oa_sh
            + d[None, :] * oa_sd,
            mask=s_valid[:, None] & dmask[None, :],
            other=0.0,
        ).to(tl.float32)
        vb = tl.load(
            ob_ptr
            + b * ob_sb
            + s_i64[:, None] * ob_ss
            + h * ob_sh
            + d[None, :] * ob_sd,
            mask=s_valid[:, None] & dmask[None, :],
            other=0.0,
        ).to(tl.float32)
        res = tl.where(
            s_valid[:, None],
            (wa[:, None] * va + wb[:, None] * vb) * inv_d[:, None],
            0.0,
        )
        tl.store(
            out_ptr
            + b * out_sb
            + s_i64[:, None] * out_ss
            + h * out_sh
            + d[None, :] * out_sd,
            res.to(out_ptr.dtype.element_ty),
            mask=s_total[:, None] & dmask[None, :],
        )


def _sink_fp32(sinks: torch.Tensor, device: torch.device) -> torch.Tensor:
    if (
        sinks.dtype == torch.float32
        and sinks.is_contiguous()
        and sinks.device == device
    ):
        return sinks
    return sinks.to(device=device, dtype=torch.float32).contiguous()


def _launch_sink_4d(
    src: torch.Tensor,
    dst: torch.Tensor,
    lse: torch.Tensor,
    sinks_1d: torch.Tensor,
    *,
    q: torch.Tensor | None = None,
    k_mean: torch.Tensor | None = None,
    gqa_ratio: int = 1,
    softmax_scale: float = 0.0,
) -> None:
    batch, valid, num_heads, head_dim = src.shape
    total_seqlen = dst.shape[1]
    sinks_f = _sink_fp32(sinks_1d, src.device)
    has_k_mean = k_mean is not None
    block_d = triton.next_power_of_2(head_dim)
    block_s = 16 if block_d <= 128 else 8
    swap_grid = torch.version.hip is not None
    grid = (
        (num_heads, triton.cdiv(total_seqlen, block_s), batch)
        if swap_grid
        else (triton.cdiv(total_seqlen, block_s), num_heads, batch)
    )
    _apply_attention_sink_4d_kernel[grid](
        src,
        dst,
        lse,
        sinks_f,
        q if has_k_mean else src,
        k_mean if has_k_mean else sinks_f,
        valid,
        total_seqlen,
        *src.stride(),
        *dst.stride(),
        *lse.stride(),
        *(q.stride() if has_k_mean else (0, 0, 0, 0)),
        *(k_mean.stride()[:2] if has_k_mean else (0, 0)),
        softmax_scale,
        D=head_dim,
        BLOCK_S=block_s,
        CUDA=torch.version.cuda is not None,
        BLOCK_D=block_d,
        SWAP_GRID=swap_grid,
        USE_HIP_LIBDEV=swap_grid and hip_libdevice is not None,
        GQA_RATIO=gqa_ratio,
        HAS_K_MEAN=has_k_mean,
        num_warps=4,
        enable_fp_fusion=False,
    )


def apply_attention_sink(
    out: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
) -> torch.Tensor:
    """In-place exact sink rescaling ``out *= sigmoid(lse - sinks)`` in fp32.

    Supports packed varlen ``out: [T, H, D]`` with ``lse: [H, T]`` and batched
    ``out: [B, S, H, D]`` with ``lse: [B, H, S]``. ``sinks`` is ``[H]`` (or
    ``[1, H]``) on the same device as ``out``.
    """
    if out.ndim not in (3, 4):
        raise ValueError(
            f"Expected 3D or 4D attention output, got shape {tuple(out.shape)}"
        )
    sinks_1d = sinks.reshape(-1)
    num_heads = out.shape[-2]
    if sinks_1d.numel() != num_heads:
        raise ValueError(
            f"sinks length ({sinks_1d.numel()}) must match num_heads ({num_heads})"
        )
    if out.numel() == 0:
        return out

    if out.is_cuda and _HAS_TRITON:
        if out.ndim == 3:
            sinks_f = _sink_fp32(sinks_1d, out.device)
            head_dim = out.shape[-1]
            block_d = triton.next_power_of_2(head_dim)
            tokens = out.shape[0]
            if lse.shape != (num_heads, tokens):
                raise ValueError(
                    f"Expected varlen lse shape {(num_heads, tokens)}, got {tuple(lse.shape)}"
                )
            _apply_attention_sink_3d_kernel[(tokens, num_heads)](
                out,
                lse,
                sinks_f,
                out.stride(0),
                out.stride(1),
                out.stride(2),
                lse.stride(0),
                lse.stride(1),
                D=head_dim,
                BLOCK_D=block_d,
            )
            return out
        batch, seqlen = out.shape[0], out.shape[1]
        if lse.shape != (batch, num_heads, seqlen):
            raise ValueError(
                f"Expected batched lse shape {(batch, num_heads, seqlen)}, got {tuple(lse.shape)}"
            )
        _launch_sink_4d(out, out, lse, sinks_1d)
        return out

    lse_f = lse.to(device=out.device, dtype=torch.float32)
    if out.ndim == 3 and lse_f.shape != (num_heads, out.shape[0]):
        raise ValueError(
            f"Expected varlen lse shape {(num_heads, out.shape[0])}, got {tuple(lse_f.shape)}"
        )
    if out.ndim == 4 and lse_f.shape != (out.shape[0], num_heads, out.shape[1]):
        raise ValueError(
            f"Expected batched lse shape {(out.shape[0], num_heads, out.shape[1])}, got {tuple(lse_f.shape)}"
        )
    sink_f = sinks_1d.to(device=out.device, dtype=torch.float32).reshape(
        *([1] * (lse_f.ndim - 2)), num_heads, 1
    )
    diff = torch.where(lse_f == float("-inf"), float("-inf"), lse_f - sink_f)
    scale = torch.sigmoid(diff).transpose(-1, -2).unsqueeze(-1)
    out.copy_((out.float() * scale).to(out.dtype))
    return out


def apply_attention_sink_and_pad(
    out: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    total_seqlen: int,
    *,
    q: torch.Tensor | None = None,
    k_mean: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Out-of-place sink rescaling + zero-padding ``[B, valid, H, D] -> [B, total_seqlen, H, D]``.

    Fuses ``apply_attention_sink`` and trailing ``F.pad`` into a single pass (and avoids
    in-place mutation on strided/expanded outputs). When ``q`` and ``k_mean`` (from
    ``aiter.ops.mha_v4._k_mean``, shape ``[B, H_kv, D]``) are provided, fuses the
    LSE shift restoration ``lse += (q @ k_mean) * softmax_scale`` into the same pass
    and skips reading ``q`` on the GPU whenever ``k_mean`` is all-zero (zero CPU sync).
    """
    if out.ndim != 4:
        raise ValueError(
            f"Expected 4D batched attention output, got {tuple(out.shape)}"
        )
    batch, valid, num_heads, head_dim = out.shape
    if total_seqlen < valid:
        raise ValueError(f"total_seqlen ({total_seqlen}) < valid ({valid})")
    sinks_1d = sinks.reshape(-1)
    if sinks_1d.numel() != num_heads:
        raise ValueError(
            f"sinks length ({sinks_1d.numel()}) must match num_heads ({num_heads})"
        )
    if lse.shape != (batch, num_heads, valid):
        raise ValueError(
            f"Expected batched lse shape {(batch, num_heads, valid)}, got {tuple(lse.shape)}"
        )
    if k_mean is not None and q is None:
        raise ValueError("q must be provided when k_mean is specified")
    has_k_mean = k_mean is not None
    gqa_ratio = 1
    km_c = None
    eff_scale = 0.0
    if has_k_mean:
        if q.shape != out.shape:
            raise ValueError(
                f"q shape {tuple(q.shape)} must match out shape {tuple(out.shape)}"
            )
        if q.device != out.device or k_mean.device != out.device:
            raise ValueError(
                f"q ({q.device}) and k_mean ({k_mean.device}) must be on out device ({out.device})"
            )
        if (
            k_mean.ndim != 3
            or k_mean.shape[0] != batch
            or k_mean.shape[1] <= 0
            or k_mean.shape[2] != head_dim
            or num_heads % k_mean.shape[1] != 0
        ):
            raise ValueError(
                f"Invalid k_mean shape {tuple(k_mean.shape)} for out {tuple(out.shape)}"
            )
        gqa_ratio = num_heads // k_mean.shape[1]
        km_c = k_mean if k_mean.is_contiguous() else k_mean.contiguous()
        eff_scale = float(
            softmax_scale if softmax_scale is not None else head_dim**-0.5
        )
    if out.is_cuda and _HAS_TRITON and total_seqlen > 0:
        # In-place when already full length and contiguous; single out-of-place pass when padding.
        if total_seqlen == valid and out.is_contiguous():
            dst = out
        else:
            dst = torch.empty(
                (batch, total_seqlen, num_heads, head_dim),
                dtype=out.dtype,
                device=out.device,
            )
        _launch_sink_4d(
            out,
            dst,
            lse,
            sinks_1d,
            q=q if has_k_mean else None,
            k_mean=km_c,
            gqa_ratio=gqa_ratio,
            softmax_scale=eff_scale,
        )
        return dst

    lse_f = lse.to(device=out.device, dtype=torch.float32)
    if has_k_mean:
        km_rep = km_c.repeat_interleave(gqa_ratio, dim=1) if gqa_ratio > 1 else km_c
        lse_f = (
            lse_f
            + torch.einsum("bshd,bhd->bhs", q, km_rep.to(q.dtype)).float() * eff_scale
        )
    sink_f = sinks_1d.to(device=out.device, dtype=torch.float32).reshape(
        1, num_heads, 1
    )
    diff = torch.where(lse_f == float("-inf"), float("-inf"), lse_f - sink_f)
    scale = torch.sigmoid(diff).transpose(1, 2).unsqueeze(-1)
    scaled = (out.float() * scale).to(out.dtype)
    if total_seqlen == valid:
        return scaled
    return torch.nn.functional.pad(scaled, (0, 0, 0, 0, 0, total_seqlen - valid))


def merge_two_lse(
    o_a: torch.Tensor,
    lse_a: torch.Tensor,
    o_b: torch.Tensor,
    lse_b: torch.Tensor,
    *,
    sinks: torch.Tensor | None = None,
    total_seqlen: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 online-softmax merge of two ``[B, valid, H, D]`` KV partitions.

    When ``sinks`` is provided, fuses ``sigmoid(lse_tot - sinks)`` and optional
    zero-padding up to ``total_seqlen`` in one pass and returns ``out``.
    When ``sinks is None``, returns ``(out, lse_tot)`` for further accumulation
    (e.g. Ring Attention).
    """
    if o_a.ndim != 4 or o_b.shape != o_a.shape:
        raise ValueError(
            f"Expected matching 4D attention outputs, got {tuple(o_a.shape)} and {tuple(o_b.shape)}"
        )
    batch, valid, num_heads, head_dim = o_a.shape
    if lse_a.shape != (batch, num_heads, valid) or lse_b.shape != (
        batch,
        num_heads,
        valid,
    ):
        raise ValueError(
            f"Expected batched lse shape {(batch, num_heads, valid)}, "
            f"got {tuple(lse_a.shape)} and {tuple(lse_b.shape)}"
        )
    dst_len = valid if total_seqlen is None else int(total_seqlen)
    if dst_len < valid:
        raise ValueError(f"total_seqlen ({dst_len}) < valid ({valid})")
    if sinks is None and dst_len != valid:
        raise ValueError("total_seqlen padding is only supported when sinks is set")
    dst_dtype = o_a.dtype if out_dtype is None else out_dtype
    sinks_1d: torch.Tensor | None = None
    if sinks is not None:
        sinks_1d = sinks.reshape(-1)
        if sinks_1d.numel() != num_heads:
            raise ValueError(
                f"sinks length ({sinks_1d.numel()}) must match num_heads ({num_heads})"
            )

    if valid == 0:
        out_empty = torch.zeros(
            (batch, dst_len, num_heads, head_dim), dtype=dst_dtype, device=o_a.device
        )
        if sinks is not None:
            return out_empty
        return out_empty, torch.empty(
            (batch, num_heads, 0), dtype=torch.float32, device=o_a.device
        )

    if o_a.is_cuda and o_b.is_cuda and _HAS_TRITON:
        dst = torch.empty(
            (batch, dst_len, num_heads, head_dim), dtype=dst_dtype, device=o_a.device
        )
        apply_sink = sinks_1d is not None
        lse_out = (
            lse_a
            if apply_sink
            else torch.empty(
                (batch, num_heads, valid), dtype=torch.float32, device=o_a.device
            )
        )
        sinks_f = _sink_fp32(sinks_1d, o_a.device) if sinks_1d is not None else lse_a
        block_d = triton.next_power_of_2(head_dim)
        block_s = 16 if block_d <= 128 else 8
        swap_grid = torch.version.hip is not None
        grid = (
            (num_heads, triton.cdiv(dst_len, block_s), batch)
            if swap_grid
            else (triton.cdiv(dst_len, block_s), num_heads, batch)
        )
        _merge_two_lse_4d_kernel[grid](
            o_a,
            lse_a,
            o_b,
            lse_b,
            dst,
            lse_out,
            sinks_f,
            valid,
            dst_len,
            o_a.stride(0),
            o_a.stride(1),
            o_a.stride(2),
            o_a.stride(3),
            lse_a.stride(0),
            lse_a.stride(1),
            lse_a.stride(2),
            o_b.stride(0),
            o_b.stride(1),
            o_b.stride(2),
            o_b.stride(3),
            lse_b.stride(0),
            lse_b.stride(1),
            lse_b.stride(2),
            dst.stride(0),
            dst.stride(1),
            dst.stride(2),
            dst.stride(3),
            lse_out.stride(0),
            lse_out.stride(1),
            lse_out.stride(2),
            D=head_dim,
            BLOCK_S=block_s,
            BLOCK_D=block_d,
            APPLY_SINK=apply_sink,
            SWAP_GRID=swap_grid,
            CUDA=torch.version.hip is None,
            USE_HIP_LIBDEV=torch.version.hip is not None and hip_libdevice is not None,
        )
        return dst if apply_sink else (dst, lse_out)

    la = lse_a.to(device=o_a.device, dtype=torch.float32)
    lb = lse_b.to(device=o_a.device, dtype=torch.float32)
    m = torch.maximum(la, lb)
    m_safe = torch.where(torch.isneginf(m), torch.zeros_like(m), m)
    wa = torch.where(torch.isneginf(m), torch.zeros_like(m), torch.exp(la - m_safe))
    wb = torch.where(torch.isneginf(m), torch.zeros_like(m), torch.exp(lb - m_safe))
    denom = wa + wb
    lse_tot = torch.where(torch.isneginf(m), m, m + torch.log(denom))
    if sinks_1d is not None:
        sink_f = sinks_1d.to(device=o_a.device, dtype=torch.float32).reshape(
            1, num_heads, 1
        )
        s_tot = torch.sigmoid(
            torch.where(torch.isneginf(lse_tot), lse_tot, lse_tot - sink_f)
        )
        inv_d = torch.where(denom > 0, s_tot / denom, torch.zeros_like(denom))
    else:
        inv_d = torch.where(denom > 0, 1.0 / denom, torch.zeros_like(denom))
    merged = (
        (
            wa.transpose(1, 2).unsqueeze(-1) * o_a.float()
            + wb.transpose(1, 2).unsqueeze(-1) * o_b.float()
        )
        * inv_d.transpose(1, 2).unsqueeze(-1)
    ).to(dst_dtype)
    if sinks_1d is not None:
        if dst_len == valid:
            return merged
        return torch.nn.functional.pad(merged, (0, 0, 0, 0, 0, dst_len - valid))
    return merged, lse_tot


def build_mha_v4_sol_range_force_mask(
    seqlen: int,
    force_dense_ranges: Iterable[tuple[int, int]],
    *,
    tile_m: int,
    tile_n: int,
    device: torch.device | str,
) -> torch.Tensor | None:
    """Build a zero-sync 2D Sol-Attn ``force_block_mask`` protecting token ranges.

    Every query tile and every KV block overlapping any non-empty ``[lo, hi)``
    range (clamped to ``[0, seqlen)``) is forced dense (``True``), ensuring
    identity-critical anchors such as ``first_frame`` and ``ref_images`` are
    never pruned by sparse block routing. Returns ``None`` when no non-empty
    ranges remain after clamping. Pure PyTorch (no AITER import, zero host sync).
    """
    if seqlen <= 0:
        raise ValueError(f"seqlen must be positive, got {seqlen}")
    if tile_m <= 0 or tile_n <= 0:
        raise ValueError(
            f"tile_m ({tile_m}) and tile_n ({tile_n}) must be positive integers"
        )
    clamped: list[tuple[int, int]] = []
    for item in force_dense_ranges:
        lo = max(0, min(int(item[0]), seqlen))
        hi = max(0, min(int(item[1]), seqlen))
        if hi > lo:
            clamped.append((lo, hi))
    if not clamped:
        return None
    nq = (seqlen + tile_m - 1) // tile_m
    nk = (seqlen + tile_n - 1) // tile_n
    q_force = torch.zeros(nq, dtype=torch.bool, device=device)
    k_force = torch.zeros(nk, dtype=torch.bool, device=device)
    for lo, hi in clamped:
        q_force[lo // tile_m : (hi - 1) // tile_m + 1] = True
        k_force[lo // tile_n : (hi - 1) // tile_n + 1] = True
    return (q_force[:, None] | k_force[None, :]).view(1, 1, nq, nk)


def build_mha_v4_sol_modality_force_mask(
    modality_valid: torch.Tensor,
    *,
    tile_m: int,
    tile_n: int,
    video_id: int = 0,
    force_dense_ranges: Iterable[tuple[int, int]] | None = None,
) -> torch.Tensor:
    """Build a zero-sync 2D Sol-Attn ``force_block_mask`` protecting non-video tokens
    and optional anchor token ranges (e.g. ``first_frame`` and ``ref_images``).

    Marks every query tile and every KV block containing any non-video token
    (e.g. audio or text) or overlapping ``force_dense_ranges`` as exact
    (``True``), ensuring minority modalities and identity anchors are never
    pruned by sparse block routing while keeping remaining video-to-video
    blocks sparse. Pure PyTorch (no AITER import) so CPU/CUDA tests can run it.
    """
    if modality_valid.ndim != 1 or modality_valid.numel() == 0:
        raise ValueError(
            f"modality_valid must be a non-empty 1D tensor, got shape "
            f"{tuple(modality_valid.shape)}"
        )
    if tile_m <= 0 or tile_n <= 0:
        raise ValueError(
            f"tile_m ({tile_m}) and tile_n ({tile_n}) must be positive integers"
        )
    valid = modality_valid.shape[0]
    non_video = modality_valid != video_id
    nq = (valid + tile_m - 1) // tile_m
    nk = (valid + tile_n - 1) // tile_n
    q_pad = nq * tile_m - valid
    k_pad = nk * tile_n - valid
    q_nv = (
        (
            torch.nn.functional.pad(non_video, (0, q_pad), value=False)
            if q_pad
            else non_video
        )
        .view(nq, tile_m)
        .any(dim=1)
    )
    k_nv = (
        (
            torch.nn.functional.pad(non_video, (0, k_pad), value=False)
            if k_pad
            else non_video
        )
        .view(nk, tile_n)
        .any(dim=1)
    )
    mask = (q_nv[:, None] | k_nv[None, :]).view(1, 1, nq, nk)
    if force_dense_ranges:
        range_mask = build_mha_v4_sol_range_force_mask(
            valid,
            force_dense_ranges,
            tile_m=tile_m,
            tile_n=tile_n,
            device=modality_valid.device,
        )
        if range_mask is not None:
            mask = mask | range_mask
    return mask
