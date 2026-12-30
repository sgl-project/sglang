# SPDX-License-Identifier: Apache-2.0
"""CUDA fast paths for the Deep Compression Autoencoder (``AutoencoderDC``).

Covers SANA / SANA1.5 ``AutoencoderDC`` decoders (``ResBlock``, ``DCUpBlock2d``,
``EfficientViTBlock`` = ``SanaMultiscaleLinearAttention`` + ``GLUMBConv``, and
``Decoder`` input/output shortcuts).

The fast paths are mathematically exact re-associations of the original
operators. Wrappers are installed once at VAE load and dispatch on a
decode-scoped :class:`VaeFastPathGate`: ``quality="lossless"`` (the default)
and ``quality="high"`` run the fast paths, while ``quality="exact"`` runs the
original diffusers module path bit-for-bit.

- channels_last: keep the entire decoder in NHWC so cuDNN convolutions skip
  NCHW<->NHWC transposes; parameter layout is swapped at decode entry to match
  the gate so ``quality="exact"`` restores the baseline NCHW layout exactly.
- fused NHWC RMSNorm (+ optional SiLU/ReLU + residual add): replaces diffusers'
  ``movedim(1, -1) -> RMSNorm -> movedim(-1, 1) + residual`` chain with a
  single coalesced Triton kernel.
- fused NHWC conv bias epilogues: cuDNN emits a separate non-vectorized
  broadcast add for biased ``channels_last`` convolutions; running the conv
  without bias and fusing the bias into the immediately following Triton
  epilogue (``bias + SiLU``, ``bias + chunk + SiLU * gate``, ``bias + shortcut
  add``, or ``bias + NHWC->NCHW``) eliminates every unvectorized elementwise
  kernel.
- folded ``DCUpBlock2d``: folds ``nearest-2x + Conv2d(k3, s1, p1)`` into
  ``ConvTranspose2d(k4, s2, p1)`` via :mod:`weight_fold` and fuses bias +
  ``pixel_shuffle(repeat_interleave(h, repeats), 2)`` shortcut add in one
  in-place Triton kernel.
- fused NHWC ``SanaMultiscaleLinearAttention``: packs ``to_q/to_k/to_v`` into a
  single projection and runs two-pass split-K Triton ReLU linear attention
  directly on NHWC per-scale tensors without NCHW transposes, ``torch.cat``, or
  ``F.pad``.
"""

from __future__ import annotations

from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.weight_fold import (
    _weight_key,
    can_fold_upsample_conv,
    folded_upsample_weight,
    register_weight_fold,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _nhwc_rmsnorm_kernel(
        x_ptr,
        res_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        N_PIXELS,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
        EPS: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_RES: tl.constexpr,
        ACT_TYPE: tl.constexpr,  # 0=none, 1=silu, 2=relu
        PIXELS_PER_CTA: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = zero64 + tl.program_id(0)
        p_offs = pid * PIXELS_PER_CTA + tl.arange(0, PIXELS_PER_CTA)
        c_offs = tl.arange(0, BLOCK_C)
        p_mask = p_offs < N_PIXELS
        c_mask = c_offs < C
        mask = p_mask[:, None] & c_mask[None, :]
        offs = p_offs[:, None] * C + c_offs[None, :]

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=1) / C
        inv_rms = tl.rsqrt(mean_sq + EPS)
        y = x * inv_rms[:, None]
        if HAS_WEIGHT:
            w = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            y = y * w[None, :]
        if HAS_BIAS:
            b = tl.load(b_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            y = y + b[None, :]
        if ACT_TYPE == 1:
            y = y * tl.sigmoid(y)
        elif ACT_TYPE == 2:
            y = tl.maximum(y, 0.0)
        if HAS_RES:
            r = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = y + r
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _nhwc_bias_silu_inplace_kernel(
        x_ptr,
        b_ptr,
        N_PIXELS,
        C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        PIXELS_PER_CTA: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid_p = zero64 + tl.program_id(0)
        pid_c = tl.program_id(1)
        p = pid_p * PIXELS_PER_CTA + tl.arange(0, PIXELS_PER_CTA)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c < C
        mask = (p[:, None] < N_PIXELS) & c_mask[None, :]
        offs = p[:, None] * C + c[None, :]

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            b = tl.load(b_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
            x = x + b[None, :]
        x = x * tl.sigmoid(x)
        tl.store(x_ptr + offs, x.to(x_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _nhwc_bias_chunk_silu_mul_kernel(
        x_ptr,
        b_ptr,
        out_ptr,
        N_PIXELS,
        HALF_C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid_p = zero64 + tl.program_id(0)
        pid_c = tl.program_id(1)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c < HALF_C
        base_in = pid_p * (2 * HALF_C)
        base_out = pid_p * HALF_C
        v = tl.load(x_ptr + base_in + c, mask=c_mask, other=0.0).to(tl.float32)
        g = tl.load(x_ptr + base_in + HALF_C + c, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            v = v + tl.load(b_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
            g = g + tl.load(b_ptr + HALF_C + c, mask=c_mask, other=0.0).to(tl.float32)
        y = v * (g * tl.sigmoid(g))
        tl.store(out_ptr + base_out + c, y.to(out_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _dc_up_bias_shortcut_inplace_kernel(
        out_ptr,
        h_ptr,
        b_ptr,
        H,
        W,
        C_OUT: tl.constexpr,
        BLOCK_C: tl.constexpr,
        C_IN: tl.constexpr,
        REPEATS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SHORTCUT: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = zero64 + tl.program_id(0)
        h64 = zero64 + H
        w64 = zero64 + W
        x = pid % w64
        tmp = pid // w64
        y = tmp % h64
        b = tmp // h64

        c = tl.arange(0, BLOCK_C)
        c_mask = c < C_OUT
        h_base = pid * C_IN
        row0 = ((b * (2 * h64) + (2 * y)) * (2 * w64) + (2 * x)) * C_OUT
        row1 = ((b * (2 * h64) + (2 * y + 1)) * (2 * w64) + (2 * x)) * C_OUT

        v00 = tl.load(out_ptr + row0 + c, mask=c_mask, other=0.0).to(tl.float32)
        v01 = tl.load(out_ptr + row0 + C_OUT + c, mask=c_mask, other=0.0).to(tl.float32)
        v10 = tl.load(out_ptr + row1 + c, mask=c_mask, other=0.0).to(tl.float32)
        v11 = tl.load(out_ptr + row1 + C_OUT + c, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            bv = tl.load(b_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
            v00 += bv
            v01 += bv
            v10 += bv
            v11 += bv
        if HAS_SHORTCUT:
            # In channel-major pixel_shuffle(2) of repeat_interleave(h, REPEATS):
            # output channel c at phase p in {0, 1, 2, 3} maps to repeated channel
            # (c * 4 + p), which comes from input channel (c * 4 + p) // REPEATS.
            v00 += tl.load(
                h_ptr + h_base + (c * 4 + 0) // REPEATS, mask=c_mask, other=0.0
            ).to(tl.float32)
            v01 += tl.load(
                h_ptr + h_base + (c * 4 + 1) // REPEATS, mask=c_mask, other=0.0
            ).to(tl.float32)
            v10 += tl.load(
                h_ptr + h_base + (c * 4 + 2) // REPEATS, mask=c_mask, other=0.0
            ).to(tl.float32)
            v11 += tl.load(
                h_ptr + h_base + (c * 4 + 3) // REPEATS, mask=c_mask, other=0.0
            ).to(tl.float32)
        dt = out_ptr.dtype.element_ty
        tl.store(out_ptr + row0 + c, v00.to(dt), mask=c_mask)
        tl.store(out_ptr + row0 + C_OUT + c, v01.to(dt), mask=c_mask)
        tl.store(out_ptr + row1 + c, v10.to(dt), mask=c_mask)
        tl.store(out_ptr + row1 + C_OUT + c, v11.to(dt), mask=c_mask)

    @triton.jit
    def _dc_in_bias_shortcut_inplace_kernel(
        out_ptr,
        z_ptr,
        b_ptr,
        C_OUT: tl.constexpr,
        BLOCK_C: tl.constexpr,
        C_IN: tl.constexpr,
        REPEATS: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SHORTCUT: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = zero64 + tl.program_id(0)
        c = tl.arange(0, BLOCK_C)
        c_mask = c < C_OUT
        v = tl.load(out_ptr + pid * C_OUT + c, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            v += tl.load(b_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_SHORTCUT:
            v += tl.load(z_ptr + pid * C_IN + c // REPEATS, mask=c_mask, other=0.0).to(
                tl.float32
            )
        tl.store(out_ptr + pid * C_OUT + c, v.to(out_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _nhwc_bias_to_nchw_kernel(
        in_ptr,
        b_ptr,
        out_ptr,
        N_PIXELS,
        HW,
        C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        pid = zero64 + tl.program_id(0)
        p64 = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        mask = p64 < N_PIXELS
        hw64 = zero64 + HW
        b_idx = p64 // hw64
        hw_idx = p64 % hw64
        for ci in tl.static_range(C):
            v = tl.load(in_ptr + p64 * C + ci, mask=mask, other=0.0).to(tl.float32)
            if HAS_BIAS:
                v += tl.load(b_ptr + ci).to(tl.float32)
            out_off = (b_idx * C + ci) * hw64 + hw_idx
            tl.store(out_ptr + out_off, v.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _linear_attn_kv_pass1_kernel(
        qkv_ptr,
        kv_part_ptr,
        ksum_part_ptr,
        N,
        STRIDE_N,
        STRIDE_H,
        H_HEADS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        N_SPLITS: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        bh = tl.program_id(0)
        split_id = tl.program_id(1)
        b = bh // H_HEADS
        h = bh % H_HEADS

        chunk = tl.cdiv(N, N_SPLITS)
        n_start = split_id * chunk
        n_end = tl.minimum(n_start + chunk, N)

        d_offs = tl.arange(0, D)
        kv_acc = tl.zeros((D, D), dtype=tl.float32)
        ksum_acc = tl.zeros((D,), dtype=tl.float32)

        stride_n64 = zero64 + STRIDE_N
        base = (zero64 + b) * N * stride_n64 + (zero64 + h) * STRIDE_H
        for n0 in range(n_start, n_end, BLOCK_N):
            n_offs = n0 + tl.arange(0, BLOCK_N)
            n_mask = n_offs < n_end
            n_offs64 = zero64 + n_offs
            k = tl.load(
                qkv_ptr + base + n_offs64[:, None] * stride_n64 + (D + d_offs[None, :]),
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            k = tl.maximum(k, 0.0)
            v = tl.load(
                qkv_ptr
                + base
                + n_offs64[:, None] * stride_n64
                + (2 * D + d_offs[None, :]),
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            kv_acc += tl.dot(tl.trans(k), v, allow_tf32=ALLOW_TF32)
            ksum_acc += tl.sum(k, axis=0)

        bh64 = zero64 + bh
        kv_off = (
            (bh64 * N_SPLITS + split_id) * (D * D)
            + d_offs[:, None] * D
            + d_offs[None, :]
        )
        tl.store(kv_part_ptr + kv_off, kv_acc)
        ks_off = (bh64 * N_SPLITS + split_id) * D + d_offs
        tl.store(ksum_part_ptr + ks_off, ksum_acc)

    @triton.jit
    def _linear_attn_out_pass2_kernel(
        qkv_ptr,
        kv_ptr,
        ksum_ptr,
        out_ptr,
        N,
        STRIDE_N,
        STRIDE_H,
        OUT_STRIDE_N,
        OUT_STRIDE_H,
        EPS: tl.constexpr,
        H_HEADS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        zero64 = tl.full((), 0, tl.int64)
        bh = tl.program_id(0)
        pid_n = tl.program_id(1)
        b = bh // H_HEADS
        h = bh % H_HEADS

        d_offs = tl.arange(0, D)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        n_offs64 = zero64 + n_offs

        bh64 = zero64 + bh
        kv = tl.load(kv_ptr + bh64 * (D * D) + d_offs[:, None] * D + d_offs[None, :])
        ksum = tl.load(ksum_ptr + bh64 * D + d_offs)

        stride_n64 = zero64 + STRIDE_N
        base = (zero64 + b) * N * stride_n64 + (zero64 + h) * STRIDE_H
        q = tl.load(
            qkv_ptr + base + n_offs64[:, None] * stride_n64 + d_offs[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        q = tl.maximum(q, 0.0)

        num = tl.dot(q, kv, allow_tf32=ALLOW_TF32)
        den = tl.sum(q * ksum[None, :], axis=1) + EPS
        out = num / den[:, None]

        out_stride_n64 = zero64 + OUT_STRIDE_N
        out_base = (zero64 + b) * N * out_stride_n64 + (zero64 + h) * OUT_STRIDE_H
        tl.store(
            out_ptr + out_base + n_offs64[:, None] * out_stride_n64 + d_offs[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=n_mask[:, None],
        )


# ---------------------------------------------------------------------------
# Kernel launch helpers
# ---------------------------------------------------------------------------


def _has_hooks(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _as_contiguous_nhwc(x_cl: torch.Tensor) -> torch.Tensor:
    nhwc = x_cl.permute(0, 2, 3, 1)
    return nhwc if nhwc.is_contiguous() else nhwc.contiguous()


def _fused_nhwc_rmsnorm(
    x_cl: torch.Tensor,
    norm: nn.Module,
    *,
    residual: torch.Tensor | None = None,
    act_type: int = 0,
    inplace: bool = False,
) -> torch.Tensor:
    b_size, c_dim, height, width = x_cl.shape
    x_nhwc = _as_contiguous_nhwc(x_cl)
    out_nhwc = (
        x_nhwc
        if (inplace and x_nhwc.data_ptr() == x_cl.data_ptr())
        else torch.empty_like(x_nhwc)
    )
    res_nhwc = _as_contiguous_nhwc(residual) if residual is not None else x_nhwc
    n_pixels = b_size * height * width
    block_c = triton.next_power_of_2(c_dim)
    ppc = (
        8 if block_c <= 128 else (4 if block_c <= 256 else (2 if block_c <= 512 else 1))
    )
    num_warps = 4 if block_c <= 256 else 8
    weight = norm.weight
    bias = norm.bias
    _nhwc_rmsnorm_kernel[(triton.cdiv(n_pixels, ppc),)](
        x_nhwc,
        res_nhwc,
        weight if weight is not None else x_nhwc,
        bias if bias is not None else x_nhwc,
        out_nhwc,
        n_pixels,
        C=c_dim,
        BLOCK_C=block_c,
        EPS=norm.eps,
        HAS_WEIGHT=weight is not None,
        HAS_BIAS=bias is not None,
        HAS_RES=residual is not None,
        ACT_TYPE=act_type,
        PIXELS_PER_CTA=ppc,
        num_warps=num_warps,
    )
    return out_nhwc.permute(0, 3, 1, 2)


def _fused_nhwc_bias_silu_inplace(
    x_cl: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    b_size, c_dim, height, width = x_cl.shape
    x_nhwc = _as_contiguous_nhwc(x_cl)
    n_pixels = b_size * height * width
    block_c = min(triton.next_power_of_2(c_dim), 512)
    ppc = 8 if block_c <= 128 else (4 if block_c <= 256 else 2)
    grid = (triton.cdiv(n_pixels, ppc), triton.cdiv(c_dim, block_c))
    _nhwc_bias_silu_inplace_kernel[grid](
        x_nhwc,
        bias if bias is not None else x_nhwc,
        n_pixels,
        C=c_dim,
        HAS_BIAS=bias is not None,
        BLOCK_C=block_c,
        PIXELS_PER_CTA=ppc,
        num_warps=4,
    )
    return x_nhwc.permute(0, 3, 1, 2)


def _fused_nhwc_bias_chunk_silu_mul(
    x_cl: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    b_size, c2, height, width = x_cl.shape
    half_c = c2 // 2
    x_nhwc = _as_contiguous_nhwc(x_cl)
    out_nhwc = torch.empty(
        (b_size, height, width, half_c), dtype=x_cl.dtype, device=x_cl.device
    )
    block_c = min(triton.next_power_of_2(half_c), 512)
    grid = (b_size * height * width, triton.cdiv(half_c, block_c))
    _nhwc_bias_chunk_silu_mul_kernel[grid](
        x_nhwc,
        bias if bias is not None else x_nhwc,
        out_nhwc,
        b_size * height * width,
        HALF_C=half_c,
        HAS_BIAS=bias is not None,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out_nhwc.permute(0, 3, 1, 2)


def _triton_nhwc_linear_attn(
    qkv_nhwc_list: list[torch.Tensor],
    out_nhwc: torch.Tensor,
    num_heads: int,
    head_dim: int,
    eps: float,
    *,
    allow_tf32: bool,
) -> None:
    b_size, height, width, _ = qkv_nhwc_list[0].shape
    num_tokens = height * width
    inner = num_heads * head_dim
    n_scales = len(qkv_nhwc_list)
    n_splits = 16 if num_tokens >= 16384 else (8 if num_tokens >= 4096 else 4)
    block_n = 128
    for si, qkv_nhwc in enumerate(qkv_nhwc_list):
        if not qkv_nhwc.is_contiguous():
            qkv_nhwc = qkv_nhwc.contiguous()
        kv_part = torch.empty(
            (b_size * num_heads, n_splits, head_dim, head_dim),
            dtype=torch.float32,
            device=qkv_nhwc.device,
        )
        ksum_part = torch.empty(
            (b_size * num_heads, n_splits, head_dim),
            dtype=torch.float32,
            device=qkv_nhwc.device,
        )
        _linear_attn_kv_pass1_kernel[(b_size * num_heads, n_splits)](
            qkv_nhwc,
            kv_part,
            ksum_part,
            num_tokens,
            3 * inner,
            3 * head_dim,
            H_HEADS=num_heads,
            D=head_dim,
            BLOCK_N=block_n,
            N_SPLITS=n_splits,
            ALLOW_TF32=allow_tf32,
            num_warps=4,
        )
        kv = kv_part.sum(dim=1)
        ksum = ksum_part.sum(dim=1)
        out_slice = out_nhwc[:, :, :, si * inner : (si + 1) * inner]
        _linear_attn_out_pass2_kernel[
            (b_size * num_heads, triton.cdiv(num_tokens, block_n))
        ](
            qkv_nhwc,
            kv,
            ksum,
            out_slice,
            num_tokens,
            3 * inner,
            3 * head_dim,
            n_scales * inner,
            head_dim,
            EPS=eps,
            H_HEADS=num_heads,
            D=head_dim,
            BLOCK_N=block_n,
            ALLOW_TF32=allow_tf32,
            num_warps=4,
        )


def _folded_qkv_weight(attn: nn.Module) -> torch.Tensor:
    key = tuple(_weight_key(proj.weight) for proj in (attn.to_q, attn.to_k, attn.to_v))
    if attn._sgl_folded is None or attn._sgl_folded_key != key:
        attn._sgl_folded = torch.cat(
            (
                attn.to_q.weight.detach(),
                attn.to_k.weight.detach(),
                attn.to_v.weight.detach(),
            ),
            dim=0,
        ).contiguous()
        attn._sgl_folded_key = key
    return attn._sgl_folded


# ---------------------------------------------------------------------------
# Module fast-path forwards
# ---------------------------------------------------------------------------


def _dc_up_fast_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if (
        not self._sgl_gate.enabled
        or hidden_states.device.type != "cuda"
        or hidden_states.ndim != 4
        or not hidden_states.is_contiguous(memory_format=torch.channels_last)
        or _has_hooks(self.conv)
    ):
        return type(self).forward(self, hidden_states)

    b_size, c_in, height, width = hidden_states.shape
    c_out = self.conv.out_channels
    wt = folded_upsample_weight(self, self.conv)
    out = F.conv_transpose2d(hidden_states, wt, None, stride=2, padding=1)
    bias = self.conv.bias
    if bias is not None or self.shortcut:
        out_nhwc = _as_contiguous_nhwc(out)
        h_nhwc = _as_contiguous_nhwc(hidden_states)
        block_c = triton.next_power_of_2(c_out)
        _dc_up_bias_shortcut_inplace_kernel[(b_size * height * width,)](
            out_nhwc,
            h_nhwc,
            bias if bias is not None else out_nhwc,
            height,
            width,
            C_OUT=c_out,
            BLOCK_C=block_c,
            C_IN=c_in,
            REPEATS=self.repeats if self.shortcut else 1,
            HAS_BIAS=bias is not None,
            HAS_SHORTCUT=self.shortcut,
            num_warps=4 if block_c <= 256 else 8,
        )
        out = out_nhwc.permute(0, 3, 1, 2)
    return out


def _resblock_fast_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if (
        not self._sgl_gate.enabled
        or hidden_states.device.type != "cuda"
        or hidden_states.ndim != 4
        or not hidden_states.is_contiguous(memory_format=torch.channels_last)
        or _has_hooks(self.conv1)
        or _has_hooks(self.conv2)
        or _has_hooks(self.norm)
        or _has_hooks(self.nonlinearity)
    ):
        return type(self).forward(self, hidden_states)

    residual = hidden_states
    x = F.conv2d(
        hidden_states,
        self.conv1.weight,
        None,
        self.conv1.stride,
        self.conv1.padding,
        self.conv1.dilation,
        self.conv1.groups,
    )
    x = _fused_nhwc_bias_silu_inplace(x, self.conv1.bias)
    x = self.conv2(x)
    return _fused_nhwc_rmsnorm(x, self.norm, residual=residual, inplace=True)


def _glumbconv_fast_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if (
        not self._sgl_gate.enabled
        or hidden_states.device.type != "cuda"
        or hidden_states.ndim != 4
        or not hidden_states.is_contiguous(memory_format=torch.channels_last)
        or _has_hooks(self.conv_inverted)
        or _has_hooks(self.conv_depth)
        or _has_hooks(self.conv_point)
        or _has_hooks(self.norm)
        or _has_hooks(self.nonlinearity)
    ):
        return type(self).forward(self, hidden_states)

    residual = hidden_states if self.residual_connection else None
    x = F.conv2d(
        hidden_states,
        self.conv_inverted.weight,
        None,
        self.conv_inverted.stride,
        self.conv_inverted.padding,
        self.conv_inverted.dilation,
        self.conv_inverted.groups,
    )
    x = _fused_nhwc_bias_silu_inplace(x, self.conv_inverted.bias)
    x = F.conv2d(
        x,
        self.conv_depth.weight,
        None,
        self.conv_depth.stride,
        self.conv_depth.padding,
        self.conv_depth.dilation,
        self.conv_depth.groups,
    )
    x = _fused_nhwc_bias_chunk_silu_mul(x, self.conv_depth.bias)
    x = self.conv_point(x)
    return _fused_nhwc_rmsnorm(x, self.norm, residual=residual, inplace=True)


def _multiscale_attn_fast_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if (
        not self._sgl_gate.enabled
        or hidden_states.device.type != "cuda"
        or hidden_states.ndim != 4
        or not hidden_states.is_contiguous(memory_format=torch.channels_last)
        or _has_hooks(self.to_q)
        or _has_hooks(self.to_k)
        or _has_hooks(self.to_v)
        or _has_hooks(self.to_out)
        or _has_hooks(self.norm_out)
    ):
        return type(self).forward(self, hidden_states)

    residual = hidden_states if self.residual_connection else None
    b_size, _c, height, width = hidden_states.shape
    num_tokens = height * width
    head_dim = self.attention_head_dim
    inner = self.to_q.out_features
    num_heads = inner // head_dim
    use_conv1x1_tf32 = (
        self._sgl_gate.high
        and hidden_states.dtype == torch.float32
        and torch.backends.cudnn.allow_tf32
    )

    w_qkv = _folded_qkv_weight(self)
    if use_conv1x1_tf32:
        w_qkv_4d = w_qkv.unsqueeze(-1).unsqueeze(-1)
        qkv_cl = F.conv2d(hidden_states, w_qkv_4d)
        qkv_nhwc = _as_contiguous_nhwc(qkv_cl)
    else:
        qkv_nhwc = F.linear(_as_contiguous_nhwc(hidden_states), w_qkv)
        qkv_cl = qkv_nhwc.permute(0, 3, 1, 2)

    scales_nhwc = [qkv_nhwc]
    for block in self.to_qkv_multiscale:
        y = block(qkv_cl)
        scales_nhwc.append(_as_contiguous_nhwc(y))

    can_triton_linear = (
        num_tokens > head_dim and head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    )
    if can_triton_linear:
        out_att_nhwc = torch.empty(
            (b_size, height, width, len(scales_nhwc) * inner),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        attn_tf32 = (
            torch.backends.cudnn.allow_tf32
            if use_conv1x1_tf32
            else torch.backends.cuda.matmul.allow_tf32
        )
        _triton_nhwc_linear_attn(
            scales_nhwc,
            out_att_nhwc,
            num_heads,
            head_dim,
            self.eps,
            allow_tf32=attn_tf32,
        )
    else:
        all_qkv = torch.cat(
            [s.permute(0, 3, 1, 2).contiguous() for s in scales_nhwc], dim=1
        )
        use_linear_attn = num_tokens > head_dim
        if use_linear_attn:
            all_qkv = all_qkv.to(dtype=torch.float32)
        all_qkv = all_qkv.reshape(b_size, -1, 3 * head_dim, num_tokens)
        query, key, value = all_qkv.chunk(3, dim=2)
        query = self.nonlinearity(query)
        key = self.nonlinearity(key)
        if use_linear_attn:
            att = self.apply_linear_attention(query, key, value).to(
                dtype=hidden_states.dtype
            )
        else:
            att = self.apply_quadratic_attention(query, key, value)
        out_att_nhwc = (
            att.reshape(b_size, -1, height, width).permute(0, 2, 3, 1).contiguous()
        )

    if use_conv1x1_tf32:
        w_out_4d = self.to_out.weight.detach().unsqueeze(-1).unsqueeze(-1)
        out_cl = F.conv2d(out_att_nhwc.permute(0, 3, 1, 2), w_out_4d, self.to_out.bias)
    else:
        out_cl = F.linear(out_att_nhwc, self.to_out.weight, self.to_out.bias).permute(
            0, 3, 1, 2
        )
    return _fused_nhwc_rmsnorm(out_cl, self.norm_out, residual=residual, inplace=True)


def _decoder_fast_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    want_cl = self._sgl_gate.enabled and hidden_states.device.type == "cuda"
    if want_cl != self._sgl_channels_last:
        # Layout swaps are pure permutations of the parameter memory (values
        # are bit-identical), so flipping back to contiguous restores the
        # baseline NCHW cuDNN kernel selection exactly.
        self.to(
            memory_format=(torch.channels_last if want_cl else torch.contiguous_format)
        )
        self._sgl_channels_last = want_cl
        logger.debug(
            "%s: decoder switched to %s layout.",
            self._sgl_label,
            "channels_last (NHWC)" if want_cl else "contiguous (NCHW)",
        )
    if not want_cl or hidden_states.ndim != 4:
        return type(self).forward(self, hidden_states)

    h = hidden_states.to(memory_format=torch.channels_last)

    # 1. conv_in (+ optional fused bias + repeat_interleave shortcut)
    if type(self.conv_in) is nn.Conv2d and not _has_hooks(self.conv_in):
        out = F.conv2d(
            h,
            self.conv_in.weight,
            None,
            self.conv_in.stride,
            self.conv_in.padding,
            self.conv_in.dilation,
            self.conv_in.groups,
        )
        bias = self.conv_in.bias
        if bias is not None or self.in_shortcut:
            b_size, c_out, height, width = out.shape
            out_nhwc = _as_contiguous_nhwc(out)
            h_nhwc = _as_contiguous_nhwc(h)
            block_c = triton.next_power_of_2(c_out)
            _dc_in_bias_shortcut_inplace_kernel[(b_size * height * width,)](
                out_nhwc,
                h_nhwc,
                bias if bias is not None else out_nhwc,
                C_OUT=c_out,
                BLOCK_C=block_c,
                C_IN=h.shape[1],
                REPEATS=self.in_shortcut_repeats if self.in_shortcut else 1,
                HAS_BIAS=bias is not None,
                HAS_SHORTCUT=self.in_shortcut,
                num_warps=4 if block_c <= 256 else 8,
            )
            h = out_nhwc.permute(0, 3, 1, 2)
        else:
            h = out
    else:
        if self.in_shortcut:
            x = h.repeat_interleave(
                self.in_shortcut_repeats,
                dim=1,
                output_size=h.shape[1] * self.in_shortcut_repeats,
            )
            h = self.conv_in(h) + x
        else:
            h = self.conv_in(h)

    # 2. up_blocks
    for up_block in reversed(self.up_blocks):
        h = up_block(h)

    # 3. norm_out + conv_act
    if not _has_hooks(self.norm_out) and not _has_hooks(self.conv_act):
        if isinstance(self.conv_act, nn.ReLU):
            act_type = 2
        elif isinstance(self.conv_act, nn.SiLU):
            act_type = 1
        elif isinstance(self.conv_act, nn.Identity):
            act_type = 0
        else:
            act_type = -1

        if act_type >= 0:
            h = _fused_nhwc_rmsnorm(h, self.norm_out, act_type=act_type, inplace=False)
        else:
            h = _fused_nhwc_rmsnorm(h, self.norm_out, act_type=0, inplace=False)
            h = self.conv_act(h)
    else:
        h = self.norm_out(h.movedim(1, -1)).movedim(-1, 1)
        h = self.conv_act(h)

    # 4. conv_out (+ fused bias + NHWC->NCHW output conversion)
    if (
        type(self.conv_out) is nn.Conv2d
        and not _has_hooks(self.conv_out)
        and self.conv_out.out_channels <= 16
    ):
        h = F.conv2d(
            h,
            self.conv_out.weight,
            None,
            self.conv_out.stride,
            self.conv_out.padding,
            self.conv_out.dilation,
            self.conv_out.groups,
        )
        b_size, c_out, height, width = h.shape
        h_nhwc = _as_contiguous_nhwc(h)
        out_nchw = torch.empty(
            (b_size, c_out, height, width), dtype=h.dtype, device=h.device
        )
        bias = self.conv_out.bias
        _nhwc_bias_to_nchw_kernel[(triton.cdiv(b_size * height * width, 256),)](
            h_nhwc,
            bias if bias is not None else h_nhwc,
            out_nchw,
            b_size * height * width,
            height * width,
            C=c_out,
            HAS_BIAS=bias is not None,
            BLOCK_P=256,
            num_warps=4,
        )
        return out_nchw

    h = self.conv_out(h)
    return h.contiguous()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _can_wrap_dc_up(module: nn.Module) -> bool:
    return (
        bool(getattr(module, "interpolate", False))
        and getattr(module, "interpolation_mode", None) == "nearest"
        and getattr(module, "factor", None) == 2
        and can_fold_upsample_conv(module.conv)
    )


def _can_wrap_resblock(module: nn.Module) -> bool:
    return (
        type(module.conv1) is nn.Conv2d
        and type(module.conv2) is nn.Conv2d
        and module.conv2.bias is None
        and module.conv1.in_channels == module.conv2.out_channels
        and getattr(module, "norm_type", None) == "rms_norm"
        and isinstance(module.nonlinearity, nn.SiLU)
    )


def _can_wrap_glumbconv(module: nn.Module) -> bool:
    return (
        type(module.conv_inverted) is nn.Conv2d
        and type(module.conv_depth) is nn.Conv2d
        and type(module.conv_point) is nn.Conv2d
        and module.conv_point.bias is None
        and module.conv_depth.out_channels % 2 == 0
        and getattr(module, "norm_type", None) == "rms_norm"
        and module.norm is not None
        and isinstance(module.nonlinearity, nn.SiLU)
    )


def _can_wrap_multiscale_attn(module: nn.Module, processor_cls: type) -> bool:
    return (
        isinstance(module.processor, processor_cls)
        and type(module.to_q) is nn.Linear
        and type(module.to_k) is nn.Linear
        and type(module.to_v) is nn.Linear
        and type(module.to_out) is nn.Linear
        and module.to_q.bias is None
        and module.to_k.bias is None
        and module.to_v.bias is None
        and module.to_q.out_features
        == module.to_k.out_features
        == module.to_v.out_features
        and module.to_q.out_features % module.attention_head_dim == 0
        and isinstance(module.nonlinearity, nn.ReLU)
        and getattr(module, "norm_type", None) == "rms_norm"
    )


def maybe_optimize_autoencoder_dc(vae: nn.Module) -> nn.Module:
    """Install the quality-gated CUDA fast paths on ``AutoencoderDC`` decoder."""
    from diffusers.models.attention_processor import (
        SanaMultiscaleAttnProcessor2_0,
        SanaMultiscaleLinearAttention,
    )
    from diffusers.models.autoencoders import autoencoder_dc as diffusers_dc

    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_dc import (
        AutoencoderDC,
    )

    if isinstance(vae, AutoencoderDC):
        if vae._inner_model is None:
            if not vae._loaded_state_dict:
                return vae
            vae._ensure_inner_model()
        inner = vae._inner_model
        if getattr(vae, "_spatial_parallel_decode_enabled", False):
            logger.info(
                "AutoencoderDC: spatial-parallel decode enabled; skipping CUDA "
                "decoder fast paths."
            )
            return vae
    elif isinstance(vae, diffusers_dc.AutoencoderDC):
        inner = vae
    else:
        return vae

    decoder = getattr(inner, "decoder", None)
    if type(decoder) is not diffusers_dc.Decoder:
        return vae

    if getattr(decoder, "_sgl_gate", None) is not None:
        return vae

    if not _HAS_TRITON:
        logger.warning(
            "AutoencoderDC: Triton unavailable; skipping CUDA decoder fast paths."
        )
        return vae

    gate = VaeFastPathGate()
    decoder._sgl_gate = gate
    decoder._sgl_label = "AutoencoderDC"
    decoder._sgl_channels_last = False
    decoder.forward = MethodType(_decoder_fast_forward, decoder)

    n_up = 0
    n_res = 0
    n_glu = 0
    n_attn = 0
    for module in decoder.modules():
        if type(module) is diffusers_dc.DCUpBlock2d and _can_wrap_dc_up(module):
            module._sgl_gate = gate
            register_weight_fold(module)
            module.forward = MethodType(_dc_up_fast_forward, module)
            n_up += 1
        elif type(module) is diffusers_dc.ResBlock and _can_wrap_resblock(module):
            module._sgl_gate = gate
            module.forward = MethodType(_resblock_fast_forward, module)
            n_res += 1
        elif type(module) is diffusers_dc.GLUMBConv and _can_wrap_glumbconv(module):
            module._sgl_gate = gate
            module.forward = MethodType(_glumbconv_fast_forward, module)
            n_glu += 1
        elif type(
            module
        ) is SanaMultiscaleLinearAttention and _can_wrap_multiscale_attn(
            module, SanaMultiscaleAttnProcessor2_0
        ):
            module._sgl_gate = gate
            register_weight_fold(module)
            module.forward = MethodType(_multiscale_attn_fast_forward, module)
            n_attn += 1

    register_vae_fast_path_gate(vae, gate)
    if inner is not vae:
        register_vae_fast_path_gate(inner, gate)

    logger.info(
        "AutoencoderDC: installed quality-gated decoder fast paths "
        "(channels_last dispatch, %d fused upsamplers, %d fused ResBlocks, "
        "%d fused GLUMBConvs, %d fused multiscale linear attention blocks).",
        n_up,
        n_res,
        n_glu,
        n_attn,
    )
    return vae
