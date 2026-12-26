# SPDX-License-Identifier: Apache-2.0
"""Vectorized channels_last_3d (NDHWC) Triton kernels for LTX-2 3D Video VAE.

Replaces three major HBM-bandwidth bottlenecks in ``AutoencoderKLLTX2Video``:
1. ``pad3d_ndhwc_replicate_reflect`` (bit-exact): fuses temporal replicate
   padding and spatial reflection padding into one coalesced NDHWC pass,
   eliminating both the intermediate temporal-pad copy and PyTorch scalar
   ``reflection_pad3d`` (which runs unvectorized on channels_last_3d tensors).
2. ``pixel_norm_silu_pad3d_ndhwc`` (lossless): single-pass NDHWC
   ``PerChannelRMSNorm + SiLU + temporal-replicate + spatial-reflect`` pad
   written straight into the conv input buffer without allocating an fp32
   squares buffer or running separate mean/norm/silu/pad passes.
3. ``upsample3d_residual_ndhwc`` (bit-exact): fused NDHWC depth-to-space
   pixel-shuffle + temporal trim + repeated residual add, keeping the tensor
   in ``channels_last_3d`` without NCDHW layout conversions.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_NORM_CHANNELS = 2048


def _is_channels_last_3d_dense(t: torch.Tensor) -> bool:
    if t.ndim != 5 or t.numel() == 0:
        return False
    b, c, d, h, w = t.shape
    if c <= 1:
        return False
    return t.is_contiguous(memory_format=torch.channels_last_3d)


@triton.jit
def _pad3d_ndhwc_kernel(
    x_ptr,
    out_ptr,
    B,
    T,
    H,
    W,
    T_out,
    H_out,
    W_out,
    left,
    pad_h,
    pad_w,
    sxb,
    sxt,
    sxh,
    sxw,
    sob,
    sot,
    soh,
    sow,
    C: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_pos = tl.program_id(0)
    pid_c = tl.program_id(1)
    hw_out = H_out * W_out
    thw_out = T_out * hw_out
    n_pos = tl.full((), B, tl.int64) * thw_out
    pos_ids = pid_pos.to(tl.int64) * ROWS + tl.arange(0, ROWS)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    b = pos_ids // thw_out
    rem = pos_ids - b * thw_out
    t_o = rem // hw_out
    rem = rem - t_o * hw_out
    h_o = rem // W_out
    w_o = rem - h_o * W_out

    t_i = tl.maximum(0, tl.minimum(T - 1, t_o - left))
    h_i = h_o - pad_h
    h_i = tl.where(h_i < 0, -h_i, tl.where(h_i >= H, 2 * (H - 1) - h_i, h_i))
    w_i = w_o - pad_w
    w_i = tl.where(w_i < 0, -w_i, tl.where(w_i >= W, 2 * (W - 1) - w_i, w_i))

    mask = (pos_ids < n_pos)[:, None] & (c_offs < C)[None, :]
    x_base = b * sxb + t_i * sxt + h_i * sxh + w_i * sxw
    o_base = b * sob + t_o * sot + h_o * soh + w_o * sow
    vals = tl.load(x_ptr + x_base[:, None] + c_offs[None, :], mask=mask)
    tl.store(out_ptr + o_base[:, None] + c_offs[None, :], vals, mask=mask)


@triton.jit
def _norm_silu_pad3d_ndhwc_kernel(
    x_ptr,
    out_ptr,
    B,
    T,
    H,
    W,
    T_out,
    H_out,
    W_out,
    left,
    pad_h,
    pad_w,
    sxb,
    sxt,
    sxh,
    sxw,
    sob,
    sot,
    soh,
    sow,
    eps,
    C: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_pos = tl.program_id(0)
    hw_out = H_out * W_out
    thw_out = T_out * hw_out
    n_pos = tl.full((), B, tl.int64) * thw_out
    pos_ids = pid_pos.to(tl.int64) * ROWS + tl.arange(0, ROWS)
    c_offs = tl.arange(0, BLOCK_C)

    b = pos_ids // thw_out
    rem = pos_ids - b * thw_out
    t_o = rem // hw_out
    rem = rem - t_o * hw_out
    h_o = rem // W_out
    w_o = rem - h_o * W_out

    t_i = tl.maximum(0, tl.minimum(T - 1, t_o - left))
    h_i = h_o - pad_h
    h_i = tl.where(h_i < 0, -h_i, tl.where(h_i >= H, 2 * (H - 1) - h_i, h_i))
    w_i = w_o - pad_w
    w_i = tl.where(w_i < 0, -w_i, tl.where(w_i >= W, 2 * (W - 1) - w_i, w_i))

    mask = (pos_ids < n_pos)[:, None] & (c_offs < C)[None, :]
    x_base = b * sxb + t_i * sxt + h_i * sxh + w_i * sxw
    o_base = b * sob + t_o * sot + h_o * soh + w_o * sow

    x = tl.load(x_ptr + x_base[:, None] + c_offs[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    mean_sq = tl.sum(x * x, axis=1) * (1.0 / C)
    inv_rms = tl.rsqrt(mean_sq + eps)
    q = x * inv_rms[:, None]
    y = q * tl.sigmoid(q)
    tl.store(
        out_ptr + o_base[:, None] + c_offs[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _upsample3d_residual_ndhwc_kernel(
    conv_ptr,
    res_ptr,
    out_ptr,
    B,
    T_in,
    H_in,
    W_in,
    T_out,
    H_out,
    W_out,
    trim_start,
    st: tl.constexpr,
    sh: tl.constexpr,
    sw: tl.constexpr,
    C_out: tl.constexpr,
    C_res_base: tl.constexpr,
    HAS_RES: tl.constexpr,
    scb,
    sct,
    sch,
    scw,
    srb,
    srt,
    srh,
    srw,
    sob,
    sot,
    soh,
    sow,
    BLOCK_C: tl.constexpr,
):
    # Input-pixel-centric schedule: each program reads 1 contiguous NDHWC input
    # pixel of conv_out (and optional residual), scatters to st*sh*sw contiguous
    # NDHWC output pixels. Zero strided HBM reads!
    pid_in = tl.program_id(0)
    pid_c = tl.program_id(1)
    hw_in = H_in * W_in
    thw_in = T_in * hw_in
    b = pid_in // thw_in
    rem = pid_in - b * thw_in
    t_i = rem // hw_in
    rem = rem - t_i * hw_in
    h_i = rem // W_in
    w_i = rem - h_i * W_in

    stride_sub: tl.constexpr = st * sh * sw
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C_out

    conv_base = (
        b.to(tl.int64) * scb
        + t_i.to(tl.int64) * sct
        + h_i.to(tl.int64) * sch
        + w_i.to(tl.int64) * scw
    )
    if HAS_RES:
        res_base = (
            b.to(tl.int64) * srb
            + t_i.to(tl.int64) * srt
            + h_i.to(tl.int64) * srh
            + w_i.to(tl.int64) * srw
        )
        c_res_base_offs = c_offs % C_res_base

    # Load contiguous [BLOCK_C * stride_sub] block once from L1-hot pixel row
    for dt in tl.static_range(st):
        t_full = t_i * st + dt
        t_o = t_full - trim_start
        if t_o >= 0 and t_o < T_out:
            for dh in tl.static_range(sh):
                h_o = h_i * sh + dh
                for dw in tl.static_range(sw):
                    w_o = w_i * sw + dw
                    sub_idx = (dt * sh + dh) * sw + dw
                    val = tl.load(
                        conv_ptr + conv_base + c_offs * stride_sub + sub_idx,
                        mask=c_mask,
                    )
                    if HAS_RES:
                        rval = tl.load(
                            res_ptr + res_base + c_res_base_offs * stride_sub + sub_idx,
                            mask=c_mask,
                        )
                        val = (val.to(tl.float32) + rval.to(tl.float32)).to(
                            out_ptr.dtype.element_ty
                        )
                    out_base = (
                        b.to(tl.int64) * sob
                        + t_o.to(tl.int64) * sot
                        + h_o.to(tl.int64) * soh
                        + w_o.to(tl.int64) * sow
                    )
                    tl.store(out_ptr + out_base + c_offs, val, mask=c_mask)


def can_use_pad3d_ndhwc(
    x: torch.Tensor,
    left: int,
    right: int,
    pad_h: int,
    pad_w: int,
) -> bool:
    if not (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and x.dtype in _SUPPORTED_DTYPES
        and _is_channels_last_3d_dense(x)
    ):
        return False
    _, _, t, h, w = x.shape
    if left < 0 or right < 0 or pad_h < 0 or pad_w < 0:
        return False
    if t <= 0 or h <= 0 or w <= 0:
        return False
    # Reflection pad requires pad < dim (matching PyTorch reflection_pad3d).
    if (pad_h > 0 and pad_h >= h) or (pad_w > 0 and pad_w >= w):
        return False
    return True


def pad3d_ndhwc_replicate_reflect(
    x: torch.Tensor,
    left: int,
    right: int,
    pad_h: int,
    pad_w: int,
    *,
    left_pad: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bit-exact temporal-replicate + spatial-reflect 3D pad in channels_last_3d."""
    b, c, t, h, w = x.shape
    t_out = t + left + right
    h_out = h + 2 * pad_h
    w_out = w + 2 * pad_w
    if out is None:
        out = torch.empty(
            (b, c, t_out, h_out, w_out),
            dtype=x.dtype,
            device=x.device,
            memory_format=torch.channels_last_3d,
        )

    rows = 8
    block_c = min(triton.next_power_of_2(c), 256)
    grid = (
        triton.cdiv(b * t_out * h_out * w_out, rows),
        triton.cdiv(c, block_c),
    )
    _pad3d_ndhwc_kernel[grid](
        x,
        out,
        b,
        t,
        h,
        w,
        t_out,
        h_out,
        w_out,
        left,
        pad_h,
        pad_w,
        x.stride(0),
        x.stride(2),
        x.stride(3),
        x.stride(4),
        out.stride(0),
        out.stride(2),
        out.stride(3),
        out.stride(4),
        C=c,
        ROWS=rows,
        BLOCK_C=block_c,
        num_warps=4,
    )
    if left > 0 and left_pad is not None:
        lp = left_pad.to(
            device=x.device, dtype=x.dtype, memory_format=torch.channels_last_3d
        )
        pad3d_ndhwc_replicate_reflect(lp, 0, 0, pad_h, pad_w, out=out[:, :, :left])
    return out


def can_use_pixel_norm_silu_pad3d_ndhwc(
    x: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    left: int,
    right: int,
    pad_h: int,
    pad_w: int,
) -> bool:
    if not can_use_pad3d_ndhwc(x, left, right, pad_h, pad_w):
        return False
    return (
        out_dtype in _SUPPORTED_DTYPES
        and x.shape[1] <= _MAX_NORM_CHANNELS
        and eps >= 0.0
    )


def pixel_norm_silu_pad3d_ndhwc(
    x: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    left: int,
    right: int,
    pad_h: int,
    pad_w: int,
    *,
    left_pad: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass NDHWC PerChannelRMSNorm + SiLU + temporal-replicate + spatial-reflect pad."""
    b, c, t, h, w = x.shape
    t_out = t + left + right
    h_out = h + 2 * pad_h
    w_out = w + 2 * pad_w
    out = torch.empty(
        (b, c, t_out, h_out, w_out),
        dtype=out_dtype,
        device=x.device,
        memory_format=torch.channels_last_3d,
    )
    block_c = triton.next_power_of_2(c)
    rows = 4 if block_c <= 512 else 2
    num_warps = 4 if block_c <= 512 else 8
    grid = (triton.cdiv(b * t_out * h_out * w_out, rows),)
    _norm_silu_pad3d_ndhwc_kernel[grid](
        x,
        out,
        b,
        t,
        h,
        w,
        t_out,
        h_out,
        w_out,
        left,
        pad_h,
        pad_w,
        x.stride(0),
        x.stride(2),
        x.stride(3),
        x.stride(4),
        out.stride(0),
        out.stride(2),
        out.stride(3),
        out.stride(4),
        float(eps),
        C=c,
        ROWS=rows,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    if left > 0 and left_pad is not None:
        lp = left_pad.to(
            device=x.device, dtype=out_dtype, memory_format=torch.channels_last_3d
        )
        pad3d_ndhwc_replicate_reflect(lp, 0, 0, pad_h, pad_w, out=out[:, :, :left])
    return out


def can_use_upsample3d_residual_ndhwc(
    conv_out: torch.Tensor,
    residual_in: torch.Tensor | None,
    stride: tuple[int, int, int],
    upscale_factor: int,
    trim_start: int,
) -> bool:
    if not (
        isinstance(conv_out, torch.Tensor)
        and conv_out.is_cuda
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and conv_out.requires_grad)
        and conv_out.dtype in _SUPPORTED_DTYPES
        and _is_channels_last_3d_dense(conv_out)
    ):
        return False
    st, sh, sw = stride
    stride_prod = st * sh * sw
    if st <= 0 or sh <= 0 or sw <= 0 or stride_prod > 8:
        return False
    if conv_out.shape[1] % stride_prod != 0:
        return False
    if trim_start < 0 or conv_out.shape[2] * st <= trim_start:
        return False
    if residual_in is not None:
        if not (
            isinstance(residual_in, torch.Tensor)
            and residual_in.is_cuda
            and residual_in.device == conv_out.device
            and residual_in.dtype == conv_out.dtype
            and not (torch.is_grad_enabled() and residual_in.requires_grad)
            and _is_channels_last_3d_dense(residual_in)
            and residual_in.shape[0] == conv_out.shape[0]
            and residual_in.shape[2:] == conv_out.shape[2:]
            and residual_in.shape[1] % stride_prod == 0
            and stride_prod % upscale_factor == 0
        ):
            return False
        c_out = conv_out.shape[1] // stride_prod
        c_res_base = residual_in.shape[1] // stride_prod
        repeats = stride_prod // upscale_factor
        if c_res_base * repeats != c_out:
            return False
    return True


def upsample3d_residual_ndhwc(
    conv_out: torch.Tensor,
    residual_in: torch.Tensor | None,
    stride: tuple[int, int, int],
    upscale_factor: int,
    trim_start: int,
) -> torch.Tensor:
    """Bit-exact NDHWC depth-to-space upsample + temporal trim + optional residual add."""
    b, c_conv, t, h, w = conv_out.shape
    st, sh, sw = stride
    stride_prod = st * sh * sw
    c_out = c_conv // stride_prod
    t_out = t * st - trim_start
    h_out = h * sh
    w_out = w * sw
    out = torch.empty(
        (b, c_out, t_out, h_out, w_out),
        dtype=conv_out.dtype,
        device=conv_out.device,
        memory_format=torch.channels_last_3d,
    )
    has_res = residual_in is not None
    c_res_base = (residual_in.shape[1] // stride_prod) if has_res else 1
    res_ref = residual_in if has_res else conv_out
    block_c = min(triton.next_power_of_2(c_out), 256)
    grid = (b * t * h * w, triton.cdiv(c_out, block_c))
    _upsample3d_residual_ndhwc_kernel[grid](
        conv_out,
        res_ref,
        out,
        b,
        t,
        h,
        w,
        t_out,
        h_out,
        w_out,
        trim_start,
        st=st,
        sh=sh,
        sw=sw,
        C_out=c_out,
        C_res_base=c_res_base,
        HAS_RES=has_res,
        scb=conv_out.stride(0),
        sct=conv_out.stride(2),
        sch=conv_out.stride(3),
        scw=conv_out.stride(4),
        srb=res_ref.stride(0),
        srt=res_ref.stride(2),
        srh=res_ref.stride(3),
        srw=res_ref.stride(4),
        sob=out.stride(0),
        sot=out.stride(2),
        soh=out.stride(3),
        sow=out.stride(4),
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


@triton.jit
def _bias_unpatchify_ndhwc_to_ncdhw_kernel(
    x_ptr,
    bias_ptr,
    out_ptr,
    B,
    T,
    H,
    W,
    sxb,
    sxt,
    sxh,
    sxw,
    sob,
    soc,
    sot,
    soh,
    sow,
    C_out: tl.constexpr,
    PT: tl.constexpr,
    P: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_C_IN: tl.constexpr,
):
    # Maps NDHWC [B, C_pad, T, H, W] (using first C_out*PT*P*P channels)
    # -> NCDHW [B, C_out, T*PT, H*P, W*P] matching:
    #   x.reshape(B, C_out, PT, P, P, T, H, W).permute(0,1,5,2,6,4,7,3).flatten(...)
    # Note the exact permute(0, 1, 5, 2, 6, 4, 7, 3): dim 4 (ph) goes to H, dim 3 (pw) goes to W!
    pid = tl.program_id(0)
    hw = H * W
    t_hw = T * hw
    b = pid // t_hw
    rem = pid - b * t_hw
    t = rem // hw
    rem = rem - t * hw
    h = rem // W
    w = rem - h * W

    n_in: tl.constexpr = C_out * PT * P * P
    offs = tl.arange(0, BLOCK_C_IN)
    mask = offs < n_in

    x_base = (
        b.to(tl.int64) * sxb
        + t.to(tl.int64) * sxt
        + h.to(tl.int64) * sxh
        + w.to(tl.int64) * sxw
    )
    vals = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0)
    if HAS_BIAS:
        bvals = tl.load(bias_ptr + offs, mask=mask, other=0.0)
        vals = (vals.to(tl.float32) + bvals.to(tl.float32)).to(out_ptr.dtype.element_ty)

    # Decode offs = (((c * PT + dt) * P + pw) * P + ph)
    ph = offs % P
    tmp = offs // P
    pw = tmp % P
    tmp = tmp // P
    dt = tmp % PT
    c = tmp // PT

    t_o = t * PT + dt
    h_o = h * P + ph
    w_o = w * P + pw
    out_offs = (
        b.to(tl.int64) * sob
        + c.to(tl.int64) * soc
        + t_o.to(tl.int64) * sot
        + h_o.to(tl.int64) * soh
        + w_o.to(tl.int64) * sow
    )
    tl.store(out_ptr + out_offs, vals, mask=mask)


def bias_unpatchify_ndhwc_to_ncdhw(
    x: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    out_channels: int,
    patch_size_t: int,
    patch_size: int,
) -> torch.Tensor:
    """Fused bias add + LTX-2 unpatchify from padded NDHWC conv_out to NCDHW."""
    b, c_in_pad, t, h, w = x.shape
    c_needed = out_channels * patch_size_t * patch_size * patch_size
    assert c_in_pad >= c_needed
    out = torch.empty(
        (b, out_channels, t * patch_size_t, h * patch_size, w * patch_size),
        dtype=x.dtype,
        device=x.device,
    )
    block_c_in = triton.next_power_of_2(c_needed)
    has_bias = bias is not None
    bias_ref = bias.to(dtype=x.dtype).contiguous() if has_bias else x
    grid = (b * t * h * w,)
    _bias_unpatchify_ndhwc_to_ncdhw_kernel[grid](
        x,
        bias_ref,
        out,
        b,
        t,
        h,
        w,
        x.stride(0),
        x.stride(2),
        x.stride(3),
        x.stride(4),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        out.stride(4),
        C_out=out_channels,
        PT=patch_size_t,
        P=patch_size,
        HAS_BIAS=has_bias,
        BLOCK_C_IN=block_c_in,
        num_warps=2 if block_c_in <= 64 else 4,
    )
    return out


__all__ = [
    "bias_unpatchify_ndhwc_to_ncdhw",
    "can_use_pad3d_ndhwc",
    "can_use_pixel_norm_silu_pad3d_ndhwc",
    "can_use_upsample3d_residual_ndhwc",
    "pad3d_ndhwc_replicate_reflect",
    "pixel_norm_silu_pad3d_ndhwc",
    "upsample3d_residual_ndhwc",
]
