# SPDX-License-Identifier: Apache-2.0
"""NDHWC (channels_last_3d) Triton kernels for Kandinsky 6 SR causal KVAE decoder.

Keeps decoder activations in channels_last_3d throughout, fusing:
1. Optional conv-bias + residual skip add + channel RMSNorm + latent-resolution
   nearest-broadcast SpatialNorm affine + SiLU + causal temporal padding write
   (eliminating multi-GB nearest-resized conditioning tensors, full-res 1x1x1
   convs, PyTorch unvectorized 5D conv-bias aten::add_, FP32 norm copies, and
   temporal cats).
2. Coalesced 2x spatial pixel-shuffle + bias epilogue for algebraically folded
   PXSUpsample.
3. Coalesced 2x causal temporal repeat + causal temporal padding write.
4. Coalesced NDHWC residual + channel-bias epilogue.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _k6_ndhwc_spatial_norm_silu_pad_kernel(
    x_ptr,
    skip_ptr,
    in_bias_ptr,
    gamma_ptr,
    y_lat_ptr,
    b_lat_ptr,
    out_ptr,
    N_POS,
    T,
    H,
    W,
    TZ,
    HZ,
    WZ,
    SCALE,
    C: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    CACHE_FIRST: tl.constexpr,
    TIME_PAD: tl.constexpr,
    HAS_IN_BIAS: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    WRITE_BACK_X: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    pos = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    pos_mask = pos < N_POS

    hw = H * W
    t_hw = T * hw
    b_idx = pos // t_hw
    rem = pos - b_idx * t_hw
    t_idx = rem // hw
    rem2 = rem - t_idx * hw
    h_idx = rem2 // W
    w_idx = rem2 - h_idx * W

    if CACHE_FIRST:
        tz = tl.where(t_idx == 0, 0, 1 + (t_idx - 1) // ST)
    else:
        tz = t_idx // ST
    hz = h_idx // SH
    wz = w_idx // SW

    lat_pos = ((b_idx * TZ + tz) * HZ + hz) * WZ + wz

    c = tl.arange(0, BLOCK_C).to(tl.int64)
    c_mask = c < C
    mask = pos_mask[:, None] & c_mask[None, :]

    x_off = pos[:, None] * C + c[None, :]
    x = tl.load(x_ptr + x_off, mask=mask, other=0.0).to(tl.float32)

    if HAS_SKIP:
        skip = tl.load(skip_ptr + x_off, mask=mask, other=0.0).to(tl.float32)
        x = x + skip
    if HAS_IN_BIAS:
        ib = tl.load(in_bias_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
        x = x + ib[None, :]
    if WRITE_BACK_X:
        # Persist the updated residual/bias-added activation back into x_ptr in-place
        # so downstream skip connections see the exact value without extra HBM reads.
        x_low = x.to(x_ptr.dtype.element_ty)
        tl.store(x_ptr + x_off, x_low, mask=mask)
        x = x_low.to(tl.float32)

    sum_sq = tl.sum(x * x, axis=1)
    inv_norm = 1.0 / tl.maximum(tl.sqrt(sum_sq), 1.0e-12)

    gamma = tl.load(gamma_ptr + c, mask=c_mask, other=0.0).to(tl.float32)
    lat_off = lat_pos[:, None] * C + c[None, :]
    y_lat = tl.load(y_lat_ptr + lat_off, mask=mask, other=0.0).to(tl.float32)
    b_lat = tl.load(b_lat_ptr + lat_off, mask=mask, other=0.0).to(tl.float32)

    val = x * (inv_norm[:, None] * SCALE) * gamma[None, :] * y_lat + b_lat
    val = val * tl.sigmoid(val)
    out_val = val.to(out_ptr.dtype.element_ty)

    out_thw = (T + TIME_PAD) * hw
    out_pos = b_idx * out_thw + (t_idx + TIME_PAD) * hw + rem2
    out_off = out_pos[:, None] * C + c[None, :]
    tl.store(out_ptr + out_off, out_val, mask=mask)

    if CACHE_FIRST and TIME_PAD > 0:
        is_first_frame = pos_mask & (t_idx == 0)
        first_mask = is_first_frame[:, None] & c_mask[None, :]
        for p in tl.static_range(0, TIME_PAD):
            pad_pos = b_idx * out_thw + p * hw + rem2
            pad_off = pad_pos[:, None] * C + c[None, :]
            tl.store(out_ptr + pad_off, out_val, mask=first_mask)


def k6_ndhwc_spatial_norm_silu_causal_pad(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    y_lat: torch.Tensor,
    b_lat: torch.Tensor,
    *,
    cache_first: bool,
    time_pad: int = 0,
    prev_pad: torch.Tensor | None = None,
    in_bias: torch.Tensor | None = None,
    skip: torch.Tensor | None = None,
    write_back_x: bool = False,
) -> torch.Tensor:
    """Fused NDHWC [optional skip + bias in-place] + SpatialNorm3D + SiLU + causal pad."""
    B, C, T, H, W = x.shape
    _, TZ, HZ, WZ, _ = y_lat.shape
    sh = H // HZ
    sw = W // WZ
    if cache_first:
        st = 1 if TZ == 1 else (T - 1) // (TZ - 1)
    else:
        st = T // TZ

    out = torch.empty(
        (B, C, T + time_pad, H, W),
        dtype=x.dtype,
        device=x.device,
        memory_format=torch.channels_last_3d,
    )
    if time_pad > 0 and not cache_first and prev_pad is not None:
        out[:, :, :time_pad].copy_(prev_pad)

    n_pos = B * T * H * W
    block_c = max(16, triton.next_power_of_2(C))
    if block_c <= 32:
        block_m, num_warps = 64, 4
    elif block_c <= 64:
        block_m, num_warps = 32, 4
    elif block_c <= 256:
        block_m, num_warps = 4, 4
    elif block_c <= 512:
        block_m, num_warps = 2, 4
    else:
        block_m, num_warps = 1, 8

    has_in_bias = in_bias is not None
    has_skip = skip is not None
    grid = (triton.cdiv(n_pos, block_m),)
    _k6_ndhwc_spatial_norm_silu_pad_kernel[grid](
        x,
        skip if has_skip else x,
        in_bias if has_in_bias else gamma,
        gamma,
        y_lat,
        b_lat,
        out,
        n_pos,
        T,
        H,
        W,
        TZ,
        HZ,
        WZ,
        float(scale),
        C=C,
        ST=st,
        SH=sh,
        SW=sw,
        CACHE_FIRST=cache_first,
        TIME_PAD=time_pad,
        HAS_IN_BIAS=has_in_bias,
        HAS_SKIP=has_skip,
        WRITE_BACK_X=bool(write_back_x and (has_skip or has_in_bias)),
        BLOCK_M=block_m,
        BLOCK_C=block_c,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _k6_ndhwc_pixel_shuffle_2x_kernel(
    in_ptr,
    bias_ptr,
    out_ptr,
    N_POS,
    H,
    W,
    C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_2C: tl.constexpr,
):
    """Unpack [B*T, H, W, 2, 2, C] -> [B*T, 2*H, 2*W, C] with fused channel bias."""
    pid = tl.program_id(0).to(tl.int64)
    if pid >= N_POS:
        return
    hw = H * W
    bt = pid // hw
    rem = pid - bt * hw
    h = rem // W
    w = rem - h * W

    c2 = tl.arange(0, BLOCK_2C).to(tl.int64)
    mask = c2 < (2 * C)

    in_base = pid * (4 * C)
    row0 = tl.load(in_ptr + in_base + c2, mask=mask)
    row1 = tl.load(in_ptr + in_base + (2 * C) + c2, mask=mask)

    if HAS_BIAS:
        c_mod = tl.where(c2 < C, c2, c2 - C)
        b = tl.load(bias_ptr + c_mod, mask=mask, other=0.0).to(tl.float32)
        row0 = (row0.to(tl.float32) + b).to(out_ptr.dtype.element_ty)
        row1 = (row1.to(tl.float32) + b).to(out_ptr.dtype.element_ty)

    out_row_stride = (2 * W) * C
    out_bt_base = bt * (2 * H) * out_row_stride
    out_col_off = (2 * w) * C + c2

    tl.store(
        out_ptr + out_bt_base + (2 * h) * out_row_stride + out_col_off, row0, mask=mask
    )
    tl.store(
        out_ptr + out_bt_base + (2 * h + 1) * out_row_stride + out_col_off,
        row1,
        mask=mask,
    )


def k6_ndhwc_pixel_shuffle_2x(
    y: torch.Tensor, channels: int, bias: torch.Tensor | None = None
) -> torch.Tensor:
    """Coalesced NDHWC 2x spatial pixel shuffle + optional bias: [B, 4*C, T, H, W] -> [B, C, T, 2*H, 2*W]."""
    B, C4, T, H, W = y.shape
    assert C4 == 4 * channels
    out = torch.empty(
        (B, channels, T, H * 2, W * 2),
        dtype=y.dtype,
        device=y.device,
        memory_format=torch.channels_last_3d,
    )
    n_pos = B * T * H * W
    block_2c = max(32, triton.next_power_of_2(2 * channels))
    num_warps = 4 if block_2c <= 512 else 8
    has_bias = bias is not None
    _k6_ndhwc_pixel_shuffle_2x_kernel[(n_pos,)](
        y,
        bias if has_bias else y,
        out,
        n_pos,
        H,
        W,
        C=channels,
        HAS_BIAS=has_bias,
        BLOCK_2C=block_2c,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _k6_ndhwc_residual_bias_add_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    N_ELEMS,
    C: tl.constexpr,
    HAS_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Coalesced in-place NDHWC ``a += b + bias`` (replaces slow 5D broadcast aten::add_)."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < N_ELEMS
    val = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_B:
        val = val + tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        c = offs % C
        val = val + tl.load(bias_ptr + c, mask=mask, other=0.0).to(tl.float32)
    tl.store(a_ptr + offs, val.to(a_ptr.dtype.element_ty), mask=mask)


def k6_ndhwc_residual_bias_add_(
    a: torch.Tensor,
    b: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesced in-place NDHWC ``a += (b or 0) + (bias or 0)``."""
    if b is None and bias is None:
        return a
    C = a.shape[1]
    n_elems = a.numel()
    block = 1024
    grid = (triton.cdiv(n_elems, block),)
    _k6_ndhwc_residual_bias_add_kernel[grid](
        a,
        b if b is not None else a,
        bias if bias is not None else a,
        n_elems,
        C=C,
        HAS_B=b is not None,
        HAS_BIAS=bias is not None,
        BLOCK=block,
        num_warps=8,
    )
    return a


@triton.jit
def _k6_ndhwc_temporal_repeat_pad_kernel(
    x_ptr,
    out_ptr,
    T_IN,
    T_OUT,
    FRAME_ELEMS,
    CACHE_FIRST: tl.constexpr,
    TIME_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Write 2x temporally repeated frames into out[:, :, TIME_PAD:] (plus first-frame pad)."""
    elem_block = tl.program_id(0).to(tl.int64)
    t_out = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    offs = elem_block * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < FRAME_ELEMS

    if CACHE_FIRST:
        t_in = (t_out + 1) // 2
    else:
        t_in = t_out // 2

    in_off = (b * T_IN + t_in) * FRAME_ELEMS + offs
    val = tl.load(x_ptr + in_off, mask=mask)

    out_t_total = T_OUT + TIME_PAD
    out_off = (b * out_t_total + (t_out + TIME_PAD)) * FRAME_ELEMS + offs
    tl.store(out_ptr + out_off, val, mask=mask)

    if CACHE_FIRST and TIME_PAD > 0 and t_out == 0:
        for p in tl.static_range(0, TIME_PAD):
            pad_off = (b * out_t_total + p) * FRAME_ELEMS + offs
            tl.store(out_ptr + pad_off, val, mask=mask)


def k6_ndhwc_temporal_repeat_causal_pad(
    x: torch.Tensor,
    *,
    cache_first: bool,
    time_pad: int,
    prev_pad: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused 2x causal temporal repeat + causal temporal prefix padding in NDHWC."""
    B, C, T_in, H, W = x.shape
    t_out = 2 * T_in - 1 if cache_first else 2 * T_in
    out = torch.empty(
        (B, C, t_out + time_pad, H, W),
        dtype=x.dtype,
        device=x.device,
        memory_format=torch.channels_last_3d,
    )
    if time_pad > 0 and not cache_first and prev_pad is not None:
        out[:, :, :time_pad].copy_(prev_pad)

    frame_elems = H * W * C
    block = 1024
    grid = (triton.cdiv(frame_elems, block), t_out, B)
    _k6_ndhwc_temporal_repeat_pad_kernel[grid](
        x,
        out,
        T_in,
        t_out,
        frame_elems,
        CACHE_FIRST=cache_first,
        TIME_PAD=time_pad,
        BLOCK=block,
        num_warps=8,
    )
    return out
