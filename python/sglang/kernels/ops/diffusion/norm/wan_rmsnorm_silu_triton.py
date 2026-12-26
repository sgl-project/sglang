# SPDX-License-Identifier: Apache-2.0
"""Channels-last-3d Wan VAE RMSNorm(+SiLU) Triton kernel.

Fuses the Wan VAE ``WanRMS_norm -> SiLU`` chain
(``SiLU(F.normalize(x, dim=1) * scale * gamma + bias)`` on channel-first 5D
activations) into one kernel for ``channels_last_3d`` tensors. Each program
handles a ``[ROWS, C]`` tile of consecutive (b, t, h, w) pixels: the channel
rows are contiguous in memory, so loads and stores stay fully coalesced, and
tiling several pixels per program keeps every thread busy at the decoder's
small channel counts (96 - 384). A one-pixel-per-program layout ran at
0.63 TB/s on H200 for ``[1, 96, 4, 480, 832]`` bf16; this one runs at ~3 TB/s.

``conv_bias`` folds the preceding convolution's bias into the same pass:
PyTorch's cuDNN conv adds its bias as a separate ``add_`` kernel, so the
caller can run the conv without bias and hand it here. It is applied as
``x.dtype(float(x) + float(conv_bias))`` before the statistics, the exact
arithmetic of aten's ``add_``, so the norm sees the same values it would
have read from the biased tensor.

Numerics contract: fp32 channel-norm statistics, every step materialized at
the same dtype boundary as eager ``WanRMS_norm.forward`` (including the
aten promotion to fp32 at ``* gamma`` for half-precision x with fp32 affine
params -- the autocast case), SiLU in fp32. Bitwise equality with aten is
still not guaranteed (different reduction and SiLU paths), so callers must
keep this behind an opt-in gate.  Support is a predicate
(``can_use_wan_rmsnorm_silu``); the kernel raises on an unsupported input.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.srt.utils.custom_op import register_custom_op

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_MAX_CHANNELS = 1024
_MAX_INT32 = 2**31 - 1


@triton.jit
def _wan_rmsnorm_silu_kernel(
    x_ptr,
    gamma_ptr,
    bias_ptr,
    out_ptr,
    conv_bias_ptr,
    n_rows,
    channels: tl.constexpr,
    rms_scale,
    eps,
    has_bias: tl.constexpr,
    has_conv_bias: tl.constexpr,
    rows: tl.constexpr,
    block_c: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_ids = pid * rows + tl.arange(0, rows).to(tl.int64)
    col_ids = tl.arange(0, block_c)
    col_mask = col_ids < channels
    mask = (row_ids[:, None] < n_rows) & col_mask[None, :]
    # Dense channels-last-3d stores each pixel as one contiguous channel row.
    # Address it directly instead of recovering b/t/h/w with integer div/mod.
    offsets = row_ids[:, None] * channels + col_ids[None, :]

    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if has_conv_bias:
        # The conv's own bias add (aten add_): fp32 add, one rounding to x.dtype.
        conv_bias = tl.load(conv_bias_ptr + col_ids, mask=col_mask, other=0.0)
        x = (x + conv_bias.to(tl.float32)[None, :]).to(x_ptr.dtype.element_ty)
        x = x.to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, axis=1))
    inv_norm = 1.0 / tl.maximum(norm, eps)

    # Eager op boundaries: normalize/*scale in x.dtype; *gamma/+bias in the
    # promoted output dtype; SiLU in fp32, stored in the output dtype.
    y = (x * inv_norm[:, None]).to(x_ptr.dtype.element_ty)
    gamma = tl.load(gamma_ptr + col_ids, mask=col_mask, other=1.0)
    y = (y * rms_scale).to(x_ptr.dtype.element_ty)
    y = (y.to(tl.float32) * gamma.to(tl.float32)[None, :]).to(out_ptr.dtype.element_ty)
    if has_bias:
        bias = tl.load(bias_ptr + col_ids, mask=col_mask, other=0.0)
        y = (y.to(tl.float32) + bias.to(tl.float32)[None, :]).to(
            out_ptr.dtype.element_ty
        )
    y = y.to(tl.float32)
    y = y * tl.sigmoid(y)

    tl.store(out_ptr + offsets, y, mask=mask)


def _fake_wan_rmsnorm_silu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor,
    conv_bias: torch.Tensor,
    rms_scale: float,
    eps: float,
    has_bias: bool,
    has_conv_bias: bool,
) -> torch.Tensor:
    dtype = torch.promote_types(x.dtype, gamma.dtype)
    return torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=dtype)


@register_custom_op(
    op_name="triton_wan_rmsnorm_silu_cuda",
    fake_impl=_fake_wan_rmsnorm_silu,
)
def _triton_wan_rmsnorm_silu_cuda(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor,
    conv_bias: torch.Tensor,
    rms_scale: float,
    eps: float,
    has_bias: bool,
    has_conv_bias: bool,
) -> torch.Tensor:
    bsz, channels, t_size, h_size, w_size = x.shape
    n_rows = bsz * t_size * h_size * w_size
    # Preserve the input strides so the VAE keeps its channels_last_3d layout.
    dtype = torch.promote_types(x.dtype, gamma.dtype)
    out = torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=dtype)
    block_c = triton.next_power_of_2(channels)
    # ~4K elements per program: 32 pixels at C <= 128 down to 4 at C = 1024.
    rows = max(4, min(32, 4096 // block_c))
    num_warps = 8 if rows * block_c >= 2048 else 4

    with torch.get_device_module().device(x.device):
        _wan_rmsnorm_silu_kernel[(triton.cdiv(n_rows, rows),)](
            x,
            gamma,
            bias,
            out,
            conv_bias,
            n_rows,
            channels,
            rms_scale,
            eps,
            has_bias,
            has_conv_bias,
            rows,
            block_c,
            num_warps=num_warps,
        )
    return out


def _affine_supported(x: torch.Tensor, t: torch.Tensor) -> bool:
    # Same dtype, or fp32 affine params on half-precision x (autocast case).
    return (
        t.is_cuda
        and t.device == x.device
        and (t.dtype == x.dtype or t.dtype == torch.float32)
        and t.numel() == x.shape[1]
    )


def can_use_wan_rmsnorm_silu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None,
    conv_bias: torch.Tensor | None = None,
) -> bool:
    return (
        x.is_cuda
        and not torch.is_grad_enabled()
        and not x.requires_grad
        and x.dtype in _SUPPORTED_DTYPES
        and x.ndim == 5
        and x.numel() > 0
        and 0 < x.shape[1] <= _MAX_CHANNELS
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        # Size-one channel tensors can satisfy the memory-format predicate
        # while retaining channel-first strides, so require dense rows too.
        and x.stride(1) == 1
        and _affine_supported(x, gamma)
        and (bias is None or _affine_supported(x, bias))
        and (conv_bias is None or _affine_supported(x, conv_bias))
    )


def wan_rmsnorm_silu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None = None,
    rms_scale: float | None = None,
    eps: float = 1e-12,
    conv_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused ``SiLU(F.normalize(x, dim=1) * rms_scale * gamma + bias)``.

    With ``conv_bias`` the input is first biased exactly like aten's conv bias
    ``add_`` (``x.dtype(x + conv_bias)``), so ``wan_rmsnorm_silu(conv_nobias,
    ..., conv_bias=b)`` equals ``wan_rmsnorm_silu(conv_nobias.add_(b), ...)``
    bit for bit. Guard with :func:`can_use_wan_rmsnorm_silu`.
    """
    if not can_use_wan_rmsnorm_silu(x, gamma, bias, conv_bias):
        raise ValueError("unsupported input for wan_rmsnorm_silu")

    channels = x.shape[1]
    gamma = gamma.reshape(channels).contiguous()
    has_bias = bias is not None
    bias = gamma if bias is None else bias.reshape(channels).contiguous()
    has_conv_bias = conv_bias is not None
    # autocast casts the conv bias to the activation dtype before the conv.
    conv_bias = (
        gamma
        if conv_bias is None
        else conv_bias.reshape(channels).to(x.dtype).contiguous()
    )
    if rms_scale is None:
        rms_scale = channels**0.5
    return _triton_wan_rmsnorm_silu_cuda(
        x, gamma, bias, conv_bias, float(rms_scale), eps, has_bias, has_conv_bias
    )


_CAT_PAD_SIZES = ["T", "H", "W", "out_t", "out_h", "out_w"]


@triton.jit(do_not_specialize=_CAT_PAD_SIZES)
def _wan_rmsnorm_silu_cat_pad_kernel(
    x_ptr,
    gamma_ptr,
    bias_ptr,
    conv_bias_ptr,
    cache_ptr,
    out_ptr,
    keep_ptr,
    n_pixels,
    out_t,
    out_h,
    out_w,
    T,
    H,
    W,
    cache_t,
    pad_t_zero,
    pad_h,
    pad_w,
    keep_t,
    channels: tl.constexpr,
    rms_scale,
    eps,
    has_bias: tl.constexpr,
    has_conv_bias: tl.constexpr,
    has_cache: tl.constexpr,
    keep_any: tl.constexpr,
    idx64: tl.constexpr,
    rows: tl.constexpr,
    block_c: tl.constexpr,
):
    """``wan_rmsnorm_silu`` output written straight into the causal conv input.

    Programs iterate over output pixels of the ``cat_pad_channels_last_3d``
    result. A pixel is either a cached frame (copied), a zero-padded border
    (zero filled) or a pixel of the hidden state, which takes the exact
    arithmetic of ``_wan_rmsnorm_silu_kernel`` (same tile, reduction and
    dtype boundaries) before it is stored. The compact next-chunk cache is
    emitted from the same values in the same pass.
    """
    if idx64:
        pix = tl.program_id(0).to(tl.int64) * rows + tl.arange(0, rows).to(tl.int64)
    else:
        pix = tl.program_id(0) * rows + tl.arange(0, rows)
    pmask = pix < n_pixels
    ow = pix % out_w
    rest = pix // out_w
    oh = rest % out_h
    rest = rest // out_h
    o_t = rest % out_t
    ob = rest // out_t

    iw = ow - pad_w
    ih = oh - pad_h
    it = o_t - pad_t_zero
    spatial_ok = (iw >= 0) & (iw < W) & (ih >= 0) & (ih < H)
    spatial_in = pmask & spatial_ok
    # Front zero-fill frames (when the cache is shorter than the temporal
    # padding) are outside the sourced interior, so they take the zero fill.
    inside = spatial_in & (it >= 0)
    from_cache = inside & (it < cache_t)
    from_x = inside & (it >= cache_t) & (it < cache_t + T)
    xt = it - cache_t

    col = tl.arange(0, block_c)
    col_mask = col < channels

    x_off = (((ob * T + xt) * H + ih) * W + iw)[:, None] * channels + col[None, :]
    x = tl.load(x_ptr + x_off, mask=from_x[:, None] & col_mask[None, :], other=0.0).to(
        tl.float32
    )
    if has_conv_bias:
        conv_bias = tl.load(conv_bias_ptr + col, mask=col_mask, other=0.0)
        x = (x + conv_bias.to(tl.float32)[None, :]).to(x_ptr.dtype.element_ty)
        x = x.to(tl.float32)
    norm = tl.sqrt(tl.sum(x * x, axis=1))
    inv_norm = 1.0 / tl.maximum(norm, eps)
    y = (x * inv_norm[:, None]).to(x_ptr.dtype.element_ty)
    gamma = tl.load(gamma_ptr + col, mask=col_mask, other=1.0)
    y = (y * rms_scale).to(x_ptr.dtype.element_ty)
    y = (y.to(tl.float32) * gamma.to(tl.float32)[None, :]).to(out_ptr.dtype.element_ty)
    if has_bias:
        bias = tl.load(bias_ptr + col, mask=col_mask, other=0.0)
        y = (y.to(tl.float32) + bias.to(tl.float32)[None, :]).to(
            out_ptr.dtype.element_ty
        )
    y = y.to(tl.float32)
    y = y * tl.sigmoid(y)

    vals = y
    if has_cache:
        c_off = (((ob * cache_t + it) * H + ih) * W + iw)[:, None] * channels + col[
            None, :
        ]
        c_vals = tl.load(
            cache_ptr + c_off, mask=from_cache[:, None] & col_mask[None, :], other=0.0
        )
        vals = tl.where(from_cache[:, None], c_vals.to(tl.float32), vals)
    # Padded positions are zero filled, as cat_pad_channels_last_3d does.
    vals = tl.where(inside[:, None], vals, 0.0)

    out_off = pix[:, None] * channels + col[None, :]
    tl.store(out_ptr + out_off, vals, mask=pmask[:, None] & col_mask[None, :])
    if keep_any:
        ct = o_t - (out_t - keep_t)
        k_off = (((ob * keep_t + ct) * H + ih) * W + iw)[:, None] * channels + col[
            None, :
        ]
        k_mask = (spatial_in & (ct >= 0))[:, None] & col_mask[None, :]
        tl.store(keep_ptr + k_off, vals, mask=k_mask)


def can_use_wan_rmsnorm_silu_cat_pad(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None,
    conv_bias: torch.Tensor | None,
    cache: torch.Tensor | None,
    padding: list[int] | tuple[int, ...],
    keep_cache_t: int,
) -> bool:
    """Predicate for :func:`wan_rmsnorm_silu_cat_pad`: a
    :func:`can_use_wan_rmsnorm_silu` input whose output dtype is ``x.dtype``, a
    dense ``channels_last_3d`` hidden state and cache, and a symmetric,
    causal-front ``padding`` as ``cat_pad_channels_last_3d`` takes."""
    if not can_use_wan_rmsnorm_silu(x, gamma, bias, conv_bias):
        return False
    # One buffer holds the conv input and the cache, so the normalized
    # frame must keep x's dtype (an fp32 affine on half-precision x does not).
    if torch.promote_types(x.dtype, gamma.dtype) != x.dtype:
        return False
    if bias is not None and bias.dtype != x.dtype:
        return False
    if len(padding) != 6:
        return False
    pw_l, pw_r, ph_t, ph_b, pt_front, pt_back = padding
    if pw_l != pw_r or ph_t != ph_b or pt_back != 0:
        return False
    bsz, channels, t_size, h_size, w_size = x.shape
    if x.stride() != (
        t_size * h_size * w_size * channels,
        1,
        h_size * w_size * channels,
        w_size * channels,
        channels,
    ):
        return False
    cache_t = 0
    if cache is not None:
        if (
            cache.dim() != 5
            or cache.dtype != x.dtype
            or cache.device != x.device
            or cache.shape[0] != bsz
            or cache.shape[1] != channels
            or cache.shape[3:] != (h_size, w_size)
        ):
            return False
        cache_t = cache.shape[2]
        if cache.stride() != (
            cache_t * h_size * w_size * channels,
            1,
            h_size * w_size * channels,
            w_size * channels,
            channels,
        ):
            return False
    if pt_front - cache_t < 0:
        return False
    out_t = pt_front + t_size
    out_h = h_size + 2 * ph_t
    out_w = w_size + 2 * pw_l
    keep_t = min(keep_cache_t, out_t)
    if bsz * channels * out_t * out_h * out_w > _MAX_INT32 * 4:
        return False
    if keep_t > 0 and bsz * channels * keep_t * h_size * w_size > _MAX_INT32 * 4:
        return False
    return True


def wan_rmsnorm_silu_cat_pad(
    x: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None = None,
    rms_scale: float | None = None,
    eps: float = 1e-12,
    conv_bias: torch.Tensor | None = None,
    cache: torch.Tensor | None = None,
    padding: list[int] | tuple[int, ...] = (1, 1, 1, 1, 2, 0),
    keep_cache_t: int = 0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """``cat_pad_channels_last_3d(SiLU(F.normalize(x, dim=1) * scale * gamma +
    bias), cache, padding, keep_cache_t)`` in one kernel: the normalized frame
    is never materialized or re-read by the input build.

    Same arithmetic as :func:`wan_rmsnorm_silu` (hence, like it, not
    guaranteed bitwise-equal to aten), followed by a pure data movement
    identical to ``cat_pad_channels_last_3d``. Guard with
    :func:`can_use_wan_rmsnorm_silu_cat_pad` and verify against the two-kernel
    chain before relying on bit equality.
    """
    if not can_use_wan_rmsnorm_silu_cat_pad(
        x, gamma, bias, conv_bias, cache, padding, keep_cache_t
    ):
        raise ValueError("unsupported input for wan_rmsnorm_silu_cat_pad")

    bsz, channels, t_size, h_size, w_size = x.shape
    pw_l, pw_r, ph_t, ph_b, pt_front, pt_back = padding
    cache_t = 0 if cache is None else cache.shape[2]
    pad_t_zero = pt_front - cache_t
    out_t = pt_front + t_size
    out_h = h_size + 2 * ph_t
    out_w = w_size + 2 * pw_l
    keep_t = min(keep_cache_t, out_t)

    gamma = gamma.reshape(channels).contiguous()
    has_bias = bias is not None
    bias_arg = gamma if bias is None else bias.reshape(channels).contiguous()
    has_conv_bias = conv_bias is not None
    conv_bias_arg = (
        gamma
        if conv_bias is None
        else conv_bias.reshape(channels).to(x.dtype).contiguous()
    )
    if rms_scale is None:
        rms_scale = channels**0.5

    out = torch.empty(
        (bsz, channels, out_t, out_h, out_w),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.channels_last_3d,
    )
    keep_arg = out
    if keep_t > 0:
        keep_arg = torch.empty(
            (bsz, channels, keep_t, h_size, w_size),
            device=x.device,
            dtype=x.dtype,
            memory_format=torch.channels_last_3d,
        )
    cache_arg = x if cache is None else cache
    n_pixels = bsz * out_t * out_h * out_w
    block_c = triton.next_power_of_2(channels)
    rows = max(4, min(32, 4096 // block_c))
    num_warps = 8 if rows * block_c >= 2048 else 4
    with torch.get_device_module().device(x.device):
        _wan_rmsnorm_silu_cat_pad_kernel[(triton.cdiv(n_pixels, rows),)](
            x,
            gamma,
            bias_arg,
            conv_bias_arg,
            cache_arg,
            out,
            keep_arg,
            n_pixels,
            out_t,
            out_h,
            out_w,
            t_size,
            h_size,
            w_size,
            cache_t,
            pad_t_zero,
            ph_t,
            pw_l,
            keep_t,
            channels,
            float(rms_scale),
            eps,
            has_bias,
            has_conv_bias,
            cache is not None,
            keep_t > 0,
            bsz * channels * out_t * out_h * out_w >= _MAX_INT32,
            rows,
            block_c,
            num_warps=num_warps,
        )
    if keep_cache_t > 0:
        return out, keep_arg
    return out


__all__ = [
    "can_use_wan_rmsnorm_silu",
    "can_use_wan_rmsnorm_silu_cat_pad",
    "wan_rmsnorm_silu",
    "wan_rmsnorm_silu_cat_pad",
]
