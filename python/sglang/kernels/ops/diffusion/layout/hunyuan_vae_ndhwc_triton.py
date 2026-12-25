# SPDX-License-Identifier: Apache-2.0
"""Channels-last 3D (NDHWC) fused Triton kernels for causal 3D VAE decoders.

Eliminates NCHW<->NDHWC layout thrashing, standalone 3D replicate padding,
FP32-upcast 3D nearest-neighbor upsampling, and unfused conv bias/residual
passes inside ``AutoencoderKLHunyuanVideo`` (``HunyuanVideoDecoder3D``):

- :func:`causal_replicate_pad3d_ndhwc`: causal replicate pad ``(1,1,1,1,2,0)``
  directly on dense ``channels_last_3d`` tensors (bit-exact vs ``F.pad``).
- :func:`group_norm_silu_causal_replicate_pad3d_ndhwc`: two-pass FP32-stats
  GroupNorm + SiLU + causal replicate pad ``(1,1,1,1,2,0)`` (with optional
  fused ``conv_bias`` and optional ``precomputed_stats`` from the previous
  block boundary) writing directly into the padded ``channels_last_3d`` input
  for the next ``Conv3d``.
- :func:`conv_bias_epilogue_gn_stats_5d`: fuses 5D ``channels_last_3d``
  ``(x + bias) [+ (residual + res_bias)]`` with Pass-1 GroupNorm partial stats
  (reusing ``_gn_partial_rows_kernel``).
- :func:`causal_nearest_upsample3d_pad_ndhwc`: fuses HunyuanVideo causal
  nearest upsample (first frame spatial-only, remaining frames temporal+spatial)
  with ``(1,1,1,1,2,0)`` causal replicate padding into one native-dtype kernel
  (bit-exact vs ``split + F.interpolate + cat + F.pad``).
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.ops.diffusion.norm.group_norm_silu_twopass_triton import (
    _gn_chunk_config,
    _gn_finalize_kernel,
    _gn_partial_rows_kernel,
)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_CHANNELS = 2048


def _dense_ndhwc(x: torch.Tensor) -> bool:
    if x.dim() != 5:
        return False
    _, c, d, h, w = x.shape
    return c > 1 and x.stride() == (d * h * w * c, 1, h * w * c, w * c, c)


def _bias_ok(x: torch.Tensor, bias: torch.Tensor) -> bool:
    return (
        isinstance(bias, torch.Tensor)
        and bias.is_cuda
        and bias.device == x.device
        and bias.numel() == x.shape[1]
        and (bias.dtype == x.dtype or bias.dtype == torch.float32)
    )


def _block_w_for_channels(c_pad: int, *, upsample: bool = False) -> int:
    if upsample:
        return 32 if c_pad <= 256 else 16
    if c_pad <= 128:
        return 32
    if c_pad <= 256:
        return 16
    return 8


@triton.jit
def _causal_rep_pad3d_ndhwc_kernel(
    x_ptr,
    out_ptr,
    D,
    H,
    W,
    DP,
    HP,
    WP,
    C: tl.constexpr,
    C_PAD: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    C_MASK: tl.constexpr = C != C_PAD
    pid_w = tl.program_id(0)
    hp = tl.program_id(1)
    dp_n = tl.program_id(2)
    n = dp_n // DP
    dp = dp_n - n * DP

    d = tl.maximum(dp - 2, 0)
    h = tl.minimum(tl.maximum(hp - 1, 0), H - 1)
    wps = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    wm = wps < WP
    ws = tl.minimum(tl.maximum(wps - 1, 0), W - 1)
    cols = tl.arange(0, C_PAD)
    if C_MASK:
        mask = wm[:, None] & (cols < C)[None, :]
    else:
        mask = wm[:, None]

    src_base = ((n.to(tl.int64) * D + d) * H + h) * W
    dst_base = ((n.to(tl.int64) * DP + dp) * HP + hp) * WP
    vals = tl.load(
        x_ptr + (src_base + ws.to(tl.int64))[:, None] * C + cols[None, :],
        mask=mask,
        other=0.0,
    )
    tl.store(
        out_ptr + (dst_base + wps.to(tl.int64))[:, None] * C + cols[None, :],
        vals,
        mask=mask,
    )


@triton.jit
def _gn_apply_silu_causal_rep_pad3d_ndhwc_kernel(
    x_ptr,
    conv_bias_ptr,
    ss_ptr,
    out_ptr,
    D,
    H,
    W,
    DP,
    HP,
    WP,
    C: tl.constexpr,
    C_PAD: tl.constexpr,
    BLOCK_W: tl.constexpr,
    HAS_CONV_BIAS: tl.constexpr,
):
    C_MASK: tl.constexpr = C != C_PAD
    pid_w = tl.program_id(0)
    hp = tl.program_id(1)
    dp_n = tl.program_id(2)
    n = dp_n // DP
    dp = dp_n - n * DP

    d = tl.maximum(dp - 2, 0)
    h = tl.minimum(tl.maximum(hp - 1, 0), H - 1)
    wps = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    wm = wps < WP
    ws = tl.minimum(tl.maximum(wps - 1, 0), W - 1)
    cols = tl.arange(0, C_PAD)
    n64 = n.to(tl.int64)
    if C_MASK:
        cm = cols < C
        mask = wm[:, None] & cm[None, :]
        sc = tl.load(ss_ptr + (n64 * 2) * C + cols, mask=cm, other=0.0)
        sh = tl.load(ss_ptr + (n64 * 2 + 1) * C + cols, mask=cm, other=0.0)
    else:
        mask = wm[:, None]
        sc = tl.load(ss_ptr + (n64 * 2) * C + cols)
        sh = tl.load(ss_ptr + (n64 * 2 + 1) * C + cols)

    src_base = ((n64 * D + d) * H + h) * W
    dst_base = ((n64 * DP + dp) * HP + hp) * WP
    x = tl.load(
        x_ptr + (src_base + ws.to(tl.int64))[:, None] * C + cols[None, :],
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    if HAS_CONV_BIAS:
        if C_MASK:
            cb = tl.load(conv_bias_ptr + cols, mask=cm, other=0.0).to(tl.float32)
        else:
            cb = tl.load(conv_bias_ptr + cols).to(tl.float32)
        x = (x + cb[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)

    y = x * sc[None, :] + sh[None, :]
    y = y * tl.sigmoid(y)
    tl.store(
        out_ptr + (dst_base + wps.to(tl.int64))[:, None] * C + cols[None, :],
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _causal_upsample3d_rep_pad3d_ndhwc_kernel(
    x_ptr,
    out_ptr,
    D,
    H,
    W,
    DP,
    HP,
    WP,
    H_UP,
    W_UP,
    FT: tl.constexpr,
    FH: tl.constexpr,
    FW: tl.constexpr,
    C: tl.constexpr,
    C_PAD: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    C_MASK: tl.constexpr = C != C_PAD
    pid_w = tl.program_id(0)
    hp = tl.program_id(1)
    dp_n = tl.program_id(2)
    n = dp_n // DP
    dp = dp_n - n * DP

    t_up = tl.maximum(dp - 2, 0)
    if FT == 1:
        t_src = t_up
    else:
        t_src = tl.where(t_up == 0, 0, 1 + (t_up - 1) // FT)
    h_src = tl.minimum(tl.maximum(hp - 1, 0), H_UP - 1) // FH

    wps = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    wm = wps < WP
    w_src = tl.minimum(tl.maximum(wps - 1, 0), W_UP - 1) // FW
    cols = tl.arange(0, C_PAD)
    if C_MASK:
        mask = wm[:, None] & (cols < C)[None, :]
    else:
        mask = wm[:, None]

    src_base = ((n.to(tl.int64) * D + t_src) * H + h_src) * W
    dst_base = ((n.to(tl.int64) * DP + dp) * HP + hp) * WP
    vals = tl.load(
        x_ptr + (src_base + w_src.to(tl.int64))[:, None] * C + cols[None, :],
        mask=mask,
        other=0.0,
    )
    tl.store(
        out_ptr + (dst_base + wps.to(tl.int64))[:, None] * C + cols[None, :],
        vals,
        mask=mask,
    )


def can_use_causal_replicate_pad3d_ndhwc(x: torch.Tensor) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and not torch.compiler.is_compiling()
        and not (torch.is_grad_enabled() and x.requires_grad)
        and x.dim() == 5
        and x.numel() > 0
        and x.dtype in _SUPPORTED_DTYPES
        and _dense_ndhwc(x)
        and 1 < x.shape[1] <= _MAX_CHANNELS
    )


def causal_replicate_pad3d_ndhwc(x: torch.Tensor) -> torch.Tensor:
    """Apply causal replicate pad ``(1, 1, 1, 1, 2, 0)`` on dense NDHWC 5D tensor."""
    if not can_use_causal_replicate_pad3d_ndhwc(x):
        raise ValueError(
            f"unsupported input for causal_replicate_pad3d_ndhwc: "
            f"shape={tuple(x.shape)} strides={tuple(x.stride())} dtype={x.dtype}"
        )
    n, c, d, h, w = x.shape
    dp, hp, wp = d + 2, h + 2, w + 2
    out = torch.empty(
        (n, c, dp, hp, wp),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.channels_last_3d,
    )
    c_pad = triton.next_power_of_2(c)
    bw = _block_w_for_channels(c_pad)
    with torch.get_device_module().device(x.device):
        _causal_rep_pad3d_ndhwc_kernel[(triton.cdiv(wp, bw), hp, n * dp)](
            x,
            out,
            d,
            h,
            w,
            dp,
            hp,
            wp,
            C=c,
            C_PAD=c_pad,
            BLOCK_W=bw,
        )
    return out


def can_use_group_norm_silu_causal_replicate_pad3d_ndhwc(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    *,
    conv_bias: torch.Tensor | None = None,
) -> bool:
    if not (
        can_use_causal_replicate_pad3d_ndhwc(x)
        and isinstance(weight, torch.Tensor)
        and isinstance(bias, torch.Tensor)
        and weight.is_cuda
        and bias.is_cuda
        and weight.device == x.device
        and bias.device == x.device
        and weight.shape == (x.shape[1],)
        and bias.shape == (x.shape[1],)
        and weight.is_contiguous()
        and bias.is_contiguous()
        and num_groups > 0
        and x.shape[1] % num_groups == 0
    ):
        return False
    if conv_bias is not None and not _bias_ok(x, conv_bias):
        return False
    return True


def group_norm_silu_causal_replicate_pad3d_ndhwc(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
    *,
    conv_bias: torch.Tensor | None = None,
    precomputed_stats: tuple[torch.Tensor, torch.Tensor, int] | None = None,
) -> torch.Tensor:
    """Fused GroupNorm + SiLU + causal replicate pad ``(1, 1, 1, 1, 2, 0)`` on NDHWC."""
    if not can_use_group_norm_silu_causal_replicate_pad3d_ndhwc(
        x, weight, bias, num_groups, conv_bias=conv_bias
    ):
        raise ValueError(
            "unsupported input for group_norm_silu_causal_replicate_pad3d_ndhwc"
        )
    n, c, d, h, w = x.shape
    rows = d * h * w
    c_pad = triton.next_power_of_2(c)
    has_cb = conv_bias is not None
    cb_buf = conv_bias.reshape(-1).to(x.dtype).contiguous() if has_cb else x
    with torch.get_device_module().device(x.device):
        if precomputed_stats is not None:
            psum, psq, nchunks = precomputed_stats
        else:
            block_r, rows_per_prog, nchunks = _gn_chunk_config(rows, c)
            psum = torch.empty((n, nchunks, c), device=x.device, dtype=torch.float32)
            psq = torch.empty_like(psum)
            _gn_partial_rows_kernel[(nchunks, n)](
                x,
                cb_buf,
                x,
                cb_buf,
                x,
                psum,
                psq,
                rows,
                rows_per_prog,
                C=c,
                C_PAD=c_pad,
                BLOCK_R=block_r,
                HAS_CONV_BIAS=has_cb,
                HAS_RES=False,
                HAS_RES_BIAS=False,
                WRITE_OUT=False,
            )

        ss = torch.empty((n, 2, c), device=x.device, dtype=torch.float32)
        cpg = c // num_groups
        block_k = min(128, triton.next_power_of_2(nchunks))
        _gn_finalize_kernel[(num_groups, n)](
            psum,
            psq,
            weight,
            bias,
            ss,
            nchunks,
            rows * cpg,
            eps,
            c,
            CPG=cpg,
            CPG_PAD=triton.next_power_of_2(cpg),
            BLOCK_K=block_k,
            num_warps=4,
        )

        dp, hp, wp = d + 2, h + 2, w + 2
        out = torch.empty(
            (n, c, dp, hp, wp),
            device=x.device,
            dtype=x.dtype,
            memory_format=torch.channels_last_3d,
        )
        bw = _block_w_for_channels(c_pad)
        _gn_apply_silu_causal_rep_pad3d_ndhwc_kernel[(triton.cdiv(wp, bw), hp, n * dp)](
            x,
            cb_buf,
            ss,
            out,
            d,
            h,
            w,
            dp,
            hp,
            wp,
            C=c,
            C_PAD=c_pad,
            BLOCK_W=bw,
            HAS_CONV_BIAS=has_cb,
            num_warps=4,
        )
    return out


def can_use_conv_bias_epilogue_gn_stats_5d(
    x: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor | None = None,
    res_bias: torch.Tensor | None = None,
) -> bool:
    if not (
        can_use_causal_replicate_pad3d_ndhwc(x)
        and _bias_ok(x, bias)
        and (
            residual is None
            or (
                isinstance(residual, torch.Tensor)
                and residual.device == x.device
                and residual.dtype == x.dtype
                and residual.shape == x.shape
                and residual.stride() == x.stride()
                and not (torch.is_grad_enabled() and residual.requires_grad)
            )
        )
    ):
        return False
    if res_bias is not None and (residual is None or not _bias_ok(residual, res_bias)):
        return False
    return True


def conv_bias_epilogue_gn_stats_5d(
    x: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    res_bias: torch.Tensor | None = None,
    inplace: bool = True,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int]]:
    """Fuse 5D NDHWC ``(x + bias) [+ (residual + res_bias)]`` with GN Pass-1 stats."""
    if not can_use_conv_bias_epilogue_gn_stats_5d(x, bias, residual, res_bias):
        raise ValueError("unsupported input for conv_bias_epilogue_gn_stats_5d")
    n, c, d, h, w = x.shape
    rows = d * h * w
    c_pad = triton.next_power_of_2(c)
    block_r, rows_per_prog, nchunks = _gn_chunk_config(rows, c)
    has_res = residual is not None
    has_rb = res_bias is not None
    out = x if inplace else torch.empty_like(x)
    cb_buf = bias.reshape(-1).to(x.dtype).contiguous()
    rb_buf = res_bias.reshape(-1).to(x.dtype).contiguous() if has_rb else cb_buf
    psum = torch.empty((n, nchunks, c), device=x.device, dtype=torch.float32)
    psq = torch.empty_like(psum)
    with torch.get_device_module().device(x.device):
        _gn_partial_rows_kernel[(nchunks, n)](
            x,
            cb_buf,
            residual if has_res else x,
            rb_buf,
            out,
            psum,
            psq,
            rows,
            rows_per_prog,
            C=c,
            C_PAD=c_pad,
            BLOCK_R=block_r,
            HAS_CONV_BIAS=True,
            HAS_RES=has_res,
            HAS_RES_BIAS=has_rb,
            WRITE_OUT=True,
        )
    return out, (psum, psq, nchunks)


def can_use_causal_nearest_upsample3d_pad_ndhwc(
    x: torch.Tensor, upsample_factor: tuple[int, ...]
) -> bool:
    if not can_use_causal_replicate_pad3d_ndhwc(x):
        return False
    if not isinstance(upsample_factor, (tuple, list)) or len(upsample_factor) != 3:
        return False
    ft, fh, fw = upsample_factor
    return (
        isinstance(ft, int)
        and isinstance(fh, int)
        and isinstance(fw, int)
        and not isinstance(ft, bool)
        and not isinstance(fh, bool)
        and not isinstance(fw, bool)
        and ft >= 1
        and fh >= 1
        and fw >= 1
    )


def causal_nearest_upsample3d_pad_ndhwc(
    x: torch.Tensor, upsample_factor: tuple[int, int, int]
) -> torch.Tensor:
    """Fused HunyuanVideo causal nearest upsample + causal replicate pad ``(1,1,1,1,2,0)``."""
    if not can_use_causal_nearest_upsample3d_pad_ndhwc(x, upsample_factor):
        raise ValueError(
            "unsupported input for causal_nearest_upsample3d_pad_ndhwc: "
            f"shape={tuple(x.shape)} factor={upsample_factor}"
        )
    n, c, d, h, w = x.shape
    ft, fh, fw = upsample_factor
    d_up = 1 + (d - 1) * ft
    h_up = h * fh
    w_up = w * fw
    dp, hp, wp = d_up + 2, h_up + 2, w_up + 2
    out = torch.empty(
        (n, c, dp, hp, wp),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.channels_last_3d,
    )
    c_pad = triton.next_power_of_2(c)
    bw = _block_w_for_channels(c_pad, upsample=True)
    with torch.get_device_module().device(x.device):
        _causal_upsample3d_rep_pad3d_ndhwc_kernel[(triton.cdiv(wp, bw), hp, n * dp)](
            x,
            out,
            d,
            h,
            w,
            dp,
            hp,
            wp,
            h_up,
            w_up,
            FT=ft,
            FH=fh,
            FW=fw,
            C=c,
            C_PAD=c_pad,
            BLOCK_W=bw,
            num_warps=8,
        )
    return out
