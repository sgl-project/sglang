# SPDX-License-Identifier: Apache-2.0
"""Channels-last two-pass GroupNorm(+SiLU) Triton kernels.

Relationship to ``group_norm_silu.py`` (``triton_group_norm_silu``): that
kernel serves the general NCHW-contiguous case (any channels-per-group, any
ndim, always applies SiLU) and keeps backing ``apply_group_norm_silu`` for
the HunyuanVAE / latent-upsampler paths. This module is a complementary
kernel for the channels_last VAE decoder fast path with a different contract:

- activations whose channel dim is innermost ((N, H, W, C) channels_last
  views or (N, L, C) rows) are normalized without any layout round-trip,
  which is what makes a channels_last decoder run end-to-end without
  nchwToNhwc transposes;
- fp32 statistics, with the affine transform folded into per-(batch, channel)
  ``scale``/``shift`` in a separate finalize kernel, so the apply pass is a
  pure elementwise kernel;
- optional conv-bias epilogue fusion (bit-exact ``(x + conv_bias).to(dtype)``
  rounding) and fused ``conv_bias [+ (residual + res_bias)] + partial stats``
  emission for block boundaries;
- optional SiLU epilogue (``apply_silu=False`` gives plain GroupNorm);
- supports any ``1 < C <= 2048`` divisible by ``num_groups`` (both power-of-two
  channel widths such as 128/256/512 and non-power-of-two widths such as
  96/192/384, with zero mask overhead when ``C`` and ``C // num_groups`` are
  powers of two). Support is a predicate (``can_use_group_norm_silu_4d`` /
  ``can_use_group_norm_silu_rows``); the kernels raise on an unsupported
  input rather than silently returning ``None``.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_MAX_CHANNELS = 2048


def _gn_chunk_config(rows: int, c: int) -> tuple[int, int, int]:
    c_pad = triton.next_power_of_2(c)
    block_r = max(1, 8192 // c_pad)
    rows_per_prog = block_r * 32
    nchunks = triton.cdiv(rows, rows_per_prog)
    return block_r, rows_per_prog, nchunks


@triton.jit
def _gn_partial_rows_kernel(
    x_ptr,
    conv_bias_ptr,
    res_ptr,
    res_bias_ptr,
    out_ptr,
    psum_ptr,
    psq_ptr,
    rows,
    rows_per_prog,
    C: tl.constexpr,
    C_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_CONV_BIAS: tl.constexpr,
    HAS_RES: tl.constexpr,
    HAS_RES_BIAS: tl.constexpr,
    WRITE_OUT: tl.constexpr,
):
    # x is (N, rows, C) with C innermost-contiguous (channels_last view).
    C_MASK: tl.constexpr = C != C_PAD
    chunk = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1).to(tl.int64)
    nchunks = tl.num_programs(0)
    row0 = chunk * rows_per_prog
    cols = tl.arange(0, C_PAD)
    if C_MASK:
        cm = cols < C
    acc_s = tl.zeros((C_PAD,), tl.float32)
    acc_q = tl.zeros((C_PAD,), tl.float32)
    if HAS_CONV_BIAS:
        if C_MASK:
            cb = tl.load(conv_bias_ptr + cols, mask=cm, other=0.0).to(tl.float32)
        else:
            cb = tl.load(conv_bias_ptr + cols).to(tl.float32)
    if HAS_RES_BIAS:
        if C_MASK:
            rb = tl.load(res_bias_ptr + cols, mask=cm, other=0.0).to(tl.float32)
        else:
            rb = tl.load(res_bias_ptr + cols).to(tl.float32)
    x_base = x_ptr + n * rows * C
    if HAS_RES:
        r_base = res_ptr + n * rows * C
    if WRITE_OUT:
        o_base = out_ptr + n * rows * C
    for r_off in range(0, rows_per_prog, BLOCK_R):
        rs = row0 + r_off + tl.arange(0, BLOCK_R)
        m = rs < rows
        if C_MASK:
            mask_2d = m[:, None] & cm[None, :]
        else:
            mask_2d = m[:, None]
        offs = rs[:, None] * C + cols[None, :]
        x = tl.load(
            x_base + offs,
            mask=mask_2d,
            other=0.0,
        ).to(tl.float32)
        if HAS_CONV_BIAS:
            # Match aten / conv_bias_epilogue rounding: (x + cb).to(x_dtype)
            # and optional second rounding after adding (residual + res_bias).
            x_d = (x + cb[None, :]).to(x_ptr.dtype.element_ty)
            if HAS_RES:
                r = tl.load(r_base + offs, mask=mask_2d, other=0.0).to(tl.float32)
                if HAS_RES_BIAS:
                    r = (r + rb[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)
                x_d = (x_d.to(tl.float32) + r).to(x_ptr.dtype.element_ty)
            if WRITE_OUT:
                tl.store(o_base + offs, x_d, mask=mask_2d)
            x = tl.where(mask_2d, x_d.to(tl.float32), 0.0)
        acc_s += tl.sum(x, 0)
        acc_q += tl.sum(x * x, 0)
    out_off = (n * nchunks + chunk) * C + cols
    if C_MASK:
        tl.store(psum_ptr + out_off, acc_s, mask=cm)
        tl.store(psq_ptr + out_off, acc_q, mask=cm)
    else:
        tl.store(psum_ptr + out_off, acc_s)
        tl.store(psq_ptr + out_off, acc_q)


@triton.jit
def _gn_finalize_kernel(
    psum_ptr,
    psq_ptr,
    w_ptr,
    b_ptr,
    ss_ptr,
    nchunks,
    group_numel,
    eps,
    C,
    CPG: tl.constexpr,
    CPG_PAD: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    CPG_MASK: tl.constexpr = CPG != CPG_PAD
    g = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1).to(tl.int64)
    local_c = tl.arange(0, CPG_PAD)
    cols = g * CPG + local_c
    if CPG_MASK:
        cm = local_c < CPG
    s = tl.zeros((), tl.float32)
    q = tl.zeros((), tl.float32)
    for k0 in range(0, nchunks, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        m = ks < nchunks
        if CPG_MASK:
            mask_2d = m[:, None] & cm[None, :]
        else:
            mask_2d = m[:, None]
        offs = (n * nchunks + ks)[:, None] * C + cols[None, :]
        s += tl.sum(tl.load(psum_ptr + offs, mask=mask_2d, other=0.0))
        q += tl.sum(tl.load(psq_ptr + offs, mask=mask_2d, other=0.0))
    mean = s / group_numel
    var = q / group_numel - mean * mean
    var = tl.maximum(var, 0.0)
    rstd = tl.rsqrt(var + eps)
    if CPG_MASK:
        w = tl.load(w_ptr + cols, mask=cm, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + cols, mask=cm, other=0.0).to(tl.float32)
    else:
        w = tl.load(w_ptr + cols).to(tl.float32)
        b = tl.load(b_ptr + cols).to(tl.float32)
    scale = w * rstd
    shift = b - mean * scale
    if CPG_MASK:
        tl.store(ss_ptr + n * 2 * C + cols, scale, mask=cm)
        tl.store(ss_ptr + (n * 2 + 1) * C + cols, shift, mask=cm)
    else:
        tl.store(ss_ptr + n * 2 * C + cols, scale)
        tl.store(ss_ptr + (n * 2 + 1) * C + cols, shift)


@triton.jit
def _gn_apply_rows_kernel(
    x_ptr,
    conv_bias_ptr,
    ss_ptr,
    y_ptr,
    rows,
    C: tl.constexpr,
    C_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SILU: tl.constexpr,
    HAS_CONV_BIAS: tl.constexpr,
):
    C_MASK: tl.constexpr = C != C_PAD
    pid = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, C_PAD)
    if C_MASK:
        cm = cols < C
        scale = tl.load(ss_ptr + n * 2 * C + cols, mask=cm, other=0.0)
        shift = tl.load(ss_ptr + (n * 2 + 1) * C + cols, mask=cm, other=0.0)
        if HAS_CONV_BIAS:
            cb = tl.load(conv_bias_ptr + cols, mask=cm, other=0.0).to(tl.float32)
    else:
        scale = tl.load(ss_ptr + n * 2 * C + cols)
        shift = tl.load(ss_ptr + (n * 2 + 1) * C + cols)
        if HAS_CONV_BIAS:
            cb = tl.load(conv_bias_ptr + cols).to(tl.float32)
    rs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    m = rs < rows
    if C_MASK:
        mask_2d = m[:, None] & cm[None, :]
    else:
        mask_2d = m[:, None]
    offs = n * rows * C + rs[:, None] * C + cols[None, :]
    x = tl.load(x_ptr + offs, mask=mask_2d, other=0.0).to(tl.float32)
    if HAS_CONV_BIAS:
        x = (x + cb[None, :]).to(x_ptr.dtype.element_ty).to(tl.float32)
    y = x * scale[None, :] + shift[None, :]
    if SILU:
        y = y * tl.sigmoid(y)
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask_2d)


def _gn_silu_rows(
    x3: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
    apply_silu: bool,
    *,
    conv_bias: torch.Tensor | None = None,
    precomputed_stats: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """x3: (N, R, C) contiguous with C innermost. Returns same-shape tensor."""
    n_batch, rows, c = x3.shape
    c_pad = triton.next_power_of_2(c)
    cpg = c // num_groups
    cpg_pad = triton.next_power_of_2(cpg)
    block_r, rows_per_prog, nchunks = _gn_chunk_config(rows, c)
    has_cb = conv_bias is not None
    cb_buf = conv_bias.reshape(-1).to(x3.dtype).contiguous() if has_cb else x3
    with torch.get_device_module().device(x3.device):
        if precomputed_stats is not None and not has_cb:
            psum, psq, saved_nchunks = precomputed_stats
            if saved_nchunks != nchunks or psum.shape != (n_batch, nchunks, c):
                precomputed_stats = None
        if precomputed_stats is None or has_cb:
            psum = torch.empty(
                (n_batch, nchunks, c), device=x3.device, dtype=torch.float32
            )
            psq = torch.empty_like(psum)
            _gn_partial_rows_kernel[(nchunks, n_batch)](
                x3,
                cb_buf,
                x3,
                x3,
                x3,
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
                num_warps=4,
            )
        ss = torch.empty((n_batch, 2, c), device=x3.device, dtype=torch.float32)
        block_k = max(1, min(4096 // cpg_pad, triton.next_power_of_2(nchunks)))
        _gn_finalize_kernel[(num_groups, n_batch)](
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
            CPG_PAD=cpg_pad,
            BLOCK_K=block_k,
            num_warps=4,
        )
        y3 = x3 if inplace else torch.empty_like(x3)
        _gn_apply_rows_kernel[(triton.cdiv(rows, block_r), n_batch)](
            x3,
            cb_buf,
            ss,
            y3,
            rows,
            C=c,
            C_PAD=c_pad,
            BLOCK_R=block_r,
            SILU=apply_silu,
            HAS_CONV_BIAS=has_cb,
            num_warps=4,
        )
    return y3


def _twopass_supported(x, weight, bias, num_groups) -> bool:
    """Tensor-level support check shared by the 4D and rows entry points."""
    if not (x.is_cuda and x.numel() > 0 and not torch.is_grad_enabled()):
        return False
    if x.requires_grad or x.dtype not in _SUPPORTED_DTYPES:
        return False
    if weight is None or bias is None:
        return False
    c = x.shape[1] if x.dim() == 4 else x.shape[-1]
    if weight.shape != (c,) or bias.shape != (c,):
        return False
    if not (
        weight.device == bias.device == x.device
        and weight.dtype == bias.dtype == x.dtype
        and weight.is_contiguous()
        and bias.is_contiguous()
    ):
        return False
    if num_groups < 1 or c % num_groups != 0:
        return False
    return c <= _MAX_CHANNELS


def _conv_bias_ok(x: torch.Tensor, conv_bias: torch.Tensor | None) -> bool:
    if conv_bias is None:
        return True
    c = x.shape[1] if x.dim() == 4 else x.shape[-1]
    return (
        isinstance(conv_bias, torch.Tensor)
        and conv_bias.is_cuda
        and conv_bias.device == x.device
        and conv_bias.numel() == c
        and (conv_bias.dtype == x.dtype or conv_bias.dtype == torch.float32)
    )


def can_use_group_norm_silu_4d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    *,
    conv_bias: torch.Tensor | None = None,
) -> bool:
    """Whether :func:`group_norm_silu_4d` supports this channels_last input."""
    if (
        x.dim() != 4
        or not _twopass_supported(x, weight, bias, num_groups)
        or not _conv_bias_ok(x, conv_bias)
    ):
        return False
    _, c, h, w = x.shape
    # c > 1 and a non-trivial spatial extent make the channels_last check
    # unambiguous (degenerate shapes are contiguous in both formats).
    return (
        c > 1
        and (h > 1 or w > 1)
        and x.is_contiguous(memory_format=torch.channels_last)
    )


def can_use_group_norm_silu_rows(
    x3: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
) -> bool:
    """Whether :func:`group_norm_silu_rows` supports this (N, L, C) input."""
    return (
        x3.dim() == 3
        and x3.is_contiguous()
        and _twopass_supported(x3, weight, bias, num_groups)
    )


def group_norm_silu_4d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
    apply_silu: bool = True,
    *,
    conv_bias: torch.Tensor | None = None,
    precomputed_stats: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    inplace: bool = False,
) -> torch.Tensor:
    """Fused GroupNorm(+SiLU) for a channels_last 4D (N, C, H, W) activation.

    Runs the rows kernel on the free (N, H*W, C) view (no layout copy) and
    preserves the channels_last output layout.  Guard with
    :func:`can_use_group_norm_silu_4d`.
    """
    if not can_use_group_norm_silu_4d(x, weight, bias, num_groups, conv_bias=conv_bias):
        raise ValueError("unsupported input for group_norm_silu_4d")
    n_batch, c, h, w = x.shape
    x3 = x.permute(0, 2, 3, 1).reshape(n_batch, h * w, c)
    y3 = _gn_silu_rows(
        x3,
        weight,
        bias,
        num_groups,
        eps,
        apply_silu,
        conv_bias=conv_bias,
        precomputed_stats=precomputed_stats,
        inplace=inplace,
    )
    if inplace:
        return x
    return y3.reshape(n_batch, h, w, c).permute(0, 3, 1, 2)


def group_norm_silu_rows(
    x3: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
    apply_silu: bool = True,
    *,
    precomputed_stats: tuple[torch.Tensor, torch.Tensor, int] | None = None,
) -> torch.Tensor:
    """Fused GroupNorm(+SiLU) over (N, L, C) rows (C = channels, innermost).

    Guard with :func:`can_use_group_norm_silu_rows`.
    """
    if not can_use_group_norm_silu_rows(x3, weight, bias, num_groups):
        raise ValueError("unsupported input for group_norm_silu_rows")
    return _gn_silu_rows(
        x3,
        weight,
        bias,
        num_groups,
        eps,
        apply_silu,
        precomputed_stats=precomputed_stats,
    )


def can_use_conv_bias_epilogue_gn_stats(
    x: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor | None = None,
    res_bias: torch.Tensor | None = None,
) -> bool:
    """Whether ``conv_bias_epilogue_gn_stats`` supports this dense 4D NHWC tensor."""
    if not (
        isinstance(x, torch.Tensor)
        and x.is_cuda
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and not x.requires_grad
        and x.dim() == 4
        and x.numel() > 0
        and x.dtype in _SUPPORTED_DTYPES
        and _conv_bias_ok(x, bias)
    ):
        return False
    n, c, h, w = x.shape
    if not (
        c > 1
        and (h > 1 or w > 1)
        and c <= _MAX_CHANNELS
        and x.stride() == (h * w * c, 1, w * c, c)
    ):
        return False
    if res_bias is not None and (residual is None or not _conv_bias_ok(x, res_bias)):
        return False
    if residual is not None:
        if not (
            isinstance(residual, torch.Tensor)
            and residual.device == x.device
            and residual.dtype == x.dtype
            and not residual.requires_grad
            and residual.shape == x.shape
            and residual.stride() == x.stride()
        ):
            return False
    return True


def conv_bias_epilogue_gn_stats(
    x: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor | None = None,
    *,
    res_bias: torch.Tensor | None = None,
    inplace: bool = True,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int]]:
    """Fuse ``x = (x + bias) [+ (residual + res_bias)]`` with GroupNorm Pass-1 stats.

    Bit-identical to ``conv_bias_epilogue`` (on residual if ``res_bias`` is
    given, then on ``x`` with ``bias`` and ``residual``) followed by
    ``_gn_partial_rows_kernel``, eliminating full HBM read/write passes on
    block boundaries and shortcut convolutions.
    """
    if not can_use_conv_bias_epilogue_gn_stats(x, bias, residual, res_bias):
        raise ValueError("unsupported input for conv_bias_epilogue_gn_stats")
    n_batch, c, h, w = x.shape
    c_pad = triton.next_power_of_2(c)
    rows = h * w
    block_r, rows_per_prog, nchunks = _gn_chunk_config(rows, c)
    x3 = x.permute(0, 2, 3, 1).reshape(n_batch, rows, c)
    has_res = residual is not None
    r3 = residual.permute(0, 2, 3, 1).reshape(n_batch, rows, c) if has_res else x3
    out = x if inplace else torch.empty_like(x)
    o3 = out.permute(0, 2, 3, 1).reshape(n_batch, rows, c)
    cb_buf = bias.reshape(-1).to(x.dtype).contiguous()
    has_rb = res_bias is not None
    rb_buf = res_bias.reshape(-1).to(x.dtype).contiguous() if has_rb else cb_buf
    psum = torch.empty((n_batch, nchunks, c), device=x.device, dtype=torch.float32)
    psq = torch.empty_like(psum)
    with torch.get_device_module().device(x.device):
        _gn_partial_rows_kernel[(nchunks, n_batch)](
            x3,
            cb_buf,
            r3,
            rb_buf,
            o3,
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
            num_warps=4,
        )
    return out, (psum, psq, nchunks)


__all__ = [
    "can_use_conv_bias_epilogue_gn_stats",
    "can_use_group_norm_silu_4d",
    "can_use_group_norm_silu_rows",
    "conv_bias_epilogue_gn_stats",
    "group_norm_silu_4d",
    "group_norm_silu_rows",
]
