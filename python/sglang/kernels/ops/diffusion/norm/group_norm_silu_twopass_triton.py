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
- fp32 centered Chan/Welford statistics, storing per-(batch, channel)
  ``mean``/``scale``/``bias`` in a separate finalize kernel and centering
  ``x - mean`` in the elementwise apply pass so large-offset activations do
  not suffer catastrophic cancellation;
- optional SiLU epilogue (``apply_silu=False`` gives plain GroupNorm);
- restricted static shapes: power-of-two ``C <= 2048`` that ``num_groups``
  divides.  Support is a predicate (``can_use_group_norm_silu_4d`` /
  ``can_use_group_norm_silu_rows``); the kernels raise on an unsupported
  input rather than silently returning ``None``.
"""

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_MAX_CHANNELS = 2048


@triton.jit
def _gn_partial_rows_kernel(
    x_ptr,
    pmean_ptr,
    pm2_ptr,
    rows,
    rows_per_prog,
    C: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    # x is (N, rows, C) with C innermost-contiguous (channels_last view).
    # Maintain anchor-shifted per-channel Chan/Welford (count, mean, m2) across
    # blocks in a single DRAM pass so large means avoid E[x^2] - E[x]^2
    # catastrophic cancellation and constant-input rounding drift.
    chunk = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1).to(tl.int64)
    nchunks = tl.num_programs(0)
    row0 = chunk * rows_per_prog
    cols = tl.arange(0, C)
    x_base = x_ptr + n * rows * C
    anchor = tl.load(x_base + row0 * C + cols).to(tl.float32)
    cnt = tl.zeros((), tl.float32)
    mean = tl.zeros((C,), tl.float32)
    m2 = tl.zeros((C,), tl.float32)
    for r_off in range(0, rows_per_prog, BLOCK_R):
        rs = row0 + r_off + tl.arange(0, BLOCK_R)
        m = rs < rows
        block_cnt = tl.sum(m.to(tl.float32))
        if block_cnt > 0.0:
            x = tl.load(
                x_base + rs[:, None] * C + cols[None, :],
                mask=m[:, None],
                other=0.0,
            ).to(tl.float32)
            dx0 = tl.where(m[:, None], x - anchor[None, :], 0.0)
            block_mean = anchor + tl.sum(dx0, 0) / block_cnt
            dx = tl.where(m[:, None], x - block_mean[None, :], 0.0)
            block_m2 = tl.sum(dx * dx, 0)
            new_cnt = cnt + block_cnt
            delta = block_mean - mean
            mean = tl.where(
                cnt == 0.0, block_mean, mean + delta * (block_cnt / new_cnt)
            )
            m2 = m2 + block_m2 + delta * delta * (cnt * block_cnt / new_cnt)
            cnt = new_cnt
    out_off = (n * nchunks + chunk) * C + cols
    tl.store(pmean_ptr + out_off, mean)
    tl.store(pm2_ptr + out_off, m2)


@triton.jit
def _gn_finalize_kernel(
    pmean_ptr,
    pm2_ptr,
    w_ptr,
    b_ptr,
    params_ptr,
    rows,
    rows_per_prog,
    nchunks,
    group_numel,
    eps,
    C,
    CPG: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    g = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1).to(tl.int64)
    cols = g * CPG + tl.arange(0, CPG)
    # Pass 1 over partial chunks: anchor-shifted group mean.
    anchor = tl.load(pmean_ptr + (n * nchunks) * C + g * CPG)
    total_diff = tl.zeros((), tl.float32)
    for k0 in range(0, nchunks, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        m = ks < nchunks
        chunk_rows = tl.minimum(
            tl.maximum(rows - ks * rows_per_prog, 0), rows_per_prog
        ).to(tl.float32)
        offs = (n * nchunks + ks)[:, None] * C + cols[None, :]
        pmean = tl.load(pmean_ptr + offs, mask=m[:, None], other=0.0)
        total_diff += tl.sum(
            tl.where(m[:, None], (pmean - anchor) * chunk_rows[:, None], 0.0)
        )
    mean = anchor + total_diff / group_numel

    # Pass 2 over partial chunks: Chan merge of within-chunk M2 +
    # between-chunk sum(chunk_rows * (pmean - mean)^2).
    m2_total = tl.zeros((), tl.float32)
    for k0 in range(0, nchunks, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        m = ks < nchunks
        chunk_rows = tl.minimum(
            tl.maximum(rows - ks * rows_per_prog, 0), rows_per_prog
        ).to(tl.float32)
        offs = (n * nchunks + ks)[:, None] * C + cols[None, :]
        pmean = tl.load(pmean_ptr + offs, mask=m[:, None], other=0.0)
        pm2 = tl.load(pm2_ptr + offs, mask=m[:, None], other=0.0)
        diff = tl.where(m[:, None], pmean - mean, 0.0)
        m2_total += tl.sum(pm2 + diff * diff * chunk_rows[:, None])

    var = m2_total / group_numel
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols).to(tl.float32)
    b = tl.load(b_ptr + cols).to(tl.float32)
    scale = w * rstd
    tl.store(params_ptr + (n * 3) * C + cols, mean)
    tl.store(params_ptr + (n * 3 + 1) * C + cols, scale)
    tl.store(params_ptr + (n * 3 + 2) * C + cols, b)


@triton.jit
def _gn_apply_rows_kernel(
    x_ptr,
    params_ptr,
    y_ptr,
    rows,
    C: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SILU: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, C)
    mean = tl.load(params_ptr + (n * 3) * C + cols)
    scale = tl.load(params_ptr + (n * 3 + 1) * C + cols)
    bias = tl.load(params_ptr + (n * 3 + 2) * C + cols)
    rs = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    m = rs < rows
    offs = n * rows * C + rs[:, None] * C + cols[None, :]
    x = tl.load(x_ptr + offs, mask=m[:, None], other=0.0).to(tl.float32)
    # Center x before multiplying by scale so large means do not cancel in
    # x * scale + (bias - mean * scale).
    y = (x - mean[None, :]) * scale[None, :] + bias[None, :]
    if SILU:
        y = y * tl.sigmoid(y)
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=m[:, None])


def _gn_silu_rows(x3, weight, bias, num_groups, eps, apply_silu):
    """x3: (N, R, C) contiguous with C innermost. Returns same-shape tensor."""
    n_batch, rows, c = x3.shape
    cpg = c // num_groups
    block_r = max(1, 8192 // c)
    rows_per_prog = block_r * 32
    nchunks = triton.cdiv(rows, rows_per_prog)
    pmean = torch.empty((n_batch, nchunks, c), device=x3.device, dtype=torch.float32)
    pm2 = torch.empty_like(pmean)
    with torch.get_device_module().device(x3.device):
        _gn_partial_rows_kernel[(nchunks, n_batch)](
            x3, pmean, pm2, rows, rows_per_prog, C=c, BLOCK_R=block_r, num_warps=4
        )
        params = torch.empty((n_batch, 3, c), device=x3.device, dtype=torch.float32)
        block_k = max(1, min(4096 // cpg, triton.next_power_of_2(nchunks)))
        _gn_finalize_kernel[(num_groups, n_batch)](
            pmean,
            pm2,
            weight,
            bias,
            params,
            rows,
            rows_per_prog,
            nchunks,
            rows * cpg,
            eps,
            c,
            CPG=cpg,
            BLOCK_K=block_k,
            num_warps=4,
        )
        y3 = torch.empty_like(x3)
        _gn_apply_rows_kernel[(triton.cdiv(rows, block_r), n_batch)](
            x3, params, y3, rows, C=c, BLOCK_R=block_r, SILU=apply_silu, num_warps=4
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
    # tl.arange needs a power-of-two C; num_groups divides it, so the
    # channels-per-group finalize block is a power of two as well.
    return triton.next_power_of_2(c) == c and c <= _MAX_CHANNELS


def can_use_group_norm_silu_4d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
) -> bool:
    """Whether :func:`group_norm_silu_4d` supports this channels_last input."""
    if x.dim() != 4 or not _twopass_supported(x, weight, bias, num_groups):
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
) -> torch.Tensor:
    """Fused GroupNorm(+SiLU) for a channels_last 4D (N, C, H, W) activation.

    Runs the rows kernel on the free (N, H*W, C) view (no layout copy) and
    preserves the channels_last output layout.  Guard with
    :func:`can_use_group_norm_silu_4d`.
    """
    if not can_use_group_norm_silu_4d(x, weight, bias, num_groups):
        raise ValueError("unsupported input for group_norm_silu_4d")
    n_batch, c, h, w = x.shape
    x3 = x.permute(0, 2, 3, 1).reshape(n_batch, h * w, c)
    y3 = _gn_silu_rows(x3, weight, bias, num_groups, eps, apply_silu)
    return y3.reshape(n_batch, h, w, c).permute(0, 3, 1, 2)


def group_norm_silu_rows(
    x3: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_groups: int,
    eps: float,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Fused GroupNorm(+SiLU) over (N, L, C) rows (C = channels, innermost).

    Guard with :func:`can_use_group_norm_silu_rows`.
    """
    if not can_use_group_norm_silu_rows(x3, weight, bias, num_groups):
        raise ValueError("unsupported input for group_norm_silu_rows")
    return _gn_silu_rows(x3, weight, bias, num_groups, eps, apply_silu)


__all__ = [
    "can_use_group_norm_silu_4d",
    "can_use_group_norm_silu_rows",
    "group_norm_silu_4d",
    "group_norm_silu_rows",
]
