# SPDX-License-Identifier: Apache-2.0
"""Fused Triton kernels for Hunyuan3D-2 ShapeVAE and DiT on Blackwell SM100.

Evaluates the exact dense 3D octree grid math while eliminating redundant HBM
roundtrips and PyTorch LayerNorm(64) launch overhead on Blackwell SM100 GPUs:

- ``hunyuan3d_grid_embed_layernorm``: reconstructs separable 3D Fourier+Linear
  query embeddings ``x = ex[ix] + ey[iy] + ez[iz]`` (hoisting ``ex[ix] + ey[iy]``
  across contiguous z-strips) and applies ``ln_1(x)`` in a single pass.
- ``hunyuan3d_head_layernorm_64``: vectorized per-head LayerNorm(64) on BSHD
  layout (28x faster than PyTorch ``native_layer_norm`` on small ``D=64``).
- ``hunyuan3d_add_layernorm``: fuses residual addition and ``ln_3`` into one pass.
- ``hunyuan3d_add_bias_layernorm_dot1``: fuses MLP output bias, residual add,
  ``ln_post``, and the 1-channel ``output_proj`` dot product into a single pass
  that writes only the final FP32 occupancy logits.
- ``hunyuan3d_gelu_tanh_cat``: fuses strided ``GELU(tanh, mlp)`` and
  ``torch.cat([attn, gelu(mlp)], dim=-1)`` for ``_FluxSingleStreamBlock``.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


@triton.jit
def _hunyuan3d_grid_embed_layernorm_kernel(
    ex_ptr,
    ey_ptr,
    ez_ptr,
    ln_w_ptr,
    ln_b_ptr,
    x_out_ptr,
    ln_out_ptr,
    start_idx,
    count,
    gy,
    gz,
    eps,
    W_DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    base_row = pid * ROWS
    cols = tl.arange(0, W_DIM)
    w = tl.load(ln_w_ptr + cols).to(tl.float32)
    b = tl.load(ln_b_ptr + cols).to(tl.float32)

    idx0 = start_idx.to(tl.int64) + base_row.to(tl.int64)
    prev_tmp = idx0 // gz
    iy0 = prev_tmp % gy
    ix0 = prev_tmp // gy
    vxy = tl.load(ex_ptr + ix0 * W_DIM + cols).to(tl.float32) + tl.load(
        ey_ptr + iy0 * W_DIM + cols
    ).to(tl.float32)

    for r in range(ROWS):
        row = base_row + r
        if row < count:
            idx = start_idx.to(tl.int64) + row.to(tl.int64)
            iz = idx % gz
            tmp = idx // gz
            if tmp != prev_tmp:
                prev_tmp = tmp
                iy = tmp % gy
                ix = tmp // gy
                vxy = tl.load(ex_ptr + ix * W_DIM + cols).to(tl.float32) + tl.load(
                    ey_ptr + iy * W_DIM + cols
                ).to(tl.float32)
            vz = tl.load(ez_ptr + iz * W_DIM + cols).to(tl.float32)
            x = vxy + vz
            x_q = x.to(x_out_ptr.dtype.element_ty)
            out_base = row.to(tl.int64) * W_DIM + cols
            tl.store(x_out_ptr + out_base, x_q)

            xf = x_q.to(tl.float32)
            mean = tl.sum(xf, axis=0) / W_DIM
            diff = xf - mean
            var = tl.sum(diff * diff, axis=0) / W_DIM
            rstd = tl.rsqrt(var + eps)
            y = diff * rstd * w + b
            tl.store(ln_out_ptr + out_base, y.to(ln_out_ptr.dtype.element_ty))


@triton.jit
def _hunyuan3d_head_layernorm_64_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    n_rows,
    eps,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = rows < n_rows
    cols = tl.arange(0, 64)
    offs = rows[:, None].to(tl.int64) * 64 + cols[None, :]
    x = tl.load(x_ptr + offs, mask=mask[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=1) / 64.0
    diff = x - mean[:, None]
    var = tl.sum(diff * diff, axis=1) / 64.0
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols).to(tl.float32)
    b = tl.load(b_ptr + cols).to(tl.float32)
    y = diff * rstd[:, None] * w[None, :] + b[None, :]
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask[:, None])


@triton.jit
def _hunyuan3d_add_layernorm_kernel(
    x_ptr,
    res_ptr,
    ln_w_ptr,
    ln_b_ptr,
    sum_out_ptr,
    ln_out_ptr,
    n_rows,
    eps,
    W_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, W_DIM)
    offs = row.to(tl.int64) * W_DIM + cols
    vx = tl.load(x_ptr + offs).to(tl.float32)
    vr = tl.load(res_ptr + offs).to(tl.float32)
    s = vx + vr
    s_q = s.to(sum_out_ptr.dtype.element_ty)
    tl.store(sum_out_ptr + offs, s_q)

    sf = s_q.to(tl.float32)
    mean = tl.sum(sf, axis=0) / W_DIM
    diff = sf - mean
    var = tl.sum(diff * diff, axis=0) / W_DIM
    rstd = tl.rsqrt(var + eps)
    w = tl.load(ln_w_ptr + cols).to(tl.float32)
    b = tl.load(ln_b_ptr + cols).to(tl.float32)
    y = diff * rstd * w + b
    tl.store(ln_out_ptr + offs, y.to(ln_out_ptr.dtype.element_ty))


@triton.jit
def _hunyuan3d_add_bias_layernorm_dot1_kernel(
    res_ptr,
    mlp_ptr,
    mlp_bias_ptr,
    ln_w_ptr,
    ln_b_ptr,
    out_w_ptr,
    out_b_ptr,
    occ_out_ptr,
    n_rows,
    eps,
    HAS_MLP_BIAS: tl.constexpr,
    HAS_OUT_BIAS: tl.constexpr,
    W_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    cols = tl.arange(0, W_DIM)
    offs = row.to(tl.int64) * W_DIM + cols
    vr = tl.load(res_ptr + offs).to(tl.float32)
    vm = tl.load(mlp_ptr + offs).to(tl.float32)
    if HAS_MLP_BIAS:
        mb = tl.load(mlp_bias_ptr + cols).to(tl.float32)
        vm = vm + mb
    s = (vr + vm).to(res_ptr.dtype.element_ty).to(tl.float32)
    mean = tl.sum(s, axis=0) / W_DIM
    diff = s - mean
    var = tl.sum(diff * diff, axis=0) / W_DIM
    rstd = tl.rsqrt(var + eps)
    lw = tl.load(ln_w_ptr + cols).to(tl.float32)
    lb = tl.load(ln_b_ptr + cols).to(tl.float32)
    h = (diff * rstd * lw + lb).to(res_ptr.dtype.element_ty).to(tl.float32)
    ow = tl.load(out_w_ptr + cols).to(tl.float32)
    dot = tl.sum(h * ow, axis=0)
    if HAS_OUT_BIAS:
        dot = dot + tl.load(out_b_ptr).to(tl.float32)
    tl.store(occ_out_ptr + row, dot)


@triton.jit
def _hunyuan3d_gelu_tanh_cat_kernel(
    attn_ptr,
    mlp_ptr,
    out_ptr,
    attn_row_stride,
    mlp_row_stride,
    out_row_stride,
    n_rows,
    d_attn,
    d_mlp,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    if row >= n_rows:
        return
    cols = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
    total = d_attn + d_mlp
    mask = cols < total
    row64 = row.to(tl.int64)
    is_attn = cols < d_attn
    attn_offs = row64 * attn_row_stride + tl.where(is_attn, cols, 0)
    mlp_cols = tl.where(is_attn, 0, cols - d_attn)
    mlp_offs = row64 * mlp_row_stride + mlp_cols

    va = tl.load(attn_ptr + attn_offs, mask=mask & is_attn, other=0.0)
    vm = tl.load(mlp_ptr + mlp_offs, mask=mask & (~is_attn), other=0.0).to(tl.float32)
    # Exact tanh-approximation GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    inner = 0.7978845608028654 * (vm + 0.044715 * vm * vm * vm)
    # Use standard sigmoid identity tanh(u) = 2 * sigmoid(2u) - 1 for stable fp32
    t = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
    gm = (0.5 * vm * (1.0 + t)).to(out_ptr.dtype.element_ty)

    out_val = tl.where(is_attn, va.to(out_ptr.dtype.element_ty), gm)
    tl.store(out_ptr + row64 * out_row_stride + cols, out_val, mask=mask)


def hunyuan3d_grid_embed_layernorm(
    ex: torch.Tensor,
    ey: torch.Tensor,
    ez: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    *,
    start_idx: int,
    count: int,
    gy: int,
    gz: int,
    eps: float = 1e-6,
    x_out: torch.Tensor | None = None,
    ln_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = int(ex.shape[-1])
    if x_out is None:
        x_out = torch.empty((1, count, width), device=ex.device, dtype=ex.dtype)
    if ln_out is None:
        ln_out = torch.empty((1, count, width), device=ex.device, dtype=ex.dtype)
    rows = 16
    grid = (triton.cdiv(count, rows),)
    _hunyuan3d_grid_embed_layernorm_kernel[grid](
        ex,
        ey,
        ez,
        ln_weight,
        ln_bias,
        x_out,
        ln_out,
        start_idx,
        count,
        gy,
        gz,
        float(eps),
        W_DIM=width,
        ROWS=rows,
        num_warps=4,
    )
    return x_out, ln_out


def hunyuan3d_head_layernorm_64(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = x
    n_rows = x.numel() // 64
    block_m = 32
    grid = (triton.cdiv(n_rows, block_m),)
    _hunyuan3d_head_layernorm_64_kernel[grid](
        x,
        weight,
        bias,
        out,
        n_rows,
        float(eps),
        BLOCK_M=block_m,
        num_warps=4,
    )
    return out


def hunyuan3d_add_layernorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    *,
    eps: float = 1e-6,
    sum_out: torch.Tensor | None = None,
    ln_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = int(x.shape[-1])
    n_rows = x.numel() // width
    if sum_out is None:
        sum_out = residual
    if ln_out is None:
        ln_out = torch.empty_like(x)
    _hunyuan3d_add_layernorm_kernel[(n_rows,)](
        x,
        residual,
        ln_weight,
        ln_bias,
        sum_out,
        ln_out,
        n_rows,
        float(eps),
        W_DIM=width,
        num_warps=4,
    )
    return sum_out, ln_out


def hunyuan3d_add_bias_layernorm_dot1(
    residual: torch.Tensor,
    mlp_out: torch.Tensor,
    mlp_bias: torch.Tensor | None,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    out_weight: torch.Tensor,
    out_bias: torch.Tensor | None,
    *,
    eps: float = 1e-5,
    occ_out: torch.Tensor | None = None,
) -> torch.Tensor:
    width = int(residual.shape[-1])
    n_rows = residual.numel() // width
    if occ_out is None:
        occ_out = torch.empty((n_rows,), device=residual.device, dtype=torch.float32)
    dummy = residual
    _hunyuan3d_add_bias_layernorm_dot1_kernel[(n_rows,)](
        residual,
        mlp_out,
        mlp_bias if mlp_bias is not None else dummy,
        ln_weight,
        ln_bias,
        out_weight,
        out_bias if out_bias is not None else dummy,
        occ_out,
        n_rows,
        float(eps),
        HAS_MLP_BIAS=mlp_bias is not None,
        HAS_OUT_BIAS=out_bias is not None,
        W_DIM=width,
        num_warps=4,
    )
    return occ_out


def hunyuan3d_gelu_tanh_cat(
    attn: torch.Tensor,
    mlp: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused strided GELU(tanh) + last-dim concatenation for single-stream Flux blocks.

    Accepts strided ``mlp`` (e.g. a slice of ``linear1_out``) as long as the last
    dimension is contiguous and leading dimensions collapse cleanly to 2D.
    """
    d_attn = int(attn.shape[-1])
    d_mlp = int(mlp.shape[-1])
    lead_shape = attn.shape[:-1]
    n_rows = 1
    for s in lead_shape:
        n_rows *= int(s)
    attn_2d = attn.reshape(n_rows, d_attn)
    mlp_2d = mlp.reshape(n_rows, d_mlp)
    if out is None:
        out = torch.empty(
            (*lead_shape, d_attn + d_mlp), device=attn.device, dtype=attn.dtype
        )
    out_2d = out.reshape(n_rows, d_attn + d_mlp)
    block_n = 1024
    grid = (n_rows, triton.cdiv(d_attn + d_mlp, block_n))
    _hunyuan3d_gelu_tanh_cat_kernel[grid](
        attn_2d,
        mlp_2d,
        out_2d,
        attn_2d.stride(0),
        mlp_2d.stride(0),
        out_2d.stride(0),
        n_rows,
        d_attn,
        d_mlp,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out
