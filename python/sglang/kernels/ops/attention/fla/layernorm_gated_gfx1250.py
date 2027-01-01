"""Gated RMSNorm with per-token FP8 output for gfx1250, in Gluon: ``_layer_norm_fwd`` with
``quant_heads``. One program a token.

x and the gate stream into LDS through the Tensor Data Mover, so a program needs registers
only while it computes and more of them overlap on a CU. A row reduces in the order of the
norm without quantization: same bits as that norm followed by the per-token quantization.
"""

from typing import Optional

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as ttgl
from triton.experimental.gluon.language.amd import cdna5

from sglang.kernels.ops.quantization.fp8_kernel import fp8_max

NUM_WARPS = 4
QUANT_EPS = 1e-10


def supports(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: Optional[torch.Tensor],
    *,
    heads: int,
    has_bias: bool,
    is_rms_norm: bool,
    norm_before_gate: bool,
    activation: str,
) -> bool:
    return (
        x.dtype == torch.bfloat16
        and weight.dtype in (torch.bfloat16, torch.float32)
        and z is not None
        and z.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[1] == 128
        and heads >= NUM_WARPS
        and not has_bias
        and is_rms_norm
        and norm_before_gate
        and activation in ("silu", "swish", "sigmoid")
    )


@gluon.jit
def _gated_norm(
    x_in,
    z_in,
    b_w,
    eps,
    N: ttgl.constexpr,
    SILU: ttgl.constexpr,
    DT: ttgl.constexpr,
    ROWS: ttgl.constexpr,
):
    x = x_in.load(layout=ROWS).to(ttgl.float32)
    z = z_in.load(layout=ROWS).to(ttgl.float32)
    rstd = ttgl.rsqrt(ttgl.sum(x * x, axis=1) / N + eps)
    y = x * rstd[:, None] * b_w[None, :]
    sigmoid = 1 / (1 + ttgl.exp(-z))
    if SILU:
        y *= z * sigmoid
    else:
        y *= sigmoid
    return y.to(DT).to(ttgl.float32)


@gluon.jit
def _quantize(y, y_s_inv, limit):
    return ttgl.minimum(ttgl.maximum(y * y_s_inv, -limit), limit)


@gluon.jit
def _norm_gate_quant_kernel(
    x,
    z,
    w,
    q,
    s,
    eps,
    quant_eps,
    limit,
    stride_z_token,
    stride_z_head,
    H: ttgl.constexpr,
    ROWS_A: ttgl.constexpr,
    ROWS_B: ttgl.constexpr,
    N: ttgl.constexpr,
    SILU: ttgl.constexpr,
    W: ttgl.constexpr,
):
    """The token's H rows as ROWS_A + ROWS_B: powers of two, no row of padding at 48."""
    TILE: ttgl.constexpr = 2 * ROWS_A if ROWS_B > 0 else ROWS_A
    SMEM: ttgl.constexpr = ttgl.PaddedSharedLayout.with_identity_for(
        [[N, 8]], [TILE, N], [1, 0]
    )
    # Eight columns a thread, two rows a warp: the split the plain norm reduces over.
    ROWS: ttgl.constexpr = ttgl.BlockedLayout([1, 8], [2, 16], [W, 1], [1, 0])
    dt: ttgl.constexpr = x.dtype.element_ty
    token = ttgl.program_id(0).to(ttgl.int64)
    x_desc = cdna5.tdm.make_tensor_descriptor(
        base=x + token * (H * N),
        shape=(H, N),
        strides=(N, 1),
        block_shape=(TILE, N),
        layout=SMEM,
    )
    z_desc = cdna5.tdm.make_tensor_descriptor(
        base=z + token * stride_z_token,
        shape=(H, N),
        strides=(stride_z_head, 1),
        block_shape=(TILE, N),
        layout=SMEM,
    )
    x_in = ttgl.allocate_shared_memory(dt, [TILE, N], SMEM)
    z_in = ttgl.allocate_shared_memory(dt, [TILE, N], SMEM)
    cdna5.tdm.async_load(x_desc, [0, 0], x_in)
    cdna5.tdm.async_load(z_desc, [0, 0], z_in)
    cols = ttgl.arange(0, N, layout=ttgl.SliceLayout(0, ROWS))
    b_w = ttgl.load(w + cols).to(ttgl.float32)
    cdna5.tdm.async_wait(0)

    y_a = _gated_norm(
        x_in.slice(0, ROWS_A), z_in.slice(0, ROWS_A), b_w, eps, N, SILU, dt, ROWS
    )
    absmax = ttgl.max(ttgl.max(ttgl.abs(y_a), axis=1), axis=0)
    if ROWS_B > 0:
        y_b = _gated_norm(
            x_in.slice(ROWS_A, ROWS_B),
            z_in.slice(ROWS_A, ROWS_B),
            b_w,
            eps,
            N,
            SILU,
            dt,
            ROWS,
        )
        absmax = ttgl.maximum(absmax, ttgl.max(ttgl.max(ttgl.abs(y_b), axis=1), axis=0))
    y_s = ttgl.maximum(absmax, quant_eps) / limit
    y_s_inv = 1.0 / y_s

    fp8: ttgl.constexpr = q.dtype.element_ty
    q += token * (H * N)
    row = ttgl.arange(0, ROWS_A, layout=ttgl.SliceLayout(1, ROWS))
    ttgl.store(
        q + row[:, None] * N + cols[None, :], _quantize(y_a, y_s_inv, limit).to(fp8)
    )
    if ROWS_B > 0:
        row = ROWS_A + ttgl.arange(0, ROWS_B, layout=ttgl.SliceLayout(1, ROWS))
        ttgl.store(
            q + row[:, None] * N + cols[None, :],
            _quantize(y_b, y_s_inv, limit).to(fp8),
            mask=(row < H)[:, None],
        )
    ttgl.store(s + token, y_s)


def launch(
    *,
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    heads: int,
    activation: str,
    q: torch.Tensor,
    s: torch.Tensor,
) -> None:
    N = x.shape[1]
    # z is [rows, N] or a view [tokens, heads, N] of the projection's rows.
    z_head = z.stride(-2)
    z_token = z.stride(0) if z.ndim == 3 else heads * z_head
    rows_a = triton.next_power_of_2(heads + 1) // 2
    rest = heads - rows_a
    _norm_gate_quant_kernel[(x.shape[0] // heads,)](
        x,
        z,
        weight,
        q,
        s,
        eps,
        QUANT_EPS,
        fp8_max,
        z_token,
        z_head,
        H=heads,
        ROWS_A=rows_a,
        ROWS_B=triton.next_power_of_2(rest) if rest else 0,
        N=N,
        SILU=activation != "sigmoid",
        W=NUM_WARPS,
        num_warps=NUM_WARPS,
    )
