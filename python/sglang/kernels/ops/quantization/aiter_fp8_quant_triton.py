# SPDX-License-Identifier: Apache-2.0
"""Triton epilogues that quantize to FP8 like aiter's HIP quant kernels on gfx95.

A fused producer then hands the GEMM the bytes and scales the separate quant kernel writes:
per token as ``per_token_quant_hip`` for the ptpc GEMM, per 1 x 128 as
``get_hip_quant(QuantType.per_1x128)`` for the block-scale GEMMs, and per tensor as
``dynamic_per_tensor_quant`` for the per-tensor GEMM.
"""

from typing import Optional

import torch
import triton
import triton.language as tl

_FP8_MAX = 448.0


@triton.jit
def _rcp(x):
    # aiter's per-token kernel multiplies by the approximate v_rcp_f32, not 1 / scale.
    return tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        constraints="=v,v",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def fp8_per_token_quant(x, AXIS: tl.constexpr, FP8_MAX: tl.constexpr = _FP8_MAX):
    """Quantize fp32 ``x`` (the values the separate quant kernel reads, padded with
    zeros) along its token axis ``AXIS``; returns fp8 values and per-token scales."""
    scale = tl.max(tl.abs(x), axis=AXIS) * (1.0 / FP8_MAX)
    q = tl.clamp(x * tl.expand_dims(_rcp(scale), AXIS), -FP8_MAX, FP8_MAX)
    return q.to(tl.float8e4nv), scale


# Power-of-two scales adapted from the MiniMax gfx950 image cited by
# pow2_blockscale_fp8_flydsl_gfx95.py. Regular FP8 keeps its original scaling.
@triton.jit
def fp8_group_quant(
    x, GROUP: tl.constexpr, FP8_MAX: tl.constexpr = _FP8_MAX, POW2: tl.constexpr = False
):
    """Quantize fp32 ``x`` (``[n]`` or ``[rows, n]``) per ``GROUP`` consecutive values of
    its last axis; returns fp8 values shaped like ``x`` and ``[..., n / GROUP]`` scales,
    with ``POW2`` the smallest powers of two not below aiter's."""
    if len(x.shape) == 1:
        groups = tl.reshape(x, [x.shape[0] // GROUP, GROUP])
    else:
        groups = tl.reshape(x, [x.shape[0], x.shape[1] // GROUP, GROUP])
    AXIS: tl.constexpr = len(x.shape)
    # The group kernel starts its amax at 1e-10 and divides exactly (v_div_fixup).
    scale = tl.maximum(tl.max(tl.abs(groups), axis=AXIS), 1e-10) * (1.0 / FP8_MAX)
    if POW2:
        # a nonzero mantissa carries into the exponent: round up to a power of two
        bits = scale.to(tl.int32, bitcast=True)
        scale = (((bits + 0x7FFFFF) >> 23) << 23).to(tl.float32, bitcast=True)
    inv = tl.math.div_rn(tl.full(scale.shape, 1.0, tl.float32), scale)
    q = tl.clamp(groups * tl.expand_dims(inv, AXIS), -FP8_MAX, FP8_MAX)
    return tl.reshape(q.to(tl.float8e4nv), x.shape), scale


@triton.jit
def store_e8m0_words(words_ptr, scale, row, group, n_rows, mask):
    """Store power-of-two ``scale`` of (``row``, 128-K ``group``) as byte group % 4 of
    int32 word (group // 4, row) of e8m0_scale_words, whose bytes ``words_ptr`` points to."""
    e8m0 = (scale.to(tl.int32, bitcast=True) >> 23).to(tl.uint8)
    offs = (group // 4) * (n_rows * 4) + row * 4 + group % 4
    tl.store(words_ptr + offs, e8m0, mask=mask)


@triton.jit
def swiglu_oai_fp8_rows(
    x_ptr,
    q_ptr,
    scale_ptr,
    rows,
    n,
    stride_row,
    pid,
    ALPHA: tl.constexpr,
    LIMIT: tl.constexpr,
    GROUP: tl.constexpr,
    TRANSPOSE_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Rows [pid * BLOCK_M, (pid + 1) * BLOCK_M) of swiglu_oai_fp8."""
    r = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    c = tl.arange(0, BLOCK_N)
    mask = (r < rows)[:, None] & (c < n)[None, :]
    base = x_ptr + r[:, None].to(tl.int64) * stride_row + c[None, :]
    gate = tl.load(base, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base + n, mask=mask, other=0.0).to(tl.float32)
    # This is the op order Inductor emits for swiglu_no_interleaved_with_alpha_and_limit.
    gate = tl.minimum(gate, LIMIT, propagate_nan=tl.PropagateNan.ALL)
    up = tl.maximum(up, -LIMIT, propagate_nan=tl.PropagateNan.ALL)
    up = tl.minimum(up, LIMIT, propagate_nan=tl.PropagateNan.ALL)
    act = gate * tl.sigmoid(gate * ALPHA) * (up + 1.0)
    # The separate quant reads the bf16 activation; padding stays 0.
    act = tl.where(mask, act.to(tl.bfloat16).to(tl.float32), 0.0)
    if GROUP == 0:
        q, scale = fp8_per_token_quant(act, 1)
        tl.store(scale_ptr + r, scale, mask=r < rows)
    else:
        q, scale = fp8_group_quant(act, GROUP)
        g = tl.arange(0, BLOCK_N // GROUP)[None, :]
        if TRANSPOSE_SCALE:
            s_offs = g * rows + r[:, None]
        else:
            s_offs = r[:, None] * (n // GROUP) + g
        tl.store(scale_ptr + s_offs, scale, mask=(r < rows)[:, None] & (g < n // GROUP))
    tl.store(q_ptr + r[:, None].to(tl.int64) * n + c[None, :], q, mask=mask)


@triton.jit
def _swiglu_oai_fp8_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    rows,
    n,
    stride_row,
    ALPHA: tl.constexpr,
    LIMIT: tl.constexpr,
    GROUP: tl.constexpr,
    TRANSPOSE_SCALE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    swiglu_oai_fp8_rows(
        x_ptr,
        q_ptr,
        scale_ptr,
        rows,
        n,
        stride_row,
        tl.program_id(0),
        ALPHA,
        LIMIT,
        GROUP,
        TRANSPOSE_SCALE,
        BLOCK_M,
        BLOCK_N,
    )


def swiglu_oai_fp8_outputs(
    hidden: torch.Tensor,
    group_size: Optional[int] = None,
    transpose_scale: bool = False,
):
    """(q, scale, block_m, block_n) of swiglu_oai_fp8: its outputs as allocated and the
    rows / columns per program, which also size the program grid."""
    assert hidden.dim() == 2 and hidden.dtype == torch.bfloat16
    assert hidden.stride(1) == 1 and hidden.shape[1] % 2 == 0
    rows, n = hidden.shape[0], hidden.shape[1] // 2
    q = torch.empty(rows, n, dtype=torch.float8_e4m3fn, device=hidden.device)
    group = group_size or 0
    if group:
        assert n % group == 0
        groups = n // group
        scale = torch.empty(
            (groups, rows) if transpose_scale else (rows, groups),
            dtype=torch.float32,
            device=hidden.device,
        )
    else:
        scale = torch.empty(rows, 1, dtype=torch.float32, device=hidden.device)
    block_n = triton.next_power_of_2(n)
    # Arbitrary: about 2k elements per four-wave program.
    block_m = max(1, min(8, 2048 // block_n))
    return q, scale, block_m, block_n


def swiglu_oai_fp8(
    hidden: torch.Tensor,
    alpha: float,
    limit: float,
    group_size: Optional[int] = None,
    transpose_scale: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``hidden [rows, 2n]`` bf16 (gate | up) -> quantized SwiGLU-OAI.

    Equal to quantizing ``swiglu_no_interleaved_with_alpha_and_limit(hidden)`` with aiter:
    per token (``group_size`` None, scale ``[rows, 1]``) or per ``1 x group_size`` (scale
    ``[rows, n / group_size]``, column-major when ``transpose_scale``).
    """
    q, scale, block_m, block_n = swiglu_oai_fp8_outputs(
        hidden, group_size, transpose_scale
    )
    rows, n = q.shape
    group = group_size or 0
    if rows > 0:
        _swiglu_oai_fp8_kernel[(triton.cdiv(rows, block_m),)](
            hidden,
            q,
            scale,
            rows,
            n,
            hidden.stride(0),
            ALPHA=alpha,
            LIMIT=limit,
            GROUP=group,
            TRANSPOSE_SCALE=transpose_scale,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
        )
    return q, scale.t() if group and transpose_scale else scale


_SILU_BLOCK = 2048
# Every quant program reads all the tile maxima, which pays off for decode only.
SILU_AND_MUL_FP8_PER_TENSOR_MAX_ROWS = 128


@triton.jit
def _silu_and_mul_tile(x_ptr, row, cols, n, stride_row):
    """``silu(gate) * up`` of one row's ``cols`` as SiluAndMul writes it: the SiLU and
    the product each rounded to bf16. Returns it in fp32, 0 past ``n``, and the mask."""
    mask = cols < n
    base = x_ptr + row.to(tl.int64) * stride_row
    gate = tl.load(base + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(base + n + cols, mask=mask, other=0.0).to(tl.float32)
    act = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
    return (act * up).to(tl.bfloat16).to(tl.float32), mask


@triton.jit
def _silu_and_mul_absmax_kernel(
    x_ptr, tile_max_ptr, n, stride_row, TILES: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    cols = (pid % TILES) * BLOCK + tl.arange(0, BLOCK)
    act, _ = _silu_and_mul_tile(x_ptr, pid // TILES, cols, n, stride_row)
    tl.store(tile_max_ptr + pid, tl.max(tl.abs(act), axis=0))


@triton.jit
def _silu_and_mul_fp8_per_tensor_kernel(
    x_ptr,
    tile_max_ptr,
    q_ptr,
    scale_ptr,
    n,
    stride_row,
    n_tiles,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    TILES_POW2: tl.constexpr,
    FP8_MAX: tl.constexpr = _FP8_MAX,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, TILES_POW2)
    amax = tl.max(tl.load(tile_max_ptr + offs, mask=offs < n_tiles, other=0.0), axis=0)
    scale = amax * (1.0 / FP8_MAX)
    # aiter writes -FP8_MAX for an all-zero tensor at scale 0; 0 dequantizes the same.
    inv = tl.where(scale > 0, _rcp(scale), 0.0)
    row = pid // TILES
    cols = (pid % TILES) * BLOCK + tl.arange(0, BLOCK)
    act, mask = _silu_and_mul_tile(x_ptr, row, cols, n, stride_row)
    q = tl.clamp(act * inv, -FP8_MAX, FP8_MAX)
    tl.store(q_ptr + row.to(tl.int64) * n + cols, q.to(tl.float8e4nv), mask=mask)
    if pid == 0:
        tl.store(scale_ptr, scale)


def silu_and_mul_fp8_per_tensor(
    hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``hidden [rows, 2n]`` bf16 (gate | up) -> SiLU-and-mul quantized per tensor.

    Equal to ``SiluAndMul`` followed by aiter's ``dynamic_per_tensor_quant``: fp8
    ``[rows, n]`` and the ``(1,)`` fp32 scale, in two launches.
    """
    assert hidden.dim() == 2 and hidden.dtype == torch.bfloat16
    assert hidden.stride(1) == 1 and hidden.shape[1] % 2 == 0
    rows, n = hidden.shape[0], hidden.shape[1] // 2
    tiles = triton.cdiv(n, _SILU_BLOCK)
    n_tiles = rows * tiles
    tile_max = torch.empty(n_tiles, dtype=torch.float32, device=hidden.device)
    q = torch.empty(rows, n, dtype=torch.float8_e4m3fn, device=hidden.device)
    scale = torch.empty(1, dtype=torch.float32, device=hidden.device)
    if rows > 0:
        _silu_and_mul_absmax_kernel[(n_tiles,)](
            hidden, tile_max, n, hidden.stride(0), TILES=tiles, BLOCK=_SILU_BLOCK
        )
        _silu_and_mul_fp8_per_tensor_kernel[(n_tiles,)](
            hidden,
            tile_max,
            q,
            scale,
            n,
            hidden.stride(0),
            n_tiles,
            TILES=tiles,
            BLOCK=_SILU_BLOCK,
            TILES_POW2=triton.next_power_of_2(n_tiles),
        )
    return q, scale


def e8m0_words_like(rows: int, n: int, device) -> torch.Tensor:
    """The int32 e8m0_scale_words of [rows, n / 128] power-of-two scales, uninitialized."""
    return torch.empty(
        (triton.cdiv(n // 128, 4), rows), dtype=torch.int32, device=device
    )


@triton.jit
def _pow2_group_quant_fp8_kernel(
    x_ptr,
    q_ptr,
    words_ptr,
    rows,
    n,
    stride_row,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    r = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    c = tl.arange(0, BLOCK_N)
    mask = (r < rows)[:, None] & (c < n)[None, :]
    x = tl.load(
        x_ptr + r[:, None].to(tl.int64) * stride_row + c[None, :], mask=mask, other=0.0
    ).to(tl.float32)
    q, scale = fp8_group_quant(x, 128, POW2=True)
    g = tl.arange(0, BLOCK_N // 128)[None, :]
    store_e8m0_words(
        words_ptr, scale, r[:, None], g, rows, (r < rows)[:, None] & (g < n // 128)
    )
    tl.store(q_ptr + r[:, None].to(tl.int64) * n + c[None, :], q, mask=mask)


def pow2_group_quant_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``x [rows, n]`` -> (fp8 [rows, n], e8m0_scale_words int32 [ceil(n / 512), rows]):
    per 1 x 128 like aiter's group quant, but each scale rounded up to a power of two."""
    assert x.dim() == 2 and x.stride(1) == 1 and x.shape[1] % 128 == 0
    rows, n = x.shape
    q = torch.empty(rows, n, dtype=torch.float8_e4m3fn, device=x.device)
    words = e8m0_words_like(rows, n, x.device)
    block_n = triton.next_power_of_2(n)
    # Arbitrary: about 4k elements per four-wave program.
    block_m = max(1, min(8, 4096 // block_n))
    if rows > 0:
        _pow2_group_quant_fp8_kernel[(triton.cdiv(rows, block_m),)](
            x,
            q,
            words.view(torch.uint8),
            rows,
            n,
            x.stride(0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
        )
    return q, words
