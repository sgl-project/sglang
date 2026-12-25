# SPDX-License-Identifier: Apache-2.0
"""Native MXFP8 (1x32 block, E8M0 scale) quantization for AMD CDNA4 (gfx950).

* per-token MXFP8 activation quant (single fused Triton pass)
* the fp8 grid of the gfx950 native route (``fp8_grid_quant`` and the activation
  wrappers the fused producers emit).
"""

from __future__ import annotations

import math
import os
from typing import Optional, Sequence, Tuple

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_quant import _mxfp8_quant_kernel

# MXFP8 constants (OCP microscaling: 1x32 block, E8M0 shared scale).
MXFP8_VALUE_DTYPE = torch.float8_e4m3fn
MXFP8_SCALE_DTYPE = torch.uint8
MXFP8_BLOCK_SIZE = 32
MXFP8_E4M3_MAX = 448.0  # max representable magnitude of float8_e4m3fn


# --------------------------------------------------------------------------- #
# MXFP8 quantization (per-32-block E8M0 scale + FP8-E4M3 values)
# --------------------------------------------------------------------------- #
def _mxfp8_e4m3_quantize_torch(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Naive (reference) MXFP8 quantization.

    For each block of 32 elements along the last dim, compute a shared E8M0
    scale and quantize each element to float8_e4m3fn. The E8M0 exponent is
    rounded *up* -- ``ceil(log2(amax / e4m3_max)) + 127`` -- so the block amax
    stays inside the e4m3 range (no clipping) and the full dynamic range is
    used, matching ``triton_kernels`` ``downcast_to_mxfp`` (ROUND_UP) and the
    SGLang fp8 quant kernels. Returns ``(values [same shape, fp8], scales
    [..., K//32] u8)``.
    """
    assert x.shape[-1] % MXFP8_BLOCK_SIZE == 0
    orig_shape = x.shape
    num_blocks = x.shape[-1] // MXFP8_BLOCK_SIZE

    x_fp32 = x.to(torch.float32)
    x_blocked = x_fp32.view(*orig_shape[:-1], num_blocks, MXFP8_BLOCK_SIZE)

    amax = x_blocked.abs().amax(dim=-1)
    amax = amax.clamp(min=torch.finfo(torch.float32).tiny)
    scale_biased = (torch.ceil(torch.log2(amax / MXFP8_E4M3_MAX)) + 127.0).clamp(0, 254)
    scales_uint8 = scale_biased.to(torch.uint8)

    descale = torch.exp2(scale_biased - 127.0)
    x_scaled = (x_blocked / descale.unsqueeze(-1)).clamp(
        -MXFP8_E4M3_MAX, MXFP8_E4M3_MAX
    )
    x_fp8 = x_scaled.view(orig_shape).to(MXFP8_VALUE_DTYPE)

    scales_uint8 = scales_uint8.view(*orig_shape[:-1], num_blocks)
    return x_fp8, scales_uint8


@triton.jit
def _mxfp8_quant_rows_kernel(
    x_ptr,
    xq_ptr,
    s_ptr,
    M,
    sxm,
    sqm,
    ssm,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """_mxfp8_quant_kernel's per-group math on [BLOCK_M, BLOCK_K] row tiles (contiguous
    rows instead of 64 rows x one 32-column group a program)."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    x = tl.load(
        x_ptr + offs_m[:, None] * sxm + offs_k[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    xg = tl.reshape(x, (BLOCK_M * (BLOCK_K // 32), 32))
    amax = tl.maximum(tl.max(tl.abs(xg), axis=1), 1e-30)
    scale_biased = tl.ceil(tl.log2(amax / 448.0)) + 127.0
    scale_biased = tl.minimum(tl.maximum(scale_biased, 0.0), 254.0)
    descale = tl.exp2(scale_biased - 127.0)
    xq = tl.clamp(xg / descale[:, None], -448.0, 448.0).to(xq_ptr.dtype.element_ty)
    tl.store(
        xq_ptr + offs_m[:, None] * sqm + offs_k[None, :],
        tl.reshape(xq, (BLOCK_M, BLOCK_K)),
        mask=m_mask[:, None],
    )
    offs_g = pid_k * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
    tl.store(
        s_ptr + offs_m[:, None] * ssm + offs_g[None, :],
        tl.reshape(scale_biased.to(tl.uint8), (BLOCK_M, BLOCK_K // 32)),
        mask=m_mask[:, None],
    )


def _mxfp8_e4m3_quantize_triton(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused 2D MXFP8 quant (row-major [M, K//32] UE8M0 scales)."""
    M, K = x.shape
    x = x.contiguous()
    xq = torch.empty((M, K), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    scales = torch.empty(
        (M, K // MXFP8_BLOCK_SIZE), dtype=MXFP8_SCALE_DTYPE, device=x.device
    )
    if K % 256 == 0:
        # 8 x 256 tiles, two warps: 2x faster at [16384, 8192] than one 32-column group a program
        BLOCK_M, BLOCK_K = 8, 256
        if M:
            _mxfp8_quant_rows_kernel[(triton.cdiv(M, BLOCK_M), K // BLOCK_K)](
                x,
                xq,
                scales,
                M,
                x.stride(0),
                xq.stride(0),
                scales.stride(0),
                BLOCK_M=BLOCK_M,
                BLOCK_K=BLOCK_K,
                num_warps=2,
            )
        return xq, scales
    BLOCK_M = 64
    grid = (triton.cdiv(M, BLOCK_M), K // MXFP8_BLOCK_SIZE)
    _mxfp8_quant_kernel[grid](
        x,
        xq,
        scales,
        M,
        K,
        x.stride(0),
        x.stride(1),
        xq.stride(0),
        xq.stride(1),
        scales.stride(0),
        scales.stride(1),
        BLOCK_M=BLOCK_M,
    )
    return xq, scales


def mxfp8_e4m3_quantize(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token MXFP8 quant -> (fp8 values, [.., K//32] uint8 UE8M0 scales).

    Uses the single fused Triton kernel for the common 2D, ``K % 32 == 0`` case
    (activations); falls back to the torch reference otherwise.
    """
    if x.ndim == 2 and x.shape[-1] % MXFP8_BLOCK_SIZE == 0 and x.is_cuda:
        return _mxfp8_e4m3_quantize_triton(x.contiguous())
    return _mxfp8_e4m3_quantize_torch(x)


def mxfp8_operand(
    x: torch.Tensor, scale: Optional[torch.Tensor]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    A dense layer's input as 2D MXFP8: fp8 e4m3 [M, K] and ue8m0 [M, K // 32]. A bf16
    x is quantized here; an fp8 x arrives with its scale.
    """
    x2d = x.reshape(-1, x.shape[-1])
    if scale is None:
        return mxfp8_e4m3_quantize(x2d.to(torch.bfloat16))
    assert x2d.dtype == MXFP8_VALUE_DTYPE, x2d.dtype
    return x2d.contiguous(), scale.reshape(-1, scale.shape[-1]).contiguous()


def dequant_mxfp8_to_bf16(x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize an MXFP8 tensor (fp8 values + UE8M0 scales) to BF16."""
    x_float = x.to(torch.float32)
    num_blocks = x.shape[-1] // MXFP8_BLOCK_SIZE
    x_blocked = x_float.view(*x.shape[:-1], num_blocks, MXFP8_BLOCK_SIZE)
    descale = torch.exp2(scales.to(torch.float32) - 127.0)
    dequantized = (x_blocked * descale.unsqueeze(-1)).view(*x.shape)
    return dequantized.to(torch.bfloat16)


# CUDA's per_token_group_quant amax floor (LOCAL_ABSMAX_ABS); mxfp8_gemv_gfx95.cuh hard-codes it too
_FP8_GRID_AMAX_FLOOR = tl.constexpr(1e-10)


class Fp8GridActivation(msgspec.Struct, frozen=True):
    """A bf16 activation already on the fp8 e4m3 grid with a per-32 ue8m0 scale; the bf16-dequant
    linear skips fake_quant_fp8_activation for it, every other consumer unwraps .x. Not a
    tuple: a legacy (fp8, scale) pair check or a row slice must fail loudly."""

    x: torch.Tensor


class Mxfp8Activation(msgspec.Struct, frozen=True):
    """An activation quantized as the CUDA MXFP8 route quantizes it: q fp8 e4m3 [M, K] and
    scale ue8m0 exponent bytes [M, K // 32]; dequantized it is the Fp8GridActivation of
    the same input."""

    q: torch.Tensor
    scale: torch.Tensor


@triton.jit
def fp8_grid_quant(xg):
    """xg is fp32 [G, 32]; returns (q, exp): the fp8 e4m3 codes of each
    group scaled by the smallest power of two >= amax / 448, and that scale's
    ue8m0 exponent per group (the same rule as fp8_grid_round)."""
    amax = tl.max(tl.abs(xg), axis=1)
    amax = tl.maximum(amax, _FP8_GRID_AMAX_FLOOR)
    # Smallest power of two >= amax / 448, on the IEEE bits (exact at powers of two).
    raw = amax * (1.0 / 448.0)
    bits = raw.to(tl.int32, bitcast=True)
    exp = (bits >> 23) & 0xFF
    exp = exp + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    scale = (exp << 23).to(tl.float32, bitcast=True)
    scaled = tl.clamp(xg / scale[:, None], -448.0, 448.0)
    return scaled.to(tl.float8e4nv), exp


@triton.jit
def fp8_grid_round(xg):
    """xg is fp32 [G, 32], one ue8m0 group per row; returns it rounded to the
    fp8 e4m3 grid of its group scale (smallest power of two >= amax / 448)."""
    q, exp = fp8_grid_quant(xg)
    return q.to(tl.float32) * (exp << 23).to(tl.float32, bitcast=True)[:, None]


@triton.jit
def _fp8_grid_quant_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    M,
    K,
    stride_xm,
    stride_om,
    stride_sm,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EMIT_FP8: tl.constexpr,
):
    """Per-32 ue8m0 fp8 e4m3 quantization, one program per [BLOCK_M, BLOCK_K]: the fp8
    codes and ue8m0 exponents with EMIT_FP8, else their dequantized values."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    x = tl.load(
        x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    xg = tl.reshape(x, (BLOCK_M * (BLOCK_K // 32), 32))
    if EMIT_FP8:
        q, exp = fp8_grid_quant(xg)
        out = tl.reshape(q, (BLOCK_M, BLOCK_K))
        offs_g = pid_k * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
        tl.store(
            scale_ptr + offs_m[:, None] * stride_sm + offs_g[None, :],
            tl.reshape(exp, (BLOCK_M, BLOCK_K // 32)).to(tl.uint8),
            mask=m_mask[:, None],
        )
    else:
        out = tl.reshape(fp8_grid_round(xg), (BLOCK_M, BLOCK_K))
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_k[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )


def _launch_fp8_grid_quant(
    x: torch.Tensor, out: torch.Tensor, scale: Optional[torch.Tensor]
) -> None:
    M, K = x.shape
    if M == 0:
        return
    # per-element op, so the tile never changes the result
    if M >= 1024 and K % 512 == 0:
        BLOCK_M, BLOCK_K, num_warps = 32, 512, 8
    else:
        BLOCK_K = 256 if K % 256 == 0 else (128 if K % 128 == 0 else 32)
        BLOCK_M, num_warps = (16 if M >= 1024 else 8), 4
    grid = (triton.cdiv(M, BLOCK_M), K // BLOCK_K)
    _fp8_grid_quant_kernel[grid](
        x,
        out,
        scale if scale is not None else out,
        M,
        K,
        x.stride(0),
        out.stride(0),
        scale.stride(0) if scale is not None else 0,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        EMIT_FP8=scale is not None,
        num_warps=num_warps,
    )


def fake_quant_fp8_activation(x: torch.Tensor) -> torch.Tensor:
    """bf16 [M, K] -> bf16 [M, K] on the fp8 e4m3 grid with a per-32 ue8m0 scale
    (the same rule as the CUDA path's sglang_per_token_group_quant_fp8(scale_ue8m0=True))."""
    assert x.dim() == 2 and x.shape[-1] % 32 == 0, x.shape
    x = x.contiguous()
    out = torch.empty_like(x)
    _launch_fp8_grid_quant(x, out, None)
    return out


def fp8_grid_quantize(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """bf16 [M, K] -> (fp8 e4m3 [M, K], ue8m0 exponents uint8 [M, K // 32]) under the rule
    of fake_quant_fp8_activation, whose output they dequantize to exactly."""
    assert x.dim() == 2 and x.shape[-1] % 32 == 0, x.shape
    x = x.contiguous()
    M, K = x.shape
    q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    scale = torch.empty((M, K // 32), dtype=torch.uint8, device=x.device)
    _launch_fp8_grid_quant(x, q, scale)
    return q, scale


def dequant_block_fp8_weight_to_bf16(
    weight: torch.Tensor, weight_scale: torch.Tensor, block_size: Sequence[int]
) -> torch.Tensor:
    """fp8 e4m3 [N, K] with fp32 power-of-two block scales [ceil(N / bn), K // bk]
    -> bf16 [N, K], exact (an e4m3 value times a power of two fits bf16)."""
    n, k = weight.shape
    block_n, block_k = block_size
    scale = weight_scale.float().repeat_interleave(block_n, dim=0)[:n]
    scale = scale.repeat_interleave(block_k, dim=1)[:, :k]
    return (weight.float() * scale).to(torch.bfloat16)


# --------------------------------------------------------------------------- #
# GLM-5.4 AITER-Reuse MXFP8 Producers for gfx950 (pure Python wrappers)
#   1. fused_qk_rmsnorm_mxfp8            -> aiter.ops.fused_qk_rmsnorm_group_quant
#   2. silu_and_mul_mxfp8                -> aiter.ops.activation.silu_and_mul_mxfp8
# --------------------------------------------------------------------------- #


def is_glm54_fuse_mxfp8_enabled() -> bool:
    return os.environ.get("SGLANG_GLM54_FUSE_MXFP8", "0") == "1"


def _is_aligned(t: torch.Tensor, nbytes: int) -> bool:
    return (t.data_ptr() % nbytes) == 0


def _check_2d_strided_overlap(a: torch.Tensor, b: torch.Tensor, msg: str) -> None:
    if a.shape[0] == 0 or b.shape[0] == 0 or a.device != b.device:
        return
    if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
        return
    base = a.untyped_storage().data_ptr()
    es = a.element_size()
    a_off = a.data_ptr() - base
    b_off = b.data_ptr() - base
    a_len = a.shape[1] * es
    b_len = b.shape[1] * es
    if a.shape[0] > 1 and b.shape[0] > 1 and a.stride(0) == b.stride(0):
        row_bytes = a.stride(0) * es
        delta = (b_off - a_off) % row_bytes
        if delta < a_len or (row_bytes - delta) < b_len:
            raise ValueError(msg)
        return
    a_end = a_off + ((a.shape[0] - 1) * a.stride(0) + a.shape[1]) * es
    b_end = b_off + ((b.shape[0] - 1) * b.stride(0) + b.shape[1]) * es
    if a_off < b_end and b_off < a_end:
        raise ValueError(msg)


def _check_qk_non_overlapping(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: Optional[torch.Tensor] = None,
    k_weight: Optional[torch.Tensor] = None,
) -> None:
    _check_2d_strided_overlap(q, k, "q and k storage ranges must not overlap")
    for name, w in (("q_weight", q_weight), ("k_weight", k_weight)):
        if w is not None:
            w2d = w.view(1, -1)
            _check_2d_strided_overlap(
                q, w2d, f"q and {name} storage ranges must not overlap"
            )
            _check_2d_strided_overlap(
                k, w2d, f"k and {name} storage ranges must not overlap"
            )


def fused_qk_rmsnorm_mxfp8(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """In-place fused Q/K RMSNorm (Q=2048, K=512) via AITER.

    Writes BF16 q and k in-place, attaches row-major MXFP8 ``(q_fp8, q_scale)``
    to ``q._hip_mxfp8_operand`` (leaving ``q.shape`` untouched), and returns ``(q, k)``.
    """
    if not (eps > 0.0) or math.isinf(eps):
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    if (
        not q.is_cuda
        or k.device != q.device
        or q_weight.device != q.device
        or k_weight.device != q.device
    ):
        raise ValueError("q, k, q_weight, k_weight must be on the same CUDA/HIP device")
    if (
        q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or q_weight.dtype != torch.bfloat16
        or k_weight.dtype != torch.bfloat16
    ):
        raise ValueError("q, k, q_weight, k_weight must be bfloat16")
    if (
        q.ndim != 2
        or k.ndim != 2
        or q.shape[1] != 2048
        or k.shape[1] != 512
        or q.shape[0] != k.shape[0]
    ):
        raise ValueError(
            f"Expected q=(M, 2048), k=(M, 512); got q={tuple(q.shape)}, k={tuple(k.shape)}"
        )
    if q_weight.ndim != 1 or q_weight.shape != (2048,) or not q_weight.is_contiguous():
        raise ValueError("q_weight must be contiguous 1D shape (2048,)")
    if k_weight.ndim != 1 or k_weight.shape != (512,) or not k_weight.is_contiguous():
        raise ValueError("k_weight must be contiguous 1D shape (512,)")
    if q.stride(-1) != 1 or k.stride(-1) != 1:
        raise ValueError("q and k must have stride(-1) == 1")
    if q.stride(0) % 8 != 0 or k.stride(0) % 8 != 0:
        raise ValueError(
            f"q.stride(0) and k.stride(0) must be multiples of 8; got {q.stride(0)}, {k.stride(0)}"
        )
    if q.stride(0) < 2048 or k.stride(0) < 512:
        raise ValueError("q and k row strides must be >= row widths")
    if q.shape[0] > 0 and not all(
        _is_aligned(t, 16) for t in (q, k, q_weight, k_weight)
    ):
        raise ValueError("q, k, q_weight, k_weight data_ptr() must be 16-byte aligned")
    _check_qk_non_overlapping(q, k, q_weight, k_weight)

    M = q.shape[0]
    q_fp8 = torch.empty((M, 2048), dtype=MXFP8_VALUE_DTYPE, device=q.device)
    q_scale = torch.empty((M, 64), dtype=MXFP8_SCALE_DTYPE, device=q.device)
    if M > 0:
        from aiter.ops.fused_qk_rmsnorm_group_quant import (
            fused_qk_rmsnorm_group_quant as _aiter_fused_qk_rmsnorm_group_quant,
        )

        _aiter_fused_qk_rmsnorm_group_quant(
            q_out_quantized=q_fp8,
            q_out_scale=q_scale,
            q=q,
            q_weight=q_weight,
            q_epsilon=float(eps),
            q_out_unquantized=q,
            k_out=k,
            q_res_out=None,
            k=k,
            k_weight=k_weight,
            k_epsilon=float(eps),
            q_residual=None,
            group_size=MXFP8_BLOCK_SIZE,
            transpose_scale=False,
            gemma_norm=False,
            floor_1e30=True,
        )
    q._hip_mxfp8_operand = (q_fp8, q_scale)
    return q, k


def silu_and_mul_mxfp8(gate_up: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiLU-and-mul emitting row-major MXFP8 (fp8_e4m3fn [M, K], uint8 [M, K//32])
    via AITER with double BF16 rounding and 1e-30 amax floor.
    """
    if (
        not gate_up.is_cuda
        or gate_up.dtype != torch.bfloat16
        or gate_up.ndim != 2
        or not gate_up.is_contiguous()
    ):
        raise ValueError("gate_up must be a contiguous 2D CUDA/HIP bfloat16 tensor")
    M, two_k = gate_up.shape
    if two_k <= 0 or two_k % 64 != 0:
        raise ValueError(
            f"gate_up.shape[1] must be a positive multiple of 64, got {two_k}"
        )
    if M > 0 and not _is_aligned(gate_up, 8):
        raise ValueError("gate_up data_ptr() must be 8-byte aligned")
    K = two_k // 2
    y_fp8 = torch.empty((M, K), dtype=MXFP8_VALUE_DTYPE, device=gate_up.device)
    y_scale = torch.empty(
        (M, K // MXFP8_BLOCK_SIZE), dtype=MXFP8_SCALE_DTYPE, device=gate_up.device
    )
    if M > 0:
        from aiter.ops.activation import silu_and_mul_mxfp8 as _aiter_silu_and_mul_mxfp8

        _aiter_silu_and_mul_mxfp8(
            y_fp8,
            gate_up,
            y_scale,
            limit=0.0,
            double_bf16_round=True,
            floor_1e30=True,
        )
    return y_fp8, y_scale


def is_mxfp8_tuple_consumer(linear) -> bool:
    """Whether ``linear`` accepts a row-major ``(fp8_e4m3fn [M, K], uint8 [M, K//32])``
    tuple directly without re-quantizing on gfx950."""
    if linear is None:
        return False
    qm = getattr(linear, "quant_method", None)
    if qm is None or getattr(qm, "use_marlin", False):
        return False
    if getattr(qm, "use_mxfp8", False) and not getattr(
        qm, "convert_mxfp8_to_block", False
    ):
        backend = getattr(qm, "mxfp8_dense_backend", None)
        if backend is not None and (
            backend.is_deep_gemm()
            or backend.is_flashinfer_cutlass()
            or backend.is_flashinfer_cutedsl()
            or backend.is_flashinfer_trtllm()
            or backend.is_halops()
        ):
            return False
        return getattr(qm, "w8a8_mxfp8_linear", None) is not None
    if getattr(qm, "block_fp8_as_mxfp8", False) and getattr(
        linear, "block_fp8_mxfp8_ready", False
    ):
        backend = getattr(qm, "mxfp8_dense_backend", None)
        return backend is not None and (
            backend.is_gfx95_mxfp8_native() or backend.is_gfx95_mxfp8_aiter()
        )
    return False


def unwrap_mxfp8_operand(x, linear):
    """Return attached ``(fp8, scale)`` tuple iff ``x`` carries a contiguous
    shape-matching ``_hip_mxfp8_operand`` in its instance ``__dict__`` and
    ``linear`` accepts it."""
    if (
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and x.shape[1] % MXFP8_BLOCK_SIZE == 0
        and is_mxfp8_tuple_consumer(linear)
    ):
        preq = x.__dict__.get("_hip_mxfp8_operand")
        if (
            isinstance(preq, tuple)
            and len(preq) == 2
            and preq[0].shape == x.shape
            and preq[1].shape == (x.shape[0], x.shape[1] // MXFP8_BLOCK_SIZE)
            and preq[0].is_contiguous()
            and preq[1].is_contiguous()
        ):
            return preq
    return x


def unwrap_mxfp8_operand_rows(x, linear, rows: int):
    """Return contiguous row-sliced ``(fp8[:rows], scale[:rows])`` iff ``x``
    carries a contiguous shape-matching ``_hip_mxfp8_operand`` tuple,
    ``0 <= rows <= x.shape[0]``, and ``linear`` accepts MXFP8 tuples; otherwise
    return ``x[:rows]`` leaving ``x`` unmutated."""
    if isinstance(x, torch.Tensor) and x.ndim == 2 and 0 <= rows <= x.shape[0]:
        preq = unwrap_mxfp8_operand(x, linear)
        if isinstance(preq, tuple):
            return (preq[0][:rows], preq[1][:rows])
    return x[:rows]
