# SPDX-License-Identifier: Apache-2.0
"""Dense MXFP8 linears for AMD CDNA4 (gfx950).

  * dense GEMM via Triton ``tl.dot_scaled`` (consumes FP8 E4M3 weights + E8M0
    block scales directly, no dequant-to-BF16), lowering to the CDNA4 native MX
    matrix-core ops; ``K % 128 != 0`` falls back to dequant + ``F.linear``.
  * decode rows of a bf16 activation (M <= 32, up to 72 for the shapes in
    ``_DECODE_GEMV_WIDE``; ``N % 32 == 0``, ``K % 128 == 0``): one launch of a
    skinny scaled-MFMA kernel (``jit/csrc/gemm/mxfp8_rowscale_gemv_gfx95.cuh``)
    that quantizes the activation in registers and reads the weight and its
    scales as loaded. Other rows and a pre-quantized activation keep the two
    Triton launches.
  * the bf16-dequant linear for shapes the native route does not tile.

Replaces the FlyDSL ``v_mfma_scale_f32_32x32x64`` dense path with a single
Triton ``dot_scaled`` GEMM: no load-time weight reformat (fp8 + E8M0 are
consumed as-is) and the activation is MXFP8-quantized in one fused pass.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
    MXFP8_VALUE_DTYPE,
    dequant_mxfp8_to_bf16,
    fake_quant_fp8_activation,
    mxfp8_e4m3_quantize,
)


# --------------------------------------------------------------------------- #
# Dense MXFP8 linear via Triton tl.dot_scaled (CDNA4 native microscaling)
# --------------------------------------------------------------------------- #
@triton.jit
def _mxfp8_linear_kernel(
    x_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_xsm,
    stride_xsk,
    stride_wn,
    stride_wk,
    stride_wsn,
    stride_wsk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_sk = tl.arange(0, BLOCK_K // 32)
    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    xs_ptrs = xs_ptr + offs_m[:, None] * stride_xsm + offs_sk[None, :] * stride_xsk
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
    ws_ptrs = ws_ptr + offs_n[:, None] * stride_wsn + offs_sk[None, :] * stride_wsk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=n_mask[:, None], other=0.0)
        xs = tl.load(xs_ptrs, mask=m_mask[:, None], other=0)
        ws = tl.load(ws_ptrs, mask=n_mask[:, None], other=0)
        acc += tl.dot_scaled(x, xs, "e4m3", w.T, ws, "e4m3")
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk
        xs_ptrs += (BLOCK_K // 32) * stride_xsk
        ws_ptrs += (BLOCK_K // 32) * stride_wsk

    o_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(
        o_ptrs,
        acc.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


# Programs that run at once on MI355X (256 CUs) for a tiling whose LDS allows one per CU
# (256 x 256 x 128 and 512-wide K tiles).
_ONE_PER_CU_SLOTS = 256
# (N, K) -> ((first M, last M, (BLOCK_M, BLOCK_N, BLOCK_K, num_warps)), ...), measured on MI355X.
_MID_TILING = {
    (16384, 2048): (
        (33, 64, (64, 64, 512, 4)),
        (65, 72, (128, 64, 256, 8)),
    ),  # GLM-5.4 q_b, unsplit (DP attention)
}


def _wide_m_tiling(M: int, N: int, K: int) -> tuple[int, int, int, int]:
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_warps) for M > 32, measured on MI355X.

    A grid that does not fill the device is paced by one program's K loop, so it takes
    wide K tiles and small programs; a full grid takes 128 x 128 or 256 x 256 output tiles
    for operand reuse, the latter only when its last round of programs is >= 80 % used.
    """
    wide_k = 256 if K % 256 == 0 and K >= 1024 else 128
    if M > 72 and K % 512 == 0 and K >= 1024:
        for block_m, block_n, num_warps in ((32, 32, 2), (64, 32, 4), (64, 64, 4)):
            if triton.cdiv(M, block_m) * triton.cdiv(N, block_n) <= _ONE_PER_CU_SLOTS:
                return block_m, block_n, 512, num_warps
    if triton.cdiv(M, 64) * triton.cdiv(N, 64) <= 512:
        return 64, 64, wide_k, 4
    if triton.cdiv(M, 128) * triton.cdiv(N, 128) <= 256:
        return 128, 128, wide_k, 8
    programs = triton.cdiv(M, 256) * triton.cdiv(N, 256)
    rounds = triton.cdiv(programs, _ONE_PER_CU_SLOTS)
    if K >= 1024 and programs >= 192 and 5 * programs >= 4 * rounds * _ONE_PER_CU_SLOTS:
        return 256, 256, 128, 4
    # 33..72 rows were measured with 128-wide K tiles only
    return 128, 128, wide_k if M > 72 else 128, 8


def _gemm_tiling(M: int, N: int, K: int) -> tuple[int, int, int, int]:
    for first_m, last_m, tiling in _MID_TILING.get((N, K), ()):
        if first_m <= M <= last_m:
            return tiling
    if M > _DECODE_GEMV_MAX_ROWS:
        return _wide_m_tiling(M, N, K)
    if M <= 512 and (K >= 4096 or (N == 6144 and K in (2048, 3072))):
        return 64, 64, 128, 4
    return 64, 128, 128, 8


def _run_mxfp8_linear_kernel(
    x_q: torch.Tensor,  # [M, K] fp8 e4m3
    x_scale: torch.Tensor,  # [M, K//32] uint8 (E8M0)
    w: torch.Tensor,  # [N, K] fp8 e4m3
    w_scale: torch.Tensor,  # [N, K//32] uint8 (E8M0)
    out_dtype: torch.dtype,
) -> torch.Tensor:
    M, K = x_q.shape
    N = w.shape[0]
    out = torch.empty((M, N), dtype=out_dtype, device=x_q.device)
    BLOCK_M, BLOCK_N, BLOCK_K, num_warps = _gemm_tiling(M, N, K)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _mxfp8_linear_kernel[grid](
        x_q,
        x_scale,
        w,
        w_scale,
        out,
        M,
        N,
        K,
        x_q.stride(0),
        x_q.stride(1),
        x_scale.stride(0),
        x_scale.stride(1),
        w.stride(0),
        w.stride(1),
        w_scale.stride(0),
        w_scale.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=num_warps,
    )
    return out


# --------------------------------------------------------------------------- #
# Decode rows: MXFP8 quantize + GEMM in one launch (gfx950 scaled MFMA)
# --------------------------------------------------------------------------- #
_DECODE_GEMV_MAX_ROWS = 32
# Workgroup budget of a launch, spent as (N / rows) x token groups. 256: on MI355X more was
# slower at every shape and row count measured (1..32 token groups at rows 1..32).
_DECODE_GEMV_WORKGROUPS = 256
# (N, K) -> ((waves, steps, rows) for M <= 16, (waves, steps, rows, tokens) for M 17..32): per
# GLM-5.4 TP 8 shape the fastest of a grid, measured on gfx950 under graph replay, cold weights.
_DECODE_GEMV_CONFIGS = {
    (2624, 6144): ((8, 2, 16), (16, 2, 32, 16)),  # qkv_a
    (2048, 2048): ((8, 2, 16), (8, 2, 16, 16)),  # q_b
    (6144, 2048): ((8, 2, 32), (8, 2, 32, 16)),  # o_proj
    (512, 6144): ((16, 2, 16), (16, 2, 16, 16)),  # shared expert gate_up
    (6144, 256): ((4, 2, 16), (4, 2, 16, 16)),  # shared expert down
    (3072, 6144): ((8, 2, 16), (8, 2, 32, 16)),  # dense gate_up
    (6144, 1536): ((16, 1, 32), (16, 1, 32, 32)),  # dense down
    (4096, 2048): ((8, 2, 16), (8, 2, 32, 16)),  # indexer wq_b
    (128, 6144): ((16, 2, 16), (16, 2, 16, 16)),  # indexer wk
}
# M 33.._DECODE_GEMV_WIDE_MAX_ROWS: the decode batch of a DP-attention rank
_DECODE_GEMV_WIDE_MAX_ROWS = 72
# Shapes only an unsplit (DP attention) weight has: their _DECODE_GEMV_WIDE entry also covers rows <= 32.
_DECODE_GEMV_UNSPLIT = frozenset({(16384, 2048), (6144, 16384)})
# (N, K) -> ((max M, (waves, steps, rows, tokens)), ...); a shape or M without an entry keeps the
# two-launch Triton path.
_DECODE_GEMV_WIDE = {
    (512, 6144): ((72, (16, 1, 16, 16)),),  # shared expert gate_up
    (128, 6144): ((72, (16, 1, 16, 16)),),  # indexer wk
    (4096, 2048): ((64, (16, 1, 32, 32)), (72, (8, 1, 32, 48))),  # indexer wq_b
    (16384, 2048): ((16, (8, 2, 64, 16)), (32, (8, 2, 64, 32))),  # q_b, unsplit
}


def _decode_gemv_plan(n: int, k: int, m: int):
    """(waves, steps, rows, tokens) of the one-launch kernel, None = Triton path."""
    if m <= _DECODE_GEMV_MAX_ROWS and (n, k) not in _DECODE_GEMV_UNSPLIT:
        config = _DECODE_GEMV_CONFIGS.get((n, k))
        if config is not None:
            return (*config[0], 16) if m <= 16 else config[1]
        # no table: a weight of few tiles runs token groups of <= 16 on the 16-token config
        groups = min(max(_DECODE_GEMV_WORKGROUPS // max(n // 16, 1), 1), m)
        return (16, 1, 16, 16) if -(-m // groups) <= 16 else (8, 1, 16, 32)
    for max_m, plan in _DECODE_GEMV_WIDE.get((n, k), ()):
        if m <= max_m:
            return plan
    return None


@cache_once
def _jit_decode_gemv_module(waves: int, steps: int, rows: int, tokens: int):
    args = make_cpp_args(waves, steps, rows, tokens)
    return load_jit(
        "mxfp8_rowscale_gemv_gfx95",
        *args,
        cuda_files=["gemm/mxfp8_rowscale_gemv_gfx95.cuh"],
        cuda_wrappers=[("run", f"Mxfp8RowScaleGemvGfx950Kernel<{args}>::run")],
    )


@cache_once
def _decode_gemv_available() -> bool:
    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx950"


def _decode_gemv_supported(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor
) -> bool:
    m, k = x.shape
    n = weight.shape[0]
    return (
        1 <= m <= _DECODE_GEMV_WIDE_MAX_ROWS
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and n % 32 == 0
        and k % 128 == 0
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.is_contiguous()
        and weight.data_ptr() % 16 == 0
        and weight_scale.is_contiguous()
        and weight_scale.data_ptr() % 4 == 0
        and tuple(weight_scale.shape) == (n, k // 32)
        and _decode_gemv_available()
        and _decode_gemv_plan(n, k, m) is not None
    )


def _mxfp8_decode_gemv(
    x: torch.Tensor,  # [M, K] bf16, M <= _DECODE_GEMV_WIDE_MAX_ROWS
    w: torch.Tensor,  # [N, K] fp8 e4m3
    w_scale: torch.Tensor,  # [N, K//32] uint8 (E8M0)
) -> torch.Tensor:
    """out[M, N] bf16 = mxfp8_quant(x) . W^T in one launch (activation quantized in registers)."""
    m, k = x.shape
    n = w.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    _jit_decode_gemv_module(*_decode_gemv_plan(n, k, m)).run(
        w.view(torch.uint8), w_scale, x, out, _DECODE_GEMV_WORKGROUPS
    )
    return out


def dot_scaled_mxfp8_blockscaled_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Native dense MXFP8 linear (CDNA4 ``tl.dot_scaled``).

    Consumes FP8 E4M3 ``weight`` + canonical 2D UE8M0 ``weight_scale`` [N, K//32]
    directly. Activations are MXFP8-quantized per token inside the kernel path.
    Drop-in for the SGLang ``w8a8_mxfp8_linear`` callable signature.
    """
    assert weight.dtype == torch.float8_e4m3fn, "MXFP8 weight must be FP8 E4M3."
    assert weight_scale.dtype == torch.uint8, "MXFP8 weight_scale must be UE8M0 uint8."
    assert weight_scale.dim() == 2, (
        "dot_scaled MXFP8 linear expects canonical 2D [N, K//32] weight scales, "
        f"got {weight_scale.dim()}D."
    )

    input_2d = input.view(-1, input.shape[-1]).contiguous()
    output_shape = [*input.shape[:-1], weight.shape[0]]
    if output_dtype is None:
        output_dtype = (
            input_2d.dtype
            if input_2d.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.bfloat16
        )

    m, k = input_2d.shape
    n, k_w = weight.shape
    assert k == k_w, f"{k=} does not match {k_w=}"

    if k % 128 == 0:
        if input_scale is None and _decode_gemv_supported(
            input_2d, weight, weight_scale
        ):
            # Decode rows: quantizer + GEMM in one launch, faster than the pair at these M;
            # rows and shapes without a plan (_decode_gemv_plan) keep the pair.
            x_q = None
        elif input_scale is None:
            # Quantize the bf16/fp16 activations per token inside the path.
            x_q, x_scale = mxfp8_e4m3_quantize(input_2d)
            kernel_out_dtype = input_2d.dtype
        else:
            # Activations already MXFP8-quantized by a fused upstream op.
            assert input_2d.dtype == MXFP8_VALUE_DTYPE, (
                "pre-quantized input must be FP8 E4M3 when input_scale is given."
            )
            assert input_scale.dtype == torch.uint8 and input_scale.shape == (
                m,
                k // 32,
            ), "input_scale must be UE8M0 uint8 [M, K//32]."
            x_q, x_scale = input_2d, input_scale
            kernel_out_dtype = output_dtype
        if x_q is None:
            out = _mxfp8_decode_gemv(input_2d, weight, weight_scale)
        else:
            out = _run_mxfp8_linear_kernel(
                x_q, x_scale, weight, weight_scale, kernel_out_dtype
            )
    else:
        # dot_scaled tiling needs K % 128 == 0; dequantize fallback otherwise.
        w_bf16 = dequant_mxfp8_to_bf16(weight, weight_scale)
        if input_scale is not None:
            input_2d = dequant_mxfp8_to_bf16(input_2d, input_scale)
        out = F.linear(input_2d.to(w_bf16.dtype), w_bf16).to(output_dtype)

    if bias is not None:
        out = out + bias
    return out.to(output_dtype).view(*output_shape)


# at one or two rows aiter's wvSpltK (fixed-order split-K) beats hipBLASLt's small-M kernels
_SKINNY_GEMM_MAX_TOKENS = 2


@cache_once
def _skinny_cu_count() -> int:
    try:
        from aiter.jit.utils.chip_info import get_cu_num
    except ImportError:
        return 0
    return int(get_cu_num())


# both operands are exact in bf16, so only the fp32 sum order differs from the MXFP8 route
def bf16_dequant_blockscaled_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    input_on_fp8_grid: bool = False,
) -> torch.Tensor:
    """weight is the dequantized bf16 weight (dequant_block_fp8_weight_to_bf16).
    input_on_fp8_grid says a fused upstream kernel (rmsnorm_fake_quant_fp8)
    already put input on the fp8 grid, so the fake-quant here is skipped."""
    assert weight.dtype == torch.bfloat16, weight.dtype
    input_2d = input.view(-1, input.shape[-1])
    if input_on_fp8_grid:
        x = input_2d.to(torch.bfloat16)
    else:
        x = fake_quant_fp8_activation(input_2d.to(torch.bfloat16))
    cu_count = _skinny_cu_count()
    if (
        bias is None
        and x.shape[0] <= _SKINNY_GEMM_MAX_TOKENS
        and cu_count > 0
        and weight.is_contiguous()
        and weight.shape[1] % 8 == 0
    ):
        import aiter

        out = torch.empty(
            (x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device
        )
        aiter.wvSpltK(weight, x, out, x.shape[0], cu_count)
    else:
        out = F.linear(x, weight, bias)
    return out.view(*input.shape[:-1], weight.shape[0])
