"""JIT W8A8 UE8M0 block-FP8 (128x128) small-M GEMV kernel for Blackwell (SM10x).

Consumes pre-quantized float8_e4m3fn activations with DeepGEMM's TMA-aligned
column-major packed UE8M0 int32 scales and float8_e4m3fn weights with packed
UE8M0 int32 scales, emitting contiguous BF16 outputs for M in [1, 16].
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_M = 16
# Empirically calibrated weight-size envelopes on B300 (SM103) where the W8A8
# GEMV strictly beats DeepGEMM FP8 GEMM (excluding activation quantization):
#   - M in [1, 8]:  up to 42 MiB weights (e.g., 5120x8192, 6400x5120, 5120x6400)
#   - M in [9, 16]: up to 13.5 MiB weights (e.g., 2560x5120, 5120x2048, 5120x1024)
_MAX_WEIGHT_BYTES_M8 = 42 * 1024 * 1024
_MAX_WEIGHT_BYTES_M16 = 13_500_000


@cache_once
def _blackwell_fp8_block_gemv_module(k: int, n: int, use_pdl: bool) -> Module:
    if not current_arch().is_sm(10):
        raise RuntimeError("blackwell_fp8_block_gemv is supported on SM10x only")
    args = make_cpp_args(k, n, use_pdl)
    return load_jit(
        "blackwell_fp8_block_gemv",
        *args,
        cuda_files=["gemm/blackwell_fp8_block_gemv.cuh"],
        cuda_wrappers=[("run", f"sglang::BlackwellFp8BlockGemvKernel<{args}>::run")],
    )


@register_custom_op(op_name="jit_blackwell_fp8_block_gemv", mutates_args=["out"])
def _blackwell_fp8_block_gemv_run(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    out: torch.Tensor,
) -> None:
    module = _blackwell_fp8_block_gemv_module(
        wq.shape[1], wq.shape[0], is_arch_support_pdl()
    )
    module.run(xq, xs, wq, ws, out)


def use_blackwell_fp8_block_gemv(
    m: int, n: int, k: int, block_size: Sequence[int]
) -> bool:
    if not (
        1 <= m <= _MAX_M
        and tuple(block_size) == (128, 128)
        and k >= 128
        and k % 128 == 0
        and n >= 16
        and n % 16 == 0
        # Auto thresholds are calibrated on B300 (SM103).
        and current_arch().is_sm(10, 3)
    ):
        return False
    weight_bytes = n * k
    if m <= 8:
        return weight_bytes <= _MAX_WEIGHT_BYTES_M8
    return weight_bytes <= _MAX_WEIGHT_BYTES_M16


@debug_kernel_api
def blackwell_fp8_block_gemv(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wq: torch.Tensor,
    ws: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute ``dequant(xq[M,K], xs) @ dequant(wq[N,K], ws).T`` in BF16 on SM10x.

    All global loads of activations (``xq``, ``xs``) and weights (``wq``, ``ws``)
    execute strictly after ``PDLWaitPrimary`` so both upstream activation producers
    and same-stream dynamic weight updates are properly synchronized.

    Args:
        xq: Contiguous float8_e4m3fn activation tensor ``[M, K]``, ``1 <= M <= 16``,
            ``K`` divisible by 128, 16-byte aligned (32-byte aligned uses 256-bit
            loads on CUDA 12.9+ / paired 128-bit loads on earlier toolkits).
        xs: Packed UE8M0 int32 activation scales ``[M, ceil(K/512)]`` with positive strides
            (e.g. DeepGEMM TMA-aligned column-major layout ``stride=(1, ceil_align(M, 4))``).
        wq: Contiguous float8_e4m3fn weight tensor ``[N, K]``, ``N`` divisible by 16.
        ws: Packed UE8M0 int32 weight scales ``[N, ceil(K/512)]`` with positive strides.
            Every aligned 16-row tile along ``N`` must share the same scale (as in
            standard 128-row block-replicated DeepGEMM weight scales; arbitrary
            ``N``-offset slices crossing a 128-row block boundary are unsupported).
        out: Optional contiguous BF16 output tensor ``[M, N]`` (must not alias inputs).
    """
    if out is None:
        out = torch.empty(
            (xq.shape[0], wq.shape[0]), device=xq.device, dtype=torch.bfloat16
        )
    _blackwell_fp8_block_gemv_run(xq, xs, wq, ws, out)
    return out
