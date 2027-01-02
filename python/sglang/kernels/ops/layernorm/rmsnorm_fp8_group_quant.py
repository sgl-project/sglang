"""Fused (Residual Add +) RMSNorm + 1x128 FP8 group quantization (UE8M0 and FP32 scales)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
    parallel_compile,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_MAX_HIDDEN_SIZE = 16384


class _NormQuantSchedule(NamedTuple):
    warps_per_row: int
    rows_per_cta: int


def _div_ceil(a: int, b: int) -> int:
    return -(-a // b)


def is_supported_rmsnorm_fp8_group_quant_hidden_size(hidden_size: int) -> bool:
    return (
        hidden_size >= 128
        and hidden_size % 128 == 0
        and hidden_size <= _MAX_HIDDEN_SIZE
    )


@cache_once
def _schedule_rmsnorm_fp8_group_quant(
    dim: int,
    fused_add: bool,
) -> Tuple[_NormQuantSchedule, _NormQuantSchedule, int]:
    """Return ``(decode_schedule, prefill_schedule, token_threshold)``.

    Mirrors ``elementwise/rmsnorm.cuh``'s warp-per-row schedule (including its
    B200 overrides for 1536/3072) so fused norm+quant stays bit-for-bit
    identical to unfused ``rmsnorm`` / ``fused_add_rmsnorm`` +
    ``per_token_group_quant`` across both decode and prefill token regimes.
    """
    from sglang.kernels.ops.layernorm.norm import _schedule_rmsnorm

    num_groups = dim // 128
    packed_groups = _div_ceil(num_groups, 4)
    rms_decode, rms_prefill, threshold = _schedule_rmsnorm(dim, 2, fused_add)

    def _to_norm_quant(rms) -> _NormQuantSchedule:
        warps = max(1, min(packed_groups, rms.threads_per_row // 32))
        rows = max(1, min(8, rms.rows_per_cta))
        if warps * rows > 16:
            rows = max(1, 16 // warps)
        return _NormQuantSchedule(warps, rows)

    return _to_norm_quant(rms_decode), _to_norm_quant(rms_prefill), threshold


@cache_once
def _jit_module(
    dtype: torch.dtype,
    dim: int,
    fused_add: bool,
    schedule: _NormQuantSchedule,
    scale_ue8m0: bool = True,
) -> Module:
    args = make_cpp_args(
        dtype,
        dim,
        fused_add,
        is_arch_support_pdl(),
        schedule.warps_per_row,
        schedule.rows_per_cta,
        scale_ue8m0,
    )
    return load_jit(
        "rmsnorm_fp8_group_quant",
        *args,
        cuda_files=["elementwise/rmsnorm_fp8_group_quant.cuh"],
        cuda_wrappers=[
            (
                "rmsnorm_fp8_group_quant",
                f"RMSNormFP8GroupQuantKernel<{args}>::run",
            )
        ],
    )


@cache_once
def _dispatch_rmsnorm_fp8_group_quant(
    dtype: torch.dtype,
    dim: int,
    fused_add: bool,
    scale_ue8m0: bool = True,
) -> Tuple[Module, Module, int]:
    """Compile both schedules together so crossing the token threshold inside a
    CUDA graph capture never triggers lazy JIT compilation."""
    decode_sched, prefill_sched, threshold = _schedule_rmsnorm_fp8_group_quant(
        dim, fused_add
    )
    unique = list(dict.fromkeys((decode_sched, prefill_sched)))
    modules = parallel_compile(
        functools.partial(_jit_module, dtype, dim, fused_add, s, scale_ue8m0)
        for s in unique
    )
    return modules[0], modules[-1], threshold


@register_custom_op(
    op_name="rmsnorm_fp8_group_quant_ue8m0",
    mutates_args=["output_q", "output_s", "residual"],
)
def _rmsnorm_fp8_group_quant_custom_op(
    input: torch.Tensor,
    weight: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    residual: Optional[torch.Tensor],
    eps: float,
    scale_ue8m0: bool = True,
) -> None:
    num_tokens, dim = input.shape
    fused_add = residual is not None
    decode_mod, prefill_mod, threshold = _dispatch_rmsnorm_fp8_group_quant(
        input.dtype, dim, fused_add, scale_ue8m0
    )
    module = decode_mod if num_tokens <= threshold else prefill_mod
    module.rmsnorm_fp8_group_quant(
        input, weight, output_q, output_s, residual, float(eps)
    )


@debug_kernel_api
def fused_rmsnorm_fp8_group_quant_ue8m0(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: Optional[torch.Tensor] = None,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused (residual-add +) RMSNorm + 1x128 UE8M0 FP8 group quant for DeepGEMM."""
    from sglang.kernels.ops.quantization.fp8_kernel import (
        create_per_token_group_quant_fp8_output_scale,
    )

    assert input.ndim == 2
    output_q = torch.empty(input.shape, device=input.device, dtype=torch.float8_e4m3fn)
    output_s = create_per_token_group_quant_fp8_output_scale(
        x_shape=input.shape,
        device=input.device,
        group_size=128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    if input.shape[0] > 0:
        _rmsnorm_fp8_group_quant_custom_op(
            input=input,
            weight=weight,
            output_q=output_q,
            output_s=output_s,
            residual=residual,
            eps=eps,
            scale_ue8m0=True,
        )
    residual_out = input if residual is None else residual
    return (output_q, output_s), residual_out


@debug_kernel_api
def fused_rmsnorm_fp8_group_quant_fp32(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: Optional[torch.Tensor] = None,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused (residual-add +) RMSNorm + 1x128 column-major FP32-scale FP8 group quant
    emitting CUTLASS SM120 ``fp8_blockwise_scaled_mm`` native ``(M, K // 128)``
    stride-``(1, M)`` float32 scales."""
    assert input.ndim == 2
    m, k = input.shape
    output_q = torch.empty((m, k), device=input.device, dtype=torch.float8_e4m3fn)
    output_s = torch.empty(
        (k // 128, m), device=input.device, dtype=torch.float32
    ).transpose(0, 1)
    if m > 0:
        _rmsnorm_fp8_group_quant_custom_op(
            input=input,
            weight=weight,
            output_q=output_q,
            output_s=output_s,
            residual=residual,
            eps=eps,
            scale_ue8m0=False,
        )
    residual_out = input if residual is None else residual
    return (output_q, output_s), residual_out
