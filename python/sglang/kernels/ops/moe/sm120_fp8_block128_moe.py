from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    device_guard,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Small-M W8A16 GEMV for 128x128 block-scaled FP8 MoE on SM12x
# (see csrc/moe/sm120_fp8_block128_moe.cuh).
#
# Replaces Triton MoE's align/sort, dual FP8 activation quantization, BM=64
# zero-padded GEMMs, SwiGLU, and combine kernels with:
#   - M == 1: 2 direct kernels (fused w13+SwiGLU, fused w2+weighted sum)
#   - 2 <= M <= 16 (default dispatch cutoff MAX_M = 8): 1-CTA bitonic-sort
#     compaction + expert-grouped w13/w2 + combine

# Measured on SM120 DRAM-cold + E2E decode/MTP (kernel itself supports M <= 16).
SM120_FP8_BLOCK128_MOE_MAX_M = 8
_KERNEL_MAX_M = 16
_MAX_TOP_K = 16
_MAX_ROUTES = 256
_FP8_BLOCK_SIZE = 128
# 48 KB default CUDA limit minus 1024 B compiler-reserved static SMEM (SHARED:1024).
_MAX_SMEM_BYTES = 47 * 1024
_INT32_MAX = (1 << 31) - 1


def _align16(n_bytes: int) -> int:
    return (n_bytes + 15) & ~15


def _m1_smem_ok(h: int, i: int, k_top: int) -> bool:
    smem1 = _align16(h * 2)
    smem2 = _align16(k_top * i * 2) + _align16(k_top * 4) + _align16(k_top * 4)
    return smem1 <= _MAX_SMEM_BYTES and smem2 <= _MAX_SMEM_BYTES


def _require_sm12x() -> None:
    if not current_arch().is_sm(12):
        raise RuntimeError("sm120_fp8_block128_moe requires NVIDIA SM12x")


@cache_once
def _jit_sm120_fp8_block128_moe_module(is_int64_ids: bool) -> Module:
    _require_sm12x()
    args = make_cpp_args(is_arch_support_pdl(), is_int64_ids)
    return load_jit(
        "sm120_fp8_block128_moe",
        *args,
        cuda_files=["moe/sm120_fp8_block128_moe.cuh"],
        cuda_wrappers=[
            ("run_m1", f"Sm120Fp8Block128MoeKernel<{args}>::run_m1"),
            ("run_grouped", f"Sm120Fp8Block128MoeKernel<{args}>::run_grouped"),
        ],
    )


def use_sm120_fp8_block128_moe(
    m: int,
    num_experts: int,
    intermediate_size: int,
    hidden_size: int,
    top_k: int,
    block_shape: Optional[Sequence[int]],
    w2_block_shape: Optional[Sequence[int]] = None,
) -> bool:
    if not (
        1 <= m <= SM120_FP8_BLOCK128_MOE_MAX_M
        and 1 <= top_k <= _MAX_TOP_K
        and m * top_k <= _MAX_ROUTES
        and 1 <= num_experts <= _INT32_MAX
        and hidden_size >= _FP8_BLOCK_SIZE
        and hidden_size % _FP8_BLOCK_SIZE == 0
        and intermediate_size >= _FP8_BLOCK_SIZE
        and intermediate_size % _FP8_BLOCK_SIZE == 0
        and block_shape is not None
        and len(block_shape) == 2
        and block_shape[0] == _FP8_BLOCK_SIZE
        and block_shape[1] == _FP8_BLOCK_SIZE
        and (
            w2_block_shape is None
            or (
                len(w2_block_shape) == 2
                and w2_block_shape[0] == _FP8_BLOCK_SIZE
                and w2_block_shape[1] == _FP8_BLOCK_SIZE
            )
        )
    ):
        return False
    if m == 1:
        return _m1_smem_ok(hidden_size, intermediate_size, top_k)
    return True


def _launch_sm120_fp8_block128_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    routed_scaling_factor: float,
) -> None:
    if not hidden_states.is_cuda:
        raise RuntimeError("sm120_fp8_block128_moe requires CUDA tensors")
    if hidden_states.ndim != 2 or w2.ndim != 3 or topk_ids.ndim != 2:
        raise RuntimeError(
            "sm120_fp8_block128_moe expects 2D hidden_states/topk_ids and 3D w2"
        )
    m, h = hidden_states.shape
    i = w2.shape[2]
    k_top = topk_ids.shape[1]
    if not (1 <= m <= _KERNEL_MAX_M):
        raise RuntimeError(
            f"sm120_fp8_block128_moe requires 1 <= M <= {_KERNEL_MAX_M}, got {m}"
        )
    if not (1 <= k_top <= _MAX_TOP_K and m * k_top <= _MAX_ROUTES):
        raise RuntimeError(
            f"sm120_fp8_block128_moe requires 1 <= K_top <= {_MAX_TOP_K} and "
            f"M * K_top <= {_MAX_ROUTES}, got M={m}, K_top={k_top}"
        )
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise RuntimeError(
            f"sm120_fp8_block128_moe requires int32/int64 topk_ids, got {topk_ids.dtype}"
        )
    is_int64 = topk_ids.dtype == torch.int64
    with device_guard(hidden_states):
        module = _jit_sm120_fp8_block128_moe_module(is_int64)
        if m == 1:
            act = torch.empty(
                (k_top, i), dtype=torch.bfloat16, device=hidden_states.device
            )
            module.run_m1(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_ids,
                topk_weights,
                act,
                out,
                routed_scaling_factor,
            )
        else:
            r = m * k_top
            meta = torch.empty(
                (3 * r + 2,), dtype=torch.int32, device=hidden_states.device
            )
            act = torch.empty((r, i), dtype=torch.bfloat16, device=hidden_states.device)
            partial = torch.empty(
                (r, h), dtype=torch.bfloat16, device=hidden_states.device
            )
            module.run_grouped(
                hidden_states,
                w1,
                w2,
                w1_scale,
                w2_scale,
                topk_ids,
                topk_weights,
                meta,
                act,
                partial,
                out,
                routed_scaling_factor,
            )


@register_custom_op(
    op_name="sm120_fp8_block128_moe_inplace",
    mutates_args=["hidden_states"],
)
def _sm120_fp8_block128_moe_inplace(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scaling_factor: float,
) -> None:
    _launch_sm120_fp8_block128_moe(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_ids,
        topk_weights,
        hidden_states,
        routed_scaling_factor,
    )


@register_custom_op(
    op_name="sm120_fp8_block128_moe_out",
    mutates_args=["out"],
)
def _sm120_fp8_block128_moe_out(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    routed_scaling_factor: float,
) -> None:
    _launch_sm120_fp8_block128_moe(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_ids,
        topk_weights,
        out,
        routed_scaling_factor,
    )


def sm120_fp8_block128_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scaling_factor: Optional[float] = None,
    inplace: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """SM12x small-M W8A16 GEMV for 128x128 block-scaled FP8 routed MoE.

    Computes fused gate/up + SwiGLU followed by down projection and weighted
    expert combine on NVIDIA SM12x GPUs (``sm_120``/``sm_121``) for contiguous
    16B-aligned ``bf16`` activations, ``float8_e4m3fn`` expert weights
    ``w1[E, 2*I, H]`` / ``w2[E, H, I]`` (``H`` and ``I`` positive multiples of
    128), ``float32`` 128x128 block scales, ``int32``/``int64`` ``topk_ids``,
    and ``float32`` ``topk_weights``. Kernel capacity is ``1 <= M <= 16``,
    ``1 <= K_top <= 16``, ``M * K_top <= 256`` (``M == 1`` within 47 KB dynamic
    SMEM); the default Triton-runner dispatcher gates ``M <= 8`` on SM120
    (``SM120_FP8_BLOCK128_MOE_MAX_M``). Under ``torch.compile``, pass
    ``inplace=True`` or ``out=hidden_states`` for in-place execution rather
    than a distinct aliased view.
    """
    if inplace and out is not None and out is not hidden_states:
        raise ValueError("Cannot specify a distinct `out` tensor when `inplace=True`.")
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    is_inplace = (
        inplace
        or out is hidden_states
        or (
            out is not None
            and not torch.compiler.is_compiling()
            and out.data_ptr() == hidden_states.data_ptr()
        )
    )
    if is_inplace:
        _sm120_fp8_block128_moe_inplace(
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_ids,
            topk_weights,
            scale,
        )
        return hidden_states
    if out is None:
        out = torch.empty_like(hidden_states)
    _sm120_fp8_block128_moe_out(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_ids,
        topk_weights,
        out,
        scale,
    )
    return out
