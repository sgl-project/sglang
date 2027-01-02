# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 linear + SwiGLU via SM90/SM100/SM120 CuTe-DSL epilogue, gated by quality.

DiT SwiGLU MLPs compute ``F.silu(gate) * up`` over a fused ``[gate; up]``
up-projection ``[M, 2*N]``. Running a standalone GEMM followed by a separate
SwiGLU kernel materializes the full ``[M, 2*N]`` intermediate in HBM (e.g.
2.16 GiB per layer at ``M=37888, 2*N=28672``). Fusing SwiGLU directly into the
Hopper (SM90 persistent WGMMA) or Blackwell (SM100/SM103 2-CTA, SM120 persistent
warp-MMA) GEMM epilogue with ``store_preact=False`` eliminates the intermediate
HBM write/read and the standalone activation launch while computing SwiGLU on
the FP32 accumulator before rounding once to BF16.

Because computing SwiGLU before the intermediate BF16 rounding is lossless
(lower FP64-oracle error than the reference two-pass rounding) rather than
bit-exact, this fast path is gated under ``quality="lossless"`` / ``"high"``
via ``QualityGatedFusion`` and unmounted under ``quality="exact"``.
"""

from __future__ import annotations

import functools
import weakref
from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.sites.quality_gate import (
    LinearQualityGatedFusion,
    is_unquantized_linear,
)
from sglang.srt.utils.custom_op import register_custom_op

# Minimum matrix extents where the persistent CuTe-DSL epilogue reliably
# outperforms standalone cuBLAS + SwiGLU.
_SM90_SM100_MIN_M = 512
_SM120_MIN_M = 1024
_SM120_LARGE_M = 4096
_MIN_K = 1024
_MIN_N2 = 2048

# Tracks (device_index, schedule_key, dtype) keys already compiled eagerly so
# cold CUDA graph capture never triggers CuTe-DSL JIT compilation on a
# capturing stream.
_WARMED_KEYS: set[tuple[int, str, torch.dtype]] = set()


def _supported_device_capacity() -> int | None:
    """Return ``9`` on Hopper SM90, ``10`` on SM10x, ``12`` on SM12x, else ``None``."""
    arch = current_arch()
    if arch.cuda is None:
        return None
    if arch.cuda.major == 10:
        return 10
    if arch.cuda.major == 12:
        return 12
    if arch.cuda.major == 9 and arch.cuda.minor == 0:
        return 9
    return None


def _is_supported_swiglu_arch() -> bool:
    return _supported_device_capacity() is not None


def _sm90_fills_waves(m: int, n2: int) -> bool:
    # Each SM runs one 128x192 tile. The two-CTA schedules pad M in pairs.
    # On H200, fall back above 1/16 row padding or at 10% total overhead
    # including idle SMs in the last wave.
    cluster_m = 1 if m < 2048 else 2
    rows = 128 * cluster_m
    tiles_m = ((m + rows - 1) // rows) * cluster_m
    tiles_n = (n2 + 191) // 192
    if tiles_m * 128 * 16 > m * 17:
        return False
    sms = current_arch().props.multi_processor_count
    waves = (tiles_m * tiles_n + sms - 1) // sms
    return waves * sms * 128 * 10 < m * tiles_n * 11


def _select_sm90_schedule_key(m: int, n2: int) -> str:
    """Select the optimal Hopper SM90 persistent WGMMA tile schedule for ``(M, 2*N)``.

    Empirical H200 sweeps with ``concat_layout=("B",)`` across 1g/2g/4g video
    and audio DiT shapes show three regimes (all 128x192 pingpong WGMMA):
    - Small ``M < 2048`` (e.g. audio DiT ``M=620/1240``): 1x1 cluster avoids
      cluster launch under-occupancy.
    - Wide ``2*N >= 24576`` at medium ``2048 <= M < 24576`` (e.g. 2g/4g Ulysses
      ``M=9440..18880, 2*N=28672``): 2x1 cluster with ``max_swizzle_size=4``
      matches L2 tile striping.
    - Large ``M >= 24576`` (1g ``M=37760``) or TP-sharded ``2*N < 24576`` (4g
      ``TP=2 x Ulysses=2`` ``2*N=14336``): 2x1 cluster with ``max_swizzle_size=8``
      maximizes weight L2 reuse.
    """
    if m < 2048:
        return "sm90_128x192_pp_c1x1_s8"
    if m < 24576 and n2 >= 24576:
        return "sm90_128x192_pp_c2x1_s4"
    return "sm90_128x192_pp_c2x1_s8"


def _select_schedule_key(capacity: int, m: int, n2: int) -> str:
    if capacity == 10:
        return "sm100_256x256_c2x1_s8"
    if capacity == 12:
        return (
            "sm120_128x192_c1x1_s8"
            if m >= _SM120_LARGE_M
            else "sm120_128x128_pp_c1x1_s8"
        )
    if capacity == 9:
        return _select_sm90_schedule_key(m, n2)
    raise ValueError(f"Unsupported fused linear+SwiGLU device capacity: {capacity}")


@functools.lru_cache(maxsize=1)
def _load_quack_swiglu():
    """Return ``(gemm_gated, configs_by_key)`` or ``None`` if unavailable."""
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_gated
    except ImportError:
        return None
    configs = {
        # SM100/SM103 2-CTA Blackwell persistent GEMM with raster swizzle 8
        # keeps L2 reuse high on large [2*N, K] MLP weights and avoids
        # DRAM-power throttling under TDP.
        "sm100_256x256_c2x1_s8": GemmConfig(
            tile_m=256,
            tile_n=256,
            cluster_m=2,
            cluster_n=1,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            device_capacity=10,
        ),
        # SM120 persistent warp-MMA: (128, 128) pingpong wins for medium M
        # (1024 <= M < 4096), while (128, 192) cooperative maximizes L2 weight
        # reuse and throughput at production DiT shapes (M >= 4096).
        "sm120_128x128_pp_c1x1_s8": GemmConfig(
            tile_m=128,
            tile_n=128,
            pingpong=True,
            cluster_m=1,
            cluster_n=1,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            device_capacity=12,
        ),
        "sm120_128x192_c1x1_s8": GemmConfig(
            tile_m=128,
            tile_n=192,
            pingpong=False,
            cluster_m=1,
            cluster_n=1,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            device_capacity=12,
        ),
        # Hopper SM90 shape-adaptive 3-regime persistent WGMMA schedules.
        "sm90_128x192_pp_c1x1_s8": GemmConfig(
            tile_m=128,
            tile_n=192,
            pingpong=True,
            cluster_m=1,
            cluster_n=1,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "sm90_128x192_pp_c2x1_s4": GemmConfig(
            tile_m=128,
            tile_n=192,
            pingpong=True,
            cluster_m=2,
            cluster_n=1,
            is_dynamic_persistent=True,
            max_swizzle_size=4,
            device_capacity=9,
        ),
        "sm90_128x192_pp_c2x1_s8": GemmConfig(
            tile_m=128,
            tile_n=192,
            pingpong=True,
            cluster_m=2,
            cluster_n=1,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            device_capacity=9,
        ),
    }
    return gemm_gated, configs


def _fused_linear_swiglu_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_fused_linear_swiglu",
    mutates_args=[],
    fake_impl=_fused_linear_swiglu_fake,
)
def fused_linear_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.silu(gate) * up`` for ``[gate; up] = x @ weight.T`` in one CuTe-DSL GEMM.

    ``weight`` has shape ``[2*N, K]`` with ``gate`` in ``[:N]`` and ``up`` in
    ``[N:]`` (standard ``MergedColumnParallelLinear`` layout). Registered as a
    custom op so it stays opaque under ``torch.compile`` and CUDA graph capture.
    """
    loaded = _load_quack_swiglu()
    if loaded is None:
        raise RuntimeError(
            "quack SM90/SM100/SM120 fused linear+SwiGLU backend is unavailable"
        )
    cap = _supported_device_capacity()
    if cap is None:
        raise RuntimeError(
            "fused_linear_swiglu requires SM90, SM100/SM103, or SM120 CUDA GPU"
        )
    gemm_gated, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    schedule_key = _select_schedule_key(cap, x2d.shape[0], weight.shape[0])
    _, postact = gemm_gated(
        x2d,
        weight.t(),
        activation="swiglu",
        store_preact=False,
        concat_layout=("B",),
        tuned=False,
        config=configs[schedule_key],
    )
    if not torch.cuda.is_current_stream_capturing():
        _WARMED_KEYS.add((x.device.index, schedule_key, x.dtype))
    return postact.reshape(*x.shape[:-1], weight.shape[0] // 2)


def _static_reject_reason(linear: Any) -> str | None:
    """Input-independent guards: whether ``linear`` may ever use fused SwiGLU."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        linear = linear.base_layer
    if _load_quack_swiglu() is None:
        return "quack gemm_gated unavailable"
    if not is_unquantized_linear(linear):
        return "quantized linear"
    if getattr(linear, "bias", None) is not None:
        return "bias present"
    if getattr(linear, "gather_output", False) and getattr(linear, "tp_size", 1) > 1:
        return "multi-rank gather_output"
    weight = getattr(linear, "weight", None)
    if weight is None:
        return "missing weight"
    if weight.dtype != torch.bfloat16:
        return f"unsupported weight dtype {weight.dtype}"
    if not getattr(weight, "_sglang_layerwise_offloaded", False):
        if weight.dim() != 2:
            return "non-2D weight"
        n2, k = weight.shape
        if n2 == 0 or (n2 & 31) != 0 or (k & 15) != 0:
            return f"unaligned weight shape ({n2}, {k})"
    return None


def can_use_linear_swiglu_static(linear: Any) -> bool:
    """Input-independent guards: whether ``linear`` may ever use fused SwiGLU."""
    return _static_reject_reason(linear) is None


_VERDICTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _input_independent_ok(linear: Any) -> bool:
    if not _is_supported_swiglu_arch():
        return False
    return can_use_linear_swiglu_static(linear)


def _has_forward_hooks(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks)


def can_use_linear_swiglu(
    linear: nn.Module, x: torch.Tensor, *, activation: nn.Module | None = None
) -> bool:
    """Whether ``silu(gate) * up`` of ``linear(x)`` can use the fused CuTe-DSL GEMM."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() >= 2
        and x.is_contiguous()
        and x.numel() > 0
    ):
        return False
    cap = _supported_device_capacity()
    if cap is None:
        return False
    if (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or _has_forward_hooks(linear)
        or (activation is not None and _has_forward_hooks(activation))
    ):
        return False
    if isinstance(linear, BaseLayerWithLoRA):
        if linear.lora_active or _has_forward_hooks(linear.base_layer):
            return False
        base = linear.base_layer
    else:
        base = linear
    weight = getattr(base, "weight", None)
    if (
        weight is None
        or not weight.is_cuda
        or weight.device != x.device
        or weight.dtype != torch.bfloat16
        or weight.dim() != 2
        or not weight.is_contiguous()
    ):
        return False
    n2, k = weight.shape
    m = x.numel() // x.shape[-1]
    min_m = _SM120_MIN_M if cap == 12 else _SM90_SM100_MIN_M
    if (
        x.shape[-1] != k
        or m < min_m
        or (cap == 9 and not _sm90_fills_waves(m, n2))
        or k < _MIN_K
        or n2 < _MIN_N2
        or (k & 15) != 0
        or (n2 & 31) != 0
    ):
        return False
    if torch.compiler.is_compiling():
        return _input_independent_ok(linear)
    if torch.cuda.is_current_stream_capturing():
        schedule_key = _select_schedule_key(cap, m, n2)
        if (x.device.index, schedule_key, x.dtype) not in _WARMED_KEYS:
            return False
    verdict = _VERDICTS.get(linear)
    if verdict is None:
        verdict = _VERDICTS[linear] = _input_independent_ok(linear)
    return verdict


def _site_reject_reason(site: nn.Module) -> str | None:
    linear = getattr(site, FUSED_LINEAR_SWIGLU.metadata(site), None)
    return "missing linear" if linear is None else _static_reject_reason(linear)


FUSED_LINEAR_SWIGLU = LinearQualityGatedFusion(
    name="fused linear+SwiGLU",
    marker_attr="_sgl_fused_swiglu_linear_attr",
    enabled_attr="_sgl_fused_swiglu_enabled",
    verdicts=_VERDICTS,
    reject_reason=_site_reject_reason,
)
