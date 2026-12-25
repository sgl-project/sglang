# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 linear + SwiGLU via SM100 2-CTA CuTe-DSL epilogue, gated by quality.

DiT SwiGLU MLPs compute ``F.silu(gate) * up`` over a fused ``[gate; up]``
up-projection ``[M, 2*N]``. Running a standalone GEMM followed by a separate
SwiGLU kernel materializes the full ``[M, 2*N]`` intermediate in HBM (e.g.
2.16 GiB per layer at ``M=37888, 2*N=28672``). Fusing SwiGLU directly into the
SM100 2-CTA GEMM epilogue with ``store_preact=False`` eliminates the intermediate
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
from sglang.kernels.ops.diffusion.common.platform import platform_key
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion
from sglang.srt.utils.custom_op import register_custom_op

# Minimum matrix extents where the SM100 2-CTA (256x256) persistent epilogue
# reliably outperforms standalone cuBLAS + SwiGLU.
_MIN_M = 512
_MIN_K = 1024
_MIN_N2 = 2048


@functools.lru_cache(maxsize=1)
def _load_quack_swiglu():
    """Return ``(gemm_gated, sm100_config)`` or ``None`` if unavailable."""
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_gated
    except Exception:
        return None
    # 2-CTA Blackwell persistent GEMM with raster swizzle 8 keeps L2 reuse high
    # on large [2*N, K] MLP weights and avoids DRAM-power throttling under TDP.
    config = GemmConfig(
        tile_m=256,
        tile_n=256,
        cluster_m=2,
        cluster_n=1,
        is_dynamic_persistent=True,
        max_swizzle_size=8,
        device_capacity=10,
    )
    return gemm_gated, config


def _fused_linear_swiglu_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_fused_linear_swiglu",
    mutates_args=[],
    fake_impl=_fused_linear_swiglu_fake,
)
def fused_linear_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.silu(gate) * up`` for ``[gate; up] = x @ weight.T`` in one SM100 GEMM.

    ``weight`` has shape ``[2*N, K]`` with ``gate`` in ``[:N]`` and ``up`` in
    ``[N:]`` (standard ``MergedColumnParallelLinear`` layout). Registered as a
    custom op so it stays opaque under ``torch.compile`` and CUDA graph capture.
    """
    loaded = _load_quack_swiglu()
    if loaded is None:
        raise RuntimeError("quack SM100 fused linear+SwiGLU backend is unavailable")
    gemm_gated, config = loaded
    x2d = x.reshape(-1, x.shape[-1])
    _, postact = gemm_gated(
        x2d,
        weight.t(),
        activation="swiglu",
        store_preact=False,
        concat_layout=("B",),
        tuned=False,
        config=config,
    )
    return postact.view(*x.shape[:-1], weight.shape[0] // 2)


def _is_unquantized(linear: Any) -> bool:
    if getattr(linear, "quant_config", None) is not None:
        return False
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None:
        return True
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

    return isinstance(quant_method, UnquantizedLinearMethod)


def _static_reject_reason(linear: Any) -> str | None:
    """Input-independent guards: whether ``linear`` may ever use fused SwiGLU."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        linear = linear.base_layer
    if _load_quack_swiglu() is None:
        return "quack gemm_gated unavailable"
    if not _is_unquantized(linear):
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


def _is_supported_sm10x_arch() -> bool:
    arch = current_arch()
    return arch.cuda is not None and arch.cuda.major == 10


def _input_independent_ok(linear: Any) -> bool:
    if not _is_supported_sm10x_arch():
        return False
    return can_use_linear_swiglu_static(linear)


def can_use_linear_swiglu(linear: Any, x: torch.Tensor) -> bool:
    """Whether ``silu(gate) * up`` of ``linear(x)`` can use the SM100 fused GEMM."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() >= 2
        and x.is_contiguous()
        and x.numel() > 0
    ):
        return False
    if isinstance(linear, BaseLayerWithLoRA):
        if linear.lora_active:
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
    if (
        x.shape[-1] != k
        or m < _MIN_M
        or k < _MIN_K
        or n2 < _MIN_N2
        or (k & 15) != 0
        or (n2 & 31) != 0
    ):
        return False
    if torch.compiler.is_compiling():
        return _input_independent_ok(linear)
    verdict = _VERDICTS.get(linear)
    if verdict is None:
        verdict = _VERDICTS[linear] = _input_independent_ok(linear)
    return verdict


def _site_reject_reason(site: nn.Module) -> str | None:
    linear = getattr(site, FUSED_LINEAR_SWIGLU.metadata(site), None)
    return "missing linear" if linear is None else _static_reject_reason(linear)


class _LinearSwiGLUFusion(QualityGatedFusion):
    def mark(self, module: nn.Module, metadata: Any = True) -> None:
        if platform_key() in ("npu", "musa"):
            return
        super().mark(module, metadata)

    def mount(self, root: nn.Module) -> bool:
        _VERDICTS.clear()
        return super().mount(root)

    def unmount(self, root: nn.Module) -> None:
        _VERDICTS.clear()
        super().unmount(root)


FUSED_LINEAR_SWIGLU = _LinearSwiGLUFusion(
    name="fused linear+SwiGLU",
    marker_attr="_sgl_fused_swiglu_linear_attr",
    enabled_attr="_sgl_fused_swiglu_enabled",
    reject_reason=_site_reject_reason,
)
