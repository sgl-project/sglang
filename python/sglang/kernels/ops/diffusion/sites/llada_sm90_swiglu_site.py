# SPDX-License-Identifier: Apache-2.0
"""Hopper SM90 TMA-multicast CuTe-DSL fused linear+SwiGLU site for LLaDA-Image.

Eliminates the full ``[M, 2*H]`` BF16 pre-activation buffer write/read and
standalone ``act_and_mul_kernel`` launch in ``LLaDAImageFeedForward`` by fusing
SwiGLU directly into the Hopper SM90 persistent CuTe-DSL GEMM epilogue with
``store_preact=False`` and shape-adaptive TMA cluster-multicast schedules.

Because SwiGLU executes on the FP32 accumulator before rounding once to BF16
(yielding strictly lower FP64-oracle RMS error than the two-step BF16 reference),
this fast path is gated under ``quality="lossless"`` / ``"high"`` via
``QualityGatedFusion`` and unmounted under ``quality="exact"``.
"""

from __future__ import annotations

import functools
import weakref
from typing import Any

import torch
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.platform import platform_key
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion
from sglang.srt.utils.custom_op import register_custom_op

_MIN_M = 1024
_MIN_K = 1024
_MIN_N2 = 2048

_VERDICTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_WARMED_KEYS: set[tuple[int, int, str]] = set()


@functools.lru_cache(maxsize=1)
def _load_quack_sm90_swiglu():
    """Return ``(gemm_gated, configs_dict)`` or ``None`` if quack is unavailable."""
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_gated
    except (ImportError, OSError, RuntimeError):
        return None
    configs = {
        "c1x2_160": GemmConfig(
            tile_m=128,
            tile_n=160,
            cluster_m=1,
            cluster_n=2,
            pingpong=True,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "c2x1_160": GemmConfig(
            tile_m=128,
            tile_n=160,
            cluster_m=2,
            cluster_n=1,
            pingpong=True,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "c1x2_192": GemmConfig(
            tile_m=128,
            tile_n=192,
            cluster_m=1,
            cluster_n=2,
            pingpong=True,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            device_capacity=9,
        ),
        "c2x1_192": GemmConfig(
            tile_m=128,
            tile_n=192,
            cluster_m=2,
            cluster_n=1,
            pingpong=True,
            is_dynamic_persistent=True,
            max_swizzle_size=8,
            device_capacity=9,
        ),
    }
    return gemm_gated, configs


def _select_sm90_schedule_name(m: int, n2: int) -> str:
    """Pick the fastest Hopper SM90 TMA cluster-multicast schedule for ``(m, n2)``."""
    if m >= 8192:
        return "c2x1_192"
    if (m % 256) == 0 and (n2 % 160) == 0:
        return "c2x1_160"
    if (n2 % 320) == 0:
        return "c1x2_160"
    return "c1x2_192"


def _llada_sm90_swiglu_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_llada_sm90_swiglu",
    mutates_args=[],
    fake_impl=_llada_sm90_swiglu_fake,
)
def llada_sm90_swiglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Fused BF16 ``F.silu(gate) * up`` over ``x @ weight.T`` on Hopper SM90."""
    loaded = _load_quack_sm90_swiglu()
    if loaded is None:
        raise RuntimeError("quack SM90 fused linear+SwiGLU backend is unavailable")
    gemm_gated, configs = loaded
    x2d = x.reshape(-1, x.shape[-1])
    m = x2d.shape[0]
    n2 = weight.shape[0]
    sched_name = _select_sm90_schedule_name(m, n2)
    _, postact = gemm_gated(
        x2d,
        weight.t(),
        activation="swiglu",
        store_preact=False,
        concat_layout=("B",),
        tuned=False,
        config=configs[sched_name],
    )
    _WARMED_KEYS.add((n2, weight.shape[1], sched_name))
    return postact.view(*x.shape[:-1], n2 // 2)


def _is_unquantized(linear: Any) -> bool:
    if getattr(linear, "quant_config", None) is not None:
        return False
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None:
        return True
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

    return isinstance(quant_method, UnquantizedLinearMethod)


def _has_hooks(module: Any) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
    )


def _static_reject_reason(linear: Any) -> str | None:
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        linear = linear.base_layer
    if _load_quack_sm90_swiglu() is None:
        return "quack gemm_gated unavailable"
    if not _is_unquantized(linear):
        return "quantized linear"
    if getattr(linear, "bias", None) is not None:
        return "bias present"
    if getattr(linear, "tp_size", 1) > 1:
        return "multi-rank tensor parallel"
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


def _is_supported_sm90_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(9, 0)


def _input_independent_ok(linear: Any) -> bool:
    if not _is_supported_sm90_arch():
        return False
    return _static_reject_reason(linear) is None


def can_use_llada_sm90_swiglu(linear: Any, x: torch.Tensor) -> bool:
    """Whether ``silu(gate) * up`` of ``linear(x)`` can use Hopper SM90 quack."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if (
        torch.is_grad_enabled()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.dim() < 2
        or not x.is_contiguous()
        or x.numel() == 0
    ):
        return False
    if _has_hooks(linear):
        return False
    if isinstance(linear, BaseLayerWithLoRA):
        if linear.lora_active:
            return False
        base = linear.base_layer
        if _has_hooks(base):
            return False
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
    sched_name = _select_sm90_schedule_name(m, n2)
    if (
        torch.cuda.is_current_stream_capturing()
        and (n2, k, sched_name) not in _WARMED_KEYS
    ):
        return False
    if torch.compiler.is_compiling():
        return _input_independent_ok(linear)
    verdict = _VERDICTS.get(linear)
    if verdict is None:
        verdict = _VERDICTS[linear] = _input_independent_ok(linear)
    return verdict


def _site_reject_reason(site: nn.Module) -> str | None:
    if not _is_supported_sm90_arch():
        return "not Hopper SM90"
    linear = getattr(site, LLADA_SM90_SWIGLU.metadata(site), None)
    return "missing linear" if linear is None else _static_reject_reason(linear)


class _LLaDASM90SwiGLUFusion(QualityGatedFusion):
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


LLADA_SM90_SWIGLU = _LLaDASM90SwiGLUFusion(
    name="LLaDA Hopper SM90 fused linear+SwiGLU",
    marker_attr="_sgl_llada_sm90_swiglu_linear_attr",
    enabled_attr="_sgl_llada_sm90_swiglu_enabled",
    reject_reason=_site_reject_reason,
)
