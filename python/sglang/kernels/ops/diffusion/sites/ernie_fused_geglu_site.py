# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 linear + GeGLU via Hopper SM90 CuTe-DSL epilogue, gated by quality.

ERNIE-Image MLPs compute ``F.gelu(gate) * up`` over a merged ``[gate; up]``
projection ``[M, 2*N]``. At high resolutions (e.g. 2048x2048, ``M >= 8192``,
``2*N = 24576``), materializing the intermediate ``[M, 2*N]`` BF16 tensor writes
and reads ~800 MiB per layer. Fusing GeGLU into the SM90 CuTe-DSL GEMM epilogue
with ``store_preact=False`` and ``concat_layout=("B",)`` eliminates that HBM
round-trip without mutating weights, while reducing FP64-oracle error by >2x
(GeGLU is evaluated directly on the FP32 accumulator before a single BF16 round).

Gated under ``quality="lossless"`` / ``"high"`` via ``QualityGatedFusion`` and
unmounted under ``quality="exact"``.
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

# Minimum token count where SM90 CuTe-DSL concat_layout=("B",) GeGLU beats
# cuBLAS + shared-memory LUT GeGLU inside CUDA Graph replay.
_MIN_M = 8192
_MIN_K = 1024
_MIN_N2 = 4096


@functools.lru_cache(maxsize=1)
def _load_quack_geglu():
    try:
        from quack.gemm_interface import gemm_gated
    except Exception:
        return None
    return gemm_gated


def _ernie_fused_linear_geglu_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0] // 2))


@register_custom_op(
    op_name="diffusion_ernie_fused_linear_geglu",
    mutates_args=[],
    fake_impl=_ernie_fused_linear_geglu_fake,
)
def ernie_fused_linear_geglu(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.gelu(gate) * up`` for ``[gate; up] = x @ weight.T`` in one SM90 GEMM."""
    gemm_gated = _load_quack_geglu()
    if gemm_gated is None:
        raise RuntimeError("quack SM90 fused linear+GeGLU backend is unavailable")
    x2d = x.reshape(-1, x.shape[-1])
    _, postact = gemm_gated(
        x2d,
        weight.t(),
        activation="geglu",
        store_preact=False,
        concat_layout=("B",),
        dynamic_scheduler=True,
        tuned=True,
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
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        return "LoRA wrapper"
    if not _is_unquantized(linear):
        return "quantized linear"
    if getattr(linear, "bias", None) is not None:
        return "has bias"
    if getattr(linear, "gather_output", False) and getattr(linear, "tp_size", 1) > 1:
        return "multi-rank gather_output"
    weight = getattr(linear, "weight", None)
    if weight is None:
        return "missing weight"
    if not weight.is_cuda or weight.dtype is not torch.bfloat16:
        return "non-CUDA or non-BF16 weight"
    if weight.ndim != 2 or not weight.is_contiguous():
        return "non-contiguous 2D weight"
    n2, k = weight.shape
    if n2 < _MIN_N2 or k < _MIN_K or n2 % 32 != 0 or k % 16 != 0:
        return f"weight shape {(n2, k)} outside SM90 GeGLU bounds"
    return None


def _is_sm90_supported() -> bool:
    if torch.version.hip is not None or not torch.cuda.is_available():
        return False
    if not current_arch().is_sm(9, 0):
        return False
    return _load_quack_geglu() is not None


_STATIC_CACHE: weakref.WeakKeyDictionary[nn.Module, bool] = weakref.WeakKeyDictionary()


def can_use_ernie_fused_geglu(linear: Any, x: torch.Tensor) -> bool:
    if (
        not _is_sm90_supported()
        or torch.is_grad_enabled()
        or not x.is_cuda
        or x.dtype is not torch.bfloat16
        or not x.is_contiguous()
    ):
        return False
    ok = _STATIC_CACHE.get(linear)
    if ok is None:
        ok = _static_reject_reason(linear) is None
        if isinstance(linear, nn.Module):
            _STATIC_CACHE[linear] = ok
    if not ok:
        return False
    m = x.numel() // x.shape[-1]
    if m < _MIN_M or x.shape[-1] != linear.weight.shape[1]:
        return False
    return True


def _site_reject_reason(site: nn.Module) -> str | None:
    linear = getattr(site, ERNIE_FUSED_GEGLU.metadata(site), None)
    return "missing linear" if linear is None else _static_reject_reason(linear)


class _ErnieLinearGeGLUFusion(QualityGatedFusion):
    def mark(self, module: nn.Module, metadata: Any = True) -> None:
        if platform_key() in ("npu", "musa"):
            return
        super().mark(module, metadata)

    def mount(self, root: nn.Module) -> bool:
        _STATIC_CACHE.clear()
        return super().mount(root)

    def unmount(self, root: nn.Module) -> None:
        _STATIC_CACHE.clear()
        super().unmount(root)


ERNIE_FUSED_GEGLU = _ErnieLinearGeGLUFusion(
    name="ERNIE SM90 fused linear+GeGLU",
    marker_attr="_sgl_ernie_fused_geglu_linear_attr",
    enabled_attr="_sgl_ernie_fused_geglu_enabled",
    reject_reason=_site_reject_reason,
)
