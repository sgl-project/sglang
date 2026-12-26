"""Fused linear + tanh-GELU via the cublasLt GELU epilogue, gated by quality.

Many diffusion DiT FeedForwards compute ``gelu(linear(x), approximate="tanh")``
as a standalone up-projection GEMM followed by a separate, bandwidth-bound GELU
kernel over the ``[tokens, 4*dim]`` MLP intermediate. ``torch._addmm_activation``
folds the bias-add and GELU into the GEMM epilogue (cublasLt), removing the
extra kernel launch and the intermediate HBM round-trip. cublasLt's GELU is the
tanh-approximate GELU (max abs diff ~5e-6 vs ``F.gelu(approximate="tanh")`` in
fp32), so for half-precision inference the fused path differs from the
reference only at bf16/fp16 rounding-order level -- close, but not bit-exact.

Because it is not bit-exact, the fused path is a ``"lossless"``-tier fast path
(see ``SamplingParams.quality``): model code marks its GELU up-projection sites
with ``FUSED_LINEAR_GELU.mark`` (unmounted: bit-exact reference path), and the
denoising stage mounts it at batch boundaries for ``quality="lossless"`` (the
default) and ``"high"`` requests and unmounts it for ``"exact"``. Mounting is
all-or-nothing per transformer: if any marked site fails the static guards
(quantized weights, missing bias, non-half dtype, ...) no site on that
transformer is fused. A mounted site still runs its linear's forward while a
LoRA adapter on that linear adds output: the epilogue multiplies only the base
weight.

The fused GEMM is exposed as a registered custom op (``register_custom_op``)
exactly like the other diffusion kernels (e.g. qknorm_rope), so it stays a
single opaque op under ``torch.compile`` -- no graph break.
"""

from __future__ import annotations

import weakref
from typing import Any

import torch
import torch.nn as nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.platform import platform_key
from sglang.kernels.ops.diffusion.sites.quality_gate import QualityGatedFusion
from sglang.srt.utils.custom_op import register_custom_op

# ``torch._addmm_activation`` is the (private but stable) entry point to the
# cublasLt GEMM+bias+activation epilogue. Guard for builds where it is absent
# so the reference path is always available.
_HAS_ADDMM_ACTIVATION = hasattr(torch, "_addmm_activation")


def _fused_linear_gelu_tanh_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@register_custom_op(
    op_name="diffusion_fused_linear_gelu_tanh",
    mutates_args=[],
    fake_impl=_fused_linear_gelu_tanh_fake,
)
def fused_linear_gelu_tanh(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """``gelu_tanh(x @ weight.T + bias)`` fused in the GEMM epilogue.

    ``weight`` is ``[out, in]`` (nn.Linear / sglang linear layout). Registered
    as a custom op so it is opaque under torch.compile.

    Two epilogues serve this contract because neither covers the other's
    hardware: cublasLt everywhere it is tuned, and the FlyDSL TDM GEMM on
    gfx1250, whose hipBLASLt epilogue is unusable (see
    ``_vendor_gelu_epilogue_is_slow``).
    """
    from sglang.multimodal_gen.runtime.layers.linear import (
        apply_unquantized_linear,
        flydsl_gelu_epilogue_available,
        flydsl_linear_gelu_tanh,
        use_flydsl_linear_gelu_tanh,
    )

    if flydsl_gelu_epilogue_available():
        if use_flydsl_linear_gelu_tanh(x, weight, bias):
            return flydsl_linear_gelu_tanh(x, weight, bias)
        # Operands the TDM kernel turns down keep a separate GELU; the vendor
        # epilogue this would otherwise reach is the slow one.
        return torch.nn.functional.gelu(
            apply_unquantized_linear(x, weight, bias), approximate="tanh"
        )
    x2d = x.reshape(-1, x.shape[-1])
    out = torch._addmm_activation(bias, x2d, weight.t(), use_gelu=True)
    return out.view(*x.shape[:-1], weight.shape[0])


def _is_unquantized(linear: Any) -> bool:
    """True iff ``linear`` carries plain, unquantized weights."""
    # Quantized checkpoints can leave selected layers unquantized via their
    # exclude list; keep every layer of a quantized model on the reference
    # path (all-or-nothing would reject the model anyway).
    if getattr(linear, "quant_config", None) is not None:
        return False
    quant_method = getattr(linear, "quant_method", None)
    if quant_method is None:
        # Plain nn.Linear has no quant_method.
        return True
    from sglang.multimodal_gen.runtime.layers.linear import UnquantizedLinearMethod

    return isinstance(quant_method, UnquantizedLinearMethod)


def _static_reject_reason(linear: Any) -> str | None:
    """Why ``linear`` may never use the epilogue, or None if it may.

    Input-independent guards: requires the fused API and an unquantized,
    bias'd, non-bias-deferring linear with a half-precision 2D weight. A
    column-parallel layer that gathers across multiple ranks is excluded (the
    per-shard fused op would skip the cross-rank gather);
    ``gather_output=False`` sharded layers are fine because the local shard is
    exactly what the reference forward multiplies. The weight's *device* is
    deliberately not checked here -- under CPU offload the weights live on CPU
    between requests -- the runtime guard checks the input device per call.
    A LoRA wrapper is judged by the layer it wraps, whose weight the epilogue
    multiplies; whether its adapter adds output is a per-call check.
    """
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if isinstance(linear, BaseLayerWithLoRA):
        linear = linear.base_layer
    if not _HAS_ADDMM_ACTIVATION:
        return "torch._addmm_activation unavailable"
    if not _is_unquantized(linear):
        return "quantized linear"
    if getattr(linear, "skip_bias_add", False):
        return "skip_bias_add (bias returned separately)"
    if getattr(linear, "gather_output", False) and getattr(linear, "tp_size", 1) > 1:
        return "multi-rank gather_output"
    weight = getattr(linear, "weight", None)
    bias = getattr(linear, "bias", None)
    if weight is None or bias is None:
        return "missing bias or non-2D weight"
    # A layerwise-offloaded weight is a shared (1,) placeholder whenever its
    # layer is not on the device, so only the shape is judged at use time.
    if weight.dim() != 2 and not getattr(weight, "_sglang_layerwise_offloaded", False):
        return "missing bias or non-2D weight"
    if weight.dtype not in (torch.bfloat16, torch.float16):
        return f"non-half weight dtype {weight.dtype}"
    if bias.dtype != weight.dtype:
        return f"bias dtype {bias.dtype} != weight dtype {weight.dtype}"
    return None


def can_use_linear_gelu_static(linear: Any) -> bool:
    """Input-independent guards: whether ``linear`` may ever use the epilogue."""
    return _static_reject_reason(linear) is None


# Input-independent verdict per linear, computed on first use; mounting and
# unmounting clear it so a re-mount re-reads the linear.
_VERDICTS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


# On SM12.x, cublasLt's GELU epilogue picks a slower tile schedule than
# GEMM + native GELU for small token counts whose intermediate fits inside L2
# (e.g. FLUX text stream M=512, N=12288). Once M >= 2048 and the BF16/FP16
# intermediate reaches >= 50 MB (M * N >= 25_000_000), eliminating the GDDR7
# round-trip makes the fused epilogue consistently faster across production
# image and video DiT up-projections.
_SM120_MIN_M = 2048
_SM120_MIN_OUTPUT_ELEMENTS = 25_000_000


def _vendor_gelu_epilogue_is_slow() -> bool:
    """Archs whose vendor BLAS GELU epilogue is slower than GEMM + GELU at every M."""
    arch = current_arch()
    # Measured on gfx1250: hipBLASLt runs the epilogue as a Tensile MT32x16x32
    # kernel ~13x slower than GEMM + GELU at every M (249 ms vs 19 ms at M=90000).
    # The FlyDSL TDM GEMM carries its own epilogue and is dispatched ahead of
    # this, so gfx1250 is only held back where that kernel is unavailable.
    hip = arch.hip
    return hip is not None and hip.gcn_arch.startswith("gfx12")


def _shape_benefits_from_gelu_epilogue(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether cublasLt's GELU epilogue beats GEMM + GELU for ``(x, weight)`` on this arch."""
    if not current_arch().is_sm_at_least(12):
        return True
    if x.ndim < 2 or x.shape[-1] <= 0 or weight.ndim != 2:
        return False
    m = x.numel() // x.shape[-1]
    n = weight.shape[0]
    return m >= _SM120_MIN_M and m * n >= _SM120_MIN_OUTPUT_ELEMENTS


def _input_independent_ok(linear: Any) -> bool:
    from sglang.multimodal_gen.runtime.layers.linear import (
        flydsl_gelu_epilogue_available,
    )

    if _vendor_gelu_epilogue_is_slow() and not flydsl_gelu_epilogue_available():
        return False
    return can_use_linear_gelu_static(linear)


def can_use_linear_gelu(linear: Any, x: torch.Tensor) -> bool:
    """Whether ``gelu(linear(x))`` can use the fused cublasLt epilogue now."""
    from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

    if not (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)):
        return False
    # the epilogue reads the base weight only; an active adapter needs the forward
    if isinstance(linear, BaseLayerWithLoRA) and linear.lora_active:
        return False
    weight = getattr(linear, "weight", None)
    if weight is None or x.dtype != weight.dtype:
        return False
    if not _shape_benefits_from_gelu_epilogue(x, weight):
        return False
    if torch.compiler.is_compiling():
        # dynamo guards on the cache's size, so reading it recompiles per linear
        return _input_independent_ok(linear)
    verdict = _VERDICTS.get(linear)
    if verdict is None:
        verdict = _VERDICTS[linear] = _input_independent_ok(linear)
    return verdict


def _site_reject_reason(site: nn.Module) -> str | None:
    linear = getattr(site, FUSED_LINEAR_GELU.metadata(site), None)
    return "missing linear" if linear is None else _static_reject_reason(linear)


class _LinearGeluFusion(QualityGatedFusion):
    def mark(self, module: nn.Module, metadata: Any = True) -> None:
        # The cublasLt GELU epilogue is CUDA-only.
        if platform_key() in ("npu", "musa"):
            return
        super().mark(module, metadata)

    def mount(self, root: nn.Module) -> bool:
        _VERDICTS.clear()
        return super().mount(root)

    def unmount(self, root: nn.Module) -> None:
        _VERDICTS.clear()
        super().unmount(root)


# A site's marker metadata names its up-projection linear, whose output feeds
# ``F.gelu(..., approximate="tanh")``.
FUSED_LINEAR_GELU = _LinearGeluFusion(
    name="fused linear+GELU",
    marker_attr="_sgl_fused_gelu_linear_attr",
    enabled_attr="_sgl_fused_gelu_enabled",
    reject_reason=_site_reject_reason,
)
