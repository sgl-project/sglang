# SPDX-License-Identifier: Apache-2.0
"""16-bit GEMMs on the high-precision steps of a step_precision request.

On those steps an FP8 linear dequantizes its resident weight and runs a 16-bit
GEMM (W8A16): the activations skip quantization, the weights keep their FP8
rounding, and no second copy of the weights is kept. Covered methods: the
online and checkpoint ``Fp8LinearMethod`` (per-tensor, per-channel and 128x128
block scales, except UE8M0-requantized blocks, Marlin and gfx1250) and both
ModelOpt FP8 methods. Other linears keep their own path on every step.
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.linear import LinearBase

# Set by the denoising stage around each step; one request runs at a time.
_HIGH_PRECISION = False


def set_high_precision_linear(enabled: bool) -> None:
    global _HIGH_PRECISION
    _HIGH_PRECISION = enabled


def _covered(method, layer) -> bool:
    fp8_mod = sys.modules.get("sglang.multimodal_gen.runtime.layers.quantization.fp8")
    if fp8_mod is not None and type(method) is fp8_mod.Fp8LinearMethod:
        if method.use_marlin or method.use_gfx1250_triton_fp8:
            return False
        return not (
            method.block_quant
            and getattr(layer.weight_scale_inv, "format_ue8m0", False)
        )
    mo = sys.modules.get(
        "sglang.multimodal_gen.runtime.layers.quantization.modelopt.step_precision"
    )
    return mo is not None and isinstance(method, mo.MODELOPT_FP8_LINEAR_METHODS)


def dequantized_weight(method, layer, dtype: torch.dtype) -> torch.Tensor:
    """The [out, in] weight a covered FP8 method's GEMM multiplies by, in ``dtype``."""
    fp8_mod = sys.modules.get("sglang.multimodal_gen.runtime.layers.quantization.fp8")
    if (
        fp8_mod is not None
        and isinstance(method, fp8_mod.Fp8LinearMethod)
        and method.block_quant
    ):
        rows, columns = layer.weight.shape
        block_rows, block_columns = method.quant_config.weight_block_size
        scale = layer.weight_scale_inv.float().repeat_interleave(block_rows, 0)
        scale = scale[:rows].repeat_interleave(block_columns, 1)[:, :columns]
        return (layer.weight.float() * scale).to(dtype)
    # Otherwise the FP8 weight is the [in, out] view of an [out, in] tensor, with
    # a per-tensor or per-output-channel scale.
    scale = layer.weight_scale.float()
    scale = scale.reshape(-1, 1) if scale.numel() > 1 else scale.reshape(())
    return (layer.weight.t().float() * scale).to(dtype)


def _wrap(method) -> None:
    # Wrap the instance's own apply (it may already carry the kernel API
    # logging wrapper), so isinstance checks on the method still hold.
    base_apply = method.apply

    def apply(layer, x, bias=None):
        if _HIGH_PRECISION and isinstance(x, torch.Tensor):
            return F.linear(x, dequantized_weight(method, layer, x.dtype), bias)
        return base_apply(layer, x, bias)

    method.apply = apply
    method._step_precision = True


def install_step_precision_linears(modules) -> int:
    """Let the covered FP8 linears under ``modules`` run W8A16 per step.

    Idempotent; returns how many linears can switch.
    """
    count = 0
    for root in modules:
        for module in root.modules():
            method = getattr(module, "quant_method", None)
            if not isinstance(module, LinearBase) or method is None:
                continue
            if not getattr(method, "_step_precision", False):
                if not _covered(method, module):
                    continue
                _wrap(method)
            count += 1
    return count
