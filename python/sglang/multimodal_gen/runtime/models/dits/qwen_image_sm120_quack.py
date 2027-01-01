# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX PRO 6000 Blackwell) CuTe-DSL persistent BF16 GEMM and fused
Linear+GELU(tanh) fast paths for QwenImageTransformer2DModel.

Auto-enabled on SM120 (12.0, 188 SMs) for unquantized BF16 projections when
request_allows_lossless() holds (so quality=exact stays bit-exact on
the stock PyTorch/cuBLAS path). Zero extra weight VRAM, zero CLI flags/env
vars, and guarded against cold JIT compilation during CUDA Graph capture.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.gemm.sm120_quack_common import (
    check_aligned_bf16_gemm_tensors,
    has_forward_hooks,
    is_sm120_188sm_quack_supported,
    run_sm120_quack_gemm,
)
from sglang.multimodal_gen.runtime.distributed import get_tp_world_size
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)

_SM120_QUACK_WARMED: set[tuple[str, int, int, int, int, bool]] = set()
_PLAIN_LINEAR_TYPES = (ColumnParallelLinear, RowParallelLinear, ReplicatedLinear)


def is_sm120_quack_supported(device_index: int) -> bool:
    return is_sm120_188sm_quack_supported(device_index)


def _is_plain_unquantized_linear(layer: nn.Module) -> bool:
    # Strict type check automatically excludes LoRA wrappers and quantized subclasses.
    layer_type = type(layer)
    if layer_type not in _PLAIN_LINEAR_TYPES:
        return False
    if has_forward_hooks(layer):
        return False
    if not isinstance(getattr(layer, "quant_method", None), UnquantizedLinearMethod):
        return False
    if getattr(layer, "skip_bias_add", False):
        return False
    if layer_type is ColumnParallelLinear and getattr(layer, "gather_output", False):
        return False
    if layer_type is RowParallelLinear and get_tp_world_size() != 1:
        return False
    return True


def _sm120_quack_linear_eligible(m: int, n: int, k: int) -> bool:
    # Empirically tuned on RTX PRO 6000 Blackwell (SM120, 188 SMs) across
    # Qwen-Image resolutions (512^2..2048^2 and official aspect ratios).
    if (n, k) == (3072, 3072):
        return (1024 <= m <= 7168) or (m >= 12288 and m % 1024 == 0)
    if (n, k) == (3072, 12288):
        return m == 1024 or (3584 <= m <= 6144) or (m >= 14336 and m % 1024 == 0)
    return False


def _sm120_quack_gelu_eligible(m: int, n: int, k: int) -> bool:
    if (n, k) == (12288, 3072):
        return (
            (1 <= m <= 80)
            or (192 <= m <= 1536)
            or (3584 <= m <= 6144)
            or (6400 <= m <= 6720)
            or (m >= 8192 and m % 1024 == 0)
        )
    return False


def _check_common_operands(
    layer: nn.Module,
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, int, int, int] | None:
    if (
        torch.compiler.is_compiling()
        or not request_allows_lossless()
        or not _is_plain_unquantized_linear(layer)
    ):
        return None
    weight = getattr(layer, "weight", None)
    bias = getattr(layer, "bias", None)
    checked = check_aligned_bf16_gemm_tensors(x, weight, bias, out=out)
    if checked is None:
        return None
    m, n, k = checked
    return weight, bias, m, n, k


def try_sm120_quack_linear(
    layer: nn.Module,
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    checked = _check_common_operands(layer, x, out=out)
    if checked is None:
        return None
    weight, bias, m, n, k = checked
    dev_idx = x.device.index
    if not (
        _sm120_quack_linear_eligible(m, n, k) and is_sm120_quack_supported(dev_idx)
    ):
        return None
    return run_sm120_quack_gemm(
        x,
        weight,
        bias,
        m=m,
        n=n,
        k=k,
        activation=None,
        out=out,
        warmed=_SM120_QUACK_WARMED,
        key=("linear", dev_idx, m, n, k, bias is not None),
    )


def try_sm120_quack_linear_gelu_tanh(
    layer: nn.Module, x: torch.Tensor
) -> torch.Tensor | None:
    checked = _check_common_operands(layer, x)
    if checked is None:
        return None
    weight, bias, m, n, k = checked
    dev_idx = x.device.index
    if not (_sm120_quack_gelu_eligible(m, n, k) and is_sm120_quack_supported(dev_idx)):
        return None
    return run_sm120_quack_gemm(
        x,
        weight,
        bias,
        m=m,
        n=n,
        k=k,
        activation="gelu_tanh_approx",
        warmed=_SM120_QUACK_WARMED,
        key=("gelu_tanh", dev_idx, m, n, k, bias is not None),
    )


def try_sm120_quack_qkv(
    to_q: nn.Module,
    to_k: nn.Module,
    to_v: nn.Module,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    q = try_sm120_quack_linear(to_q, x)
    if q is None:
        return None
    k = try_sm120_quack_linear(to_k, x)
    if k is None:
        return None
    v = try_sm120_quack_linear(to_v, x)
    if v is None:
        return None
    return q, k, v
