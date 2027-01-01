# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX PRO 6000 Blackwell, 188 SMs) CuTe-DSL persistent BF16 GEMM and
fused Linear+GELU(tanh) routing for WanTransformer3DModel (Wan2.1 / Wan2.2).

Auto-enabled only on NVIDIA Blackwell SM120 (188 SMs) when quack is available
and request_allows_lossless() holds so quality="exact" stays bit-exact.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion.gemm.sm120_quack_common import (
    RangeTable,
    check_aligned_bf16_gemm_tensors,
    has_forward_hooks,
    is_sm120_188sm_quack_supported,
    run_sm120_quack_gemm,
    shape_in_ranges,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)

_MAX_TOKENS = 131072
_SM120_QUACK_WARMED: set[tuple[str, int, int, int, int]] = set()
_WAN_LINEAR_TYPES = (ColumnParallelLinear, RowParallelLinear)

# Inclusive M ranges per (N, K) measured on 188-SM RTX PRO 6000 against
# SM120 cuBLAS / cublasLt-GELU across Wan 1.3B, 5B, and 14B families.
_LINEAR_M_RANGES: RangeTable = {
    # Wan2.1-1.3B (D=1536, FFN=8960)
    (4608, 1536): ((1536, _MAX_TOKENS),),
    (1536, 1536): ((3072, _MAX_TOKENS),),
    (1536, 8960): ((12288, _MAX_TOKENS),),
    # Wan2.2-5B (D=3072, FFN=14336)
    (9216, 3072): ((4096, _MAX_TOKENS),),
    (3072, 3072): ((3584, 8192), (14336, _MAX_TOKENS)),
    (3072, 14336): ((3584, 6144), (14336, _MAX_TOKENS)),
    # Wan2.1-14B / Wan2.2-A14B (D=5120, FFN=13824)
    (15360, 5120): ((8192, _MAX_TOKENS),),
    (5120, 5120): ((20480, _MAX_TOKENS),),
    (5120, 13824): ((20480, _MAX_TOKENS),),
}
_GELU_M_RANGES: RangeTable = {
    # Wan 1.3B / 5B / 14B FFN up-projection + GELU(tanh)
    (8960, 1536): ((1024, 6144), (12288, _MAX_TOKENS)),
    (14336, 3072): ((4096, _MAX_TOKENS),),
    (13824, 5120): ((8192, _MAX_TOKENS),),
}


def is_sm120_quack_supported(device_index: int) -> bool:
    return is_sm120_188sm_quack_supported(device_index, required_attrs=("gemm_act",))


def _is_sm120_cuda_input(x: torch.Tensor) -> bool:
    if (
        torch.compiler.is_compiling()
        or not isinstance(x, torch.Tensor)
        or x.device.type != "cuda"
    ):
        return False
    dev_idx = x.device.index
    return dev_idx is not None and is_sm120_quack_supported(dev_idx)


def _plain_linear_weights(
    layer: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    # Strict type check excludes LoRA wrappers and quantized subclasses.
    if (
        type(layer) not in _WAN_LINEAR_TYPES
        or has_forward_hooks(layer)
        or type(layer.quant_method) is not UnquantizedLinearMethod
        or layer.skip_bias_add
        or layer.tp_size != 1
        or layer.bias is None
    ):
        return None
    return layer.weight, layer.bias


def _check_tensors(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[int, int, int] | None:
    if not request_allows_lossless():
        return None
    return check_aligned_bf16_gemm_tensors(
        x,
        weight,
        bias,
        require_bias=True,
        require_aligned_bias=True,
    )


def _try_sm120_quack_weights(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    ranges: RangeTable,
    activation: str | None,
) -> torch.Tensor | None:
    checked = _check_tensors(x, weight, bias)
    if checked is None:
        return None
    m, n, k = checked
    if not shape_in_ranges(ranges, m, n, k):
        return None
    op_key = "linear" if activation is None else activation
    return run_sm120_quack_gemm(
        x,
        weight,
        bias,
        m=m,
        n=n,
        k=k,
        activation=activation,
        warmed=_SM120_QUACK_WARMED,
        key=(op_key, x.device.index, m, n, k),
    )


def _try_sm120_quack_layer(
    layer: nn.Module,
    x: torch.Tensor,
    *,
    ranges: RangeTable,
    activation: str | None,
) -> torch.Tensor | None:
    if not _is_sm120_cuda_input(x):
        return None
    weights = _plain_linear_weights(layer)
    if weights is None:
        return None
    weight, bias = weights
    return _try_sm120_quack_weights(
        x, weight, bias, ranges=ranges, activation=activation
    )


def try_sm120_quack_linear_weights(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor | None:
    if not _is_sm120_cuda_input(x):
        return None
    return _try_sm120_quack_weights(
        x, weight, bias, ranges=_LINEAR_M_RANGES, activation=None
    )


def try_sm120_quack_linear(layer: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    return _try_sm120_quack_layer(layer, x, ranges=_LINEAR_M_RANGES, activation=None)


def try_sm120_quack_linear_gelu_tanh(
    layer: nn.Module, x: torch.Tensor
) -> torch.Tensor | None:
    return _try_sm120_quack_layer(
        layer, x, ranges=_GELU_M_RANGES, activation="gelu_tanh_approx"
    )


def run_wan_linear(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    fast_out = try_sm120_quack_linear(layer, x)
    if fast_out is not None:
        return fast_out
    out = layer(x)
    return out[0] if isinstance(out, tuple) else out
