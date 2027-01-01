# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX PRO 6000 Blackwell, 188 SMs) CuTe-DSL persistent BF16 GEMM and
fused Linear+GELU(tanh) routing for WanTransformer3DModel (Wan2.1 / Wan2.2).

Auto-enabled only on NVIDIA Blackwell SM120 (188 SMs) when quack is available
and request_allows_lossless() holds so quality="exact" stays bit-exact.
"""

from __future__ import annotations

from functools import cache

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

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
_RangeTable = dict[tuple[int, int], tuple[tuple[int, int], ...]]

# Inclusive M ranges per (N, K) measured on 188-SM RTX PRO 6000 against
# SM120 cuBLAS / cublasLt-GELU across Wan 1.3B, 5B, and 14B families.
_LINEAR_M_RANGES: _RangeTable = {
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
_GELU_M_RANGES: _RangeTable = {
    # Wan 1.3B / 5B / 14B FFN up-projection + GELU(tanh)
    (8960, 1536): ((1024, 6144), (12288, _MAX_TOKENS)),
    (14336, 3072): ((4096, _MAX_TOKENS),),
    (13824, 5120): ((8192, _MAX_TOKENS),),
}


@cache
def is_sm120_quack_supported(device_index: int) -> bool:
    if not torch.cuda.is_available() or torch.version.hip:
        return False
    prop = torch.cuda.get_device_properties(device_index)
    if (prop.major, prop.minor, prop.multi_processor_count) != (12, 0, 188):
        return False
    try:
        from quack.gemm_interface import gemm_act
    except ImportError:
        return False
    return callable(gemm_act)


def _is_sm120_cuda_input(x: torch.Tensor) -> bool:
    if (
        torch.compiler.is_compiling()
        or not isinstance(x, torch.Tensor)
        or x.device.type != "cuda"
    ):
        return False
    dev_idx = x.device.index
    return dev_idx is not None and is_sm120_quack_supported(dev_idx)


def _has_forward_hooks(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _plain_linear_weights(
    layer: nn.Module,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    # Strict type check excludes LoRA wrappers and quantized subclasses.
    if (
        type(layer) not in _WAN_LINEAR_TYPES
        or _has_forward_hooks(layer)
        or type(layer.quant_method) is not UnquantizedLinearMethod
        or layer.skip_bias_add
        or layer.tp_size != 1
        or layer.bias is None
    ):
        return None
    return layer.weight, layer.bias


def _shape_in_ranges(ranges: _RangeTable, m: int, n: int, k: int) -> bool:
    return any(lo <= m <= hi for lo, hi in ranges.get((n, k), ()))


def _is_aligned_bf16_tensor(t: torch.Tensor, device: torch.device) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and not isinstance(t, DTensor)
        and t.device == device
        and t.dtype is torch.bfloat16
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def _check_tensors(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[int, int, int] | None:
    if (
        not request_allows_lossless()
        or not _is_aligned_bf16_tensor(x, x.device)
        or x.ndim < 2
        or x.numel() == 0
    ):
        return None
    if (
        torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") is not torch.bfloat16
    ):
        return None
    if (
        not _is_aligned_bf16_tensor(weight, x.device)
        or weight.ndim != 2
        or not _is_aligned_bf16_tensor(bias, x.device)
        or bias.ndim != 1
    ):
        return None
    n, k = weight.shape
    if x.shape[-1] != k or bias.shape[0] != n or n % 8 or k % 8:
        return None
    if torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad or bias.requires_grad
    ):
        return None
    return x.numel() // k, n, k


def _run_sm120_quack_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    m: int,
    n: int,
    k: int,
    activation: str | None,
) -> torch.Tensor | None:
    dev_idx = x.device.index
    op_key = "linear" if activation is None else activation
    key = (op_key, dev_idx, m, n, k)
    cold = key not in _SM120_QUACK_WARMED
    with torch.cuda.device(x.device):
        if cold and torch.cuda.is_current_stream_capturing():
            return None
        from quack.gemm_interface import gemm_act

        out_2d = x.new_empty((m, n))
        gemm_act(
            x.view(m, k),
            weight.T,
            bias=bias,
            activation=activation,
            postact_out=out_2d,
            store_preact=False,
            tuned=True,
            split_k=None,
        )
        if cold:
            _SM120_QUACK_WARMED.add(key)
    return out_2d.view(*x.shape[:-1], n)


def _try_sm120_quack_weights(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    ranges: _RangeTable,
    activation: str | None,
) -> torch.Tensor | None:
    checked = _check_tensors(x, weight, bias)
    if checked is None:
        return None
    m, n, k = checked
    if not _shape_in_ranges(ranges, m, n, k):
        return None
    return _run_sm120_quack_gemm(x, weight, bias, m=m, n=n, k=k, activation=activation)


def _try_sm120_quack_layer(
    layer: nn.Module,
    x: torch.Tensor,
    *,
    ranges: _RangeTable,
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
