# SPDX-License-Identifier: Apache-2.0
"""SM120 (RTX PRO 6000 Blackwell, 188 SMs) CuTe-DSL persistent BF16 GEMM &
fused Linear+GELU(tanh) routing for FluxTransformer2DModel (FLUX.1).

Strictly auto-enabled on NVIDIA Blackwell SM120 (188 SMs) when quack is
available and request_allows_lossless() holds so quality="exact" stays
100% bit-exact untouched. Every dispatched (M, N, K) shape is empirically
gated against SM120 cuBLAS / cublasLt-GELU across FLUX.1 double-stream and
single-stream blocks (512^2..2048^2).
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
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.mlp import FeedForward
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)

_SM120_QUACK_WARMED: set[tuple[str, int, int, int, int, bool]] = set()
_PLAIN_LINEAR_TYPES = (
    nn.Linear,
    ColumnParallelLinear,
    RowParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
)


def is_sm120_quack_supported(device_index: int) -> bool:
    return is_sm120_188sm_quack_supported(device_index)


def _is_plain_unquantized_linear(layer: nn.Module) -> bool:
    # Strict type check automatically excludes LoRA wrappers and quantized subclasses.
    layer_type = type(layer)
    if layer_type not in _PLAIN_LINEAR_TYPES:
        return False
    if has_forward_hooks(layer):
        return False
    if layer_type is nn.Linear:
        return True
    if not isinstance(getattr(layer, "quant_method", None), UnquantizedLinearMethod):
        return False
    if getattr(layer, "skip_bias_add", False):
        return False
    if get_tp_world_size() != 1:
        return False
    return True


def _sm120_quack_linear_eligible(m: int, n: int, k: int) -> bool:
    # Empirically tuned on RTX PRO 6000 Blackwell (SM120, 188 SMs) against
    # cuBLAS BF16 GEMM across FLUX.1 double- and single-stream shapes.
    if (n, k) == (3072, 3072):
        return (
            m in (1024, 2048) or (3584 <= m <= 8192) or (m >= 12288 and m % 1024 == 0)
        )
    if (n, k) == (9216, 3072):
        return m in (2048, 4096, 6144, 9728)
    if (n, k) == (3072, 12288):
        return m in (1024, 4096, 6144, 8192) or (m >= 12288 and m % 2048 == 0)
    return False


def _sm120_quack_gelu_eligible(m: int, n: int, k: int) -> bool:
    # Empirically tuned against cublasLt Linear+GELU(tanh) on SM120 (188 SMs).
    if (n, k) == (12288, 3072):
        return m in (256, 512) or (768 <= m <= 16384)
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


def run_flux_linear(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    fast_out = try_sm120_quack_linear(layer, x)
    if fast_out is not None:
        return fast_out
    out = layer(x)
    return out[0] if isinstance(out, tuple) else out


def try_sm120_quack_flux_qkv(
    attn: nn.Module,
    x: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None,
) -> (
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]
    | None
):
    if (
        not x.is_cuda
        or x.dtype is not torch.bfloat16
        or not request_allows_lossless()
        or not is_sm120_quack_supported(x.device.index)
        or has_forward_hooks(attn)
    ):
        return None
    if getattr(attn, "use_fused_qkv", False):
        qkv = run_flux_linear(attn.to_qkv, x)
        query, key, value = qkv.chunk(3, dim=-1)
    else:
        query = run_flux_linear(attn.to_q, x)
        key = run_flux_linear(attn.to_k, x)
        value = run_flux_linear(attn.to_v, x)

    encoder_query = encoder_key = encoder_value = None
    if encoder_hidden_states is not None:
        if getattr(attn, "use_fused_added_qkv", False):
            enc_qkv = run_flux_linear(attn.to_added_qkv, encoder_hidden_states)
            encoder_query, encoder_key, encoder_value = enc_qkv.chunk(3, dim=-1)
        else:
            encoder_query = run_flux_linear(attn.add_q_proj, encoder_hidden_states)
            encoder_key = run_flux_linear(attn.add_k_proj, encoder_hidden_states)
            encoder_value = run_flux_linear(attn.add_v_proj, encoder_hidden_states)
    return query, key, value, encoder_query, encoder_key, encoder_value


def run_flux_feed_forward(ff: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if (
        type(ff) is FeedForward
        and len(ff.net) == 3
        and isinstance(ff.net[1], nn.Dropout)
        and ff.net[1].p == 0.0
        and not has_forward_hooks(ff)
        and not has_forward_hooks(ff.net[1])
        and x.is_cuda
        and x.dtype is torch.bfloat16
        and request_allows_lossless()
        and is_sm120_quack_supported(x.device.index)
    ):
        hidden = ff.net[0](x)
        return run_flux_linear(ff.net[2], hidden)
    return ff(x)
