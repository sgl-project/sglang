"""SM100 Blackwell fused Linear + ReLU^2 ops for Cosmos3-Edge dense MLPs."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)


@functools.lru_cache(maxsize=8)
def _is_sm100_device(device_index: int) -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device_index)
    return major == 10 and minor in (0, 3)


@functools.lru_cache(maxsize=1)
def _load_quack_gemm_act():
    try:
        from quack.gemm_config import GemmConfig
        from quack.gemm_interface import gemm_act
    except Exception:
        return None
    small_m_cfg = GemmConfig(
        tile_m=256,
        tile_n=256,
        cluster_m=2,
        cluster_n=1,
        pingpong=False,
        device_capacity=10,
    )
    return gemm_act, small_m_cfg


def _is_unquantized_linear(linear: nn.Module) -> bool:
    if type(linear) not in (ColumnParallelLinear, nn.Linear):
        return False
    if getattr(linear, "gather_output", False):
        return False
    if getattr(linear, "_forward_hooks", None) or getattr(
        linear, "_forward_pre_hooks", None
    ):
        return False
    qmethod = getattr(linear, "quant_method", None)
    return qmethod is None or isinstance(qmethod, UnquantizedLinearMethod)


def can_use_sm100_quack_relu_sq(
    x: torch.Tensor,
    up_proj: nn.Module,
) -> bool:
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.ndim < 2
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not request_allows_lossless()
        or not _is_sm100_device(x.device.index or 0)
        or _load_quack_gemm_act() is None
        or not _is_unquantized_linear(up_proj)
        or getattr(up_proj, "bias", None) is not None
    ):
        return False
    weight = getattr(up_proj, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.device != x.device
        or weight.dtype != torch.bfloat16
        or weight.ndim != 2
        or not weight.is_contiguous()
    ):
        return False
    m = x.numel() // x.shape[-1]
    n, k = weight.shape
    return m >= 16 and k == x.shape[-1] and (k % 16) == 0 and (n % 16) == 0


def quack_linear_relu_sq(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``relu(x @ weight.T) ** 2`` in a single SM100 persistent CuTe-DSL GEMM."""
    loaded = _load_quack_gemm_act()
    assert loaded is not None
    gemm_act, small_m_cfg = loaded
    orig_prefix = x.shape[:-1]
    k = x.shape[-1]
    m = x.numel() // k
    x_2d = x.reshape(m, k)
    cfg = small_m_cfg if m <= 2048 else None
    _, postact = gemm_act(
        x_2d,
        weight.t(),
        activation="relu_sq",
        store_preact=False,
        tuned=False,
        config=cfg,
    )
    return postact.reshape(*orig_prefix, weight.shape[0])
