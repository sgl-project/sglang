# SPDX-License-Identifier: Apache-2.0
"""Shared SM120 (Blackwell) CuTe-DSL / QuACK helpers for diffusion GEMMs.

Pure PyTorch + lazy ``quack`` utilities with zero ``multimodal_gen`` imports
and zero import-time ``cutlass`` / ``quack`` loading.
"""

from __future__ import annotations

import functools
from functools import cache
from typing import Any

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from sglang.kernels.arch import current_arch

RangeTable = dict[tuple[int, int], tuple[tuple[int, int], ...]]


def is_sm120_cuda() -> bool:
    """Return True strictly on NVIDIA CUDA SM120 (12.0), excluding HIP/ROCm."""
    arch = current_arch()
    return arch.cuda is not None and arch.cuda.is_sm(12, 0)


@cache
def is_sm120_188sm_cuda(device_index: int) -> bool:
    """Return True strictly on 188-SM RTX PRO 6000 Blackwell (SM120) CUDA GPUs."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    prop = torch.cuda.get_device_properties(device_index)
    return (prop.major, prop.minor, prop.multi_processor_count) == (12, 0, 188)


@cache
def load_quack_gemm_interface() -> Any | None:
    """Lazily import ``quack.gemm_interface`` or return None if unavailable."""
    try:
        import quack.gemm_interface as quack_gemm_interface

        return quack_gemm_interface
    except Exception:
        return None


@cache
def is_sm120_188sm_quack_supported(
    device_index: int,
    required_attrs: tuple[str, ...] = ("gemm", "gemm_act"),
) -> bool:
    """Return True on 188-SM SM120 CUDA when ``quack.gemm_interface`` exposes ``required_attrs``."""
    if not is_sm120_188sm_cuda(device_index):
        return False
    qgi = load_quack_gemm_interface()
    if qgi is None:
        return False
    return all(callable(getattr(qgi, attr, None)) for attr in required_attrs)


def sm120_gemm_config(
    tile_m: int,
    tile_n: int,
    *,
    pingpong: bool = False,
    swap_ab: bool = False,
) -> Any:
    """Build a persistent SM120 ``quack.gemm_config.GemmConfig``."""
    from quack.gemm_config import GemmConfig

    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        pingpong=pingpong,
        swap_ab=swap_ab,
        cluster_m=1,
        cluster_n=1,
        is_dynamic_persistent=True,
        max_swizzle_size=8,
        device_capacity=12,
    )


@functools.lru_cache(maxsize=1)
def load_sm120_gemm_configs() -> dict[str, Any] | None:
    """Return the standard pinned SM120 CuTe-DSL tile configs, or None if quack is unavailable."""
    try:
        c128_128 = sm120_gemm_config(128, 128)
        c128_128_pp = sm120_gemm_config(128, 128, pingpong=True)
        c128_128_pp_sw = sm120_gemm_config(128, 128, pingpong=True, swap_ab=True)
        c128_160 = sm120_gemm_config(128, 160)
        c128_160_pp = sm120_gemm_config(128, 160, pingpong=True)
        c128_160_sw = sm120_gemm_config(128, 160, swap_ab=True)
        c128_192 = sm120_gemm_config(128, 192)
        c128_192_sw = sm120_gemm_config(128, 192, swap_ab=True)
    except Exception:
        return None
    return {
        "128x128": c128_128,
        "128x128_pp": c128_128_pp,
        "128x128_pp_sw": c128_128_pp_sw,
        "128x160": c128_160,
        "128x160_pp": c128_160_pp,
        "128x160_sw": c128_160_sw,
        "128x160_swap": c128_160_sw,
        "128x192": c128_192,
        "128x192_sw": c128_192_sw,
        "128x192_swap": c128_192_sw,
    }


@functools.lru_cache(maxsize=1)
def load_sm120_bias_gelu_residual_epilogues() -> (
    tuple[Any, Any, Any, dict[str, Any]] | None
):
    """Lazily build SM120 CuTe-DSL bias, bias+GELU(tanh), and gated-residual epilogues."""
    configs = load_sm120_gemm_configs()
    if configs is None:
        return None
    try:
        from quack.activation import gelu_tanh_approx
        from quack.epilogue.frontend import gemm_epilogue
        from quack.epilogue.ops import RowVecLoad
    except Exception:
        return None

    @gemm_epilogue(ops={"bias": RowVecLoad("bias")})
    def _bias_d_epi(acc, bias):
        return {"D": acc + bias}

    @gemm_epilogue(ops={"bias": RowVecLoad("bias")})
    def _gelu_bias_d_epi(acc, bias):
        return {"D": gelu_tanh_approx(acc + bias)}

    @gemm_epilogue(ops={"bias": RowVecLoad("bias"), "gate": RowVecLoad("gate")})
    def _gated_residual_bias_epi(acc, c, bias, gate):
        return {"D": c + (acc + bias) * gate}

    return _bias_d_epi, _gelu_bias_d_epi, _gated_residual_bias_epi, configs


def has_forward_hooks(module: nn.Module, *, include_global: bool = False) -> bool:
    """Return True if ``module`` (or optionally global registry) carries forward hooks."""
    if getattr(module, "_forward_hooks", None) or getattr(
        module, "_forward_pre_hooks", None
    ):
        return True
    if include_global:
        return bool(
            nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
        )
    return False


def is_aligned_bf16_tensor(t: Any, device: torch.device) -> bool:
    """Return True iff ``t`` is a plain contiguous 16B-aligned BF16 tensor on ``device``."""
    return (
        isinstance(t, torch.Tensor)
        and not isinstance(t, DTensor)
        and t.device == device
        and t.dtype is torch.bfloat16
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def shape_in_ranges(ranges: RangeTable, m: int, n: int, k: int) -> bool:
    return any(lo <= m <= hi for lo, hi in ranges.get((n, k), ()))


def check_aligned_bf16_gemm_tensors(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    require_bias: bool = False,
    require_aligned_bias: bool = False,
    check_autocast: bool = True,
    div_n: int = 8,
    div_k: int = 8,
) -> tuple[int, int, int] | None:
    """Validate BF16 GEMM operands and return ``(m, n, k)`` or None."""
    if (
        not isinstance(x, torch.Tensor)
        or x.device.type != "cuda"
        or not is_aligned_bf16_tensor(x, x.device)
        or x.ndim < 2
        or x.numel() == 0
    ):
        return None
    if (
        check_autocast
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") is not torch.bfloat16
    ):
        return None
    if not is_aligned_bf16_tensor(weight, x.device) or weight.ndim != 2:
        return None
    n, k = weight.shape
    if x.shape[-1] != k or n % div_n or k % div_k:
        return None
    if require_bias and bias is None:
        return None
    if bias is not None:
        if require_aligned_bias:
            if not is_aligned_bf16_tensor(bias, x.device) or bias.ndim != 1:
                return None
        elif (
            not isinstance(bias, torch.Tensor)
            or isinstance(bias, DTensor)
            or bias.device != x.device
            or bias.dtype is not torch.bfloat16
            or bias.ndim != 1
            or not bias.is_contiguous()
        ):
            return None
        if bias.shape[0] != n:
            return None
    if out is not None and (
        not is_aligned_bf16_tensor(out, x.device)
        or tuple(out.shape) != (*x.shape[:-1], n)
    ):
        return None
    if torch.is_grad_enabled() and (
        x.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        return None
    return x.numel() // k, n, k


def run_sm120_quack_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    m: int,
    n: int,
    k: int,
    activation: str | None,
    warmed: set[Any],
    key: Any,
    out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Launch SM120 QuACK tuned GEMM / GEMM+act with cold-capture protection."""
    cold = key not in warmed
    with torch.cuda.device(x.device):
        if cold and torch.cuda.is_current_stream_capturing():
            return None
        qgi = load_quack_gemm_interface()
        if qgi is None:
            return None
        out_2d = x.new_empty((m, n)) if out is None else out.view(m, n)
        if activation is None and bias is None:
            qgi.gemm(
                x.view(m, k),
                weight.T,
                out=out_2d,
                tuned=True,
                split_k=None,
            )
        else:
            qgi.gemm_act(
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
            warmed.add(key)
    return out_2d.view(*x.shape[:-1], n)


def run_sm120_quack_swiglu(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    m: int,
    n_total: int,
    k: int,
    warmed: set[Any],
    key: Any,
) -> torch.Tensor | None:
    """Launch SM120 QuACK fused ``gemm_gated_out(..., activation='swiglu', concat_layout='B')``."""
    cold = key not in warmed
    with torch.cuda.device(x.device):
        if cold and torch.cuda.is_current_stream_capturing():
            return None
        qgi = load_quack_gemm_interface()
        if qgi is None:
            return None
        n_half = n_total // 2
        out_2d = x.new_empty((m, n_half))
        qgi.gemm_gated_out(
            x.view(m, k),
            weight.T,
            None,
            out_2d,
            activation="swiglu",
            tuned=True,
            concat_layout="B",
        )
        if cold:
            warmed.add(key)
    return out_2d.view(*x.shape[:-1], n_half)
