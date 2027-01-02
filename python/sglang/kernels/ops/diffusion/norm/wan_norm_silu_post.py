# SPDX-License-Identifier: Apache-2.0
"""Wan normalization post-ops with the native L2 denominator supplied.

Two chains, told apart by the denominator's dtype: FP32 end to end (an FP32
activation, or a BF16 one whose norm CUDA autocast promoted), and the BF16
chain of a BF16 activation outside autocast, which rounds to BF16 after every
op and returns BF16.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float32)


@cache_once
def _module(
    x_dtype: torch.dtype,
    affine_dtype: torch.dtype,
    channels_last: bool,
    half_chain: bool,
) -> Module:
    if current_arch().cuda is None:
        raise RuntimeError("wan_norm_silu_post requires NVIDIA CUDA")
    if x_dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"wan_norm_silu_post unsupported input dtype {x_dtype}; "
            f"expected one of {_SUPPORTED_DTYPES}"
        )
    if affine_dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"wan_norm_silu_post unsupported affine dtype {affine_dtype}; "
            f"expected one of {_SUPPORTED_DTYPES}"
        )
    if half_chain and (
        x_dtype is not torch.bfloat16 or affine_dtype is not torch.bfloat16
    ):
        raise ValueError(
            "wan_norm_silu_post half_chain requires bfloat16 input and affine weights"
        )
    args = make_cpp_args(x_dtype, affine_dtype, channels_last, half_chain)
    return load_jit(
        "wan_norm_silu_post",
        *args,
        cuda_files=["elementwise/wan_norm_silu_post.cuh"],
        extra_cuda_cflags=["--fmad=false"],
        cuda_wrappers=[("run", f"wan_norm_silu_post<{args}>")],
    )


def _resolve_layout(x: torch.Tensor) -> bool | None:
    """Return True for channels_last_3d, False for contiguous NCDHW, or None."""
    if x.ndim != 5 or x.numel() == 0:
        return None
    if x.is_contiguous() and math.prod(x.shape[2:]) % 4 == 0:
        return False
    if x.is_contiguous(memory_format=torch.channels_last_3d) and x.shape[1] % 4 == 0:
        return True
    return None


def _storage(x: torch.Tensor, channels_last: bool) -> torch.Tensor:
    return x.permute(0, 2, 3, 4, 1).view(-1) if channels_last else x.view(-1)


@register_custom_op(mutates_args=["out"])
def _wan_norm_silu_post(
    x: torch.Tensor,
    denominator: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    scale: float,
    channels_last: bool,
) -> None:
    half_chain = denominator.dtype != torch.float32
    _module(x.dtype, gamma.dtype, channels_last, half_chain).run(
        _storage(x, channels_last),
        denominator.view(-1),
        gamma.view(-1),
        None if bias is None else bias.view(-1),
        _storage(out, channels_last),
        x.shape[1],
        math.prod(x.shape[2:]),
        scale,
    )


def wan_norm_silu_post(
    x: torch.Tensor,
    denominator: torch.Tensor,
    gamma: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    scale: float | None = None,
) -> torch.Tensor:
    channels_last = _resolve_layout(x)
    if channels_last is None:
        raise ValueError(
            "wan_norm_silu_post requires a non-empty 5D contiguous "
            "(spatial % 4 == 0) or channels_last_3d (channels % 4 == 0) tensor, "
            f"got shape {tuple(x.shape)}"
        )
    expected_denom_shape = (x.shape[0], 1, *x.shape[2:])
    if denominator.shape != expected_denom_shape:
        raise ValueError(
            f"wan_norm_silu_post expected denominator shape {expected_denom_shape}, "
            f"got {tuple(denominator.shape)}"
        )
    out = torch.empty_like(x, dtype=denominator.dtype)
    _wan_norm_silu_post(
        x,
        denominator,
        gamma,
        bias,
        out,
        x.shape[1] ** 0.5 if scale is None else scale,
        channels_last,
    )
    return out


__all__ = ["wan_norm_silu_post"]
