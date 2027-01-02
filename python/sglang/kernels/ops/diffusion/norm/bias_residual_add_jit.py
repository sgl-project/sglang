# SPDX-License-Identifier: Apache-2.0
"""Conv bias + residual add in one pass, bit-exact against aten's two adds.

``(y + bias.view(1, C, 1, ...)) + h`` for a conv output ``y`` produced without its
bias: aten adds bf16 tensors in fp32 and rounds once per op, and so does the
kernel, so the fused result equals the eager chain bit for bit while the bias
pass's read + write of ``y`` disappears. Supports channels_last-dense tensors
(``C % 8 == 0``) and NCHW / NCDHW contiguous tensors (spatial ``% 8 == 0``);
``h`` must share ``y``'s shape and strides. bf16, CUDA only.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, Callable

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.diffusion.norm.channel_rmsnorm_silu_nhwc_jit import (
    is_channels_last_dense,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_VEC = 8
_ALIGN = 2 * _VEC


@cache_once
def _jit_module(channels_inner: bool) -> Module:
    args = make_cpp_args(channels_inner)
    return load_jit(
        "bias_residual_add",
        *args,
        cuda_files=["diffusion/bias_residual_add.cuh"],
        cuda_wrappers=[("run", f"bias_residual_add::Kernel<{args}>::run")],
    )


def bias_residual_add_builder(channels_inner: bool) -> Callable[[], Module]:
    """The module factory of one layout, for ``parallel_compile``."""
    return functools.partial(_jit_module, channels_inner)


def _same_layout(y: torch.Tensor, h: torch.Tensor) -> bool:
    # strides of size-1 dims are arbitrary (a squeezed frame dim differs between
    # a permuted view and a fresh tensor) and do not change the element order
    return all(
        hs == ys for size, hs, ys in zip(y.shape, h.stride(), y.stride()) if size > 1
    )


def _layout(y: torch.Tensor, bias: torch.Tensor, h: torch.Tensor) -> str | None:
    if not (
        y.is_cuda
        and not torch.compiler.is_compiling()
        and current_arch().cuda is not None
        and y.ndim in (4, 5)
        and y.numel() > 0
        and y.dtype is torch.bfloat16
        and h.dtype is torch.bfloat16
        and bias.dtype is torch.bfloat16
        and h.device == y.device
        and bias.device == y.device
        and h.shape == y.shape
        and _same_layout(y, h)
        and bias.numel() == y.shape[1]
        and bias.is_contiguous()
        and y.data_ptr() % _ALIGN == 0
        and h.data_ptr() % _ALIGN == 0
    ):
        return None
    channels = y.shape[1]
    if (
        is_channels_last_dense(y)
        and channels % _VEC == 0
        and bias.data_ptr() % _ALIGN == 0
    ):
        return "inner"
    if y.is_contiguous() and math.prod(y.shape[2:]) % _VEC == 0:
        return "outer"
    return None


def can_use_bias_residual_add(
    y: torch.Tensor, bias: torch.Tensor, h: torch.Tensor
) -> bool:
    return _layout(y, bias, h) is not None


def _fake(y, bias, h):
    return torch.empty_like(y)


@register_custom_op(op_name="bias_residual_add", mutates_args=[], fake_impl=_fake)
def bias_residual_add(
    y: torch.Tensor, bias: torch.Tensor, h: torch.Tensor
) -> torch.Tensor:
    """``(y + bias) + h`` with aten's per-op bf16 rounding; output keeps ``y``'s strides."""
    if h.shape != y.shape:
        raise ValueError(f"Shape mismatch: y {tuple(y.shape)} vs h {tuple(h.shape)}")
    channels = y.shape[1]
    channels_inner = is_channels_last_dense(y) and (
        not y.is_contiguous()
        or (channels % _VEC == 0 and bias.data_ptr() % _ALIGN == 0)
    )
    out = torch.empty_like(y)
    if channels_inner:
        dims = (0, *range(2, y.ndim), 1)
        out_flat = out.permute(*dims).view(-1)
        y_flat = y.permute(*dims).view(-1)
        h_flat = h.permute(*dims).view(-1)
        spatial = 1
    else:
        out_flat = out.view(-1)
        y_flat = y.view(-1)
        h_flat = h.view(-1)
        spatial = math.prod(y.shape[2:])
    _jit_module(channels_inner).run(
        out_flat, y_flat, h_flat, bias.view(-1), channels, spatial
    )
    return out


__all__ = [
    "bias_residual_add",
    "bias_residual_add_builder",
    "can_use_bias_residual_add",
]
