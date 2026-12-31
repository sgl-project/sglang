"""Fused SAM window-unpartition and residual-add kernel wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_window_unpartition_add_module(hidden_size: int) -> Module:
    if hidden_size <= 0 or hidden_size % 8 != 0:
        raise ValueError(
            f"Unsupported hidden_size {hidden_size}. Must be a positive multiple of 8."
        )
    args = make_cpp_args(hidden_size, is_arch_support_pdl())
    return load_jit(
        "window_unpartition_add",
        *args,
        cuda_files=["elementwise/window_unpartition_add.cuh"],
        cuda_wrappers=[("window_unpartition_add", f"window_unpartition_add<{args}>")],
    )


def window_unpartition_add(
    windows: torch.Tensor,
    shortcut: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    """Restore SAM windows and add the residual without padded intermediates.

    ``windows`` is ``[num_windows, window_size, window_size, C]`` and
    ``shortcut`` ``[B, H, W, C]`` (BHWC or BCHW-permuted), bf16 on CUDA with
    ``C % 8 == 0``; the output keeps ``shortcut``'s strides.
    """
    module = _jit_window_unpartition_add_module(shortcut.shape[-1])
    output = torch.empty_strided(
        shortcut.shape, shortcut.stride(), dtype=shortcut.dtype, device=shortcut.device
    )
    module.window_unpartition_add(output, windows, shortcut, window_size)
    return output
