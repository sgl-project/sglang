"""Precompute bit-exact FP32 hyper-connection gates and apply them after the block."""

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
def _jit_module(hc_count: int, hidden_size: int, dtype: torch.dtype) -> Module:
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("HC early gates require BF16 or FP16")
    if (
        hc_count < 1
        or not 0 < hidden_size <= 16384
        or hidden_size % 512
        or (hc_count * hidden_size) % 2048
    ):
        raise ValueError(
            "Expected positive HC, H in 512..16384 (multiple of 512), "
            "and HC * H divisible by 2048"
        )
    args = make_cpp_args(hc_count, hidden_size, is_arch_support_pdl(), dtype)
    kernel = f"HcEarlyGateExact<{args}>"
    return load_jit(
        "hc_early_gate_exact",
        *args,
        cuda_files=["elementwise/hc_early_gate_exact.cuh"],
        cuda_wrappers=[
            ("gate", f"{kernel}::gate"),
            ("apply", f"{kernel}::apply"),
        ],
    )


def _vector_input(x: torch.Tensor, align_bytes: int) -> torch.Tensor:
    # Check raw data_ptr alignment (covers DLPack/sub-storage views with offset 0).
    if x.data_ptr() % align_bytes != 0 or not x.is_contiguous():
        return x.clone(memory_format=torch.contiguous_format)
    return x


def hc_inject_gate_exact(
    normed_residual: torch.Tensor, inject_weight: torch.Tensor
) -> torch.Tensor:
    """Return [M, HC] FP32 gates, including the sigmoid and factor of two."""
    x_2d = normed_residual.reshape(-1, normed_residual.shape[-1])
    rows, width = x_2d.shape
    hc = inject_weight.shape[0]
    if hc < 1 or width % hc:
        raise ValueError("Expected positive HC dividing the residual width")
    module = _jit_module(hc, width // hc, x_2d.dtype)
    gates = torch.empty((rows, hc), device=x_2d.device, dtype=torch.float32)
    module.gate(_vector_input(x_2d, 16), _vector_input(inject_weight, 16), gates)
    return gates


def hc_combine_apply_exact(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    gates: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    """Apply one saved gate per row and branch, rounding once to residual.dtype."""
    orig_shape = residual.shape
    y_2d = block_output.reshape(-1, hidden_size)
    r_2d = residual.reshape(-1, hc_count * hidden_size)
    g_2d = gates.reshape(-1, hc_count)
    module = _jit_module(hc_count, hidden_size, r_2d.dtype)
    out = torch.empty_like(r_2d, memory_format=torch.contiguous_format)
    module.apply(
        _vector_input(y_2d, 32),
        _vector_input(r_2d, 32),
        _vector_input(g_2d, 4),
        out,
    )
    return out.reshape(orig_shape)
