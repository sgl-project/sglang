"""CUDA/HIP JIT elementwise 3-way add: out = bf16(bf16(a + b) + c)."""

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
def _jit_add3_module() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "add3_bf16",
        *args,
        cuda_files=["elementwise/add3.cuh"],
        cuda_wrappers=[("run", f"Add3Kernel<{args}>::launch")],
        extra_cuda_cflags=["--use_fast_math"],
    )


def add3(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    prefetch_bc: bool = False,
) -> torch.Tensor:
    """out = bf16(bf16(a + b) + c); double rounding matches the unfused add
    pair bit-for-bit. With prefetch_bc, b/c are loaded before the PDL wait —
    only safe when their producers are at least two kernels back."""
    if not (a.shape == b.shape == c.shape):
        raise ValueError(
            "a, b, and c must have the same shape, got "
            f"{tuple(a.shape)}, {tuple(b.shape)}, and {tuple(c.shape)}"
        )
    if out is None:
        out = torch.empty_like(a)
    elif out.shape != a.shape:
        raise ValueError(
            f"out shape {tuple(out.shape)} must match input shape {tuple(a.shape)}"
        )
    module = _jit_add3_module()
    module.run(a.view(-1), b.view(-1), c.view(-1), out.view(-1), prefetch_bc)
    return out


__all__ = ["add3"]
