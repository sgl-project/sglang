"""CUDA JIT K3 MLA output gate: out = x * sigmoid(gate) in one kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils import is_npu

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_THREADS: int = 256
_is_npu = is_npu()


@cache_once
def _jit_mla_output_gate_module() -> Module:
    args = make_cpp_args(_THREADS, is_arch_support_pdl())
    return load_jit(
        "kimi_k3_mla_output_gate_" + str(_THREADS),
        *args,
        cuda_files=["kimi_k3/mla_output_gate.cuh"],
        cuda_wrappers=[("run", f"MlaOutputGateKernel<{args}>::run")],
        extra_cuda_cflags=["-O3"],
    )


def _strided_rows(gate: torch.Tensor) -> bool:
    # [T, H] rows with a unit inner stride, each row 8-byte aligned for the 4 x bf16
    # loads (e.g. a column slice of a merged GEMM output)
    return (
        gate.ndim == 2
        and gate.stride(1) == 1
        and gate.shape[1] % 4 == 0
        and gate.stride(0) % 4 == 0
        and gate.stride(0) >= gate.shape[1]
        and gate.data_ptr() % 8 == 0
    )


def covered(x: torch.Tensor, gate: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and gate.is_cuda
        and not _is_npu
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and x.shape == gate.shape
        and x.is_contiguous()
        and (gate.is_contiguous() or _strided_rows(gate))
        and x.numel() % 8 == 0
        and x.numel() > 0
    )


# Not fused_sigmoid_mul: this rounds sigmoid(gate) to bf16 before the multiply.
def kimi_k3_mla_output_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """out = bf16(x * bf16(sigmoid(gate))); double rounding matches the
    unfused torch.sigmoid + mul pair bit-for-bit. Caller checks covered()."""
    out = torch.empty_like(x)
    if gate.is_contiguous():
        span = gate.view(-1)
        row_vecs = gate_row_vecs = x.numel() // 4
    else:
        rows, width = gate.shape
        span = gate.as_strided(((rows - 1) * gate.stride(0) + width,), (1,))
        row_vecs, gate_row_vecs = width // 4, gate.stride(0) // 4
    _jit_mla_output_gate_module().run(
        x.view(-1), span, out.view(-1), row_vecs, gate_row_vecs
    )
    return out
