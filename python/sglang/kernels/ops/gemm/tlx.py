"""gfx950 BF16/FP16 GEMM from upstream ``tlx.ops.mm``, vendored as ``tlx_mm``.

``linear`` runs ``x @ weight.T`` for an ``[N, K]`` weight and ``x`` of any leading
dims and strides, any M/N/K. Rejected (see ``mm_supported``): other or mixed dtypes,
empty inputs, and BF16 single rows when the TLX build has no ``tlx.amd_packed_dot2``.
Bias is not part of the contract, and the caller gates the architecture. Runtime requirements are in
``sglang/kernels/jit/utils/tlx_runtime.py``.
"""

import functools

import torch


def mm_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``linear(x, weight)`` handles these operands; host-only, never reads device data."""
    if x.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != x.dtype:
        return False
    # mm sends bf16 single rows to a packed GEMV built on tlx.amd_packed_dot2, which uTLX 3.9.0.post6 lacks;
    # drop the check once the minimum uTLX has it.
    bf16_single_row = x.dtype == torch.bfloat16 and x.numel() == x.shape[-1]
    return x.numel() > 0 and (not bf16_single_row or _has_packed_dot2())


@functools.cache
def _has_packed_dot2() -> bool:
    import triton.language.extra.tlx as tlx

    return hasattr(tlx, "amd_packed_dot2")


def linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``x @ weight.T`` for a ``[N, K]`` weight, over any leading dims of ``x``."""
    from sglang.kernels.jit.utils.tlx_runtime import (
        add_missing_hip_options,
        add_missing_triton_knobs,
        inline_intra_wave_pipeline_stages,
    )
    from sglang.kernels.ops.gemm.tlx_mm import mm

    add_missing_triton_knobs()
    add_missing_hip_options()
    inline_intra_wave_pipeline_stages()
    out = mm(x.reshape(-1, x.shape[-1]), weight.t())
    return out.view(*x.shape[:-1], weight.shape[0])
