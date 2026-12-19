"""gfx950 GEMMs from upstream ``tlx.ops``: BF16/FP16 ``tlx.ops.mm`` (vendored as ``tlx_mm``) and FP8 ``tlx.ops.mm_fp8``
(vendored as ``tlx_mm_fp8``).

``linear`` runs ``x @ weight.T`` for an ``[N, K]`` weight and ``x`` of any leading
dims and strides, any M/N/K. Rejected (see ``mm_supported``): other or mixed dtypes,
empty inputs, and BF16 single rows. Bias is not part of the contract, and the caller
gates the architecture. Runtime requirements are in
``sglang/kernels/jit/utils/tlx_runtime.py``.
"""

import torch


def mm_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether ``linear(x, weight)`` handles these operands; host-only, never reads device data."""
    if x.dtype not in (torch.bfloat16, torch.float16) or weight.dtype != x.dtype:
        return False
    # mm sends bf16 single rows to a packed GEMV built on tlx.amd_packed_dot2, which uTLX lacks.
    return x.numel() > 0 and not (
        x.dtype == torch.bfloat16 and x.numel() == x.shape[-1]
    )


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


def mm_fp8_supported(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether ``mm_fp8(a, ., b, .)`` handles these operands: E4M3 ``a [M, K]`` and ``b [N, K]``, both row-major, K a
    multiple of 128; host-only, never reads device data."""
    return (
        a.dtype == b.dtype == torch.float8_e4m3fn
        and a.dim() == b.dim() == 2
        and a.shape[1] == b.shape[1]
        and a.shape[0] > 0
        and a.shape[1] % 128 == 0
        and a.stride(1) == b.stride(1) == 1
        and a.stride(0) == a.shape[1]
        and b.stride(0) == b.shape[1]
    )


def mm_fp8(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor | None = None,
    config=None,
) -> torch.Tensor:
    """BF16 ``(a @ b.T) * a_scale[:, None] * b_scale[None, :]`` for E4M3 ``a [M, K]`` / ``b [N, K]`` and FP32 scales of
    M / N elements (any shape that views as 1-D), FP32 accumulation: the contract of aiter's ``gemm_a8w8`` CK kernels.
    ``out``: a BF16 ``[M, N]`` destination with unit column stride (e.g. a row block of a larger output). ``config``:
    a ``tlx_mm_fp8.Config`` tile for the single-launch simple kernel instead of the kernel's own route (a caller's
    measured table for shapes the route does not serve well). The caller checks ``mm_fp8_supported``."""
    from sglang.kernels.jit.utils.tlx_runtime import (
        add_missing_hip_options,
        add_missing_triton_knobs,
        inline_intra_wave_pipeline_stages,
    )
    from sglang.kernels.ops.gemm.tlx_mm_fp8 import mm_fp8 as _mm_fp8

    add_missing_triton_knobs()
    add_missing_hip_options()
    inline_intra_wave_pipeline_stages()
    return _mm_fp8(
        a, a_scale.reshape(-1).float(), b, b_scale.reshape(-1).float(), out, config
    )
